//! A segment's model, and the segment made again from it (`Model`, `Reencoder`): byte for byte the
//! build's (K1), exact whatever rows are left out or however the rotation sums (K2), and the
//! model's encoding of a new row the segment's own (K3).

use calipers::{build, BuildOptions, Metric, Model, Rows, Scratch, Segment, Tolerance};

/// A small deterministic generator (xorshift), uniform in [-1, 1).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() as f64 + 1.0) / 2.0 * n as f64) as usize % n
    }
}

/// Clustered rows with a decaying spectrum, like embeddings.
fn data(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    let centres: Vec<f32> = (0..20 * d).map(|_| r.next()).collect();
    (0..n).flat_map(|i| { let c = (i * 7) % 20; (0..d).map(move |j| (c, j)) }).map(|(c, j)| centres[c * d + j] + r.next() / (1.0 + j as f32 * 0.2)).collect()
}

fn aligned(bytes: &[u8]) -> Vec<u64> {
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: the words hold at least bytes.len() bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    words
}

fn bytes(words: &[u64]) -> &[u8] {
    // SAFETY: the words' bytes.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }
}

fn dist2(a: &[f32], b: &[f32], metric: Metric) -> f64 {
    let n = |v: &[f32]| if metric == Metric::Cosine { v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt() } else { 1.0 };
    let (na, nb) = (n(a), n(b));
    a.iter().zip(b).map(|(&x, &y)| (x as f64 / na - y as f64 / nb).powi(2)).sum()
}

/// Rows given by a list of row indices into `all` (of `d` floats each).
struct Picked<'a> {
    all: &'a [f32],
    d: usize,
    rows: Vec<usize>,
}

impl Rows for Picked<'_> {
    fn len(&self) -> usize {
        self.rows.len()
    }
    fn dim(&self) -> usize {
        self.d
    }
    fn row(&self, r: usize, out: &mut [f32]) {
        out.copy_from_slice(&self.all[self.rows[r] * self.d..][..self.d]);
    }
}

/// A built index: the rows, their ids (row i is id 3i + 5), and the segment's bytes.
struct Built {
    rows: Vec<f32>,
    d: usize,
    ids: Vec<u64>,
    seg: Vec<u64>,
    #[allow(dead_code)]
    metric: Metric,
}

fn built(n: usize, d: usize, metric: Metric, seed: u64) -> Built {
    built_with(n, d, metric, seed, Vec::new(), Vec::new())
}

fn built_with(n: usize, d: usize, metric: Metric, seed: u64, levels: Vec<usize>, bits: Vec<usize>) -> Built {
    let rows = data(n, d, seed);
    let ids: Vec<u64> = (0..n as u64).map(|i| i * 3 + 5).collect();
    let mut o = BuildOptions::default();
    o.metric = metric;
    (o.levels, o.bits) = (levels, bits);
    let seg = aligned(&build(&rows, d, &ids, &o).unwrap());
    Built { rows, d, ids, seg, metric }
}

impl Built {
    fn segment(&self) -> Segment<'_> {
        Segment::from_bytes(bytes(&self.seg)).unwrap()
    }
    /// The model's bytes, as a host keeps them.
    fn model_words(&self) -> Vec<u64> {
        let seg = self.segment();
        let mut out = vec![0u8; seg.model_len()];
        seg.write_model(&mut out).unwrap();
        aligned(&out)
    }
    /// The row index of each place in the segment.
    fn row_of_place(&self) -> Vec<usize> {
        self.segment().ids().iter().map(|&id| ((id - 5) / 3) as usize).collect()
    }
}

/// Exact search of `seg` against brute force over the rows `alive` (by id): for 40 queries and
/// k of 1, 10 and 37, every bound holds and scoring the rows returned gives the true top k.
fn exact(seg: &Segment, rows: &[f32], d: usize, metric: Metric, alive: &[u64], queries: &[f32]) -> Result<(), String> {
    let mut scratch = Scratch::default();
    let row = |id: u64| &rows[((id - 5) / 3) as usize * d..][..d];
    for q in queries.chunks_exact(d) {
        let mut truth: Vec<(f64, u64)> = alive.iter().map(|&id| (dist2(q, row(id), metric), id)).collect();
        truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for k in [1, 10, 37] {
            let hits = seg.search(q, k, 0, Tolerance::default(), None, &mut scratch);
            let mut scored = Vec::new();
            for h in &hits {
                let true_d = dist2(q, row(h.id), metric);
                if !(h.lower <= true_d && true_d <= h.upper) {
                    return Err(format!("bounds {}..{} miss the distance {true_d} of row {}", h.lower, h.upper, h.id));
                }
                scored.push((true_d, h.id));
            }
            scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
            scored.truncate(k);
            if scored != truth[..k.min(truth.len())] {
                return Err(format!("top {k}: {scored:?} against {:?}", &truth[..k.min(truth.len())]));
            }
        }
    }
    Ok(())
}

/// The segment made again from the model on `threads` threads, the rows given in `order` (places)
/// in groups of `group`, those in `missing` never given, rotated plainly if `plain`; with the
/// rows given.
fn reencode(b: &Built, model: &Model, threads: usize, order: &[u32], group: usize, plain: bool, swap: Option<(usize, usize)>) -> (Vec<u64>, Vec<u64>) {
    let row_of = b.row_of_place();
    let seg_ids = b.segment().ids().to_vec();
    let mut out = vec![0u8; model.segment_len()];
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let present = pool.install(|| {
        let mut r = model.reencoder(&seg_ids, &mut out).unwrap();
        r.set_plain_rotation(plain);
        for g in order.chunks(group) {
            // (`swap`: place a is given place b's vector, as a hash that collided would)
            let rows = g.iter().map(|&p| row_of[match swap { Some((a, b)) if p as usize == a => b, _ => p as usize }]).collect();
            r.add(g, &Picked { all: &b.rows, d: b.d, rows }).unwrap();
        }
        let present = r.present().to_vec();
        r.finish().unwrap();
        present
    });
    (aligned(&out), present)
}

/// The rows of `seg_words` whose `present` bit is set, folded into a segment of their own.
fn folded(seg_words: &[u64], present: &[u64]) -> Vec<u64> {
    let seg = Segment::from_bytes(bytes(seg_words)).unwrap();
    let fold = seg.fold(Some(present), &[]);
    let mut out = vec![0u8; fold.len()];
    fold.write(&mut out).unwrap();
    aligned(&out)
}

#[test]
fn k1_reencode_is_byte_identical() {
    for (n, d, metric) in [(100_000, 64, Metric::L2), (20_000, 100, Metric::Cosine)] {
        let b = built(n, d, metric, 7 + d as u64);
        let model_words = b.model_words();
        let model = Model::from_bytes(bytes(&model_words)).unwrap();
        assert_eq!((model.rows(), model.dims(), model.metric()), (n, d, metric));
        assert!(model.segment_len() <= b.seg.len() * 8, "segment length");
        let in_order: Vec<u32> = (0..n as u32).collect();
        let mut shuffled = in_order.clone();
        let mut rng = Rng(99);
        for i in (1..n).rev() {
            shuffled.swap(i, rng.below(i + 1));
        }
        for threads in [1, 2, 4] {
            for (what, order, group) in [("segment order", &in_order, 4096), ("shuffled", &shuffled, 777)] {
                let (again, present) = reencode(&b, &model, threads, order, group, false, None);
                assert!(present.iter().map(|w| w.count_ones() as usize).sum::<usize>() == n);
                let len = model.segment_len();
                assert!(bytes(&again)[..len] == bytes(&b.seg)[..len], "{n} rows {metric:?}, {threads} threads, {what}: the bytes differ from the build's");
            }
        }
        // The model viewed in the segment makes the same.
        let seg = b.segment();
        let rows = Picked { all: &b.rows, d, rows: b.row_of_place() };
        let again = seg.reencode_to(&rows, |l| Ok(vec![0u8; l])).unwrap();
        assert!(again[..] == bytes(&b.seg)[..again.len()], "Segment::reencode_to");
    }
}

#[test]
fn k2_reencode_keeps_exactness() {
    for (n, d, metric) in [(30_000, 64, Metric::L2), (20_000, 100, Metric::Cosine)] {
        let b = built(n, d, metric, 11 + d as u64);
        let model_words = b.model_words();
        let model = Model::from_bytes(bytes(&model_words)).unwrap();
        // 3% of the rows never given (left out by the fold that follows), and a plain rotation.
        let order: Vec<u32> = (0..n as u32).filter(|p| p % 33 != 7).collect();
        let (again, present) = reencode(&b, &model, 2, &order, 5000, true, None);
        let seg_ids = b.segment().ids().to_vec();
        let alive: Vec<u64> = (0..n).filter(|&p| present[p / 64] >> (p % 64) & 1 == 1).map(|p| seg_ids[p]).collect();
        assert_eq!(alive.len(), order.len());
        let f = folded(&again, &present);
        let seg = Segment::from_bytes(bytes(&f)).unwrap();
        assert_eq!(seg.rows(), alive.len());
        exact(&seg, &b.rows, d, metric, &alive, &data(40, d, 1234)).unwrap();
        // And the plain rotation changes some codes, or it would stand in for nothing.
        let (gemm, _) = reencode(&b, &model, 2, &order, 5000, false, None);
        if gemm != again {
            eprintln!("k2 ({metric:?}): the plain rotation changed bytes; exact all the same");
        }
    }
}

#[test]
fn k4_reencode_without_the_farthest_row_keeps_bmax() {
    // A row added no farther out than `Model::bmax` changes no search of other lists (a host's
    // serializable locks rely on it), so every segment of a model keeps a bmax at least that
    // large: one made again without its farthest row too, and the fold that leaves the row out.
    for (n, d, metric) in [(20_000, 64, Metric::L2), (20_000, 100, Metric::Cosine)] {
        let b = built(n, d, metric, 13 + d as u64);
        let model_words = b.model_words();
        let model = Model::from_bytes(bytes(&model_words)).unwrap();
        let seg = b.segment();
        assert_eq!(model.bmax(), seg.bmax());
        let row_of = b.row_of_place();
        let norm = |p: usize| seg.encode(&b.rows[row_of[p] * d..][..d]).unwrap().norm as f64;
        let far = (0..n).max_by(|&a, &c| norm(a).partial_cmp(&norm(c)).unwrap()).unwrap();
        let rest = (0..n).filter(|&p| p != far).map(norm).fold(0f64, f64::max);
        assert!(rest < model.bmax(), "{metric:?}: the farthest row sets bmax ({rest} of {})", model.bmax());
        let order: Vec<u32> = (0..n as u32).filter(|&p| p as usize != far).collect();
        let (again, present) = reencode(&b, &model, 2, &order, 5000, false, None);
        assert_eq!(Segment::from_bytes(bytes(&again)).unwrap().bmax(), model.bmax(), "{metric:?}: made again");
        let f = folded(&again, &present);
        let f = Segment::from_bytes(bytes(&f)).unwrap();
        assert_eq!(f.rows(), n - 1);
        assert_eq!(f.bmax(), model.bmax(), "{metric:?}: folded without the row");
    }
}

#[test]
fn k3_model_encode_is_segment_encode() {
    let b = built(30_000, 96, Metric::L2, 5);
    let seg = b.segment();
    let model_words = b.model_words();
    let model = Model::from_bytes(bytes(&model_words)).unwrap();
    let fresh = data(10_000, 96, 77);
    for v in fresh.chunks_exact(96) {
        assert_eq!(seg.encode(v), model.encode(v), "Model::encode differs from Segment::encode");
    }
    assert_eq!(seg.model().encode(&fresh[..96]), seg.encode(&fresh[..96]));
    // A collision of hashes would hand the re-encoding another vector than the row's: the exact
    // check of K2 catches it, for a query at the row's own vector.
    let n = b.ids.len();
    let order: Vec<u32> = (0..n as u32).collect();
    let row_of = b.row_of_place();
    let (victim, other) = (123usize, (0..n).find(|&p| row_of[p] % 20 != row_of[123] % 20 && p != 123).unwrap());
    let (again, present) = reencode(&b, &model, 2, &order, 4096, false, Some((victim, other)));
    let s = Segment::from_bytes(bytes(&again)).unwrap();
    let alive: Vec<u64> = s.ids().to_vec();
    let q = b.rows[row_of[victim] * 96..][..96].to_vec();
    let caught = exact(&s, &b.rows, 96, Metric::L2, &alive, &q);
    assert!(caught.is_err(), "a row encoded from another vector went unnoticed");
    assert!(present.iter().map(|w| w.count_ones() as usize).sum::<usize>() == n);
    // (the same check passes on the segment made from the right vectors)
    let (right, _) = reencode(&b, &model, 2, &order, 4096, false, None);
    exact(&Segment::from_bytes(bytes(&right)).unwrap(), &b.rows, 96, Metric::L2, &alive, &q).unwrap();
}

#[test]
fn a_model_of_another_version_is_refused() {
    let b = built(3_000, 32, Metric::L2, 3);
    let mut words = b.model_words();
    let raw = bytes(&words);
    let tag = raw.windows(8).position(|w| w == b"PRVMODEL").expect("the model's tail");
    assert!(Model::from_bytes(raw).is_ok());
    let at = (tag + 8) / 8;
    assert_eq!(words[at], calipers::MODEL_VERSION);
    words[at] += 1;
    let err = Model::from_bytes(bytes(&words)).err().expect("a later version is refused");
    assert!(err.to_string().contains("version"), "{err}");
}

/// K1 to K3 on segments with 4-bit levels (PROVEN05): the model keeps each level's bits, the
/// re-encoding packs them as the build does, byte for byte, and it stays exact.
#[test]
fn k1_to_k3_with_four_bit_levels() {
    for (n, d, metric, levels, bits) in [(30_000, 128, Metric::L2, vec![32, 32, 64], vec![8, 8, 4]), (20_000, 160, Metric::Cosine, vec![32, 64, 64], vec![8, 4, 4])] {
        let b = built_with(n, d, metric, 3 + d as u64, levels, bits.clone());
        // (rows with sketches lie in records, the first level again in sections of its own, with
        // checksums, PROVEN09, whose level words carry their bits)
        let seg_words = &b.seg;
        assert!(&bytes(seg_words)[..8] == b"PROVEN09" && (0..bits.len()).all(|i| (seg_words[8 + i] >> 32) as usize == bits[i]), "the build kept a 4-bit level");
        let model_words = b.model_words();
        let model = Model::from_bytes(bytes(&model_words)).unwrap();
        let in_order: Vec<u32> = (0..n as u32).collect();
        let mut shuffled = in_order.clone();
        let mut rng = Rng(5);
        for i in (1..n).rev() {
            shuffled.swap(i, rng.below(i + 1));
        }
        let len = model.segment_len();
        for (threads, order, group) in [(1, &in_order, 4096), (4, &shuffled, 777)] {
            let (again, _) = reencode(&b, &model, threads, order, group, false, None);
            assert!(bytes(&again)[..len] == bytes(&b.seg)[..len], "{bits:?}, {threads} threads: the bytes differ from the build's");
        }
        let fresh = data(2_000, d, 77);
        for v in fresh.chunks_exact(d) {
            assert_eq!(b.segment().encode(v), model.encode(v), "Model::encode differs from Segment::encode");
        }
        let order: Vec<u32> = (0..n as u32).filter(|p| p % 29 != 3).collect();
        let (again, present) = reencode(&b, &model, 2, &order, 5000, true, None);
        let seg_ids = b.segment().ids().to_vec();
        let alive: Vec<u64> = (0..n).filter(|&p| present[p / 64] >> (p % 64) & 1 == 1).map(|p| seg_ids[p]).collect();
        let f = folded(&again, &present);
        exact(&Segment::from_bytes(bytes(&f)).unwrap(), &b.rows, d, metric, &alive, &data(40, d, 4321)).unwrap();
    }
}
