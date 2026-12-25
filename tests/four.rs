//! Levels of 4-bit codes past the first, and segments of the format before them: every bound
//! still holds and scoring the returned rows still gives exactly the true top k, on data made to
//! make a 4-bit code as wrong as it can be.

use calipers::{build, BuildOptions, Hit, Metric, Scratch, Segment, Tolerance};

/// A small deterministic generator (xorshift), uniform in [-1, 1).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// Clustered rows with a decaying spectrum (as `tests/exact.rs` makes them).
fn data(n: usize, d: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = Rng(seed);
    let centres: Vec<f32> = (0..20 * d).map(|_| r.next()).collect();
    (0..n).flat_map(|i| { let c = (i * 7) % 20; (0..d).map(move |j| (c, j)) }).map(|(c, j)| scale * (centres[c * d + j] + r.next() / (1.0 + j as f32 * 0.2))).collect()
}

/// Rows with heavy tails: each coordinate a ratio of uniforms (about Cauchy, cut at 1000), so a
/// 4-bit code, whose range covers 2.6 standard deviations, clips many of them at -7 or 7 and is
/// off by far more than its step; and one row in fifty is a single coordinate far out.
fn heavy(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    let mut rows = Vec::with_capacity(n * d);
    for i in 0..n {
        let spike = (i % 50 == 7).then(|| (i * 31) % d);
        rows.extend((0..d).map(|j| {
            let x = (r.next() / r.next().abs().max(1e-3)).clamp(-1000.0, 1000.0) / (1.0 + j as f32 * 0.05);
            if spike == Some(j) { 5e3 } else { x }
        }));
    }
    rows
}

/// Rows that sit on a few values only, two levels apart in every coordinate, so that their codes
/// are the extremes: whatever the step, the rows at +-1 code to the ends of the range.
fn two_valued(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n * d).map(|i| { let j = i % d; let s = if r.next() > 0.0 { 1.0 } else { -1.0 }; s / (1.0 + j as f32 * 0.02) + 1e-3 * r.next() }).collect()
}

fn aligned(bytes: &[u8]) -> Vec<u64> {
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: the words hold at least bytes.len() bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    words
}

fn segment(words: &[u64]) -> Segment<'_> {
    // SAFETY: the words' bytes, 8-aligned.
    Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap()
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

fn options(metric: Metric, levels: &[usize], bits: &[usize]) -> BuildOptions {
    let mut o = BuildOptions::default();
    (o.metric, o.levels, o.bits) = (metric, levels.to_vec(), bits.to_vec());
    o
}

/// Every bound of `hits` holds the row's true distance; scored, the rows give the true top k (when
/// `exact`). Rows are named by their place in `rows`.
fn holds(hits: &[Hit], q: &[f32], rows: &[f32], d: usize, metric: Metric, truth: &[(f64, u64)], k: usize, exact: bool, what: &str) {
    assert!(hits.windows(2).all(|w| w[0].lower <= w[1].lower), "nearest lower bound first ({what})");
    let mut scored: Vec<(f64, u64)> = Vec::new();
    for h in hits {
        let true_d = dist2(q, &rows[h.id as usize * d..][..d], metric);
        assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d} ({what})", h.lower, h.upper);
        scored.push((true_d, h.id));
    }
    if exact {
        scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
        scored.truncate(k);
        assert_eq!(scored, truth[..k.min(truth.len())], "top {k} after scoring ({what})");
        let n = rows.len() / d;
        assert!(hits.len() == n || hits.iter().any(|h| h.lower >= truth[k.min(n) - 1].0), "nothing tells the host it has the top {k} ({what})");
    }
}

/// Exact search (k = 1, 10, 37), a search of a quarter of the lists that proves and one that
/// guesses, and a search by radius, against brute force, over `rows` built with `o`.
fn check(rows: &[f32], d: usize, o: &BuildOptions, queries: &[f32], what: &str) -> (u64, u64) {
    let n = rows.len() / d;
    let ids: Vec<u64> = (0..n as u64).collect();
    let words = aligned(&build(rows, d, &ids, o).unwrap());
    let seg = segment(&words);
    let mut scratch = Scratch::default();
    let metric = o.metric;
    for q in queries.chunks_exact(d) {
        let mut truth: Vec<(f64, u64)> = rows.chunks_exact(d).zip(&ids).map(|(r, &id)| (dist2(q, r, metric), id)).collect();
        truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for k in [1, 10, 37] {
            let hits = seg.search(q, k, 0, Tolerance::default(), None, &mut scratch);
            holds(&hits, q, rows, d, metric, &truth, k, true, &format!("{what}, k = {k}"));
        }
        for tail in [1.0, 0.5] {
            let hits = seg.search_with(q, 10, (seg.lists() / 4).max(1), Tolerance::default(), None, tail, &mut scratch);
            holds(&hits, q, rows, d, metric, &truth, 10, false, &format!("{what}, a quarter of the lists, tail {tail}"));
        }
        let radius2 = truth[4.min(n - 1)].0;
        let hits = seg.within(q, radius2, Tolerance::default(), None, &mut scratch);
        holds(&hits, q, rows, d, metric, &truth, 10, false, &format!("{what}, within"));
        let mut inside: Vec<u64> = hits.iter().filter(|h| dist2(q, &rows[h.id as usize * d..][..d], metric) <= radius2).map(|h| h.id).collect();
        let mut want: Vec<u64> = truth.iter().take_while(|t| t.0 <= radius2).map(|t| t.1).collect();
        (inside.sort(), want.sort());
        assert_eq!(inside, want, "rows within {radius2} ({what})");
    }
    (scratch.outlasted, scratch.finished)
}

#[test]
fn levels_of_four_bits_are_exact_against_brute_force() {
    for metric in [Metric::L2, Metric::Cosine] {
        let (rows, queries) = (data(3000, 64, 65, 1.0), data(30, 64, 99, 1.0));
        for (levels, bits) in [(vec![16, 16, 32], vec![8, 8, 4]), (vec![32, 32], vec![8, 4]), (vec![16, 32], vec![8, 4])] {
            check(&rows, 64, &options(metric, &levels, &bits), &queries, &format!("{metric:?}, levels {levels:?} of {bits:?} bits"));
        }
        let (rows, queries) = (data(3000, 80, 81, 1.0), data(30, 80, 83, 1.0));
        for (levels, bits) in [(vec![16, 32, 32], vec![8, 4, 4]), (vec![16, 32, 32], vec![8, 8, 4]), (vec![16, 64], vec![8, 4])] {
            check(&rows, 80, &options(metric, &levels, &bits), &queries, &format!("{metric:?}, d = 80, levels {levels:?} of {bits:?} bits"));
        }
    }
    // a dimension that needs padding, far from unit scale; tiny and huge scales
    let (rows, queries) = (data(2500, 100, 101, 250.0), data(20, 100, 7, 250.0));
    check(&rows, 100, &options(Metric::L2, &[16, 32, 64], &[8, 4, 4]), &queries, "d = 100, scale 250");
    for scale in [3e-9f32, 2e9] {
        let (rows, queries) = (data(1500, 48, 3, scale), data(20, 48, 9, scale));
        check(&rows, 48, &options(Metric::L2, &[16, 32], &[8, 4]), &queries, &format!("scale {scale}"));
    }
    let (rows, queries) = (data(2000, 300, 301, 0.01), data(15, 300, 13, 0.01));
    let mut o = options(Metric::Cosine, &[48, 64, 192], &[8, 4, 4]);
    o.lists = 7;
    check(&rows, 300, &o, &queries, "d = 300, 7 lists");
    // every width a 4-bit level's kernels take apart differently: 32 to 512 coordinates
    let (rows, queries) = (data(1500, 640, 641, 1.0), data(8, 640, 17, 1.0));
    for (levels, bits) in [(vec![128, 32, 96, 160, 224], vec![8, 4, 4, 4, 4]), (vec![128, 512], vec![8, 4]), (vec![64, 192, 384], vec![8, 4, 4])] {
        check(&rows, 640, &options(Metric::Cosine, &levels, &bits), &queries, &format!("d = 640, levels {levels:?} of {bits:?} bits"));
    }
}

/// Heavy tails and single coordinates far out: 4-bit codes clipped at -7 and 7 for many rows, their
/// error norms far above a step. The bounds charge what the codes got wrong, so they hold.
#[test]
fn clipped_codes_of_four_bits_still_bound_their_rows() {
    for metric in [Metric::L2, Metric::Cosine] {
        let (n, d) = (3000, 80);
        let all = heavy(n + 25, d, 77);
        let (rows, queries) = all.split_at(n * d);
        let (outlasted, finished) = check(rows, d, &options(metric, &[16, 32, 32], &[8, 4, 4]), queries, &format!("heavy tails, {metric:?}"));
        assert!(outlasted > 0 && finished > 0, "the deeper levels are read");
        let all = two_valued(n + 25, d, 78);
        let (rows, queries) = all.split_at(n * d);
        check(rows, d, &options(metric, &[16, 32, 32], &[8, 4, 4]), queries, &format!("codes at the ends of the range, {metric:?}"));
    }
    // the queries far out too: a few rows' own coordinates multiplied
    let (n, d) = (2000, 64);
    let rows = heavy(n, d, 79);
    let queries: Vec<f32> = rows[..10 * d].iter().enumerate().map(|(i, &x)| if i % 7 == 0 { x * 300.0 } else { x }).collect();
    check(&rows, d, &options(Metric::L2, &[32, 32], &[8, 4]), &queries, "far queries over heavy tails");
}

/// A first principal component seven times the next one's: the query's weights for the first
/// level come in two sets; the 4-bit levels after it are read with their own (and with two sets
/// where their own weights are dominated: a heavy coordinate in a deep level).
#[test]
fn a_dominated_query_reads_levels_of_four_bits_exactly() {
    let (n, d) = (5000, 128);
    let mut r = Rng(5);
    let lead: Vec<f32> = (0..d).map(|_| r.next()).collect();
    let size = lead.iter().map(|x| x * x).sum::<f32>().sqrt();
    let mut rows = Vec::with_capacity((n + 20) * d);
    for i in 0..n + 20 {
        let g = 7.0 * r.next() / size;
        rows.extend((0..d).map(|j| 3.0 + g * lead[j] + r.next() / (1.0 + j as f32 * 0.1) + if i % 3 == 0 && j == 100 { 40.0 * r.next() } else { 0.0 }));
    }
    let (rows, queries) = rows.split_at(n * d);
    for metric in [Metric::Cosine, Metric::L2] {
        check(rows, d, &options(metric, &[32, 32, 64], &[8, 4, 4]), queries, &format!("dominated, {metric:?}"));
    }
}

/// Rows added after the build to a segment with 4-bit levels: encoded, gathered, searched beside
/// it, and folded into a segment of their own, exactly.
#[test]
fn added_and_folded_rows_keep_codes_of_four_bits() {
    for metric in [Metric::L2, Metric::Cosine] {
        let (n, built, d) = (4000, 2500, 80);
        let mut rows = data(n, d, 55, 1.0);
        // one added row far out: its codes clip, its error norm takes it in
        rows[built * d..][..d].iter_mut().for_each(|v| *v *= 40.0);
        let ids: Vec<u64> = (0..n as u64).collect();
        let o = options(metric, &[16, 32, 32], &[8, 4, 4]);
        let words = aligned(&build(&rows[..built * d], d, &ids[..built], &o).unwrap());
        let seg = segment(&words);
        let encoded: Vec<calipers::Encoded> = rows[built * d..].chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect();
        assert!(encoded.iter().all(|e| e.codes.len() == 80 && e.codes[16..].iter().all(|&c| (-7..=7).contains(&c))), "codes of the 4-bit levels within 7");
        assert!(encoded[0].codes[16..].iter().any(|&c| c.abs() == 7), "the far row's codes clip");
        let extra = calipers::Extra::new(&seg, n - built, |i| {
            let e = &encoded[i];
            calipers::Added { id: ids[built + i], list: e.list, norm: e.norm, codes: &e.codes, numbers: &e.numbers, sketch: &e.sketch, sketch_numbers: e.sketch_numbers }
        });
        let fold = seg.fold(None, &[(&extra, None)]);
        let mut out = vec![0u8; fold.len()];
        fold.write(&mut out).unwrap();
        let folded_words = aligned(&out);
        // (rows with sketches: a fold keeps them in records, the first level again in sections of
        // its own, each level's word with its bits, and checksums of what a search reads)
        assert_eq!(folded_words[0], u64::from_le_bytes(*b"PROVEN09"), "a fold keeps records");
        assert_eq!(folded_words[8..11].iter().map(|w| (w & 0xffff_ffff, w >> 32)).collect::<Vec<_>>(), [(16, 8), (32, 4), (32, 4)], "a fold keeps the levels of 4 bits");
        let folded = segment(&folded_words);
        assert_eq!(folded.rows(), n);
        let mut scratch = Scratch::default();
        for q in rows.chunks_exact(d).step_by(173) {
            let mut truth: Vec<(f64, u64)> = rows.chunks_exact(d).zip(&ids).map(|(r, &id)| (dist2(q, r, metric), id)).collect();
            truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let hits = seg.search_also(q, 10, 0, Tolerance::default(), None, 1.0, &[(&extra, None)], &mut scratch);
            holds(&hits, q, &rows, d, metric, &truth, 10, true, &format!("built and added, {metric:?}"));
            let hits = folded.search(q, 10, 0, Tolerance::default(), None, &mut scratch);
            holds(&hits, q, &rows, d, metric, &truth, 10, true, &format!("folded, {metric:?}"));
            let hits = folded.search_with(q, 10, folded.lists() / 3, Tolerance::default(), None, 0.5, &mut scratch);
            holds(&hits, q, &rows, d, metric, &truth, 10, false, &format!("folded, guessing, {metric:?}"));
        }
    }
}

/// A segment of the format before levels had bits (PROVEN04: every level int8, its header word
/// its width alone) is what a build with no level of 4 bits still writes, so readers of that
/// format read it; and it searches as the same segment said in the new format (PROVEN05, every
/// level's word saying 8 bits): the same rows and bounds, bit for bit. A build with a level of 4
/// bits writes PROVEN05, which readers of the format before refuse by its magic. (Builds with
/// sketches keep rows in records, the first level again in sections of its own, with checksums,
/// PROVEN09, unless asked not to; so does a fold of rows with sketches, whatever it folds, with the
/// read checks its segment had: none here, PROVEN08.)
#[test]
fn a_segment_of_the_format_before_opens_and_searches_as_before() {
    let (n, d) = (3000, 64);
    let rows = data(n, d, 21, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    (o.metric, o.records) = (Metric::Cosine, false);
    let before = aligned(&build(&rows, d, &ids, &o).unwrap());
    let nl = before[6] as usize;
    assert_eq!(before[0], u64::from_le_bytes(*b"PROVEN04"), "a build of int8 levels is written as before");
    assert!((0..nl).all(|i| before[8 + i] >> 32 == 0 && before[8 + i] % 16 == 0), "its levels' words are their widths");
    let mut now = before.clone();
    now[0] = u64::from_le_bytes(*b"PROVEN05");
    (0..nl).for_each(|i| now[8 + i] |= 8 << 32);
    let (a, b) = (segment(&now), segment(&before));
    assert_eq!(calipers::ids_at(bytes(&before)).unwrap(), calipers::ids_at(bytes(&now)).unwrap());
    let mut scratch = Scratch::default();
    let key = |h: &[Hit]| h.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>();
    for q in rows.chunks_exact(d).step_by(301) {
        for (probes, tail) in [(0, 1.0), (a.lists() / 5, 0.5)] {
            let x = a.search_with(q, 10, probes, Tolerance::default(), None, tail, &mut scratch);
            let y = b.search_with(q, 10, probes, Tolerance::default(), None, tail, &mut scratch);
            assert_eq!(key(&x), key(&y), "probes {probes}, tail {tail}");
        }
    }
    // A fold of it keeps its rows in records (it has sketches); a build with a level of 4 bits
    // and no records is PROVEN05.
    assert!(b.sketch_bytes() > 0);
    let fold = b.fold(None, &[]);
    let mut out = vec![0u8; fold.len()];
    fold.write(&mut out).unwrap();
    assert_eq!(aligned(&out)[0], u64::from_le_bytes(*b"PROVEN08"), "a fold keeps records, and no read checks where there were none");
    let mut sections = options(Metric::Cosine, &[16, 16, 32], &[8, 8, 4]);
    sections.records = false;
    let four = aligned(&build(&rows, d, &ids, &sections).unwrap());
    assert_eq!(four[0], u64::from_le_bytes(*b"PROVEN05"));
    assert_eq!(four[8..11].iter().map(|w| (w & 0xffff_ffff, w >> 32)).collect::<Vec<_>>(), [(16, 8), (16, 8), (32, 4)]);
    // A segment of the earlier format cannot say a level is of 4 bits: its words are widths.
    let mut odd = before.clone();
    odd[8 + nl - 1] |= 4 << 32;
    assert!(Segment::from_bytes(bytes(&odd)).is_err());
}

/// What the format refuses: a first level of 4 bits, bits other than 8 or 4, a 4-bit level whose
/// width is not a multiple of 32, a magic of another version; and what a build refuses.
#[test]
fn refuses_levels_it_cannot_read() {
    let (n, d) = (500, 64);
    let rows = data(n, d, 3, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let words = aligned(&build(&rows, d, &ids, &options(Metric::L2, &[16, 16, 32], &[8, 8, 4])).unwrap());
    assert!(Segment::from_bytes(bytes(&words)).is_ok());
    for (word, value) in [(8, 16 | 4 << 32), (9, 16 | 6 << 32), (9, 16 | 4 << 32), (10, 32 | 2 << 32)] {
        let mut bad = words.clone();
        bad[word] = value;
        assert!(Segment::from_bytes(bytes(&bad)).is_err(), "word {word} = {value:x}");
    }
    let mut bad = words.clone();
    bad[0] = u64::from_le_bytes(*b"PROVEN11");
    let err = Segment::from_bytes(bytes(&bad)).err().unwrap();
    assert!(err.to_string().contains("format version"), "{err}");
    assert!(calipers::ids_at(bytes(&bad)).is_err());
    for (levels, bits) in [(vec![16, 16, 32], vec![4, 8, 8]), (vec![16, 16, 32], vec![8, 4, 8]), (vec![16, 16, 32], vec![8, 8, 6]), (vec![16, 16, 32], vec![8, 8])] {
        assert!(build(&rows, d, &ids, &options(Metric::L2, &levels, &bits)).is_err(), "levels {levels:?} of {bits:?} bits");
    }
}

/// `four_bit_tail`: the last two levels made one block, half of it (rounded down to 32) at 4 bits.
/// Byte for byte the build given those levels and bits, and exact; fewer than three levels, or a
/// block under 64 coordinates, stay int8 (the format before 4-bit levels).
#[test]
fn a_four_bit_tail_is_the_build_of_its_levels() {
    let (rows, queries) = (data(3000, 128, 129, 1.0), data(20, 128, 131, 1.0));
    let ids: Vec<u64> = (0..3000).collect();
    for metric in [Metric::L2, Metric::Cosine] {
        for (levels, want_levels, want_bits) in [
            (vec![32, 32, 64], vec![32, 64, 32], vec![8, 8, 4]),
            (vec![16, 16, 32, 64], vec![16, 16, 64, 32], vec![8, 8, 8, 4]),
            (vec![32, 96], vec![32, 96], vec![8, 8]),
            (vec![16, 16, 16], vec![16, 16, 16], vec![8, 8, 8]),
        ] {
            let what = format!("{metric:?}, levels {levels:?} with a 4-bit tail");
            let mut o = options(metric, &levels, &[]);
            o.four_bit_tail = true;
            let made = build(&rows, 128, &ids, &o).unwrap();
            let want = build(&rows, 128, &ids, &options(metric, &want_levels, &want_bits)).unwrap();
            assert!(made == want, "not the build of levels {want_levels:?} of {want_bits:?} bits ({what})");
            let sketched = segment(&aligned(&made)).sketch_bytes() > 0;
            let magic: &[u8] = if sketched { b"PROVEN09" } else if want_bits.contains(&4) { b"PROVEN05" } else { b"PROVEN04" };
            assert_eq!(&made[..8], magic, "{what}");
            check(&rows, 128, &o, &queries, &what);
        }
        // the levels the build picks: 16, 16, 32, 64 with every coordinate coded (`rest` 0), and
        // as `rest` cuts them by default
        let mut o = options(metric, &[], &[]);
        (o.four_bit_tail, o.rest) = (true, 0.0);
        let made = build(&rows, 128, &ids, &o).unwrap();
        let mut want = options(metric, &[16, 16, 64, 32], &[8, 8, 8, 4]);
        want.rest = 0.0;
        assert!(made == build(&rows, 128, &ids, &want).unwrap(), "{metric:?}: the picked levels with a 4-bit tail");
        o.rest = BuildOptions::default().rest;
        check(&rows, 128, &o, &queries, &format!("{metric:?}, picked and cut levels with a 4-bit tail"));
    }
}
