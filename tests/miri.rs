//! A suite small enough for Miri, which checks every read and write of the crate's unsafe code but
//! runs some ten thousand times slower than the machine: segments of 60 to 150 rows that between
//! them reach the unsafe code of every layout, level and kernel, each answer held against brute
//! force. `./miri.sh` runs it (and the kernels' own unit tests) under Miri, once for each set of
//! CPU features; `cargo test` runs it as any other test.
//!
//! Building is most of what a test costs, and safe code for the most part, so Miri is given the
//! segments built: with `CALIPERS_MIRI_CASES` naming a directory, a run outside Miri leaves each
//! segment there, with its rows, queries and their distances, and a run under Miri reads them.
//! `small_builds` builds a few under Miri itself.

use calipers::{build, Added, BuildOptions, CheckKind, Encoded, Extra, Hit, Metric, Model, Scratch, Segment, Source, Tail, Tolerance};
use std::io::{Read, Write};

/// A segment, in an allocation of just its length, and what brute force says of its rows.
struct Case {
    name: &'static str,
    d: usize,
    n: usize, // rows built; those of `rows` past them are added later
    len: usize,
    words: Vec<u64>,
    rows: Vec<f32>,
    queries: Vec<f32>,
    dist: Vec<f64>, // query by query, the squared distance to each row
}

const ADDED: usize = 9;
const QUERIES: usize = 2;
const NAMES: [&str; 6] = ["l2-33", "cosine-64", "l2-130", "lists-130", "one-level-8", "sections-64"];

fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: plain numbers' bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), size_of_val(v)) }
}

fn bytes_mut<T: Copy>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: plain numbers' bytes, of which any are a number.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), size_of_val(v)) }
}

fn aligned(b: &[u8]) -> Vec<u64> {
    let mut words = vec![0u64; b.len().div_ceil(8)];
    bytes_mut(&mut words)[..b.len()].copy_from_slice(b);
    words
}

fn id_of(row: usize) -> u64 {
    row as u64 * 3 + 5
}

/// Rows about six centres, their later coordinates smaller (as embeddings' are once rotated).
fn data(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut x = seed | 1;
    let mut unit = || {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    };
    let centres: Vec<f32> = (0..6 * d).map(|_| unit()).collect();
    (0..n * d).map(|i| (centres[(i / d * 7 % 6) * d + i % d] + unit() + unit()) / (1.0 + (i % d) as f32 / 8.0)).collect()
}

fn dist2(a: &[f32], b: &[f32], metric: Metric) -> f64 {
    let norm = |v: &[f32]| if metric == Metric::Cosine { v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt() } else { 1.0 };
    let (na, nb) = (norm(a), norm(b));
    a.iter().zip(b).map(|(&x, &y)| (x as f64 / na - y as f64 / nb).powi(2)).sum()
}

/// How each case is built: every layout (records with sketches, sections, one level alone), levels
/// of 8 and 4 bits, both metrics, both kinds of read checks and none, copies, the basis's int16
/// copy, and dimensions that need padding and that do not.
fn options(name: &str) -> (usize, usize, BuildOptions) {
    let mut o = BuildOptions::default();
    let (n, d) = match name {
        "l2-33" => {
            (o.lists, o.levels, o.bits, o.sketch, o.short_basis) = (4, vec![16, 32], vec![8, 4], Some(48), true);
            (120, 33)
        }
        "cosine-64" => {
            (o.metric, o.lists, o.levels, o.sketch, o.copies, o.check_sums) = (Metric::Cosine, 5, vec![16, 16, 32], Some(32), 0.2, false);
            (150, 64)
        }
        "l2-130" => {
            (o.lists, o.levels, o.bits, o.sketch, o.short_basis) = (3, vec![32, 48, 64], vec![8, 8, 4], Some(128), true);
            (90, 130)
        }
        "lists-130" => {
            (o.metric, o.lists, o.levels, o.sketch) = (Metric::Cosine, 40, vec![48, 96], Some(64));
            (100, 130)
        }
        "one-level-8" => {
            (o.lists, o.levels, o.sketch) = (3, vec![16], Some(0));
            (60, 8)
        }
        "sections-64" => {
            (o.lists, o.levels, o.bits, o.sketch, o.records) = (4, vec![16, 16, 32], vec![8, 8, 4], Some(64), false);
            (100, 64)
        }
        _ => unreachable!("{name}"),
    };
    (n, d, o)
}

impl Case {
    fn new(name: &'static str) -> Case {
        let (n, d, o) = options(name);
        let dir = std::env::var_os("CALIPERS_MIRI_CASES").map(std::path::PathBuf::from);
        let file = dir.map(|dir| dir.join(name));
        if cfg!(miri) {
            let file = file.expect("under Miri the segments are read, not built: run ./miri.sh");
            let mut file = std::fs::File::open(&file).unwrap_or_else(|e| panic!("{}: {e} (./miri.sh makes it)", file.display()));
            let mut len = [0u64; 1];
            file.read_exact(bytes_mut(&mut len)).unwrap();
            let len = len[0] as usize;
            let (all, queries) = (n + ADDED, QUERIES);
            let mut c = Case { name, d, n, len, words: vec![0; len / 8], rows: vec![0.0; all * d], queries: vec![0.0; queries * d], dist: vec![0.0; queries * all] };
            for part in [bytes_mut(&mut c.words), bytes_mut(&mut c.rows), bytes_mut(&mut c.queries), bytes_mut(&mut c.dist)] {
                file.read_exact(part).unwrap();
            }
            return c;
        }
        let rows = data(n + ADDED, d, 40 + d as u64);
        // (a query near a row, and one of its own)
        let mut queries = data(QUERIES, d, 900 + d as u64);
        queries[..d].iter_mut().zip(&rows[7 * d..]).for_each(|(q, r)| *q = r + *q * 0.05);
        let ids: Vec<u64> = (0..n).map(id_of).collect();
        let built = build(&rows[..n * d], d, &ids, &o).unwrap();
        assert_eq!(built.len() % 8, 0);
        let dist = queries.chunks_exact(d).flat_map(|q| rows.chunks_exact(d).map(|r| dist2(q, r, o.metric)).collect::<Vec<_>>()).collect();
        let c = Case { name, d, n, len: built.len(), words: aligned(&built), rows, queries, dist };
        if let Some(file) = file {
            // (whole under a name of this thread's, then moved: tests run side by side)
            let part = file.with_extension(format!("{:?}", std::thread::current().id()));
            let mut out = std::fs::File::create(&part).unwrap();
            for b in [bytes(&[c.len as u64]), bytes(&c.words), bytes(&c.rows), bytes(&c.queries), bytes(&c.dist)] {
                out.write_all(b).unwrap();
            }
            std::fs::rename(part, file).unwrap();
        }
        c
    }

    fn segment(&self) -> Segment<'_> {
        Segment::from_bytes(self.bytes()).unwrap()
    }

    fn bytes(&self) -> &[u8] {
        &bytes(&self.words)[..self.len]
    }

    fn query(&self, q: usize) -> &[f32] {
        &self.queries[q * self.d..][..self.d]
    }

    fn row(&self, r: usize) -> &[f32] {
        &self.rows[r * self.d..][..self.d]
    }

    /// Every row of `hits` is one of `among`, given once and with bounds that hold its distance to
    /// query `q`; and, if the search proves, the `k` nearest of `among` are there.
    fn holds(&self, q: usize, hits: &[Hit], among: &dyn Fn(usize) -> bool, k: Option<usize>, what: &str) {
        let what = format!("{}, query {q}: {what}", self.name);
        let dist = &self.dist[q * (self.n + ADDED)..][..self.n + ADDED];
        let mut met = vec![false; dist.len()];
        for h in hits {
            let r = ((h.id - 5) / 3) as usize;
            assert!(h.id == id_of(r) && among(r) && !met[r], "id {} ({what})", h.id);
            assert!(h.lower <= dist[r] && dist[r] <= h.upper, "bounds {}..{} miss the distance {} ({what})", h.lower, h.upper, dist[r]);
            met[r] = true;
        }
        let mut near: Vec<usize> = (0..dist.len()).filter(|&r| among(r)).collect();
        near.sort_by(|&a, &b| dist[a].total_cmp(&dist[b]));
        for &r in near.iter().take(k.unwrap_or(0)) {
            assert!(met[r], "row {r}, at {}, is among the nearest and was not found ({what})", dist[r]);
        }
    }

    /// The distance to query `q` that `count` rows of `among` lie within.
    fn radius(&self, q: usize, among: &dyn Fn(usize) -> bool, count: usize) -> f64 {
        let mut d: Vec<f64> = (0..self.n + ADDED).filter(|&r| among(r)).map(|r| self.dist[q * (self.n + ADDED) + r]).collect();
        d.sort_by(f64::total_cmp);
        d[count - 1]
    }
}

/// A bit for each of `ids`' rows that `keep` keeps.
fn bits(ids: &[u64], keep: impl Fn(usize) -> bool) -> Vec<u64> {
    let mut bits = vec![0u64; ids.len().div_ceil(64)];
    ids.iter().enumerate().for_each(|(at, &id)| bits[at / 64] |= (keep(((id - 5) / 3) as usize) as u64) << (at % 64));
    bits
}

/// The filters: half the rows, and too few of them for whole lists to be read.
const FILTERS: [(&str, fn(usize) -> bool); 2] = [("a dense filter", |r| r % 2 == 1), ("a sparse filter", |r| r % 17 == 7)];

/// Every kind of search of a case, with one `Scratch` for all of them, against brute force: exact;
/// some lists, proved and guessed, rotated with each copy of the basis; under filters; by radius.
fn searches(name: &'static str) {
    let c = Case::new(name);
    let seg = c.segment();
    let (_, d, o) = options(name);
    assert_eq!((seg.rows(), seg.dims(), seg.lists(), seg.metric()), (c.n, d, o.lists, o.metric));
    let kind = if o.records && o.sketch != Some(0) { o.check_kind() } else { CheckKind::None };
    assert_eq!((seg.check_kind(), seg.records().is_some()), (kind, o.records && o.sketch != Some(0)));
    assert!(seg.check_model().is_none() && seg.check_ids().is_none());
    assert!(seg.trust_short_basis() == (o.short_basis && kind != CheckKind::None));
    let some = seg.lists().div_ceil(2);
    let built = |r: usize| r < c.n;
    let ids = seg.ids();
    let mut scratch = Scratch::default();
    for q in 0..QUERIES {
        let query = c.query(q);
        for k in [1, 10] {
            c.holds(q, &seg.search(query, k, 0, Tolerance::default(), None, &mut scratch), &built, Some(k), "exact");
        }
        let guess = Tail::from(0.5);
        let short = Tail { half_basis: false, short_basis: true, ..guess };
        let plain = Tail { half_basis: false, ..guess };
        for (probes, tail, what) in [(some, guess, "half the lists, the half basis"), (1, short, "one list, the short basis"), (some, plain, "half the lists, the basis"), (some, Tail { share: 1.0, ..short }, "half the lists, proved")] {
            let hits = seg.search_with(query, 5, probes, Tolerance::default(), None, tail, &mut scratch);
            assert!(!hits.is_empty(), "{name}: {what}");
            c.holds(q, &hits, &built, None, what);
        }
        for (filter, keep) in FILTERS {
            let (include, among) = (bits(ids, keep), |r: usize| built(r) && keep(r));
            for (probes, tail) in [(0, Tail::from(1.0)), (some, guess), (1, plain)] {
                let hits = seg.search_with(query, 4, probes, Tolerance::default(), Some(&include), tail, &mut scratch);
                c.holds(q, &hits, &among, (probes == 0).then_some(4), &format!("{filter}, {probes} lists"));
            }
            let radius = c.radius(q, &among, 3);
            c.holds(q, &seg.within(query, radius, Tolerance::default(), Some(&include), &mut scratch), &among, Some(3), &format!("{filter}, by radius"));
        }
        // (fewer rows kept than asked for: the search reads on, list after list)
        let (include, among) = (bits(ids, |r| r % 5 == 2), |r: usize| built(r) && r % 5 == 2);
        for k in [15, c.n] {
            let hits = seg.search_with(query, k, some, Tolerance::default(), Some(&include), guess, &mut scratch);
            c.holds(q, &hits, &among, None, "a filter that keeps too few");
        }
        c.holds(q, &seg.within(query, c.radius(q, &built, 6), Tolerance::default(), None, &mut scratch), &built, Some(6), "by radius");
        assert!(scratch.damage().is_none());
    }
    // a host that asks for the rows ahead is given bytes it can read
    scratch.advise = Some(|b| assert!(b.iter().map(|&x| x as usize).sum::<usize>() <= 255 * b.len()));
    assert!(seg.trust_basis());
    let hits = seg.search_with(c.query(1), 5, some, Tolerance::default(), None, 0.5, &mut scratch);
    c.holds(1, &hits, &built, None, "with advice");
    // a query too far for f32: every row, none ruled out
    let far = vec![1e30f32; d];
    let hits = seg.search(&far, 3, 0, Tolerance::default(), None, &mut scratch);
    assert!(o.metric == Metric::Cosine || hits.len() == c.n);
}

#[test]
fn searches_l2_33() {
    searches("l2-33");
}

#[test]
fn searches_cosine_64() {
    searches("cosine-64");
}

#[test]
fn searches_l2_130() {
    searches("l2-130");
}

#[test]
fn searches_lists_130() {
    searches("lists-130");
}

#[test]
fn searches_one_level_8() {
    searches("one-level-8");
}

#[test]
fn searches_sections_64() {
    searches("sections-64");
}

fn added(e: &Encoded, id: u64) -> Added<'_> {
    Added { id, list: e.list, norm: e.norm, codes: &e.codes, numbers: &e.numbers, sketch: &e.sketch, sketch_numbers: e.sketch_numbers }
}

/// Rows added after the build: encoded one at a time and together, held in memory and read from
/// bytes (which are refused cut short, not aligned, or damaged), and searched beside the segment.
fn adds(name: &'static str) {
    let c = Case::new(name);
    let seg = c.segment();
    let vectors: Vec<&[f32]> = (c.n..c.n + ADDED).map(|r| c.row(r)).collect();
    let encoded: Vec<Encoded> = seg.encode_many(&vectors).into_iter().map(Option::unwrap).collect();
    let alone = seg.encode(vectors[3]).unwrap();
    assert!((alone.list, &alone.codes, &alone.sketch) == (encoded[3].list, &encoded[3].codes, &encoded[3].sketch));
    let own = Extra::new(&seg, ADDED, |i| added(&encoded[i], id_of(c.n + i)));
    let mut store = aligned(&own.to_bytes());
    let len = own.byte_len();
    assert_eq!(store.len(), len.div_ceil(8));
    // SAFETY: `store` outlives the views, and is not written while they live.
    let read = |b: &[u8], sum: bool| unsafe { Extra::from_bytes(&seg, b, sum) };
    // bytes cut short, moved or changed are refused
    for cut in [0, 7, 8, 80, len / 2, len - 1] {
        assert!(read(&bytes(&store)[..cut], true).is_err(), "{name}: {cut} of {len} bytes");
    }
    let mut moved = vec![0u64; store.len() + 1];
    bytes_mut(&mut moved)[1..][..len].copy_from_slice(&bytes(&store)[..len]);
    assert!(read(&bytes(&moved)[1..][..len], true).is_err());
    for at in [2 * 8, 9 * 8, len / 3, len / 2, len - 9] {
        bytes_mut(&mut store)[at] ^= 1;
        assert!(read(&bytes(&store)[..len], true).is_err(), "{name}: byte {at} changed");
        bytes_mut(&mut store)[at] ^= 1;
    }
    let borrowed = read(&bytes(&store)[..len], true).unwrap();
    let (some, mut scratch) = (seg.lists().div_ceil(2), Scratch::default());
    let every = |_: usize| true;
    let odd = |r: usize| r % 2 == 1;
    let (keep, keep_added) = (bits(seg.ids(), odd), bits(own.ids(), odd));
    for (extra, q) in [(&own, 0), (&borrowed, 1)] {
        let query = c.query(q);
        let hits = seg.search_also(query, 6, 0, Tolerance::default(), None, 1.0, &[(extra, None)], &mut scratch);
        c.holds(q, &hits, &every, Some(6), "exact, with rows added");
        let hits = seg.search_also(query, 6, some, Tolerance::default(), None, 0.5, &[(extra, None)], &mut scratch);
        c.holds(q, &hits, &every, None, "half the lists, with rows added");
        let hits = seg.search_also(query, 6, 0, Tolerance::default(), Some(&keep), 1.0, &[(extra, Some(&keep_added))], &mut scratch);
        c.holds(q, &hits, &odd, Some(6), "exact under a filter, with rows added");
        let few = bits(seg.ids(), |r| r % 17 == 7);
        let hits = seg.search_also(query, 6, some, Tolerance::default(), Some(&few), 0.5, &[(extra, Some(&keep_added))], &mut scratch);
        c.holds(q, &hits, &|r| if r < c.n { r % 17 == 7 } else { odd(r) }, None, "a sparse filter, with rows added");
        let hits = seg.within_also(query, c.radius(q, &every, 7), Tolerance::default(), None, &[(extra, None)], &mut scratch);
        c.holds(q, &hits, &every, Some(7), "by radius, with rows added");
        assert!(scratch.damage().is_none());
    }
}

/// A segment and the rows added to it folded into one: the odd rows of both, then every row.
fn folds(name: &'static str) {
    let c = Case::new(name);
    let seg = c.segment();
    let encoded: Vec<Encoded> = (c.n..c.n + ADDED).map(|r| seg.encode(c.row(r)).unwrap()).collect();
    let extra = Extra::new(&seg, ADDED, |i| added(&encoded[i], id_of(c.n + i)));
    let (every, odd) = (|_: usize| true, |r: usize| r % 2 == 1);
    let (keep, keep_added) = (bits(seg.ids(), odd), bits(extra.ids(), odd));
    let (some, mut scratch) = (seg.lists().div_ceil(2), Scratch::default());
    for (keep, bits, among) in [(Some(&keep[..]), Some(&keep_added[..]), &odd as &dyn Fn(usize) -> bool), (None, None, &every)] {
        let also = (&extra, bits);
        let fold = seg.fold(keep, &[also]);
        assert_eq!(fold.rows(), (0..c.n + ADDED).filter(|&r| among(r)).count());
        let mut out = vec![0u64; fold.len().div_ceil(8)];
        fold.write(&mut bytes_mut(&mut out)[..fold.len()]).unwrap();
        let new = Segment::from_bytes(&bytes(&out)[..fold.len()]).unwrap();
        for (i, &id) in new.ids().iter().enumerate() {
            let of = match fold.source(i) {
                Source::Built(r) => seg.ids()[r],
                Source::Added(_, r) => id_of(c.n + r),
            };
            assert_eq!(id, of);
        }
        for q in 0..QUERIES {
            c.holds(q, &new.search(c.query(q), 6, 0, Tolerance::default(), None, &mut scratch), among, Some(6), "exact, folded");
            c.holds(q, &new.search_with(c.query(q), 6, some, Tolerance::default(), None, 0.5, &mut scratch), among, None, "half the lists, folded");
        }
        assert!(scratch.damage().is_none());
    }
}

#[test]
fn adds_l2_33() {
    adds("l2-33");
}

#[test]
fn adds_l2_130() {
    adds("l2-130");
}

#[test]
fn adds_lists_130() {
    adds("lists-130");
}

#[test]
fn adds_sections_64() {
    adds("sections-64");
}

#[test]
fn folds_l2_33() {
    folds("l2-33");
}

#[test]
fn folds_l2_130() {
    folds("l2-130");
}

#[test]
fn folds_sections_64() {
    folds("sections-64");
}

/// A segment made again from its model's bytes (which are refused cut short, or not aligned), and
/// sealed again.
#[test]
fn models() {
    for name in ["l2-33", "one-level-8"] {
        let c = Case::new(name);
        let seg = c.segment();
        let len = seg.model_len();
        let mut words = vec![0u64; len.div_ceil(8)];
        seg.write_model(&mut bytes_mut(&mut words)[..len]).unwrap();
        for cut in [0, 8, 200, len - 8] {
            assert!(Model::from_bytes(&bytes(&words)[..cut]).is_err(), "{name}: {cut} of {len} bytes");
        }
        assert!(Model::from_bytes(&bytes(&words)[1..]).is_err());
        let model = Model::from_bytes(&bytes(&words)[..len]).unwrap();
        assert_eq!(model.encode(c.row(c.n)).unwrap().codes, seg.encode(c.row(c.n)).unwrap().codes);
        // (the rows by their places, in two parts, each place's row that which has its id)
        let mut out = vec![0u64; model.segment_len().div_ceil(8)];
        let ids = seg.ids().to_vec();
        let mut made = model.reencoder(&ids, &mut bytes_mut(&mut out)[..model.segment_len()]).unwrap();
        for places in [(0..c.n as u32 / 3).collect::<Vec<_>>(), (c.n as u32 / 3..c.n as u32).collect()] {
            let rows: Vec<f32> = places.iter().flat_map(|&p| c.row(((ids[p as usize] - 5) / 3) as usize)).copied().collect();
            made.add(&places, &Picked { d: c.d, rows }).unwrap();
        }
        made.finish().unwrap();
        // sealed again where it lies
        let (at, count) = calipers::ids_at(bytes(&out)).unwrap();
        assert_eq!(count, c.n);
        calipers::reseal(bytes_mut(&mut out)).unwrap();
        assert!(calipers::checks_at(bytes(&out)) == (seg.check_kind() != CheckKind::None));
        assert_eq!(&bytes(&out)[at..][..8 * count], bytes(&ids));
        let again = Segment::from_bytes(&bytes(&out)[..model.segment_len()]).unwrap();
        let mut scratch = Scratch::default();
        for q in 0..QUERIES {
            c.holds(q, &again.search(c.query(q), 5, 0, Tolerance::default(), None, &mut scratch), &|r| r < c.n, Some(5), "made again");
        }
        assert!(scratch.damage().is_none());
    }
}

struct Picked {
    d: usize,
    rows: Vec<f32>,
}

impl calipers::Rows for Picked {
    fn len(&self) -> usize {
        self.rows.len() / self.d
    }
    fn dim(&self) -> usize {
        self.d
    }
    fn row(&self, r: usize, out: &mut [f32]) {
        out.copy_from_slice(&self.rows[r * self.d..][..self.d]);
    }
}

/// `from_bytes` refuses bytes cut short, bytes not aligned to 8, and headers that say anything
/// else than the bytes hold.
#[test]
fn bytes_that_are_no_segment_are_refused() {
    for name in ["l2-33", "sections-64", "one-level-8"] {
        let c = Case::new(name);
        for cut in [0, 7, 8, 120, 400, c.len / 2, c.len - 64] {
            assert!(Segment::from_bytes(&c.bytes()[..cut]).is_err(), "{name}: {cut} of {} bytes", c.len);
        }
        let mut words = vec![0u64; c.words.len() + 1];
        for by in [1, 4] {
            bytes_mut(&mut words)[by..][..c.len].copy_from_slice(c.bytes());
            assert!(Segment::from_bytes(&bytes(&words)[by..][..c.len]).is_err(), "{name}: {by} bytes off");
        }
    }
}

/// Runs `f`, which may panic, and says nothing if it does.
fn quietly<T>(f: impl FnOnce() -> T) -> Option<T> {
    static QUIET: std::sync::Once = std::sync::Once::new();
    thread_local!(static HUSH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });
    QUIET.call_once(|| {
        let loud = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |p| if !HUSH.with(|h| h.get()) { loud(p) }));
    });
    HUSH.with(|h| h.set(true));
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).ok();
    HUSH.with(|h| h.set(false));
    out
}

/// A segment with read checks, damaged at a byte: refused, or its searches say so, or they give
/// the answer they gave before (the byte is one they do not read, or do not use).
#[test]
fn damage_is_found_or_changes_nothing() {
    for name in ["l2-33", "cosine-64"] {
        let mut c = Case::new(name);
        let query = c.query(1).to_vec();
        let mut scratch = Scratch::default();
        let mut found = 0;
        let mut look = |c: &Case, was: Option<&[Vec<(u64, u64, u64)>; 2]>| {
            let seg = Segment::from_bytes(c.bytes()).ok()?;
            Some([(0, 1.0), (2, 0.5)].map(|(probes, tail)| {
                let hits = seg.search_with(&query, 4, probes, Tolerance::default(), None, tail, &mut scratch);
                let hits: Vec<_> = hits.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect();
                match was {
                    Some(was) if scratch.damage().is_none() => assert!(hits == was[(probes > 0) as usize], "{name}: another answer from damaged bytes"),
                    _ => found += scratch.damage().is_some() as usize,
                }
                hits
            }))
        };
        let was = look(&c, None).unwrap();
        let places = if cfg!(miri) { 9 } else { 400 };
        for i in 0..places {
            let at = c.len * i / places + i % 8;
            bytes_mut(&mut c.words)[at] ^= 1 << (i % 8);
            assert!(look(&c, Some(&was)).is_none() || at >= 160, "{name}: byte {at}, in the header, was let through");
            bytes_mut(&mut c.words)[at] ^= 1 << (i % 8);
        }
        assert!(found > places / 4, "{name}: damage was found {found} times of {places} places");
    }
}

/// A segment without read checks, any word of whose header, section table or offsets is wrong:
/// refused, or its searches panic or answer (what they like), and read nothing outside it. (That
/// is for Miri and AddressSanitizer to see; here there is nothing to assert.)
#[test]
fn a_damaged_segment_without_checks_is_never_read_past_its_end() {
    for name in ["sections-64", "one-level-8"] {
        let mut c = Case::new(name);
        let (off, mean) = {
            let seg = c.segment();
            ((seg.off().as_ptr() as usize - c.words.as_ptr() as usize) / 8, 8)
        };
        // (the header and the table; the lists' offsets; words all over the segment)
        let step = if cfg!(miri) { 5 } else { 1 };
        let places: Vec<usize> = (0..mean).chain((mean..64).step_by(step)).chain(off..off + c.segment().lists() + 1).chain((64..c.words.len()).step_by(c.words.len() / if cfg!(miri) { 6 } else { 300 })).collect();
        let mut scratch = Scratch::default();
        for (i, at) in places.into_iter().enumerate() {
            let was = c.words[at];
            let wrong = [u64::MAX, was.wrapping_add(1), was.wrapping_sub(1), 1 << 63, was ^ 0x40, 0x7ff8_0000_7fc0_0000, 1 << 32, was.wrapping_mul(2), 0];
            for w in if cfg!(miri) { &wrong[i % 9..][..1] } else { &wrong[..] } {
                c.words[at] = *w;
                quietly(|| {
                    let Ok(seg) = Segment::from_bytes(c.bytes()) else { return };
                    if seg.rows() > 1000 || seg.dims() != c.d {
                        return;
                    }
                    let few = vec![0x1111_1111_1111_1111u64; seg.rows().div_ceil(64)];
                    for (probes, tail, include) in [(0, 1.0, None), (2, 0.5, None), (0, 1.0, Some(&few[..]))] {
                        seg.search_with(c.query(0), 3, probes, Tolerance::default(), include, tail, &mut scratch);
                    }
                });
            }
            c.words[at] = was;
        }
    }
}

/// A few builds of a size that Miri has the time for (some of the build's own unsafe code, and
/// the stand-ins of `src/miri.rs`, which nothing else tests).
#[test]
fn small_builds() {
    for (n, d, metric, records) in [(60, 8, Metric::L2, true), (61, 19, Metric::Cosine, true), (40, 16, Metric::L2, false)] {
        let rows = data(n, d, 3);
        let ids: Vec<u64> = (0..n).map(id_of).collect();
        let mut o = BuildOptions::default();
        (o.metric, o.lists, o.sketch, o.records, o.short_basis) = (metric, 3, Some(16), records, records);
        let words = aligned(&build(&rows, d, &ids, &o).unwrap());
        let seg = Segment::from_bytes(bytes(&words)).unwrap();
        let dist: Vec<f64> = rows.chunks_exact(d).map(|r| dist2(&rows[..d], r, metric)).collect();
        let mut near = dist.clone();
        near.sort_by(f64::total_cmp);
        let hits = seg.search(&rows[..d], 5, 0, Tolerance::default(), None, &mut Scratch::default());
        assert!(hits.iter().all(|h| (h.lower..=h.upper).contains(&dist[((h.id - 5) / 3) as usize])));
        assert!((0..n).filter(|&r| dist[r] <= near[4]).all(|r| hits.iter().any(|h| h.id == id_of(r))), "{n} rows of {d}");
    }
}

/// `NAMES` is every case: what `miri.sh` has made before a run under Miri.
#[test]
fn every_case_is_made() {
    if !cfg!(miri) {
        NAMES.iter().for_each(|name| assert!(Case::new(name).segment().rows() > 0));
    }
}
