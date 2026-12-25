//! Adversarial review of 87646c5 (levels of 4-bit codes past the first, PROVEN05): every attack is
//! checked against brute force. A search of every list must return rows whose bounds hold the true
//! distance and which, scored, give exactly the true top k; a search of some lists must still hand
//! back true bounds; `within` must miss nothing inside its radius; a fold must bound its rows as
//! the segment and the added rows did; a malformed or truncated PROVEN05 must be refused or read
//! without a panic.
//!
//! `REVIEW_SEEDS` (default 600) sets how many random cases each of the four fuzz threads runs;
//! `REVIEW_DIGEST=1` prints a digest of every hit of the fuzz (ids and the bits of the bounds), so
//! runs on different instruction sets can be compared bit for bit; `REVIEW_STRICT=1` fails the
//! fuzz on results with no closing row too, a fault of the search that int8 builds share.

use calipers::{build, BuildOptions, Hit, Metric, Scratch, Segment, Tolerance};
use std::panic::{catch_unwind, AssertUnwindSafe};

// ---------------------------------------------------------------------------------------------
// helpers

/// splitmix64: a deterministic generator with every bit mixed.
#[derive(Clone)]
struct Rng(u64);
impl Rng {
    fn u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// uniform in [0, 1)
    fn unit(&mut self) -> f64 {
        (self.u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.u64() % n.max(1) as u64) as usize
    }
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + self.below(hi - lo + 1)
    }
    fn gauss(&mut self) -> f64 {
        let (u, v) = (self.unit().max(1e-300), self.unit());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }
}

fn aligned(bytes: &[u8]) -> Vec<u64> {
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: the words hold at least bytes.len() bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    words
}

fn as_bytes(words: &[u64]) -> &[u8] {
    // SAFETY: the words' bytes, 8-aligned.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }
}

fn segment(words: &[u64]) -> Segment<'_> {
    Segment::from_bytes(as_bytes(words)).unwrap()
}

/// A double-double: the real number hi + lo.
type Dd = (f64, f64);

fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// x <= t, for x an f64 and t a double-double (exact but for 2^-106 of t).
fn le(x: f64, t: Dd) -> bool {
    let (s, e) = two_sum(x, -t.0); // x - t.hi, exactly
    (s - t.1) + e <= 0.0
}

/// The true squared distance, as the kernel defines it: for `Cosine`, between the vectors each
/// scaled by 1 / max(|v|, f64::MIN_POSITIVE) (a zero vector stays zero, as `build` keeps it). For
/// L2 it is exact but for 2^-100 or so of itself (double-double sums of exact differences and
/// products), so rows whose distances an f64 cannot tell apart are still ranked right; for
/// `Cosine`, an f64.
fn dist2(a: &[f32], b: &[f32], metric: Metric) -> Dd {
    if metric == Metric::Cosine {
        let n = |v: &[f32]| v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt().max(f64::MIN_POSITIVE);
        let (na, nb) = (n(a), n(b));
        return (a.iter().zip(b).map(|(&x, &y)| (x as f64 / na - y as f64 / nb).powi(2)).sum(), 0.0);
    }
    let (mut hi, mut lo) = (0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (s, e) = two_sum(x as f64, -(y as f64)); // exact: both are f32s
        let p = s * s;
        let pe = s.mul_add(s, -p);
        let (h, t) = two_sum(hi, p);
        hi = h;
        lo += t + pe + 2.0 * s * e + e * e;
    }
    two_sum(hi, lo)
}

/// x >= t, as `le`.
fn ge(x: f64, t: Dd) -> bool {
    if x == f64::INFINITY {
        return true;
    }
    let (s, e) = two_sum(x, -t.0);
    (s - t.1) + e >= 0.0
}

fn dd_cmp(a: &Dd, b: &Dd) -> std::cmp::Ordering {
    a.0.partial_cmp(&b.0).unwrap().then(a.1.partial_cmp(&b.1).unwrap())
}

fn dd_close(a: &Dd, b: &Dd) -> bool {
    let (s, e) = two_sum(a.0, -b.0);
    ((s + e) + (a.1 - b.1)).abs() <= 1e-26 * a.0.abs().max(b.0.abs()) + 1e-300
}

fn options(metric: Metric, levels: &[usize], bits: &[usize]) -> BuildOptions {
    let mut o = BuildOptions::default();
    (o.metric, o.levels, o.bits) = (metric, levels.to_vec(), bits.to_vec());
    o
}

/// Rows 0..n named by their place; `truth` sorted by (distance, id).
fn truth_of(q: &[f32], rows: &[f32], d: usize, metric: Metric, keep: &dyn Fn(u64) -> bool) -> Vec<(Dd, u64)> {
    let mut t: Vec<(Dd, u64)> = rows.chunks_exact(d).enumerate().filter(|(i, _)| keep(*i as u64)).map(|(i, r)| (dist2(q, r, metric), i as u64)).collect();
    t.sort_by(|a, b| dd_cmp(&a.0, &b.0).then(a.1.cmp(&b.1)));
    t
}

/// Every bound holds; with `exact`, scoring the hits gives the true top-k distances and something
/// tells the host it may stop. An error that starts with "closing" is only the last of these.
fn verdict(hits: &[Hit], q: &[f32], rows: &[f32], d: usize, metric: Metric, truth: &[(Dd, u64)], k: usize, exact: bool) -> Result<(), String> {
    if !hits.windows(2).all(|w| w[0].lower <= w[1].lower) {
        return Err("hits not nearest lower bound first".into());
    }
    let mut seen = std::collections::HashSet::new();
    let mut scored = Vec::with_capacity(hits.len());
    for h in hits {
        if !seen.insert(h.id) {
            return Err(format!("row {} handed back twice", h.id));
        }
        let t = dist2(q, &rows[h.id as usize * d..][..d], metric);
        if !(le(h.lower, t) && ge(h.upper, t)) {
            return Err(format!("bounds {:e}..{:e} miss the true distance {:e} (+{:e}) of row {}", h.lower, h.upper, t.0, t.1, h.id));
        }
        scored.push(t);
    }
    if exact {
        scored.sort_by(dd_cmp);
        scored.truncate(k);
        let want: Vec<Dd> = truth.iter().take(k).map(|t| t.0).collect();
        if scored.len() != want.len() || !scored.iter().zip(&want).all(|(a, b)| dd_close(a, b)) {
            let missing: Vec<&(Dd, u64)> = truth.iter().take(k).filter(|t| !seen.contains(&t.1)).collect();
            return Err(format!("top {k} after scoring differ: missing {missing:?}, got {:?} want {:?}", &scored[..scored.len().min(12)], &want[..want.len().min(12)]));
        }
        let n = truth.len();
        if n > 0 && k > 0 && !(hits.len() >= n || hits.iter().any(|h| ge(h.lower, truth[k.min(n) - 1].0))) {
            return Err(format!("closing: nothing tells the host it has the top {k}: {} hits of {n} rows, hits {:?}, truth {:?}", hits.len(), hits.iter().map(|h| (h.id, h.lower, h.upper)).collect::<Vec<_>>(), &truth[..n.min(k + 3)]));
        }
    }
    Ok(())
}

/// `within`: every row inside the radius is handed back, with true bounds.
fn within_verdict(hits: &[Hit], q: &[f32], rows: &[f32], d: usize, metric: Metric, truth: &[(Dd, u64)], radius2: f64) -> Result<(), String> {
    verdict(hits, q, rows, d, metric, truth, 0, false)?;
    let got: std::collections::HashSet<u64> = hits.iter().map(|h| h.id).collect();
    for t in truth.iter() {
        let inside = { let (s, e) = two_sum(t.0 .0, -radius2); (s + e) + t.0 .1 <= 0.0 };
        if inside && !got.contains(&t.1) {
            return Err(format!("row {} at {:e} (+{:e}) is inside {radius2:e} but not handed back", t.1, t.0 .0, t.0 .1));
        }
    }
    Ok(())
}

fn digest(h: &mut u64, hits: &[Hit]) {
    for x in hits {
        for v in [x.id, x.lower.to_bits(), x.upper.to_bits()] {
            *h = (*h ^ v).wrapping_mul(0x100_0000_01b3);
        }
    }
    *h = (*h ^ 0xff).wrapping_mul(0x100_0000_01b3);
}

/// Exact search at several k, `within` at a few radii, a search of some lists (proving and
/// guessing; true bounds either way), and a filtered exact search.
fn check_all(seg: &Segment, rows: &[f32], d: usize, metric: Metric, queries: &[Vec<f32>], ks: &[usize], dig: &mut u64, rng: &mut Rng) -> Result<(), String> {
    let n = rows.len() / d;
    let mut scratch = Scratch::default();
    for (qi, q) in queries.iter().enumerate() {
        let truth = truth_of(q, rows, d, metric, &|_| true);
        for &k in ks {
            let hits = seg.search(q, k, 0, Tolerance::default(), None, &mut scratch);
            digest(dig, &hits);
            verdict(&hits, q, rows, d, metric, &truth, k, true).map_err(|e| format!("query {qi}, exact k = {k}: {e}"))?;
        }
        for j in [0, n / 3, n - 1] {
            let r2 = truth[j].0 .0;
            let hits = seg.within(q, r2, Tolerance::default(), None, &mut scratch);
            digest(dig, &hits);
            within_verdict(&hits, q, rows, d, metric, &truth, r2).map_err(|e| format!("query {qi}, within {r2:e}: {e}"))?;
        }
        let probes = 1 + rng.below(seg.lists());
        for tail in [1.0, 0.5, 0.0] {
            let hits = seg.search_with(q, 10, probes, Tolerance::default(), None, tail, &mut scratch);
            // (a search that guesses reads sketches only where the machine has a kernel for them)
            if tail == 1.0 || std::env::var("REVIEW_DIGEST_PROOFS").is_err() {
                digest(dig, &hits);
            }
            verdict(&hits, q, rows, d, metric, &truth, 10, false).map_err(|e| format!("query {qi}, {probes} lists, tail {tail}: {e}"))?;
        }
        // a filter: about half the rows
        let mut bits = vec![0u64; n.div_ceil(64)];
        let ids = seg.ids();
        let mut kept = vec![false; n];
        for (p, &id) in ids.iter().enumerate() {
            if (id.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ qi as u64) >> 63 == 0 {
                bits[p / 64] |= 1 << (p % 64);
                kept[id as usize] = true;
            }
        }
        let ft = truth_of(q, rows, d, metric, &|id| kept[id as usize]);
        let k = ks[0].max(3);
        let hits = seg.search(q, k, 0, Tolerance::default(), Some(&bits), &mut scratch);
        digest(dig, &hits);
        if let Some(h) = hits.iter().find(|h| !kept[h.id as usize]) {
            return Err(format!("query {qi}: filtered-out row {} handed back", h.id));
        }
        verdict(&hits, q, rows, d, metric, &ft, k, true).map_err(|e| format!("query {qi}, filtered k = {k}: {e}"))?;
        // a sparse filter (a row in 13: the search scores the rows one at a time)
        let mut bits = vec![0u64; n.div_ceil(64)];
        let mut kept = vec![false; n];
        for (p, &id) in ids.iter().enumerate() {
            if (id + qi as u64) % 13 == 0 {
                bits[p / 64] |= 1 << (p % 64);
                kept[id as usize] = true;
            }
        }
        let ft = truth_of(q, rows, d, metric, &|id| kept[id as usize]);
        let hits = seg.search(q, k, 0, Tolerance::default(), Some(&bits), &mut scratch);
        digest(dig, &hits);
        if let Some(h) = hits.iter().find(|h| !kept[h.id as usize]) {
            return Err(format!("query {qi}: sparse-filtered-out row {} handed back", h.id));
        }
        verdict(&hits, q, rows, d, metric, &ft, k, true).map_err(|e| format!("query {qi}, sparse filter k = {k}: {e}"))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// data

/// Rows of one of several distributions: `kind` picks it. Every value finite.
fn rows_of(rng: &mut Rng, n: usize, d: usize, kind: usize) -> Vec<f32> {
    let decay: Vec<f64> = (0..d).map(|j| 1.0 / (1.0 + j as f64 * (0.02 + rng.unit() * 0.3))).collect();
    let mut out = Vec::with_capacity(n * d);
    match kind {
        // decaying Gaussian spectrum
        0 => (0..n * d).for_each(|i| out.push((rng.gauss() * decay[i % d]) as f32)),
        // clusters
        1 => {
            let c = rng.range(1, 12);
            let centres: Vec<f64> = (0..c * d).map(|_| rng.gauss() * 3.0).collect();
            for _ in 0..n {
                let k = rng.below(c);
                (0..d).for_each(|j| out.push((centres[k * d + j] + rng.gauss() * decay[j] * 0.3) as f32));
            }
        }
        // heavy tails (ratio of uniforms, cut at 1e4): a 4-bit code clips most of the far ones
        2 => (0..n * d).for_each(|i| out.push(((rng.unit() - 0.5) / (rng.unit().max(1e-4)) * decay[i % d]).clamp(-1e4, 1e4) as f32)),
        // two values per coordinate
        3 => (0..n * d).for_each(|i| out.push(if rng.chance(0.5) { decay[i % d] as f32 } else { -(decay[i % d] as f32) })),
        // a small integer grid: many exact ties and duplicate rows
        4 => (0..n * d).for_each(|_| out.push(rng.range(0, 4) as f32 - 2.0)),
        // sparse, a few large entries
        5 => (0..n * d).for_each(|_| out.push(if rng.chance(0.08) { (rng.gauss() * 10.0) as f32 } else { 0.0 })),
        // low rank, no noise: most principal directions have no variance (steps of f32::MIN_POSITIVE)
        6 => {
            let r = rng.range(1, 3);
            let basis: Vec<f64> = (0..r * d).map(|_| rng.gauss()).collect();
            for _ in 0..n {
                let g: Vec<f64> = (0..r).map(|_| rng.gauss()).collect();
                (0..d).for_each(|j| out.push((0..r).map(|t| g[t] * basis[t * d + j]).sum::<f64>() as f32));
            }
        }
        // a few distinct rows, repeated
        7 => {
            let m = rng.range(1, 5);
            let distinct: Vec<f32> = (0..m * d).map(|_| rng.gauss() as f32).collect();
            (0..n).for_each(|_| { let k = rng.below(m); out.extend_from_slice(&distinct[k * d..][..d]) });
        }
        // one coordinate far wider than the rest, and a mean far from the origin
        8 => (0..n * d).for_each(|i| out.push((100.0 + rng.gauss() * if i % d == d / 2 { 1000.0 } else { decay[i % d] }) as f32)),
        // coordinates on scales from 1e-3 to 1e3
        9 => {
            let s: Vec<f64> = (0..d).map(|_| 10f64.powf(rng.unit() * 6.0 - 3.0)).collect();
            (0..n * d).for_each(|i| out.push((rng.gauss() * s[i % d]) as f32));
        }
        // outliers: one row in fifty far out, along one coordinate past the first level
        10 => {
            for i in 0..n {
                let far = (i % 50 == 3).then(|| rng.range(d / 2, d - 1));
                (0..d).for_each(|j| out.push((rng.gauss() * decay[j] + if far == Some(j) { 3e3 } else { 0.0 }) as f32));
            }
        }
        // uniform in a box (no structure at all; every coordinate the same spread)
        _ => (0..n * d).for_each(|_| out.push((rng.unit() * 2.0 - 1.0) as f32)),
    }
    out
}

const KINDS: usize = 12;

/// A random layout of levels: the first one of the allowed first widths, then up to seven more,
/// 4-bit ones on widths that are multiples of 32, not always covering every coordinate.
fn layout(rng: &mut Rng, d: usize) -> (Vec<usize>, Vec<usize>) {
    let full = d.div_ceil(16) * 16;
    let firsts: Vec<usize> = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24].iter().map(|p| p * 16).filter(|&w| w <= full).collect();
    let few = if rng.chance(0.7) { 4 } else { 12 };
    let first = firsts[rng.below(firsts.len().min(few))];
    let (mut levels, mut bits) = (vec![first], vec![8]);
    let mut left = full - first;
    while levels.len() < 8 && left >= 16 && (levels.len() == 1 || rng.chance(0.8)) {
        let four = left >= 32 && rng.chance(0.7);
        let unit = if four { 32 } else { 16 };
        let most = left / unit;
        // mostly the rest, sometimes a piece of it
        let pieces = if rng.chance(0.4) { most } else { rng.range(1, most) };
        levels.push(pieces * unit);
        bits.push(if four { 4 } else { 8 });
        left -= pieces * unit;
    }
    (levels, bits)
}

fn queries_of(rng: &mut Rng, rows: &[f32], d: usize, kind: usize, count: usize) -> Vec<Vec<f32>> {
    let n = rows.len() / d;
    let mut qs = Vec::new();
    for i in 0..count {
        let r = &rows[rng.below(n) * d..][..d];
        let q: Vec<f32> = match i % 6 {
            0 => r.to_vec(),                                                       // a row itself
            1 => r.iter().map(|&x| x + (rng.gauss() * 0.01) as f32 * (x.abs() + 1e-3)).collect(), // near a row
            2 => rows_of(rng, 1, d, kind),                                         // a fresh draw
            3 => r.iter().map(|&x| x * 50.0 + 1.0).collect(),                      // far out
            4 => (0..d).map(|_| rng.gauss() as f32).collect(),                     // anything
            _ => { let s = &rows[rng.below(n) * d..][..d]; r.iter().zip(s).map(|(a, b)| (a + b) / 2.0).collect() } // between two rows
        };
        qs.push(q);
    }
    qs
}

// ---------------------------------------------------------------------------------------------
// 1. exact search against brute force: random shapes, layouts and distributions

fn fuzz_case(seed: u64, dig: &mut u64, all8: bool) -> Result<String, String> {
    let mut rng = Rng(seed.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ 0x5bd1_e995);
    let d = if rng.chance(0.2) { rng.range(33, 64) } else { rng.range(33, 260) };
    let n = match rng.below(4) {
        _ if std::env::var("REVIEW_BIG").is_ok() => rng.range(1000, 5000), // deeper lists: more rows past the first levels
        0 => rng.range(1, 12),
        1 => rng.range(12, 80),
        _ => rng.range(80, 600),
    };
    let kind = rng.below(KINDS);
    let mut rows = rows_of(&mut rng, n, d, kind);
    let scale = match rng.below(6) {
        0 => 1e-9f32,
        1 => 1e9,
        2 => 3e-5,
        _ => 1.0,
    };
    rows.iter_mut().for_each(|x| *x *= scale);
    let metric = if rng.chance(0.5) { Metric::L2 } else { Metric::Cosine };
    let (levels, mut bits) = layout(&mut rng, d);
    if all8 || std::env::var("REVIEW_ALL8").is_ok() {
        bits.iter_mut().for_each(|b| *b = 8); // the same case with every level int8
    }
    let mut o = options(metric, &levels, &bits);
    o.lists = if rng.chance(0.3) { 0 } else { rng.range(1, n.min(40)) };
    o.copies = [0.0, 0.0, 0.1, 0.5][rng.below(4)];
    o.sketch = [None, Some(0), Some(rng.range(1, 20) * 16)][rng.below(3)];
    o.clip = [4.0, 4.0, 1.0, 8.0][rng.below(4)];
    let what = format!("seed {seed}: n {n} d {d} kind {kind} scale {scale:e} {metric:?} levels {levels:?} bits {bits:?} lists {} copies {} sketch {:?} clip {}", o.lists, o.copies, o.sketch, o.clip);
    let ids: Vec<u64> = (0..n as u64).collect();
    let bytes = match build(&rows, d, &ids, &o) {
        Ok(b) => b,
        Err(e) => return Ok(format!("refused ({e}): {what}")),
    };
    let words = aligned(&bytes);
    let seg = Segment::from_bytes(as_bytes(&words)).map_err(|e| format!("{what}: the build does not open: {e}"))?;
    let four = bits.contains(&4);
    let magic = if seg.sketch_bytes() > 0 && o.records { *b"PROVEN09" } else if four { *b"PROVEN05" } else { *b"PROVEN04" };
    if words[0] != u64::from_le_bytes(magic) {
        return Err(format!("{what}: magic {:x}", words[0]));
    }
    let queries = queries_of(&mut rng, &rows, d, kind, 6);
    let ks = [1, rng.range(2, 12), n, n + 3];
    check_all(&seg, &rows, d, metric, &queries, &ks, dig, &mut rng).map_err(|e| format!("{what}: {e}"))?;
    // rows added after the build (some of them far out), searched beside it and folded
    if n >= 8 {
        let built = n - n / 4;
        let base = match build(&rows[..built * d], d, &ids[..built], &o) {
            Ok(b) => aligned(&b),
            Err(e) => return Ok(format!("the first {built} rows refused ({e}): {what}")),
        };
        let bseg = segment(&base);
        let mut grown = rows.clone();
        if rng.chance(0.5) {
            let r = built + rng.below(n - built);
            grown[r * d..][..d].iter_mut().for_each(|x| *x *= 30.0);
        }
        let encoded: Vec<calipers::Encoded> = match grown[built * d..].chunks_exact(d).map(|v| bseg.encode(v)).collect::<Option<Vec<_>>>() {
            Some(e) => e,
            None => return Ok(format!("an added row not encodable: {what}")),
        };
        for e in &encoded {
            for (li, (&w, &b)) in levels.iter().zip(&bits).enumerate() {
                let lo: usize = levels[..li].iter().sum();
                if b == 4 && lo + w <= e.codes.len() && e.codes[lo..lo + w].iter().any(|c| !(-7..=7).contains(c)) {
                    return Err(format!("{what}: an encoded 4-bit code outside -7..=7"));
                }
            }
        }
        let extra = calipers::Extra::new(&bseg, n - built, |i| {
            let e = &encoded[i];
            calipers::Added { id: (built + i) as u64, list: e.list, norm: e.norm, codes: &e.codes, numbers: &e.numbers, sketch: &e.sketch, sketch_numbers: e.sketch_numbers }
        });
        let mut scratch = Scratch::default();
        for (qi, q) in queries.iter().enumerate().take(3) {
            let truth = truth_of(q, &grown, d, metric, &|_| true);
            let hits = bseg.search_also(q, ks[1], 0, Tolerance::default(), None, 1.0, &[(&extra, None)], &mut scratch);
            digest(dig, &hits);
            verdict(&hits, q, &grown, d, metric, &truth, ks[1], true).map_err(|e| format!("{what}: added rows, query {qi}: {e}"))?;
            let r2 = truth[n / 2].0 .0;
            let hits = bseg.within_also(q, r2, Tolerance::default(), None, &[(&extra, None)], &mut scratch);
            within_verdict(&hits, q, &grown, d, metric, &truth, r2).map_err(|e| format!("{what}: added rows within, query {qi}: {e}"))?;
        }
        // the added rows filtered too: every other one, and the built rows by a sparse filter
        let mut xb = vec![0u64; extra.rows().div_ceil(64)];
        (0..extra.rows()).filter(|&p| extra.ids()[p] % 2 == 0).for_each(|p| xb[p / 64] |= 1 << (p % 64));
        let mut sb = vec![0u64; built.div_ceil(64)];
        bseg.ids().iter().enumerate().filter(|(_, &id)| id % 11 == 0).for_each(|(p, _)| sb[p / 64] |= 1 << (p % 64));
        let live = |id: u64| if id >= built as u64 { id % 2 == 0 } else { id % 11 == 0 };
        for (qi, q) in queries.iter().enumerate().take(3) {
            let truth = truth_of(q, &grown, d, metric, &|id| live(id));
            let hits = bseg.search_also(q, 3, 0, Tolerance::default(), Some(&sb), 1.0, &[(&extra, Some(&xb))], &mut scratch);
            if let Some(h) = hits.iter().find(|h| !live(h.id)) {
                return Err(format!("{what}: added rows filtered, query {qi}: row {} handed back", h.id));
            }
            verdict(&hits, q, &grown, d, metric, &truth, 3, true).map_err(|e| format!("{what}: added rows filtered, query {qi}: {e}"))?;
        }
        let fold = bseg.fold(None, &[(&extra, None)]);
        let mut out = vec![0u8; fold.len()];
        fold.write(&mut out).unwrap();
        let fw = aligned(&out);
        if fw[0] != u64::from_le_bytes(magic) {
            return Err(format!("{what}: the fold's magic {:x}", fw[0]));
        }
        let folded = Segment::from_bytes(as_bytes(&fw)).map_err(|e| format!("{what}: the fold does not open: {e}"))?;
        let qs: Vec<Vec<f32>> = queries.iter().take(3).cloned().collect();
        check_all(&folded, &grown, d, metric, &qs, &[1, ks[1], n], dig, &mut rng).map_err(|e| format!("{what}: folded: {e}"))?;
    }
    Ok(String::new())
}

fn fuzz(thread: u64) {
    let per: u64 = std::env::var("REVIEW_SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(600);
    let mut dig = 0xcbf2_9ce4_8422_2325u64;
    let (mut failures, mut notes, mut before, mut closing) = (Vec::new(), 0, Vec::new(), Vec::new());
    let only: Option<u64> = std::env::var("REVIEW_SEED").ok().and_then(|s| s.parse().ok());
    for s in 0..per {
        let seed = thread * 1_000_000 + s;
        if only.is_some_and(|o| o != seed) {
            continue;
        }
        let failed = match catch_unwind(AssertUnwindSafe(|| fuzz_case(seed, &mut dig, false))) {
            Ok(Ok(note)) => {
                notes += !note.is_empty() as usize;
                None
            }
            Ok(Err(e)) => Some(e),
            Err(p) => Some(format!("seed {seed}: panic {:?}", p.downcast_ref::<String>().map(|s| s.as_str()).or(p.downcast_ref::<&str>().copied()))),
        };
        if let Some(e) = failed {
            // a result that ruled rows out but has no closing row is the search's, not the 4-bit
            // levels' (int8 builds miss it too: `a_result_with_rows_ruled_out_is_closed`); which
            // seeds show it depends on the bounds, so it is set apart unless REVIEW_STRICT is set
            if e.contains(": closing: ") && std::env::var("REVIEW_STRICT").is_err() {
                closing.push(e);
                continue;
            }
            // the same case with every level int8: a failure there too is not the 4-bit levels'
            let mut scratch_dig = 0;
            match catch_unwind(AssertUnwindSafe(|| fuzz_case(seed, &mut scratch_dig, true))) {
                Ok(Ok(_)) => failures.push(e),
                Ok(Err(e8)) => before.push(format!("{e}\n    (int8 too: {})", &e8[e8.find(": ").map_or(0, |i| i + 2)..].chars().take(160).collect::<String>())),
                Err(_) => before.push(format!("{e}\n    (int8 too: a panic)")),
            }
        }
    }
    if !before.is_empty() {
        println!("thread {thread}: {} cases fail with every level int8 as well (not the 4-bit levels'):\n{}", before.len(), before.join("\n"));
    }
    if !closing.is_empty() {
        println!("thread {thread}: {} cases return no closing row (known, not the 4-bit levels'; REVIEW_STRICT=1 fails on them):\n{}", closing.len(), closing.join("\n"));
    }
    if std::env::var("REVIEW_DIGEST").is_ok() {
        println!("DIGEST thread {thread}: {dig:016x} ({per} cases, {notes} refused or skipped)");
    }
    assert!(failures.is_empty(), "{} of {per} cases fail:\n{}", failures.len(), failures.iter().take(10).cloned().collect::<Vec<_>>().join("\n"));
}

#[test]
fn fuzz_shapes_layouts_and_distributions_0() {
    fuzz(0)
}
#[test]
fn fuzz_shapes_layouts_and_distributions_1() {
    fuzz(1)
}
#[test]
fn fuzz_shapes_layouts_and_distributions_2() {
    fuzz(2)
}
#[test]
fn fuzz_shapes_layouts_and_distributions_3() {
    fuzz(3)
}

// ---------------------------------------------------------------------------------------------
// 2. small, nasty, deterministic inputs

fn exact_on(rows: &[f32], d: usize, o: &BuildOptions, queries: &[Vec<f32>], ks: &[usize], what: &str) {
    let n = rows.len() / d;
    let words = aligned(&build(rows, d, &(0..n as u64).collect::<Vec<_>>(), o).unwrap_or_else(|e| panic!("{what}: build: {e}")));
    let seg = segment(&words);
    let mut dig = 0;
    check_all(&seg, rows, d, o.metric, queries, ks, &mut dig, &mut Rng(7)).unwrap_or_else(|e| panic!("{what}: {e}"));
}

/// Every 4-bit width whose kernel is taken apart differently: 32 (16 bytes, masked), the widths with
/// a kernel of their own (P = 2..32, even) and those without (P = 14, 18, 20, 22, 26, 28, 30, 34,
/// 36, 40: the generic `dot4`), and a width past the largest kernel; each with rows whose codes
/// clip at both ends.
#[test]
fn every_four_bit_width_is_exact() {
    for p in [2usize, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 36, 40] {
        let w = 16 * p;
        let d = 16 + w; // a first level of 16, then the whole rest at 4 bits
        let mut rng = Rng(p as u64);
        let n = 150;
        let rows = rows_of(&mut rng, n, d, 2); // heavy tails: codes at -7 and 7
        let qs = queries_of(&mut rng, &rows, d, 2, 6);
        exact_on(&rows, d, &options(Metric::L2, &[16, w], &[8, 4]), &qs, &[1, 10, n], &format!("one 4-bit level of {w}"));
        // ... and as the middle of three, with an int8 level after it
        if w + 32 <= 16 * 42 {
            let d = 16 + w + 16;
            let rows = rows_of(&mut rng, n, d, 0);
            let qs = queries_of(&mut rng, &rows, d, 0, 6);
            exact_on(&rows, d, &options(Metric::Cosine, &[16, w, 16], &[8, 4, 8]), &qs, &[1, 10, n], &format!("4-bit level of {w} between int8 ones"));
        }
    }
}

/// Eight levels, alternating, on a dimension that needs padding; and 4-bit levels holding only
/// padding coordinates (past d: no variance, steps of 1.0, every code 0).
#[test]
fn eight_levels_and_levels_of_padding() {
    let mut rng = Rng(8);
    let d = 16 * 3 + 32 * 5 - 5; // 203: five coordinates of padding in the last level
    let rows = rows_of(&mut rng, 400, d, 1);
    let qs = queries_of(&mut rng, &rows, d, 1, 12);
    exact_on(&rows, d, &options(Metric::L2, &[16, 32, 16, 32, 16, 32, 32, 32], &[8, 4, 8, 4, 8, 4, 4, 4]), &qs, &[1, 7, 400], "eight levels");
    // d = 33: a 4-bit level of 32 whose last 15 coordinates are padding
    for d in [33usize, 34, 47, 49, 63, 65, 79] {
        let full = d.div_ceil(16) * 16;
        let w = (full - 16) / 32 * 32;
        if w == 0 {
            continue;
        }
        let rows = rows_of(&mut rng, 200, d, 0);
        let qs = queries_of(&mut rng, &rows, d, 0, 12);
        for metric in [Metric::L2, Metric::Cosine] {
            exact_on(&rows, d, &options(metric, &[16, w], &[8, 4]), &qs, &[1, 5, 200], &format!("d = {d}, levels [16, {w}]"));
        }
    }
}

/// Rows few and small: one row, two, a list of one, every row in its own list.
#[test]
fn tiny_segments_and_last_rows() {
    let mut rng = Rng(9);
    let d = 48;
    for n in [2usize, 3, 4, 5, 7, 9, 17, 33, 65] { // (one row has no spread: the build refuses it)
        let rows = rows_of(&mut rng, n, d, 0);
        let qs = queries_of(&mut rng, &rows, d, 0, 6);
        for lists in [1, n] {
            let mut o = options(Metric::L2, &[16, 32], &[8, 4]);
            o.lists = lists;
            exact_on(&rows, d, &o, &qs, &[1, n, n + 5], &format!("n = {n}, lists {lists}"));
        }
    }
}

/// The rows' spread at the edges the build accepts (about 1e-12 and 1e12 from the mean), the
/// queries far beyond it: f32 sums of terms near |a| bmax ~ 1e29. Each case is built twice, with a
/// 4-bit level and with every level int8 (the format before); a failure of both is reported, not
/// failed on (see `far_queries_relative_to_the_spread`: the final f64 bounds are not rounded
/// outward, so once |a| / bmax passes about 1e12 they can miss the true distance by an ulp,
/// int8 or not). A failure of the 4-bit build alone fails.
#[test]
fn extreme_scales() {
    let mut rng = Rng(10);
    let d = 64;
    for (scale, far) in [(1e-11f32, 1.0f32), (1e-11, 1e9), (5e11, 1.0), (5e11, 3e5), (1.0, 1e6), (1.0, 1e14)] {
        let base = rows_of(&mut rng, 300, d, 2);
        let mx = base.iter().fold(0f32, |m, x| m.max(x.abs()));
        let rows: Vec<f32> = base.iter().map(|x| x / mx * scale).collect();
        let mut qs = queries_of(&mut rng, &rows, d, 2, 6);
        qs.iter_mut().skip(3).for_each(|q| q.iter_mut().for_each(|x| *x *= far));
        let n = rows.len() / d;
        let mut verdicts = Vec::new();
        for bits in [[8, 4, 8], [8, 8, 8]] {
            let o = options(Metric::L2, &[16, 32, 16], &bits);
            let words = match build(&rows, d, &(0..n as u64).collect::<Vec<_>>(), &o) {
                Ok(b) => aligned(&b),
                Err(e) => {
                    verdicts.push(Err(format!("refused: {e}")));
                    continue;
                }
            };
            let seg = segment(&words);
            let mut dig = 0;
            verdicts.push(check_all(&seg, &rows, d, Metric::L2, &qs, &[1, 10, n], &mut dig, &mut Rng(1)));
        }
        match (&verdicts[0], &verdicts[1]) {
            (Err(four), Ok(())) => panic!("scale {scale:e}, far {far:e}: the 4-bit build alone fails: {four}"),
            (Err(four), Err(_)) => println!("scale {scale:e}, far {far:e}: int8 and 4-bit both fail (not the 4-bit levels'): {four}"),
            _ => {}
        }
    }
}

/// All rows the same (no spread at all: refused or exact), the same but for one, and only two
/// distinct rows; cosine over rows that include the zero vector.
#[test]
fn identical_rows_and_zero_vectors() {
    let d = 64;
    let mut rng = Rng(11);
    let one: Vec<f32> = (0..d).map(|_| rng.gauss() as f32).collect();
    let o = options(Metric::L2, &[32, 32], &[8, 4]);
    let same: Vec<f32> = (0..100).flat_map(|_| one.clone()).collect();
    match build(&same, d, &(0..100).collect::<Vec<_>>(), &o) {
        Err(e) => println!("identical rows refused: {e}"),
        Ok(b) => {
            let words = aligned(&b);
            let seg = segment(&words);
            let mut dig = 0;
            let qs = vec![one.clone(), one.iter().map(|x| x + 1.0).collect()];
            check_all(&seg, &same, d, Metric::L2, &qs, &[1, 10, 100], &mut dig, &mut Rng(1)).unwrap_or_else(|e| panic!("identical rows: {e}"));
        }
    }
    let mut almost = same.clone();
    almost[50 * d + 40] += 1.0; // one row differs, in a coordinate of the 4-bit level
    let qs = vec![one.clone(), almost[50 * d..][..d].to_vec(), one.iter().map(|x| x * -3.0).collect()];
    exact_on(&almost, d, &o, &qs, &[1, 2, 10, 100], "identical rows but one");
    let mut two = same.clone();
    (0..100).filter(|i| i % 2 == 1).for_each(|i| two[i * d..][..d].iter_mut().enumerate().for_each(|(j, x)| *x += if j >= 32 { 0.5 } else { 0.0 }));
    exact_on(&two, d, &o, &qs, &[1, 50, 51, 100], "two distinct rows, differing only in the 4-bit level");
    // cosine with zero rows among them
    let mut rows = rows_of(&mut rng, 200, d, 0);
    for r in [0usize, 77, 199] {
        rows[r * d..][..d].iter_mut().for_each(|x| *x = 0.0);
    }
    let mut qs = queries_of(&mut rng, &rows, d, 0, 6);
    qs.push(vec![0.0; d]);
    exact_on(&rows, d, &options(Metric::Cosine, &[32, 32], &[8, 4]), &qs, &[1, 10, 200], "cosine with zero rows");
}

/// Queries that are not finite, or empty: no panic, and either every row unbounded or nothing.
#[test]
fn queries_that_are_not_finite() {
    let d = 64;
    let mut rng = Rng(12);
    let rows = rows_of(&mut rng, 300, d, 0);
    for metric in [Metric::L2, Metric::Cosine] {
        let words = aligned(&build(&rows, d, &(0..300).collect::<Vec<_>>(), &options(metric, &[16, 32, 16], &[8, 4, 8])).unwrap());
        let seg = segment(&words);
        let mut scratch = Scratch::default();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN_POSITIVE] {
            for at in [0usize, 20, 40, 63] {
                let mut q = rows[..d].to_vec();
                q[at] = bad;
                let hits = seg.search(&q, 10, 0, Tolerance::default(), None, &mut scratch);
                if !bad.is_finite() {
                    assert!(hits.len() == 300 || hits.is_empty(), "{metric:?}, {bad} at {at}: {} rows", hits.len());
                } else {
                    let truth = truth_of(&q, &rows, d, metric, &|_| true);
                    verdict(&hits, &q, &rows, d, metric, &truth, 10, true).unwrap_or_else(|e| panic!("{metric:?}, {bad} at {at}: {e}"));
                }
            }
        }
    }
}

/// More than 100,000 rows: the covariance is taken over a sample (every other row), and a
/// coordinate that is zero in every sampled row has no variance there, so its step is
/// f32::MIN_POSITIVE; the unsampled rows that do have it code to the ends of the 4-bit range,
/// the whole value in the error norm.
#[test]
fn coordinates_the_sample_never_saw() {
    let (n, d) = (200_010, 48);
    let mut rng = Rng(13);
    let mut rows = Vec::with_capacity(n * d);
    for i in 0..n {
        for j in 0..d {
            rows.push(if j >= 40 { if i % 2 == 1 && i % 7 == 0 { (rng.gauss() * 5.0) as f32 } else { 0.0 } } else { (rng.gauss() / (1.0 + j as f64 * 0.1)) as f32 });
        }
    }
    let o = options(Metric::L2, &[16, 32], &[8, 4]);
    let words = aligned(&build(&rows, d, &(0..n as u64).collect::<Vec<_>>(), &o).unwrap());
    let seg = segment(&words);
    let mut qs: Vec<Vec<f32>> = (0..6).map(|i| rows[(7 * (2 * i + 1) * 101) * d..][..d].to_vec()).collect(); // rows with the unseen coordinates
    qs.push((0..d).map(|j| if j >= 40 { 5.0 } else { 0.0 }).collect());
    let mut scratch = Scratch::default();
    for (qi, q) in qs.iter().enumerate() {
        let truth = truth_of(q, &rows, d, Metric::L2, &|_| true);
        for k in [1, 10, 100] {
            let hits = seg.search(q, k, 0, Tolerance::default(), None, &mut scratch);
            verdict(&hits, q, &rows, d, Metric::L2, &truth, k, true).unwrap_or_else(|e| panic!("query {qi}, k {k}: {e}"));
        }
    }
}

/// Copies (rows stored a second time, under a second list) of a segment with 4-bit levels: their
/// codes are packed on their own, and a search of some lists reads them; their bounds must be the
/// rows' own.
#[test]
fn copies_of_rows_with_four_bit_levels_carry_true_bounds() {
    let mut rng = Rng(14);
    for (d, levels, bits) in [(80usize, vec![16, 32, 32], vec![8, 4, 4]), (128, vec![32, 96], vec![8, 4]), (200, vec![64, 64, 64], vec![8, 4, 8])] {
        let n = 3000;
        let rows = rows_of(&mut rng, n, d, 1);
        let mut o = options(Metric::L2, &levels, &bits);
        o.copies = 0.5;
        o.lists = 60;
        let words = aligned(&build(&rows, d, &(0..n as u64).collect::<Vec<_>>(), &o).unwrap());
        let seg = segment(&words);
        let mut scratch = Scratch::default();
        let mut copies_seen = 0;
        for q in queries_of(&mut rng, &rows, d, 1, 30) {
            let truth = truth_of(&q, &rows, d, Metric::L2, &|_| true);
            for probes in [1, 2, 5, 20] {
                for tail in [1.0, 0.5] {
                    let hits = seg.search_with(&q, 10, probes, Tolerance::default(), None, tail, &mut scratch);
                    verdict(&hits, &q, &rows, d, Metric::L2, &truth, 10, false).unwrap_or_else(|e| panic!("d {d}, probes {probes}, tail {tail}: {e}"));
                    copies_seen += hits.len();
                }
            }
        }
        assert!(copies_seen > 0);
    }
}

// ---------------------------------------------------------------------------------------------
// 3. the build's own choice of levels, with bits

/// With no levels given, the build cuts the coded coordinates short where under 0.6% of the
/// variance is left (`rest`); a 4-bit level cut there keeps a multiple of 32 by taking one more
/// piece of 16. The cut is meant to end the coded coordinates: here (d = 320, default levels 48,
/// 48, 96, 128; 140 coordinates of variance, so the cut is at 144) the third level is cut to 48
/// and grown to 64, ending at 160 > 144; the fourth level then computes `coded - at` = 144 - 160,
/// which underflows: a panic in a build with overflow checks (debug), and in a release build the
/// fourth level is kept whole, every level after it too (288 coordinates coded instead of 160).
#[test]
fn a_cut_four_bit_level_does_not_undo_the_cut() {
    let (n, d) = (3000, 320);
    let mut rng = Rng(15);
    let rows: Vec<f32> = (0..n * d).map(|i| if i % d < 140 { rng.gauss() as f32 } else { (rng.gauss() * 1e-4) as f32 }).collect();
    let mut o = BuildOptions::default();
    o.bits = vec![8, 8, 4, 4]; // one per default level (48, 48, 96, 128)
    let built = catch_unwind(AssertUnwindSafe(|| build(&rows, d, &(0..n as u64).collect::<Vec<_>>(), &o)));
    let words = aligned(&built.expect("the build panicked (overflow in the levels' cut)").unwrap());
    let seg = segment(&words);
    let (levels, coded) = seg.shape();
    // the int8 build cuts at 144 in three levels; the 4-bit one may take 16 more
    let mut o8 = BuildOptions::default();
    o8.bits = vec![8, 8, 8, 8];
    let w8 = aligned(&build(&rows, d, &(0..n as u64).collect::<Vec<_>>(), &o8).unwrap());
    let (levels8, coded8) = segment(&w8).shape();
    assert_eq!((levels8, coded8), (3, 144), "the int8 build's cut");
    // and it is still exact
    let qs = queries_of(&mut rng, &rows, d, 0, 6);
    let mut dig = 0;
    check_all(&seg, &rows, d, Metric::L2, &qs, &[1, 10], &mut dig, &mut Rng(2)).unwrap();
    assert!(coded <= 160 && levels == 3, "the 4-bit build codes {coded} coordinates in {levels} levels (the cut is at 144; 160 with the extra piece)");
}

/// Default levels with bits, over random spectra: the build must not panic, the segment must open
/// and be exact, and the levels' cut must not code more than 16 past where the int8 build cuts.
#[test]
fn default_levels_with_bits_over_random_spectra() {
    let mut problems = Vec::new();
    for seed in 0..120u64 {
        let mut rng = Rng(seed + 1000);
        let d = rng.range(129, 420);
        let full = d.div_ceil(16) * 16;
        // the default levels, as `default_levels` makes them
        let pieces = [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24];
        let first = pieces.iter().map(|p| p * 16).filter(|&w| w <= (full / 6).max(16)).max().unwrap();
        let mut levels = vec![first];
        let mut covered = first;
        while covered < full {
            let w = if levels.len() == 7 { full - covered } else { (full - covered).min(covered) };
            levels.push(w);
            covered += w;
        }
        let bits: Vec<usize> = levels.iter().enumerate().map(|(i, &w)| if i > 0 && w % 32 == 0 && rng.chance(0.7) { 4 } else { 8 }).collect();
        let strong = rng.range(100, d);
        let n = 1500;
        let rows: Vec<f32> = (0..n * d).map(|i| if i % d < strong { (rng.gauss() / (1.0 + (i % d) as f64 * 0.01)) as f32 } else { (rng.gauss() * 1e-4) as f32 }).collect();
        let mut o = BuildOptions::default();
        o.bits = bits.clone();
        let ids: Vec<u64> = (0..n as u64).collect();
        let what = format!("d {d}, default levels {levels:?}, bits {bits:?}, {strong} strong coordinates");
        let built = match catch_unwind(AssertUnwindSafe(|| build(&rows, d, &ids, &o))) {
            Ok(Ok(b)) => b,
            Ok(Err(e)) => { problems.push(format!("{what}: refused: {e}")); continue; }
            Err(_) => { problems.push(format!("{what}: build panicked")); continue; }
        };
        let words = aligned(&built);
        let seg = segment(&words);
        let mut o8 = BuildOptions::default();
        o8.bits = vec![8; levels.len()];
        let w8 = aligned(&build(&rows, d, &ids, &o8).unwrap());
        let coded8 = segment(&w8).shape().1;
        let coded = seg.shape().1;
        if coded > coded8 + 16 {
            problems.push(format!("{what}: codes {coded} coordinates where the int8 build codes {coded8}"));
        }
        let qs = queries_of(&mut rng, &rows, d, 0, 3);
        let mut dig = 0;
        if let Err(e) = check_all(&seg, &rows, d, Metric::L2, &qs, &[1, 10], &mut dig, &mut Rng(3)) {
            problems.push(format!("{what}: {e}"));
        }
    }
    assert!(problems.is_empty(), "{} of 120:\n{}", problems.len(), problems.join("\n"));
}

// ---------------------------------------------------------------------------------------------
// 4. folds

/// Rows added (some far out, some in lists the build left empty, some with codes at both ends of
/// the 4-bit range), folded with some old and some added rows left out; then more rows added to
/// the folded segment and folded again. Every stage exact against brute force.
#[test]
fn folds_of_folds_stay_exact() {
    for metric in [Metric::L2, Metric::Cosine] {
        let (n, built, d) = (3000, 1200, 96);
        let mut rng = Rng(16);
        let mut rows = rows_of(&mut rng, n, d, 1);
        for r in (built..n).step_by(97) {
            rows[r * d..][..d].iter_mut().for_each(|x| *x *= 25.0);
        }
        for r in (built + 5..n).step_by(131) {
            rows[r * d..][..d].iter_mut().enumerate().for_each(|(j, x)| *x = if j > 40 { 9.0 * if j % 2 == 0 { 1.0 } else { -1.0 } } else { 0.0 });
        }
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = options(metric, &[32, 32, 32], &[8, 4, 4]);
        o.lists = 50;
        let w0 = aligned(&build(&rows[..built * d], d, &ids[..built], &o).unwrap());
        let s0 = segment(&w0);
        let mid = 2100;
        let enc = |seg: &Segment, from: usize, to: usize| -> Vec<calipers::Encoded> { rows[from * d..to * d].chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect() };
        let e1 = enc(&s0, built, mid);
        let x1 = calipers::Extra::new(&s0, mid - built, |i| calipers::Added { id: (built + i) as u64, list: e1[i].list, norm: e1[i].norm, codes: &e1[i].codes, numbers: &e1[i].numbers, sketch: &e1[i].sketch, sketch_numbers: e1[i].sketch_numbers });
        let gone = |id: u64| id % 9 == 4;
        let keep: Vec<u64> = s0.ids().chunks(64).map(|c| c.iter().enumerate().fold(0u64, |w, (i, &id)| w | ((!gone(id)) as u64) << i)).collect();
        let mut kb = vec![0u64; x1.rows().div_ceil(64)];
        (0..x1.rows()).filter(|&p| !gone(x1.ids()[p])).for_each(|p| kb[p / 64] |= 1 << (p % 64));
        let f1 = s0.fold(Some(&keep), &[(&x1, Some(&kb))]);
        let mut b1 = vec![0u8; f1.len()];
        f1.write(&mut b1).unwrap();
        let w1 = aligned(&b1);
        let s1 = segment(&w1);
        let e2 = enc(&s1, mid, n);
        let x2 = calipers::Extra::new(&s1, n - mid, |i| calipers::Added { id: (mid + i) as u64, list: e2[i].list, norm: e2[i].norm, codes: &e2[i].codes, numbers: &e2[i].numbers, sketch: &e2[i].sketch, sketch_numbers: e2[i].sketch_numbers });
        let f2 = s1.fold(None, &[(&x2, None)]);
        let mut b2 = vec![0u8; f2.len()];
        f2.write(&mut b2).unwrap();
        let w2 = aligned(&b2);
        let s2 = segment(&w2);
        let live = |id: u64| id >= mid as u64 || !gone(id);
        assert_eq!(s2.rows(), (0..n as u64).filter(|&i| live(i)).count());
        let mut scratch = Scratch::default();
        for q in queries_of(&mut rng, &rows, d, 1, 24) {
            let truth = truth_of(&q, &rows, d, metric, &|id| live(id));
            for k in [1, 10, 50] {
                let hits = s2.search(&q, k, 0, Tolerance::default(), None, &mut scratch);
                verdict(&hits, &q, &rows, d, metric, &truth, k, true).unwrap_or_else(|e| panic!("{metric:?}, twice folded, k {k}: {e}"));
                let hits = s1.search_also(&q, k, 0, Tolerance::default(), None, 1.0, &[(&x2, None)], &mut scratch);
                verdict(&hits, &q, &rows, d, metric, &truth, k, true).unwrap_or_else(|e| panic!("{metric:?}, folded once and added, k {k}: {e}"));
            }
            let hits = s2.search_with(&q, 10, 5, Tolerance::default(), None, 0.5, &mut scratch);
            verdict(&hits, &q, &rows, d, metric, &truth, 10, false).unwrap_or_else(|e| panic!("{metric:?}, twice folded, guessing: {e}"));
        }
    }
}

/// A host's tolerance widens the bounds by its own error: the bounds must still hold for values
/// off by that much, and the top k by those values be among the rows.
#[test]
fn a_tolerance_still_holds() {
    let mut rng = Rng(17);
    let d = 96;
    let rows = rows_of(&mut rng, 800, d, 2);
    let words = aligned(&build(&rows, d, &(0..800).collect::<Vec<_>>(), &options(Metric::L2, &[32, 64], &[8, 4])).unwrap());
    let seg = segment(&words);
    let mut scratch = Scratch::default();
    for q in queries_of(&mut rng, &rows, d, 2, 12) {
        let truth = truth_of(&q, &rows, d, Metric::L2, &|_| true);
        let tol = Tolerance { relative: 1e-3, absolute: 1e-2 };
        let hits = seg.search(&q, 10, 0, tol, None, &mut scratch);
        for h in &hits {
            let t = truth.iter().find(|t| t.1 == h.id).unwrap().0 .0;
            assert!(h.lower <= t * (1.0 - 1e-3) - 1e-2 + 1e-9 * t.abs().max(1.0) || h.lower <= 0.0, "lower {} not below the host's lowest {}", h.lower, t * (1.0 - 1e-3) - 1e-2);
            assert!(h.upper >= t * (1.0 + 1e-3) + 1e-2 - 1e-9 * t.abs().max(1.0), "upper {} not above the host's highest", h.upper);
        }
        verdict(&hits, &q, &rows, d, Metric::L2, &truth, 10, true).unwrap();
    }
}

// ---------------------------------------------------------------------------------------------
// 5. the format: malformed and truncated PROVEN05

fn small_four() -> (Vec<f32>, usize, Vec<u64>) {
    let mut rng = Rng(18);
    let d = 80;
    let rows = rows_of(&mut rng, 150, d, 0);
    let mut o = options(Metric::Cosine, &[16, 32, 32], &[8, 4, 4]);
    o.copies = 0.3;
    o.lists = 6;
    o.sketch = Some(32);
    (rows.clone(), d, aligned(&build(&rows, d, &(0..150).collect::<Vec<_>>(), &o).unwrap()))
}

/// Searches a segment that opened, catching a panic; a panic is reported.
fn search_survives(seg: &Segment, d: usize) -> Result<(), String> {
    let q: Vec<f32> = (0..d).map(|j| (j as f32 * 0.37).sin()).collect();
    catch_unwind(AssertUnwindSafe(|| {
        let mut scratch = Scratch::default();
        let _ = seg.search(&q, 5, 0, Tolerance::default(), None, &mut scratch);
        let _ = seg.search_with(&q, 5, 2, Tolerance::default(), None, 0.5, &mut scratch);
        let _ = seg.within(&q, 1.0, Tolerance::default(), None, &mut scratch);
        let _ = seg.encode(&q);
        let fold = seg.fold(None, &[]);
        let mut out = vec![0u8; fold.len()];
        fold.write(&mut out).unwrap();
    }))
    .map_err(|p| format!("{:?}", p.downcast_ref::<String>().map(|s| s.as_str()).or(p.downcast_ref::<&str>().copied())))
}

/// Every prefix of a PROVEN05 segment: refused, or (only within the trailing padding) opened and
/// searched without a panic.
#[test]
fn a_truncated_segment_is_refused_without_a_panic() {
    let (_, d, words) = small_four();
    let bytes = as_bytes(&words);
    let mut opened = Vec::new();
    for len in 0..bytes.len() {
        match catch_unwind(|| Segment::from_bytes(&bytes[..len]).is_ok()) {
            Err(_) => panic!("from_bytes panics on {len} of {} bytes", bytes.len()),
            Ok(true) => opened.push(len),
            Ok(false) => {}
        }
        let _ = catch_unwind(|| calipers::ids_at(&bytes[..len])).unwrap_or_else(|_| panic!("ids_at panics on {len} bytes"));
    }
    for &len in &opened {
        let seg = Segment::from_bytes(&bytes[..len]).unwrap();
        search_survives(&seg, d).unwrap_or_else(|e| panic!("a prefix of {len} of {} bytes opens and its search panics: {e}", bytes.len()));
    }
    assert!(opened.iter().all(|&l| l + 64 > bytes.len()), "prefixes short of the last section open: {:?}", &opened[..opened.len().min(5)]);
}

/// Each header and section-table word of a PROVEN05 segment set to values chosen to break it (and
/// random ones): from_bytes must not panic; whatever it opens must search without a panic.
#[test]
fn a_corrupt_header_is_refused_without_a_panic() {
    let (_, d, words) = small_four();
    let nl = words[6] as usize;
    let table = 24 + 2 * (12 + 4 * nl);
    let mut rng = Rng(19);
    let mut failures = Vec::new();
    let level_words: Vec<u64> = (0..nl).map(|i| words[8 + i]).collect();
    let mut values: Vec<u64> = vec![0, 1, 4, 8, 15, 16, 31, 32, 48, 64, 4 << 32, 8 << 32, 16 | 4 << 32, 32 | 4 << 32, 32 | 8 << 32, 64 | 4 << 32, 48 | 4 << 32, 0xffff_ffff, 0xffff_ffff | 4 << 32, u64::MAX, 1 << 63, u32::MAX as u64 + 1, (1 << 32) - 32 | 4 << 32];
    values.extend(level_words.iter().map(|w| w ^ (1 << 32)));
    values.extend(level_words.iter().map(|w| w ^ (12 << 32)));
    for word in 0..table {
        let mut tries: Vec<u64> = values.clone();
        tries.extend((0..24).map(|_| words[word] ^ (1 << rng.below(64))));
        tries.extend((0..8).map(|_| rng.u64()));
        tries.extend([words[word].wrapping_add(1), words[word].wrapping_sub(1), words[word].wrapping_add(64), words[word] / 2, words[word] * 2]);
        for v in tries {
            let mut bad = words.clone();
            bad[word] = v;
            let opened = catch_unwind(|| Segment::from_bytes(as_bytes(&bad)).is_ok());
            match opened {
                Err(_) => failures.push(format!("word {word} = {v:#x}: from_bytes panics")),
                Ok(true) => {
                    let seg = Segment::from_bytes(as_bytes(&bad)).unwrap();
                    if let Err(e) = search_survives(&seg, d) {
                        failures.push(format!("word {word} = {v:#x} (was {:#x}): opens, and a search or fold panics: {e}", words[word]));
                    }
                }
                Ok(false) => {}
            }
        }
    }
    failures.dedup();
    assert!(failures.is_empty(), "{} corruptions:\n{}", failures.len(), failures.iter().take(25).cloned().collect::<Vec<_>>().join("\n"));
}

/// Codes a build never writes: a 4-bit level's nibbles of 0 (-8). Reading them must not panic (the
/// kernels read -8 exactly; the bounds are then of what the codes say, not of the rows).
#[test]
fn nibbles_of_minus_eight_are_read_without_a_panic() {
    let (_, d, words) = small_four();
    let seg = segment(&words);
    let n = seg.rows();
    let nl = words[6] as usize;
    let mut bad = words.clone();
    // (rows in records, PROVEN08 or 09: a row's codes of a level every record; else a section a
    // level. The first level's own sections of PROVEN08 hold int8 codes only.)
    let records = words[0] == u64::from_le_bytes(*b"PROVEN08") || words[0] == u64::from_le_bytes(*b"PROVEN09");
    let rec: usize = (0..nl).map(|i| 16 + ((words[8 + i] & 0xffff_ffff) * (words[8 + i] >> 32) / 8) as usize).sum();
    for i in 1..nl {
        let (at, len) = (words[24 + 2 * (7 + 2 * i)] as usize, words[24 + 2 * (7 + 2 * i) + 1] as usize);
        assert_eq!(len, if records { n } else { n * 16 }, "a 4-bit level of 32 coordinates keeps 16 bytes a row");
        for r in 0..n {
            let row_at = if records { at + r * rec } else { at + 16 * r };
            let b: &mut [u8] = unsafe { std::slice::from_raw_parts_mut(bad.as_mut_ptr().cast::<u8>().add(row_at), 16) };
            b.iter_mut().enumerate().for_each(|(j, x)| *x = if (16 * r + j) % 3 == 0 { 0 } else { 0xf0 });
        }
    }
    // (read as the format before checksums, which would refuse these codes: what is tried here is
    // how the kernels read them)
    if records {
        bad[0] = u64::from_le_bytes(*b"PROVEN08");
    }
    let seg = segment(&bad);
    search_survives(&seg, d).unwrap();
}

/// Queries far from rows of ordinary spread (|a| / bmax from 1e6 to 1e18, while |a| bmax stays far
/// under the 1e30 past which a search gives up): where does a bound first miss the true distance,
/// and is the top k then still right? The same for every level int8 (the format before) and with
/// a 4-bit level, so a failure that is not the 4-bit levels' shows as such.
#[test]
fn far_queries_relative_to_the_spread() {
    let (n, d) = (500, 64);
    let mut rng = Rng(20);
    let rows = rows_of(&mut rng, n, d, 0);
    let mut report = Vec::new();
    for (levels, bits) in [(vec![32, 32], vec![8, 8]), (vec![32, 32], vec![8, 4]), (vec![16, 32, 16], vec![8, 4, 8])] {
        let words = aligned(&build(&rows, d, &(0..n as u64).collect::<Vec<_>>(), &options(Metric::L2, &levels, &bits)).unwrap());
        let seg = segment(&words);
        let mut scratch = Scratch::default();
        let (mut first_bound, mut first_topk) = (None, None);
        for e in 6..=18 {
            let far = 10f32.powi(e);
            for t in 0..8 {
                let dir: Vec<f32> = (0..d).map(|_| rng.gauss() as f32).collect();
                let q: Vec<f32> = rows[(t * 37) * d..][..d].iter().zip(&dir).map(|(x, v)| x + far * v).collect();
                let truth = truth_of(&q, &rows, d, Metric::L2, &|_| true);
                for k in [1, 10] {
                    let hits = seg.search(&q, k, 0, Tolerance::default(), None, &mut scratch);
                    if let Err(err) = verdict(&hits, &q, &rows, d, Metric::L2, &truth, k, true) {
                        if err.contains("miss the true") {
                            first_bound.get_or_insert(format!("1e{e}: {err}"));
                        } else if !err.starts_with("closing") {
                            first_topk.get_or_insert(format!("1e{e}: {err}"));
                        }
                    }
                }
            }
        }
        report.push(format!("levels {levels:?} bits {bits:?}:\n  first bound missed at |a| ~ {}\n  first wrong top k at {}", first_bound.unwrap_or("-".into()), first_topk.unwrap_or("-".into())));
    }
    println!("{}", report.join("\n"));
    assert!(report.iter().all(|r| !r.contains("1e")), "{}", report.join("\n"));
}

/// Rows ruled out with proof, and no row closing the result: a host reading in order is not told
/// it may stop. Found by the fuzz (`REVIEW_SEED`); the same with every level int8, so not the
/// 4-bit levels'. (A row the second level drops in the batched `next_level` pass sets no
/// `beyond`, and only the first level's dismissals are searched for one afterwards.)
#[test]
fn a_result_with_rows_ruled_out_is_closed() {
    for seed in [2000124u64, 3000021] {
        for all8 in [true, false] {
            let mut dig = 0;
            let r = fuzz_case(seed, &mut dig, all8);
            assert!(r.is_ok(), "seed {seed}, every level int8: {all8}: {}", r.unwrap_err());
        }
    }
}

/// The candidate default: levels of 128, 192 and 192 coordinates of 8, 8 and 4 bits, on rows of a
/// decaying spectrum like an embedding's, in 512 dimensions (every coordinate coded) and 768 (the
/// last 256 not coded at all), cosine and L2; exact against brute force, with rows added and
/// folded.
#[test]
fn the_candidate_default_layout_is_exact() {
    for (d, metric) in [(512usize, Metric::Cosine), (768, Metric::Cosine), (768, Metric::L2)] {
        let mut rng = Rng(21 + d as u64);
        let n = 4000;
        // clusters on a spectrum falling as 1 / (1 + j / 20): most variance in the first coordinates
        let c = 30;
        let centres: Vec<f64> = (0..c * d).map(|i| rng.gauss() * 0.6 / (1.0 + (i % d) as f64 / 20.0)).collect();
        let rows: Vec<f32> = (0..n).flat_map(|i| (0..d).map(move |j| (i, j))).map(|(i, j)| (centres[(i % c) * d + j] + rng.gauss() / (1.0 + j as f64 / 20.0)) as f32).collect();
        let o = options(metric, &[128, 192, 192], &[8, 8, 4]);
        let built = 3500;
        let words = aligned(&build(&rows[..built * d], d, &(0..built as u64).collect::<Vec<_>>(), &o).unwrap());
        // (rows with sketches: in records, the first level again in sections of its own, with
        // checksums)
        assert_eq!(words[0], u64::from_le_bytes(*b"PROVEN09"));
        let seg = segment(&words);
        let qs = queries_of(&mut rng, &rows[..built * d], d, 0, 12);
        let mut dig = 0;
        check_all(&seg, &rows[..built * d], d, metric, &qs, &[1, 10, 100], &mut dig, &mut Rng(4)).unwrap_or_else(|e| panic!("d {d} {metric:?}: {e}"));
        let enc: Vec<calipers::Encoded> = rows[built * d..].chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect();
        let extra = calipers::Extra::new(&seg, n - built, |i| calipers::Added { id: (built + i) as u64, list: enc[i].list, norm: enc[i].norm, codes: &enc[i].codes, numbers: &enc[i].numbers, sketch: &enc[i].sketch, sketch_numbers: enc[i].sketch_numbers });
        let fold = seg.fold(None, &[(&extra, None)]);
        let mut out = vec![0u8; fold.len()];
        fold.write(&mut out).unwrap();
        let fw = aligned(&out);
        let folded = segment(&fw);
        check_all(&folded, &rows, d, metric, &qs, &[1, 10, 100], &mut dig, &mut Rng(5)).unwrap_or_else(|e| panic!("d {d} {metric:?}, folded: {e}"));
    }
}
