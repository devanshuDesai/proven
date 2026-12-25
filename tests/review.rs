//! Review of ee54b39 (narrowed bar, `Tail::hedge`, lighter deeper levels) and d2bda55 (empty lists
//! ranked last): adversarial checks against brute force.

use calipers::{build, BuildOptions, Extra, Hit, Metric, Scratch, Segment, Tail, Tolerance};
use std::collections::HashSet;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    fn bits(&mut self) -> u64 {
        self.next();
        self.0
    }
}

fn data(n: usize, d: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = Rng(seed);
    let centres: Vec<f32> = (0..20 * d).map(|_| r.next()).collect();
    (0..n).flat_map(|i| { let c = (i * 7) % 20; (0..d).map(move |j| (c, j)) }).map(|(c, j)| scale * (centres[c * d + j] + r.next() / (1.0 + j as f32 * 0.2))).collect()
}

/// A few points, each repeated with a little noise: most lists are left empty.
fn clumps(n: usize, d: usize, clusters: usize, noise: f32, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    let centres: Vec<f32> = (0..clusters * d).map(|_| r.next()).collect();
    (0..n).flat_map(|i| (0..d).map(move |j| (i, j))).map(|(i, j)| centres[(i % clusters) * d + j] + noise * r.next()).collect()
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

fn dist2(a: &[f32], b: &[f32], metric: Metric) -> f64 {
    let n = |v: &[f32]| if metric == Metric::Cosine { v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt() } else { 1.0 };
    let (na, nb) = (n(a), n(b));
    a.iter().zip(b).map(|(&x, &y)| (x as f64 / na - y as f64 / nb).powi(2)).sum()
}

fn extra_of(seg: &Segment, vectors: &[Vec<f32>], first_id: u64) -> Extra {
    let enc: Vec<calipers::Encoded> = vectors.iter().map(|v| seg.encode(v).unwrap()).collect();
    Extra::new(seg, enc.len(), |i| calipers::Added { id: first_id + i as u64, list: enc[i].list, norm: enc[i].norm, codes: &enc[i].codes, numbers: &enc[i].numbers, sketch: &enc[i].sketch, sketch_numbers: enc[i].sketch_numbers })
}

/// Every hit's bounds hold its true distance, hits come nearest lower bound first, and no id twice.
fn check_hits(hits: &[Hit], truth: &dyn Fn(u64) -> f64, what: &str) -> Result<(), String> {
    let mut seen = HashSet::new();
    for (i, h) in hits.iter().enumerate() {
        let t = truth(h.id);
        if !(h.lower <= t && t <= h.upper) {
            return Err(format!("{what}: hit {i} (id {}) bounds {}..{} miss its distance {t}", h.id, h.lower, h.upper));
        }
        if !seen.insert(h.id) {
            return Err(format!("{what}: id {} twice", h.id));
        }
    }
    if let Some(i) = (1..hits.len()).find(|&i| hits[i - 1].lower > hits[i].lower) {
        return Err(format!("{what}: not nearest lower bound first at {i}: {:?} then {:?} ({} hits)", hits[i - 1], hits[i], hits.len()));
    }
    Ok(())
}

/// What pg_calipers's amgettuple does with a search's hits: hand them out in order, each with the
/// largest lower bound handed out so far. Postgres raises "index returned tuples in wrong order"
/// if a value handed out is above the row's true distance.
fn hand_out(hits: &[Hit], truth: &dyn Fn(u64) -> f64, what: &str) -> Result<(), String> {
    let mut last = f64::NEG_INFINITY;
    for h in hits {
        last = last.max(h.lower);
        let t = truth(h.id);
        if last > t {
            return Err(format!("{what}: id {} handed out at {last}, above its distance {t}", h.id));
        }
    }
    Ok(())
}

struct Case {
    name: &'static str,
    rows: Vec<f32>,
    d: usize,
    o: BuildOptions,
}

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let mut o = BuildOptions::default();
    o.sketch = Some(64);
    out.push(Case { name: "l2-sketch", rows: data(6000, 64, 3, 1.0), d: 64, o });
    let mut o = BuildOptions::default();
    (o.metric, o.copies, o.lists) = (Metric::Cosine, 0.15, 90);
    out.push(Case { name: "cos-copies", rows: data(6000, 96, 5, 1.0), d: 96, o });
    let mut o = BuildOptions::default();
    o.levels = vec![32, 32, 64, 64, 16];
    o.sketch = Some(64);
    out.push(Case { name: "levels", rows: data(4000, 200, 7, 30.0), d: 200, o });
    // low dimension: every coordinate coded, tight bounds (the shape of pg_calipers's check.sql)
    let mut o = BuildOptions::default();
    o.rest = 0.0;
    out.push(Case { name: "d16", rows: data(6000, 16, 9, 1.0), d: 16, o });
    let mut o = BuildOptions::default();
    o.lists = 64;
    out.push(Case { name: "clumps", rows: clumps(3000, 32, 6, 0.01, 71), d: 32, o });
    let mut o = BuildOptions::default();
    (o.lists, o.copies, o.metric) = (64, 0.2, Metric::Cosine);
    out.push(Case { name: "clumps-copies", rows: clumps(3000, 32, 5, 0.02, 72), d: 32, o });
    out
}

/// ee54b39: whatever the share and hedge, every returned row's bounds are true bounds, in order,
/// and a host handing them out as pg_calipers does never hands one out above its distance.
#[test]
fn approximate_bounds_hold_for_any_share_and_hedge() {
    let shares = [0.0, -0.0, 1e-300, 0.05, 0.3, 0.5, 0.75, 0.999_999, -1.0, f64::NEG_INFINITY];
    let hedges = [0.0, 5e-324, 0.1, 0.25, 0.5, 0.999, 1.0, f64::NAN, -2.0, 3.0, f64::INFINITY, f64::NEG_INFINITY];
    let mut failures = Vec::new();
    let mut checked = 0usize;
    // short results closed by a row dropped against the narrowed bar, under its own lower bound
    // (below the k-th upper bound), and those of them below a returned row's lower bound
    let (mut own_lower, mut below_last) = (0usize, 0usize);
    for c in cases() {
        let (d, n) = (c.d, c.rows.len() / c.d);
        let ids: Vec<u64> = (0..n as u64).collect();
        let words = aligned(&build(&c.rows, d, &ids, &c.o).unwrap());
        let seg = segment(&words);
        let lists = seg.lists();
        let mut r = Rng(0xfeed ^ d as u64);
        let mut queries: Vec<Vec<f32>> = (0..8).map(|i| c.rows[(i * 541 % n) * d..][..d].iter().map(|&x| x + 0.02 * r.next()).collect()).collect();
        queries.extend((0..3).map(|_| (0..d).map(|_| r.next()).collect::<Vec<f32>>()));
        queries.extend((0..3).map(|_| (0..d).map(|_| 30.0 * r.next()).collect::<Vec<f32>>()));
        let mut added: Vec<Vec<f32>> = (0..150).map(|i| c.rows[(i * 97 % n) * d..][..d].iter().map(|&x| x + 0.2 * r.next()).collect()).collect();
        added.extend((0..20).map(|_| (0..d).map(|_| 30.0 * r.next()).collect::<Vec<f32>>()));
        let extra = extra_of(&seg, &added, 1 << 40);
        let half: Vec<u64> = (0..n.div_ceil(64)).map(|_| r.bits()).collect();
        let sparse: Vec<u64> = (0..n.div_ceil(64)).map(|i| if i % 2 == 0 { 1u64 << (i * 7 % 64) } else { 0 }).collect();
        let extra_half: Vec<u64> = (0..added.len().div_ceil(64)).map(|_| r.bits()).collect();
        let tols = [Tolerance::default(), Tolerance { relative: (d as f64 + 8.0) / (1u64 << 24) as f64, absolute: d as f64 * f32::MIN_POSITIVE as f64 }];
        let mut s = Scratch::default();
        for q in &queries {
            let truth = |id: u64| if id >= 1 << 40 { dist2(q, &added[(id - (1 << 40)) as usize], c.o.metric) } else { dist2(q, &c.rows[id as usize * d..][..d], c.o.metric) };
            for k in [1usize, 3, 10, 40] {
                for probes in [1usize, 2, 5, lists / 4, lists - 1, 0] {
                    for (fi, inc) in [None, Some(&half[..]), Some(&sparse[..])].into_iter().enumerate() {
                        for &share in &shares {
                            for &hedge in &hedges {
                                for (ti, &tol) in tols.iter().enumerate() {
                                    if ti == 1 && (hedge != 0.25 || fi == 2) {
                                        continue;
                                    }
                                    let tail = Tail { share, hedge, half_basis: true, short_basis: false };
                                    let what = format!("{} k={k} probes={probes} filter={fi} share={share} hedge={hedge} tol={ti}", c.name);
                                    let hits = seg.search_with(q, k, probes, tol, inc, tail, &mut s);
                                    let also = seg.search_also(q, k, probes, tol, inc, tail, &[(&extra, if fi == 0 { None } else { Some(&extra_half[..]) })], &mut s);
                                    checked += 2;
                                    for h in [&hits, &also] {
                                        let bounded: Vec<&Hit> = h.iter().filter(|h| h.upper.is_finite()).collect();
                                        if let Some(last) = h.last().filter(|l| l.upper.is_infinite() && bounded.len() == k && share < 1.0) {
                                            let kth = bounded.iter().map(|h| h.upper).fold(f64::NEG_INFINITY, f64::max);
                                            own_lower += (last.lower < kth) as usize;
                                            below_last += (last.lower < bounded.iter().map(|h| h.lower).fold(f64::NEG_INFINITY, f64::max)) as usize;
                                        }
                                    }
                                    for (h, w) in [(&hits, what.clone()), (&also, format!("{what} also"))] {
                                        if let Err(e) = check_hits(h, &truth, &w).and_then(|_| hand_out(h, &truth, &w)) {
                                            if failures.len() < 20 {
                                                failures.push(e);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!("{checked} searches; {own_lower} short results closed under the closing row's own bound, {below_last} of them below a returned row's");
    assert!(failures.is_empty(), "{} searches checked; failures:\n{}", checked, failures.join("\n"));
}

/// A share of 1 (or NaN, or above 1) proves whatever the hedge: bit for bit the plain search.
#[test]
fn a_proof_ignores_any_hedge() {
    for c in cases() {
        let (d, n) = (c.d, c.rows.len() / c.d);
        let ids: Vec<u64> = (0..n as u64).collect();
        let words = aligned(&build(&c.rows, d, &ids, &c.o).unwrap());
        let seg = segment(&words);
        let mut s = Scratch::default();
        let key = |h: &[Hit]| h.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>();
        for q in c.rows.chunks_exact(d).step_by(n / 7).take(7) {
            for probes in [0, 1, 3, seg.lists() / 2] {
                let plain = key(&seg.search(q, 10, probes, Tolerance::default(), None, &mut s));
                for share in [1.0, f64::NAN, 1.5, f64::INFINITY] {
                    for hedge in [0.0, 1.0, f64::NAN, -5.0, 7.0, f64::NEG_INFINITY] {
                        let h = key(&seg.search_with(q, 10, probes, Tolerance::default(), None, Tail { share, hedge, half_basis: true, short_basis: false }, &mut s));
                        assert_eq!(h, plain, "{} share {share} hedge {hedge} probes {probes}", c.name);
                    }
                }
            }
        }
    }
}

/// d2bda55: with lists empty, a search of all lists (probes 0 or every list) is exact against
/// brute force, also when rows added since are filed under empty lists and a filter leaves only
/// those; and with tail 1, the fewest lists that return every row are those that hold rows.
#[test]
fn every_row_is_reachable_with_empty_lists() {
    for metric in [Metric::L2, Metric::Cosine] {
        let (n, d) = (3000, 32);
        let rows = clumps(n, d, 6, 0.0, 81);
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = BuildOptions::default();
        (o.metric, o.lists) = (metric, 64);
        let words = aligned(&build(&rows, d, &ids, &o).unwrap());
        let seg = segment(&words);
        let lists = seg.lists();
        let mut r = Rng(5);
        // rows added far from the data: filed under the nearest centre, which can be an empty list
        let added: Vec<Vec<f32>> = (0..6).map(|_| (0..d).map(|_| 20.0 * r.next()).collect()).collect();
        let extra = extra_of(&seg, &added, 1 << 40);
        let truth_of = |q: &[f32], id: u64| if id >= 1 << 40 { dist2(q, &added[(id - (1 << 40)) as usize], metric) } else { dist2(q, &rows[id as usize * d..][..d], metric) };
        let none = vec![0u64; n.div_ceil(64)];
        let mut s = Scratch::default();
        let mut queries: Vec<Vec<f32>> = added.iter().take(10).map(|v| v.iter().map(|x| x * 1.01).collect()).collect();
        queries.extend((0..10).map(|_| (0..d).map(|_| 50.0 * r.next()).collect::<Vec<f32>>()));
        queries.extend(rows.chunks_exact(d).step_by(700).map(|x| x.to_vec()));
        let mut needed: Option<usize> = None;
        for q in &queries {
            for (inc, label) in [(None, "all rows"), (Some(&none[..]), "added rows only")] {
                let mut truth: Vec<(f64, u64)> = added.iter().enumerate().map(|(i, v)| (dist2(q, v, metric), (1 << 40) + i as u64)).collect();
                if inc.is_none() {
                    truth.extend(rows.chunks_exact(d).zip(&ids).map(|(x, &id)| (dist2(q, x, metric), id)));
                }
                truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
                for k in [1, 10, 70] {
                    for probes in [0, lists] {
                        let hits = seg.search_also(q, k, probes, Tolerance::default(), inc, 1.0, &[(&extra, None)], &mut s);
                        check_hits(&hits, &|id| truth_of(q, id), label).unwrap();
                        let mut scored: Vec<(f64, u64)> = hits.iter().map(|h| (truth_of(q, h.id), h.id)).collect();
                        scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        scored.truncate(k);
                        assert_eq!(scored.iter().map(|x| x.1).collect::<Vec<_>>(), truth[..k.min(truth.len())].iter().map(|x| x.1).collect::<Vec<_>>(), "{metric:?} {label} k={k} probes={probes}");
                    }
                }
            }
            // The fewest lists whose search (k past every row, nothing dismissed) returns every row:
            // the lists that hold rows, for any query, near or far.
            let total = n + added.len();
            let reach = |p: usize, s: &mut Scratch| seg.search_also(q, total + 1, p, Tolerance::default(), None, 1.0, &[(&extra, None)], s).len();
            let full = (1..=lists).find(|&p| reach(p, &mut s) == total).unwrap();
            // the same count for every query, near the data or far from it
            assert_eq!(*needed.get_or_insert(full), full, "{metric:?}: lists needed to reach every row differ by query");
            eprintln!("{metric:?}: {full} of {lists} lists reach every row");
            assert!(full < lists, "{metric:?}: every list needed to reach every row ({full} of {lists}): empty lists are not ranked last");
        }
    }
}

/// d2bda55 with a fold: the rows of some lists all left out (those lists become empty) and rows
/// added to lists that were empty: the folded segment searches exactly, and a search of one list
/// still returns k rows for a far query.
#[test]
fn a_fold_that_empties_lists_and_fills_others() {
    let (n, d) = (3000, 32);
    let rows = clumps(n, d, 6, 0.01, 91);
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    o.lists = 64;
    let words = aligned(&build(&rows, d, &ids, &o).unwrap());
    let seg = segment(&words);
    // leave out every row of the first clump (whatever lists hold it)
    let mut keep = vec![0u64; n.div_ceil(64)];
    let order = seg.ids();
    for (r, &id) in order.iter().enumerate() {
        if id % 6 != 0 {
            keep[r / 64] |= 1 << (r % 64);
        }
    }
    let mut rr = Rng(3);
    let added: Vec<Vec<f32>> = (0..80).map(|_| (0..d).map(|_| 20.0 * rr.next()).collect()).collect();
    let extra = extra_of(&seg, &added, 1 << 40);
    let fold = seg.fold(Some(&keep), &[(&extra, None)]);
    let mut out = vec![0u8; fold.len()];
    fold.write(&mut out).unwrap();
    let words2 = aligned(&out);
    let seg2 = segment(&words2);
    let kept: Vec<(u64, Vec<f32>)> = (0..n).filter(|i| i % 6 != 0).map(|i| (i as u64, rows[i * d..][..d].to_vec())).chain(added.iter().enumerate().map(|(i, v)| ((1 << 40) + i as u64, v.clone()))).collect();
    let truth_of = |q: &[f32], id: u64| kept.iter().find(|x| x.0 == id).map(|x| dist2(q, &x.1, Metric::L2)).unwrap();
    let mut s = Scratch::default();
    let mut queries: Vec<Vec<f32>> = (0..10).map(|_| (0..d).map(|_| 50.0 * rr.next()).collect()).collect();
    queries.extend(rows.chunks_exact(d).take(12).map(|x| x.to_vec())); // the first clump's point: its rows are gone
    for q in &queries {
        let mut truth: Vec<(f64, u64)> = kept.iter().map(|x| (dist2(q, &x.1, Metric::L2), x.0)).collect();
        truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for k in [1, 10, 30] {
            let hits = seg2.search(q, k, 0, Tolerance::default(), None, &mut s);
            check_hits(&hits, &|id| truth_of(q, id), "fold").unwrap();
            let mut scored: Vec<(f64, u64)> = hits.iter().map(|h| (truth_of(q, h.id), h.id)).collect();
            scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
            scored.truncate(k);
            assert_eq!(scored.iter().map(|x| x.0).collect::<Vec<_>>(), truth[..k].iter().map(|x| x.0).collect::<Vec<_>>(), "fold k={k}");
            for tail in [1.0, 0.5] {
                let hits = seg2.search_with(q, k, 1, Tolerance::default(), None, tail, &mut s);
                check_hits(&hits, &|id| truth_of(q, id), "fold, one list").unwrap();
                assert!(!hits.is_empty(), "a search of one list of the folded segment returned nothing (tail {tail})");
            }
        }
    }
}

/// d2bda55 changes a search of every list: its seeds (the nearest lists, read first to set the
/// bar) no longer include empty lists, so the lists are read in another order and the row that
/// closes the result (a row ruled out, under the k-th upper bound) is another one. The rows with
/// bounds and every bound's bits are the same; only the closing row's id differs. The ids below
/// are what d20f1ff returns (the data are those of `a_far_query_of_few_lists_still_finds_k_rows`,
/// queries far from them): d2bda55 closes queries 2, 3, 5, 6 and 7 with rows 1, 4, 1, 2, 5.
#[test]
fn a_search_of_every_list_closes_with_the_same_row_as_d20f1ff() {
    let (n, d, clusters) = (2000, 32, 6);
    let mut r = Rng(71);
    let centres: Vec<f32> = (0..clusters * d).map(|_| r.next()).collect();
    let rows: Vec<f32> = (0..n).flat_map(|i| centres[(i % clusters) * d..][..d].iter().copied()).collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    o.lists = 64;
    let words = aligned(&build(&rows, d, &ids, &o).unwrap());
    let seg = segment(&words);
    let mut s = Scratch::default();
    let mut got = Vec::new();
    for _ in 0..8 {
        let q: Vec<f32> = (0..d).map(|_| 50.0 * r.next()).collect();
        let h = seg.search(&q, 10, 0, Tolerance::default(), None, &mut s);
        let last = h.last().unwrap();
        assert!(last.upper.is_infinite());
        got.push((h.len(), last.id));
    }
    let base: [(usize, u64); 8] = [(334, 0), (335, 0), (334, 0), (335, 0), (334, 0), (334, 0), (335, 1), (335, 0)];
    assert_eq!(got, base, "(rows, closing id) per query, against d20f1ff");
}

/// Every list empty (a fold that keeps no row): rows added since are found by a search of one
/// list, and a search of every list or of a few returns them all with true bounds.
#[test]
fn a_segment_with_every_list_empty_finds_rows_added_since() {
    let (n, d) = (2000, 24);
    let rows = data(n, d, 13, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    o.lists = 40;
    let words = aligned(&build(&rows, d, &ids, &o).unwrap());
    let seg = segment(&words);
    let none = vec![0u64; n.div_ceil(64)];
    let fold = seg.fold(Some(&none), &[]);
    let mut out = vec![0u8; fold.len()];
    fold.write(&mut out).unwrap();
    let words2 = aligned(&out);
    let empty = segment(&words2);
    assert_eq!(empty.rows(), 0);
    let mut s = Scratch::default();
    let q = &rows[..d];
    for probes in [0, 1, 5, 40] {
        for tail in [1.0, 0.5] {
            assert!(empty.search_with(q, 10, probes, Tolerance::default(), None, tail, &mut s).is_empty());
        }
    }
    let mut r = Rng(17);
    let added: Vec<Vec<f32>> = (0..25).map(|i| rows[(i * 61) * d..][..d].iter().map(|&x| x + 0.05 * r.next()).collect()).collect();
    let extra = extra_of(&empty, &added, 1 << 40);
    let truth = |q: &[f32], id: u64| dist2(q, &added[(id - (1 << 40)) as usize], Metric::L2);
    for q in added.iter().take(10) {
        for probes in [1, 3, 0, 40] {
            for tail in [1.0, 0.5, 0.0] {
                let hits = empty.search_also(q, 5, probes, Tolerance::default(), None, tail, &[(&extra, None)], &mut s);
                check_hits(&hits, &|id| truth(q, id), "every list empty").unwrap();
                assert!(hits.iter().filter(|h| h.upper.is_finite()).count() >= 1, "probes {probes} tail {tail}: no row found");
                if probes == 0 || probes == 40 {
                    let mut t: Vec<(f64, u64)> = added.iter().enumerate().map(|(i, v)| (dist2(q, v, Metric::L2), (1 << 40) + i as u64)).collect();
                    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    let mut scored: Vec<(f64, u64)> = hits.iter().map(|h| (truth(q, h.id), h.id)).collect();
                    scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    if tail == 1.0 {
                        assert_eq!(scored[..5], t[..5]);
                    }
                }
            }
        }
    }
}

/// A query whose neighbours are all far lets many rows past their sketches. A search that guesses
/// reads only about a share of them (`PAST_SHARE` in scan.rs), those the sketch allows most, and
/// finds its nearest rows all the same; asked for more rows (k) it reads more, and asked for every
/// list it proves. (Measured: the search before the share found the same 103 of 111 neighbours,
/// reading 1,320 to 1,781 rows a query past their sketches where it now reads 1,242 to 1,650: on
/// lists this short each round reads the 50 per row asked for that `PAST_LEAST` lets it. Without
/// that, 894 to 1,212; on 200,000 rows in lists of 800, 3,391 to 4,511 against 3,516 to 5,711, and
/// the same 90 of 109 neighbours.)
#[test]
fn a_query_with_far_neighbours_reads_a_bounded_share_past_its_sketches() {
    // rows spread evenly over a cube: in 48 dimensions every row's nearest are far
    let (n, d) = (40_000, 48);
    let mut r = Rng(21);
    let rows: Vec<f32> = (0..n * d).map(|_| r.next()).collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    o.sketch = Some(48);
    let words = aligned(&build(&rows, d, &ids, &o).unwrap());
    let seg = segment(&words);
    let probes = seg.lists() / 3;
    let (mut found, mut wanted) = (0, 0);
    for i in 0..12 {
        let q: Vec<f32> = rows[(i * 2711 % n) * d..][..d].iter().map(|&x| x + 0.1 * r.next()).collect();
        let truth = |id: u64| dist2(&q, &rows[id as usize * d..][..d], Metric::L2);
        let mut t: Vec<(f64, u64)> = (0..n as u64).map(|id| (truth(id), id)).collect();
        t.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let search = |k: usize, probes: usize| {
            let mut s = Scratch::default();
            let hits = seg.search_with(&q, k, probes, Tolerance::default(), None, 0.5, &mut s);
            check_hits(&hits, &truth, "far neighbours").unwrap();
            let ids: HashSet<u64> = hits.iter().filter(|h| h.upper.is_finite()).map(|h| h.id).collect();
            (ids, s.swept, s.passed)
        };
        let (got, swept, passed) = search(10, probes);
        let (wide, _, more) = search(200, probes);
        assert!(more * 3 > swept, "query {i}: at k = 200, {more} of {swept} rows pass their sketches (the data should make them many)");
        assert!(passed * 7 < swept && passed * 2 < more, "query {i}: {passed} of {swept} rows read past their sketches at k = 10, {more} at k = 200");
        assert!(t[..10].iter().all(|(_, id)| search(10, 0).0.contains(id)), "query {i}: a search of every list proves");
        // the nearest rows that a search of the same lists with a far weaker bar finds
        wanted += t[..10].iter().filter(|(_, id)| wide.contains(id)).count();
        found += t[..10].iter().filter(|(_, id)| got.contains(id)).count();
    }
    assert!(wanted >= 100 && found * 10 >= wanted * 9, "{found} of {wanted} nearest rows found");
}

/// Where the bounds are wide for every row, the rows the sketches let through mostly go past every
/// level and the host's scoring picks among them: which of them a search reads must not be left to
/// the sketch (`PAST_FINISHED` in scan.rs), or recall falls short of what reading them all finds,
/// and can fall as lists are added. Rows with heavy tails (about Student's t with 1.5 degrees of
/// freedom) in 32 dimensions; at k = 10 for queries among the rows, and at k = 1 for queries three
/// times as far out. (Measured, with the share left to the sketch: 0.947, 0.950, 0.955 and 0.980 at
/// 1/16 to 1/2 of the lists against 0.959, 0.976, 0.981 and 0.991 reading them all, as now; at
/// k = 1, 0.875, 0.850, 0.855 and 0.910 against 0.88, 0.88, 0.88 and 0.91.)
#[test]
fn rows_the_levels_cannot_set_apart_are_not_left_to_the_sketch() {
    let (n, d) = (60_000, 32);
    let mut r = Rng(5);
    let rows: Vec<f32> = (0..n * d).map(|_| { let (u, v) = (r.next(), r.next()); u / v.abs().max(1e-6).powf(2.0 / 3.0) }).collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    let words = aligned(&build(&rows, d, &ids, &BuildOptions::default()).unwrap());
    let seg = segment(&words);
    let lists = seg.lists();
    let mut s = Scratch::default();
    for (k, scale, queries) in [(10, 1.0, 100), (1, 3.0, 200)] {
        let mut r = Rng(99);
        let queries: Vec<Vec<f32>> = (0..queries).map(|i| rows[(i * 7919 % n) * d..][..d].iter().map(|&x| scale * x + 0.05 * r.next()).collect()).collect();
        // (a row as near as the k-th counts: ties)
        let kth: Vec<f64> = queries.iter().map(|q| {
            let mut t: Vec<f64> = (0..n).map(|id| dist2(q, &rows[id * d..][..d], Metric::L2)).collect();
            *t.select_nth_unstable_by(k - 1, |a, b| a.partial_cmp(b).unwrap()).1
        }).collect();
        let ladder = [lists / 16, lists / 8, lists / 4, lists / 2];
        let recall: Vec<f64> = ladder.iter().map(|&probes| {
            let found: usize = queries.iter().zip(&kth).map(|(q, &kth)| {
                let hits = seg.search_with(q, k, probes, Tolerance::default(), None, 0.5, &mut s);
                let mut got: Vec<f64> = hits.iter().map(|h| dist2(q, &rows[h.id as usize * d..][..d], Metric::L2)).collect();
                got.sort_by(|a, b| a.partial_cmp(b).unwrap());
                got.iter().take(k).filter(|&&x| x <= kth).count()
            }).sum();
            found as f64 / (queries.len() * k) as f64
        }).collect();
        let shown: Vec<String> = ladder.iter().zip(&recall).map(|(p, r)| format!("{p}:{r:.3}")).collect();
        for w in recall.windows(2) {
            assert!(w[1] >= w[0] - 0.005, "k = {k}: recall fell with more of the {lists} lists: {shown:?}");
        }
        if k == 10 {
            assert!(recall[1] >= 0.97 && recall[2] >= 0.975, "k = 10: recall short of reading every row the sketches let through: {shown:?}");
        }
    }
}
