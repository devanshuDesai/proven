//! The contract, checked against brute force: every bound holds, and scoring the returned rows
//! gives exactly the true top k.

use calipers::{build, BuildOptions, Metric, Scratch, Segment, Tail, Tolerance};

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

/// Clustered rows with a decaying spectrum, like embeddings; `scale` moves them off unit size.
/// Whether the scan has a kernel for sketches here: NEON, or pshufb, which x86 finds at run time.
fn sketch_kernel() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("ssse3");
    #[cfg(not(target_arch = "x86_64"))]
    return cfg!(target_arch = "aarch64");
}

fn data(n: usize, d: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = Rng(seed);
    let centres: Vec<f32> = (0..20 * d).map(|_| r.next()).collect();
    (0..n).flat_map(|i| { let c = (i * 7) % 20; (0..d).map(move |j| (c, j)) }).map(|(c, j)| scale * (centres[c * d + j] + r.next() / (1.0 + j as f32 * 0.2))).collect()
}

/// An encoded row as `Extra::new` takes it.
fn added(e: &calipers::Encoded, id: u64) -> calipers::Added<'_> {
    calipers::Added { id, list: e.list, norm: e.norm, codes: &e.codes, numbers: &e.numbers, sketch: &e.sketch, sketch_numbers: e.sketch_numbers }
}

fn segment(words: &[u64]) -> Segment<'_> {
    // SAFETY: the words' bytes, 8-aligned.
    Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap()
}

fn as_bytes(words: &[u64]) -> &[u8] {
    // SAFETY: the words' bytes.
    unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }
}

fn aligned(bytes: &[u8]) -> Vec<u64> {
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: the words hold at least bytes.len() bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    words
}

fn dist2(a: &[f32], b: &[f32], metric: Metric) -> f64 {
    let n = |v: &[f32]| if metric == Metric::Cosine { v.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt() } else { 1.0 };
    let (na, nb) = (n(a), n(b));
    a.iter().zip(b).map(|(&x, &y)| (x as f64 / na - y as f64 / nb).powi(2)).sum()
}

fn check(n: usize, d: usize, metric: Metric, scale: f32, lists: usize) {
    let (rows, queries) = (data(n, d, 1 + d as u64, scale), data(40, d, 99, scale));
    let ids: Vec<u64> = (0..n as u64).map(|i| i * 3 + 5).collect();
    let mut o = BuildOptions::default();
    (o.metric, o.lists) = (metric, lists);
    let words = aligned(&build(&rows, d, &ids, &o).unwrap());
    // SAFETY: the words' bytes, 8-aligned.
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    assert_eq!((seg.rows(), seg.dims(), seg.metric()), (n, d, metric));
    let mut scratch = Scratch::default();
    for q in queries.chunks_exact(d) {
        let mut truth: Vec<(f64, u64)> = rows.chunks_exact(d).zip(&ids).map(|(r, &id)| (dist2(q, r, metric), id)).collect();
        truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for k in [1, 10, 37] {
            let hits = seg.search(q, k, 0, Tolerance::default(), None, &mut scratch);
            assert!(hits.windows(2).all(|w| w[0].lower <= w[1].lower), "nearest lower bound first");
            let mut scored: Vec<(f64, u64)> = Vec::new();
            for h in &hits {
                let true_d = dist2(q, &rows[((h.id - 5) / 3) as usize * d..][..d], metric);
                assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d} (n={n} d={d} {metric:?})", h.lower, h.upper);
                scored.push((true_d, h.id));
            }
            scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
            scored.truncate(k);
            assert_eq!(scored, truth[..k.min(n)], "top {k} after scoring (n={n} d={d} {metric:?})");
            assert!(hits.len() <= k + n / 4 + 2, "{} rows returned for k={k}", hits.len());
            // A host reading in order can stop: unless every row came back, some lower bound reaches the k-th distance.
            assert!(hits.len() == n || hits.iter().any(|h| h.lower >= truth[k.min(n) - 1].0), "nothing tells the host it has the top {k}");
        }
        // Everything within a radius: the 5th-nearest distance, so the answer is neither empty nor everything.
        let radius2 = truth[4.min(n - 1)].0;
        let hits = seg.within(q, radius2, Tolerance::default(), None, &mut scratch);
        let mut inside: Vec<u64> = Vec::new();
        for h in &hits {
            let true_d = dist2(q, &rows[((h.id - 5) / 3) as usize * d..][..d], metric);
            assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d}", h.lower, h.upper);
            assert!(h.lower <= radius2, "a row that cannot be inside came back");
            if true_d <= radius2 {
                inside.push(h.id);
            }
        }
        let mut want: Vec<u64> = truth.iter().take_while(|t| t.0 <= radius2).map(|t| t.1).collect();
        (inside.sort(), want.sort());
        assert_eq!(inside, want, "rows within {radius2} (n={n} d={d} {metric:?})");
        assert!(hits.len() <= want.len() + n / 4 + 2, "{} rows returned for {} inside", hits.len(), want.len());
    }
}

#[test]
fn exact_against_brute_force() {
    check(3000, 64, Metric::L2, 1.0, 0);
    check(3000, 64, Metric::Cosine, 1.0, 0);
    check(2500, 100, Metric::L2, 250.0, 0); // a dimension that needs padding, far from unit scale
    check(2000, 300, Metric::Cosine, 0.01, 7);
    check(50, 20, Metric::L2, 1.0, 0); // fewer rows than a sensible index has
    check(5, 3, Metric::L2, 1.0, 0);
    check(1500, 32, Metric::L2, 3e-9, 0); // tiny and huge, inside what build accepts
    check(1500, 32, Metric::L2, 2e9, 0);
}

/// What a host does with an ordered scan: hand rows out in order, never with a value below the
/// last one, and search again for four times as many when they run out. Every value handed out
/// must still be a lower bound of that row's distance, or the host would order rows wrongly.
#[test]
fn reading_on_with_a_larger_k_keeps_every_value_a_lower_bound() {
    let (n, d) = (3000, 40);
    let rows = data(n, d, 31, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    for (lists, probes) in [(0, 0), (1, 0), (40, 0), (40, 5)] {
        o.lists = lists;
        let words = aligned(&build(&rows, d, &ids, &o).unwrap());
        // SAFETY: the words' bytes, 8-aligned.
        let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
        let mut scratch = Scratch::default();
        for q in data(15, d, 77, 1.0).chunks_exact(d) {
            let (mut last, mut seen, mut k) = (0f64, std::collections::HashSet::new(), 1);
            loop {
                for h in seg.search(q, k, probes, Tolerance::default(), None, &mut scratch) {
                    if seen.insert(h.id) {
                        last = last.max(h.lower);
                        let true_d = dist2(q, &rows[h.id as usize * d..][..d], Metric::L2);
                        assert!(last <= true_d, "row {} handed out at {last}, but it is at {true_d} (k={k}, lists={lists}, probes={probes})", h.id);
                    }
                }
                if k >= n {
                    break;
                }
                k *= 4;
            }
            assert!(probes > 0 || seen.len() == n, "an exact scan read to the end returns every row");
        }
    }
}

#[test]
fn a_query_out_of_range_rules_nothing_out() {
    let (n, d) = (500, 16);
    let rows = data(n, d, 21, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let words = aligned(&build(&rows, d, &ids, &BuildOptions::default()).unwrap());
    // SAFETY: the words' bytes, 8-aligned.
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    let hits = seg.search(&vec![3e35f32; d], 5, 0, Tolerance::default(), None, &mut Scratch::default());
    assert!(hits.len() == n && hits.iter().all(|h| h.lower == 0.0 && h.upper == f64::INFINITY));
    assert!(build(&data(100, 8, 2, 1e-20), 8, &(0..100).collect::<Vec<u64>>(), &BuildOptions::default()).is_err(), "data too small for f32 bounds is refused");
}

#[test]
fn a_few_probes_return_rows_of_those_lists_only() {
    let (n, d) = (4000, 48);
    let rows = data(n, d, 7, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let words = aligned(&build(&rows, d, &ids, &BuildOptions::default()).unwrap());
    // SAFETY: the words' bytes, 8-aligned.
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    let mut scratch = Scratch::default();
    let (few, all) = (seg.search(&rows[..d], 10, 2, Tolerance::default(), None, &mut scratch), seg.search(&rows[..d], 10, 0, Tolerance::default(), None, &mut scratch));
    assert!(!few.is_empty() && few.iter().any(|h| h.id == 0), "the query's own row is in its nearest list");
    assert!(all.iter().any(|h| h.id == 0) && all[0].lower <= 1e-6);
}

#[test]
fn a_search_that_guesses_still_returns_true_bounds() {
    let (n, d) = (6000, 64);
    let rows = data(n, d, 21, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    // Without the rows' sketches, then with them: (neighbours found, of those the lists hold, asked for).
    let mut tally = [(0, 0, 0); 2];
    for (sketch, (found, kept, asked)) in [0, 192].into_iter().zip(&mut tally) {
        let mut o = BuildOptions::default();
        o.sketch = Some(sketch);
        let words = aligned(&build(&rows, d, &ids, &o).unwrap());
        // SAFETY: the words' bytes, 8-aligned.
        let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
        let mut scratch = Scratch::default();
        for q in rows.chunks_exact(d).step_by(97) {
            let hits = seg.search_with(q, 10, seg.lists() / 3, Tolerance::default(), None, 0.5, &mut scratch);
            let proving = seg.search_with(q, 10, seg.lists() / 3, Tolerance::default(), None, 1.0, &mut scratch);
            assert!(hits.len() <= proving.len(), "{} rows where the proving search of the same lists returns {}", hits.len(), proving.len());
            assert!(hits.windows(2).all(|w| w[0].lower <= w[1].lower));
            for h in &hits {
                let true_d = dist2(q, &rows[h.id as usize * d..][..d], Metric::L2);
                assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d}", h.lower, h.upper);
            }
            let mut truth: Vec<(f64, u64)> = rows.chunks_exact(d).zip(&ids).map(|(r, &id)| (dist2(q, r, Metric::L2), id)).collect();
            truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
            *found += truth[..10].iter().filter(|t| hits.iter().any(|h| h.id == t.1)).count();
            // the nearest ten among the lists read, which the proving search cannot miss
            let mut best: Vec<(f64, u64)> = proving.iter().map(|h| (dist2(q, &rows[h.id as usize * d..][..d], Metric::L2), h.id)).collect();
            best.sort_by(|a, b| a.partial_cmp(b).unwrap());
            *kept += best[..10].iter().filter(|t| hits.iter().any(|h| h.id == t.1)).count();
            *asked += 10;
        }
        // (on a machine with a kernel for the sketches, the guessing searches of a segment that has them went through them)
        assert_eq!(scratch.passed > 0, sketch > 0 && sketch_kernel());
    }
    let [(found, plain, asked), (_, sketched, _)] = tally;
    assert!(found * 10 >= asked * 6, "a third of the lists found only {found} of {asked} neighbours");
    assert!(sketched * 100 >= plain * 99, "reading sketches first kept {sketched} of the lists' neighbours, the first level alone {plain}");
}

/// Codes for some of the coordinates only (here half of them, far more left out than a build
/// would leave by itself): every bound still holds and the search is still exact, with more rows
/// handed to the host.
#[test]
fn coordinates_left_without_codes_are_still_bounded() {
    for metric in [Metric::L2, Metric::Cosine] {
        let (n, d) = (3000, 64);
        let (rows, queries) = (data(n, d, 17, 1.0), data(30, d, 71, 1.0));
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = BuildOptions::default();
        (o.metric, o.levels) = (metric, vec![16, 16]);
        let words = aligned(&build(&rows, d, &ids, &o).unwrap());
        // SAFETY: the words' bytes, 8-aligned.
        let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
        assert_eq!(seg.shape(), (2, 32));
        let late = seg.encode(&rows[..d]).unwrap();
        assert_eq!(late.codes.len(), 32);
        let mut scratch = Scratch::default();
        for q in queries.chunks_exact(d) {
            let mut truth: Vec<(f64, u64)> = rows.chunks_exact(d).zip(&ids).map(|(r, &id)| (dist2(q, r, metric), id)).collect();
            truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let hits = seg.search(q, 10, 0, Tolerance::default(), None, &mut scratch);
            for h in &hits {
                let true_d = dist2(q, &rows[h.id as usize * d..][..d], metric);
                assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d} ({metric:?})", h.lower, h.upper);
            }
            assert!(truth[..10].iter().all(|t| hits.iter().any(|h| h.id == t.1)), "a true neighbour is missing ({metric:?})");
        }
    }
}

#[test]
fn rows_added_after_the_build_are_found_exactly() {
    for (metric, scale) in [(Metric::L2, 1.0f32), (Metric::Cosine, 1.0), (Metric::L2, 4e6)] {
        let (n, built, d) = (3000, 2200, 48);
        let rows = data(n, d, 33, scale);
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = BuildOptions::default();
        o.metric = metric;
        let words = aligned(&build(&rows[..built * d], d, &ids[..built], &o).unwrap());
        // SAFETY: the words' bytes, 8-aligned.
        let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
        // the rest arrive later, one of them twice as far out as anything built
        let mut late = rows[built * d..].to_vec();
        late[..d].iter_mut().for_each(|v| *v *= 2.0);
        let all: Vec<f32> = rows[..built * d].iter().chain(&late).copied().collect();
        let encoded: Vec<calipers::Encoded> = late.chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect();
        // in two batches, as a host gathers them while rows keep arriving
        let half = (n - built) / 3;
        let batch = |from: usize, to: usize| calipers::Extra::new(&seg, to - from, |i| added(&encoded[from + i], ids[built + from + i]));
        let (first, second) = (batch(0, half), batch(half, n - built));
        assert_eq!(first.rows() + second.rows(), n - built);
        // every third added row is left out by a bit
        let bits_of = |extra: &calipers::Extra, from: usize| {
            let mut bits = vec![0u64; extra.rows().div_ceil(64)];
            (0..extra.rows()).filter(|i| (from + i) % 3 != 0).for_each(|i| bits[extra.order()[i] as usize / 64] |= 1 << (extra.order()[i] % 64));
            bits
        };
        let (bits1, bits2) = (bits_of(&first, 0), bits_of(&second, half));
        let mut scratch = Scratch::default();
        for q in all.chunks_exact(d).step_by(131) {
            for (kept, mask) in [([(&first, None), (&second, None)], 1), ([(&first, Some(&bits1[..])), (&second, Some(&bits2[..]))], 3)] {
                let kept = &kept[..];
                let live = |id: u64| id < built as u64 || mask == 1 || (id as usize - built) % 3 != 0;
                let mut truth: Vec<(f64, u64)> = all.chunks_exact(d).zip(&ids).filter(|(_, &id)| live(id)).map(|(r, &id)| (dist2(q, r, metric), id)).collect();
                truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let hits = seg.search_also(q, 10, 0, Tolerance::default(), None, 1.0, kept, &mut scratch);
                let mut scored: Vec<(f64, u64)> = Vec::new();
                for h in &hits {
                    let true_d = dist2(q, &all[h.id as usize * d..][..d], metric);
                    assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d} of row {} ({metric:?}, scale {scale})", h.lower, h.upper, h.id);
                    scored.push((true_d, h.id));
                }
                scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
                scored.truncate(10);
                assert_eq!(scored, truth[..10], "top 10 over built and added rows ({metric:?}, scale {scale})");
                let radius2 = truth[6].0;
                let inside: Vec<u64> = seg.within_also(q, radius2, Tolerance::default(), None, kept, &mut scratch).iter().map(|h| h.id).collect();
                assert!(truth.iter().take_while(|t| t.0 <= radius2).all(|t| inside.contains(&t.1)), "a row within the radius was missed");
            }
        }
    }
}

#[test]
fn a_filter_gives_the_top_k_of_the_rows_it_includes() {
    let (n, d) = (6000, 48);
    let rows = data(n, d, 11, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let words = aligned(&build(&rows, d, &ids, &BuildOptions::default()).unwrap());
    // SAFETY: the words' bytes, 8-aligned.
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    let mut scratch = Scratch::default();
    for keep_one_in in [2u64, 20, 1000, 7000] {
        let keeps = |id: u64| (id * 2654435761) % keep_one_in == 0;
        let mut bits = vec![0u64; n.div_ceil(64)];
        seg.ids().iter().enumerate().filter(|(_, &id)| keeps(id)).for_each(|(r, _)| bits[r / 64] |= 1 << (r % 64));
        for q in data(20, d, 5, 1.0).chunks_exact(d) {
            let mut truth: Vec<(f64, u64)> = rows.chunks_exact(d).zip(&ids).filter(|(_, &id)| keeps(id)).map(|(r, &id)| (dist2(q, r, Metric::L2), id)).collect();
            truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let hits = seg.search(q, 10, 0, Tolerance::default(), Some(&bits), &mut scratch);
            assert!(hits.iter().all(|h| keeps(h.id)), "only included rows come back");
            let mut scored: Vec<(f64, u64)> = hits.iter().map(|h| (dist2(q, &rows[h.id as usize * d..][..d], Metric::L2), h.id)).collect();
            scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
            scored.truncate(10);
            assert_eq!(scored, truth[..truth.len().min(10)], "top 10 of one row in {keep_one_in}");
        }
    }
}

/// Under a sparse filter (fewer than one row in eight kept) a search of every list reads only the
/// lists that hold a row it keeps, and a search of some lists reads the nearest of all lists,
/// whether they hold such rows or not, as an unfiltered search does: as many as it was asked for,
/// or more, nearest first, until they hold as many kept rows as that many lists do on average; and
/// every list where the lists asked for hold fewer than that by more than chance explains (three
/// standard deviations of the count, or half of it if that is more); or every kept row, where
/// that is less work than ranking the lists (`Scratch::read_every_kept`: here under the filter
/// that keeps one row in 1,000, and the one that keeps none). Either way every bound
/// holds, only rows the filter keeps come back, a search of every list (or a proving one of every
/// kept row) scores to the true top k of the rows kept, and a proving search of some lists to the
/// top k of the rows kept in the lists that an unfiltered search of that many lists reads. Filters
/// that keep
/// one row in 100 and one in 1,000, none, and the rows of three lists only; alone, and with rows
/// added since the build, kept by bits of their own or all of them.
#[test]
fn one_scratch_kept_from_search_to_search_answers_as_a_new_one() {
    // A host may keep one Scratch for every search it makes (pg_calipers keeps one a backend): what
    // a search returns must not depend on the segment, filter or list count of the searches before.
    let d = 32;
    let built: Vec<(Vec<u64>, usize)> = [(3_000, 1u64, 16), (9_000, 2, 64)]
        .iter()
        .map(|&(n, seed, lists)| {
            let ids: Vec<u64> = (0..n as u64).collect();
            let mut o = BuildOptions::default();
            o.lists = lists;
            (aligned(&build(&data(n, d, seed, 1.0), d, &ids, &o).unwrap()), n)
        })
        .collect();
    let queries = data(6, d, 77, 1.0);
    let hash = |id: u64| id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 24;
    let mut kept = Scratch::default();
    assert_eq!(kept.bytes(), 0);
    let (mut searches, mut most) = (0, 0);
    for which in [1, 0, 1, 1, 0, 0] {
        let (words, n) = &built[which];
        let seg = segment(words);
        for one_in in [0u64, 3, 100] {
            let mut bits = vec![0u64; n.div_ceil(64)];
            seg.ids().iter().enumerate().filter(|(_, &id)| one_in > 0 && hash(id) % one_in == 0).for_each(|(p, _)| bits[p / 64] |= 1 << (p % 64));
            let include = (one_in > 0).then_some(&bits[..]);
            for probes in [0, 1, 4, seg.lists() / 2] {
                for (q, k) in queries.chunks_exact(d).zip([1, 10, 10, 1, 10, 37]) {
                    let fresh = seg.search(q, k, probes, Tolerance::default(), include, &mut Scratch::default());
                    let again = seg.search(q, k, probes, Tolerance::default(), include, &mut kept);
                    let key = |h: &[calipers::Hit]| h.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>();
                    assert_eq!(key(&again), key(&fresh), "segment {which}, 1 in {one_in}, probes {probes}, k {k}");
                    searches += 1;
                    most = most.max(kept.bytes());
                }
            }
        }
    }
    assert!(searches > 0 && most > 0 && kept.bytes() <= most);
}

#[test]
fn a_sparse_filter_reads_the_lists_that_hold_its_rows() {
    let (n, built, d) = (24_000, 20_000, 48);
    let rows = data(n, d, 41, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let words = aligned(&build(&rows[..built * d], d, &ids[..built], &BuildOptions::default()).unwrap());
    let seg = segment(&words);
    let lists = seg.lists();
    // (each row's list: a built row's from where the segment keeps it, an added row's as encoded)
    let off = seg.model().off().to_vec();
    let mut list_of = vec![0usize; n];
    seg.ids().iter().enumerate().for_each(|(p, &id)| list_of[id as usize] = off.partition_point(|&o| o <= p as u64) - 1);
    let encoded: Vec<calipers::Encoded> = rows[built * d..].chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect();
    encoded.iter().enumerate().for_each(|(i, e)| list_of[built + i] = e.list as usize);
    let extra = calipers::Extra::new(&seg, n - built, |i| added(&encoded[i], ids[built + i]));
    let hash = |id: u64| id.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 24;
    let few = [3, lists / 2, lists - 1];
    let filters: [(&str, Box<dyn Fn(u64) -> bool + '_>); 4] = [
        ("one row in 100", Box::new(|id| hash(id) % 100 == 0)),
        ("one row in 1,000", Box::new(|id| hash(id) % 1000 == 0)),
        ("no row", Box::new(|_| false)),
        ("three lists", Box::new(|id| few.contains(&list_of[id as usize]))),
    ];
    let mut scratch = Scratch::default();
    let (mut read_on, mut read_all) = (0, 0); // (searches that read past the lists asked for, and every list)
    let (mut random, mut random_all) = (0, 0); // (searches under a filter that keeps rows at random; of those, of every list)
    let mut every_kept: std::collections::HashMap<&str, usize> = std::collections::HashMap::new(); // (searches of some lists that read every kept row, by filter)
    for (name, keeps) in &filters {
        let mut bits = vec![0u64; built.div_ceil(64)];
        seg.ids().iter().enumerate().filter(|(_, &id)| keeps(id)).for_each(|(p, _)| bits[p / 64] |= 1 << (p % 64));
        let mut extra_bits = vec![0u64; (n - built).div_ceil(64)];
        (0..n - built).filter(|&i| keeps(ids[built + i])).for_each(|i| extra_bits[extra.order()[i] as usize / 64] |= 1 << (extra.order()[i] % 64));
        assert!(bits.iter().map(|w| w.count_ones() as usize).sum::<usize>() * 8 < built, "{name}: a sparse filter");
        // (no rows added; added rows, all of them kept; added rows, those the filter keeps)
        for (also, added_kept) in [(&[][..], 0), (&[(&extra, None)][..], 1), (&[(&extra, Some(&extra_bits[..]))][..], 2)] {
            let kept = |id: u64| if (id as usize) < built { keeps(id) } else { added_kept == 1 || (added_kept == 2 && keeps(id)) };
            let kept_rows = (0..n as u64).filter(|&id| (added_kept > 0 || (id as usize) < built) && kept(id)).count() as u64;
            let what = format!("{name}, added rows {}", ["none", "all kept", "filtered"][added_kept]);
            for (i, q) in (0..12).map(|i| (i, &rows[(i * 2711) % n * d..][..d])) {
                let truth = |read: &dyn Fn(usize) -> bool| {
                    let mut t: Vec<(f64, u64)> = (0..n as u64).filter(|&id| (added_kept > 0 || (id as usize) < built) && kept(id) && read(list_of[id as usize])).map(|id| (dist2(q, &rows[id as usize * d..][..d], Metric::L2), id)).collect();
                    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    t
                };
                let check = |hits: &[calipers::Hit], read: &dyn Fn(usize) -> bool, proves: bool, how: &str| {
                    assert!(hits.windows(2).all(|w| w[0].lower <= w[1].lower), "nearest lower bound first ({how})");
                    let mut scored: Vec<(f64, u64)> = Vec::new();
                    for h in hits {
                        assert!(kept(h.id) && read(list_of[h.id as usize]), "row {} comes back, not kept or of no list read ({how})", h.id);
                        let true_d = dist2(q, &rows[h.id as usize * d..][..d], Metric::L2);
                        assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d} of row {} ({how})", h.lower, h.upper, h.id);
                        scored.push((true_d, h.id));
                    }
                    if proves {
                        let t = truth(read);
                        scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        scored.truncate(10);
                        assert_eq!(scored, t[..t.len().min(10)], "top 10 ({how})");
                        assert!(hits.len() == t.len() || hits.iter().any(|h| h.lower >= t[9].0), "nothing tells the host it has the top 10 ({how})");
                    }
                };
                // Every list: a proof, whatever the share asked for.
                for (probes, tail) in [(0, 1.0), (lists, 1.0), (0, 0.5)] {
                    let hits = seg.search_also(q, 10, probes, Tolerance::default(), Some(&bits), tail, also, &mut scratch);
                    check(&hits, &|_| true, true, &format!("{what}, query {i}, {probes} lists, share {tail}"));
                }
                // Some lists: those an unfiltered search of as many reads (asked for every row, it
                // returns each row of each list it reads).
                let every_row = [(&extra, None)];
                let lists_read = |probes: usize, scratch: &mut Scratch| -> std::collections::HashSet<usize> {
                    let unfiltered = seg.search_also(q, n, probes, Tolerance::default(), None, 1.0, if also.is_empty() { &[] } else { &every_row }, scratch);
                    unfiltered.iter().map(|h| list_of[h.id as usize]).collect()
                };
                // The built rows the filter keeps in a set of lists; the lists with no rows to read.
                let held = |read: &std::collections::HashSet<usize>| (0..built).filter(|&id| keeps(id as u64) && read.contains(&list_of[id])).count();
                for probes in [1, 2, lists / 4] {
                    // (or every kept row: as a search of every list, and a proof only at share 1)
                    let mut all_kept = false;
                    for tail in [1.0, 0.5] {
                        let swept = scratch.swept;
                        let hits = seg.search_also(q, 10, probes, Tolerance::default(), Some(&bits), tail, also, &mut scratch);
                        if scratch.read_every_kept() {
                            assert_eq!(scratch.swept - swept, kept_rows, "every kept row read ({what}, query {i}, {probes} lists, share {tail})");
                            assert_eq!(scratch.lists_used(), None, "lists named ({what}, query {i}, {probes} lists)");
                            check(&hits, &|_| true, tail == 1.0, &format!("{what}, query {i}, {probes} lists read as every kept row, share {tail}"));
                            all_kept = true;
                        }
                    }
                    if all_kept {
                        *every_kept.entry(*name).or_default() += 1;
                        continue;
                    }
                    let asked = lists_read(probes, &mut scratch);
                    assert!(!asked.is_empty() && asked.len() <= probes, "{probes} lists read as {} ({what}, query {i})", asked.len());
                    // As many as were asked for, or the fewest nearest that hold as many kept rows as
                    // a filter that kept rows at random would leave in them: their rows times the
                    // share kept.
                    let in_asked = (0..built).filter(|&id| asked.contains(&list_of[id])).count();
                    let want = (in_asked as f64 * held(&(0..lists).collect()) as f64 / built as f64).ceil() as usize;
                    let have = held(&asked);
                    random += (*name == "one row in 100" || *name == "one row in 1,000") as usize;
                    if (have as f64) < want as f64 - 3.0 * (want as f64).sqrt() {
                        read_all += 1;
                        random_all += (*name == "one row in 100" || *name == "one row in 1,000") as usize;
                        for tail in [1.0, 0.5] {
                            let hits = seg.search_also(q, 10, probes, Tolerance::default(), Some(&bits), tail, also, &mut scratch);
                            check(&hits, &|_| true, true, &format!("{what}, query {i}, {probes} lists read as every list, share {tail}"));
                        }
                        continue;
                    }
                    let read = if have >= want {
                        asked
                    } else {
                        read_on += 1;
                        let (mut lo, mut hi) = (probes, lists); // held(lists_read(lo)) < want <= held(lists_read(hi))
                        while hi - lo > 1 {
                            let mid = (lo + hi) / 2;
                            if held(&lists_read(mid, &mut scratch)) >= want { hi = mid } else { lo = mid }
                        }
                        lists_read(hi, &mut scratch)
                    };
                    for tail in [1.0, 0.5] {
                        let hits = seg.search_also(q, 10, probes, Tolerance::default(), Some(&bits), tail, also, &mut scratch);
                        check(&hits, &|list| read.contains(&list), tail == 1.0, &format!("{what}, query {i}, {probes} lists, share {tail}"));
                    }
                }
            }
        }
    }
    assert!(read_on > 0 && read_all > 0, "searches that read past the lists asked for: {read_on}; every list: {read_all}");
    // (every kept row where a filter keeps few rows, one in 1,000 or none; never at one row in
    // 100, where the lists are less work)
    assert!(every_kept.get("one row in 1,000").is_some_and(|&c| c > 0) && every_kept.get("no row").is_some_and(|&c| c > 0), "every kept row read: {every_kept:?}");
    assert!(!every_kept.contains_key("one row in 100"), "every kept row read: {every_kept:?}");
    // A filter that keeps rows at random seldom looks far from the query (three standard deviations
    // short: about one search in 700).
    assert!(random_all * 50 <= random, "of {random} searches under filters that keep rows at random, {random_all} read every list");
}

#[test]
fn refuses_what_is_not_a_segment() {
    assert!(Segment::from_bytes(&[]).is_err());
    let words = vec![0u64; 64];
    // SAFETY: the words' bytes, 8-aligned.
    assert!(Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), 512) }).is_err());
    let rows = data(100, 16, 3, 1.0);
    let mut words = aligned(&build(&rows, 16, &(0..100).collect::<Vec<u64>>(), &BuildOptions::default()).unwrap());
    words.truncate(words.len() / 2);
    // SAFETY: the words' bytes, 8-aligned.
    assert!(Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).is_err());
    assert!(build(&rows, 16, &[1, 2, 3], &BuildOptions::default()).is_err());
}

/// `write_with` writes what `write` does, and calls back after each 8,192 rows (and each 8,192
/// sketch lanes, where the segment has them): where a host checks for a cancel.
#[test]
fn a_fold_written_with_a_callback_is_the_same() {
    let (n, d) = (140_000, 64);
    let rows = data(n, d, 43, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let words = aligned(&build(&rows, d, &ids, &BuildOptions::default()).unwrap());
    let seg = segment(&words);
    let fold = seg.fold(None, &[]);
    let (mut plain, mut with) = (vec![0u8; fold.len()], vec![0u8; fold.len()]);
    fold.write(&mut plain).unwrap();
    let mut calls = 0;
    fold.write_with(&mut with, || calls += 1).unwrap();
    assert!(plain == with, "the same bytes");
    // 17 for the rows; for the sketches, one per 8,192 lanes (each list's rows, padded to 16)
    assert!((33..=36).contains(&calls), "{calls} calls for {n} rows");

    // `write_on` gives its last step to the host's own pool: the step runs once, on that pool's
    // threads and no others, and the bytes are the same.
    let named = |b: rayon::ThreadPoolBuilder| b.num_threads(3).thread_name(|i| format!("host {i}")).build().unwrap();
    let pool = named(rayon::ThreadPoolBuilder::new());
    let (mut on, mut runs) = (vec![0u8; fold.len()], 0);
    fold.write_on(&mut on, || {}, |last| {
        runs += 1;
        pool.install(|| {
            assert!(std::thread::current().name().unwrap().starts_with("host "));
            last()
        })
    })
    .unwrap();
    assert!(plain == on && runs == 1, "the same bytes, in one step ({runs})");
    let e = fold.write_on(&mut on, || {}, |_| Err(std::io::Error::other("no pool"))).unwrap_err();
    assert_eq!(e.to_string(), "no pool", "the host's error is the fold's");
    // (a segment that keeps no read checks has no such step)
    let mut o = BuildOptions::default();
    o.checks = false;
    let words = aligned(&build(&rows[..5000 * d], d, &ids[..5000], &o).unwrap());
    let seg = segment(&words);
    let fold = seg.fold(None, &[]);
    fold.write_on(&mut vec![0u8; fold.len()], || {}, |_| panic!("a step for read checks it does not keep")).unwrap();
}

/// Rows added after the build, folded into a segment of their own with some old and some added
/// rows left out: the folded segment answers exactly over the rows kept, its rows' sources say
/// where each came from, and the added rows have sketches a guessing search reads.
#[test]
fn a_fold_keeps_every_row_it_is_given_and_its_bounds() {
    for metric in [Metric::L2, Metric::Cosine] {
        let (n, built, d) = (5000, 3000, 64);
        let rows = data(n, d, 41, 1.0);
        let ids: Vec<u64> = (0..n as u64).map(|i| i * 7 + 1).collect();
        let mut o = BuildOptions::default();
        o.metric = metric;
        let words = aligned(&build(&rows[..built * d], d, &ids[..built], &o).unwrap());
        let seg = segment(&words);
        let encoded: Vec<calipers::Encoded> = rows[built * d..].chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect();
        assert!(encoded.iter().all(|e| e.sketch.len() * 8 >= 64), "added rows carry sketches");
        let batch = |from: usize, to: usize| calipers::Extra::new(&seg, to - from, |i| added(&encoded[from + i], ids[built + from + i]));
        let (first, second) = (batch(0, 700), batch(700, n - built));
        // vacuum's verdict: every fifth built row, and every fourth added one, is gone
        let row_of = |id: u64| ((id - 1) / 7) as usize;
        let gone = |id: u64| { let r = row_of(id); if r < built { r % 5 == 0 } else { r % 4 == 0 } };
        let keep: Vec<u64> = seg.ids().chunks(64).map(|c| c.iter().enumerate().fold(0u64, |w, (i, &id)| w | ((!gone(id)) as u64) << i)).collect();
        let bits = |extra: &calipers::Extra| -> Vec<u64> {
            let mut b = vec![0u64; extra.rows().div_ceil(64)];
            (0..extra.rows()).filter(|&p| !gone(extra_id(extra, p))).for_each(|p| b[p / 64] |= 1 << (p % 64));
            b
        };
        fn extra_id(e: &calipers::Extra, place: usize) -> u64 {
            e.ids()[place]
        }
        let (b1, b2) = (bits(&first), bits(&second));
        let fold = seg.fold(Some(&keep), &[(&first, Some(&b1)), (&second, Some(&b2))]);
        let mut bytes = vec![0u8; fold.len()];
        fold.write(&mut bytes).unwrap();
        let words2 = aligned(&bytes);
        let folded = segment(&words2);
        let live: Vec<u64> = ids.iter().copied().filter(|&id| !gone(id)).collect();
        assert_eq!(folded.rows(), live.len());
        let mut got: Vec<u64> = folded.ids().to_vec();
        got.sort();
        assert_eq!(got, live, "the folded segment holds exactly the rows kept");
        assert_eq!(fold.off(), folded.off(), "the planned lists are the written segment's");
        assert_eq!(seg.off().len(), folded.off().len(), "the same lists");
        for l in 0..seg.lists() {
            let added = |e: &calipers::Extra, b: &[u64]| (0..e.rows()).filter(|&p| b[p / 64] >> (p % 64) & 1 == 1 && seg.encode(&rows[row_of(e.ids()[p]) * d..][..d]).unwrap().list == l as u32).count() as u64;
            let kept = (seg.off()[l]..seg.off()[l + 1]).filter(|&r| !gone(seg.ids()[r as usize])).count() as u64;
            assert_eq!(folded.off()[l + 1] - folded.off()[l], kept + added(&first, &b1) + added(&second, &b2), "list {l}'s rows");
        }
        for i in 0..folded.rows() {
            let id = match fold.source(i) {
                calipers::Source::Built(r) => seg.ids()[r],
                calipers::Source::Added(0, g) => ids[built + g],
                calipers::Source::Added(_, g) => ids[built + 700 + g],
            };
            assert_eq!(id, folded.ids()[i], "row {i}'s source");
        }
        let mut scratch = Scratch::default();
        let (mut found, mut asked) = (0, 0);
        for q in rows.chunks_exact(d).step_by(97) {
            let mut truth: Vec<(f64, u64)> = live.iter().map(|&id| (dist2(q, &rows[row_of(id) * d..][..d], metric), id)).collect();
            truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let hits = folded.search(q, 10, 0, Tolerance::default(), None, &mut scratch);
            let mut scored: Vec<(f64, u64)> = hits.iter().map(|h| {
                let true_d = dist2(q, &rows[row_of(h.id) * d..][..d], metric);
                assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss {true_d} ({metric:?})", h.lower, h.upper);
                (true_d, h.id)
            }).collect();
            scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
            scored.truncate(10);
            assert_eq!(scored, truth[..10], "top 10 of the folded segment ({metric:?})");
            let guessed = folded.search_with(q, 10, folded.lists() / 3, Tolerance::default(), None, 0.5, &mut scratch);
            for h in &guessed {
                let true_d = dist2(q, &rows[row_of(h.id) * d..][..d], metric);
                assert!(h.lower <= true_d && true_d <= h.upper, "a guessing search's bounds {}..{} miss {true_d}", h.lower, h.upper);
            }
            found += truth[..10].iter().filter(|t| guessed.iter().any(|h| h.id == t.1)).count();
            asked += 10;
        }
        assert!(found * 10 >= asked * 6, "a third of the folded lists found {found} of {asked}");
        assert_eq!(scratch.passed > 0, sketch_kernel(), "the guessing searches read sketches");
    }
}

/// A build whose host sets its cancel flag stops with an `Interrupted` error, before or after it
/// has asked for its buffer; one whose flag stays clear builds as usual.
#[test]
fn a_cancelled_build_stops() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    let (n, d) = (5000, 32);
    let rows = data(n, d, 7, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    let flag = Arc::new(AtomicBool::new(true));
    o.cancel = Some(flag.clone());
    let err = build(&rows, d, &ids, &o).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::Interrupted);
    // Set while the buffer is made: the build stops after it, and drops it.
    let made = std::cell::Cell::new(false);
    let err = calipers::build_to(&rows, d, &ids, &o, |len| {
        made.set(true);
        Ok(vec![0u8; len])
    });
    assert!(!made.get() && err.is_err());
    flag.store(false, Ordering::Relaxed);
    let err = calipers::build_to(&rows, d, &ids, &o, |len| {
        flag.store(true, Ordering::Relaxed);
        Ok(vec![0u8; len])
    });
    assert_eq!(err.unwrap_err().kind(), std::io::ErrorKind::Interrupted);
    flag.store(false, Ordering::Relaxed);
    assert!(build(&rows, d, &ids, &o).is_ok());
}

/// Rows kept some other way (here as f64, which holds each float exactly), read through `Rows`.
struct Wide {
    rows: Vec<f64>,
    d: usize,
}

impl calipers::Rows for Wide {
    fn len(&self) -> usize {
        self.rows.len() / self.d
    }
    fn dim(&self) -> usize {
        self.d
    }
    fn row(&self, r: usize, out: &mut [f32]) {
        out.iter_mut().zip(&self.rows[r * self.d..][..self.d]).for_each(|(o, &v)| *o = v as f32);
    }
}

#[test]
fn rows_read_through_rows_build_the_same_segment() {
    let (n, d) = (9000, 40);
    let rows = data(n, d, 11, 3.0);
    let ids: Vec<u64> = (0..n as u64).map(|i| i * 3 + 1).collect();
    let wide = Wide { rows: rows.iter().map(|&v| v as f64).collect(), d };
    for metric in [Metric::L2, Metric::Cosine] {
        let mut o = BuildOptions::default();
        o.metric = metric;
        let slice = build(&rows, d, &ids, &o).unwrap();
        let read = calipers::build_rows(&wide, &ids, &o, |len| Ok(vec![0u8; len])).unwrap();
        assert!(slice == read, "{metric:?}: the segments differ");
    }
    // A row that is not finite is refused, and the buffer never made.
    let mut bad = Wide { rows: wide.rows.clone(), d };
    bad.rows[5 * d + 3] = f64::NAN;
    let err = calipers::build_rows(&bad, &ids, &BuildOptions::default(), |_| -> std::io::Result<Vec<u8>> { panic!("made a buffer") }).unwrap_err();
    assert!(err.to_string().contains("finite"), "{err}");
    // Rows that are not the ones named.
    assert!(calipers::build_rows(&wide, &ids[1..], &BuildOptions::default(), |len| Ok(vec![0u8; len])).is_err());
}

/// Rows whose first principal component dominates, as Cohere's embeddings do at 10M rows: its
/// spread is seven times the next one's, around a common centre (so cosine sees it too).
fn dominated(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    let lead: Vec<f32> = (0..d).map(|_| r.next()).collect();
    let size = lead.iter().map(|x| x * x).sum::<f32>().sqrt();
    let centre: Vec<f32> = (0..d).map(|_| 3.0 + r.next()).collect();
    let mut rows = Vec::with_capacity(n * d);
    for _ in 0..n {
        let g = 7.0 * r.next() / size;
        rows.extend((0..d).map(|j| centre[j] + g * lead[j] + r.next() / (1.0 + j as f32 * 0.1)));
    }
    rows
}

/// On such rows one set of int8 weights spends its grid on the leading coordinate and rounds the
/// others coarsely, so the first level's rounding outweighs most of what the deeper levels can
/// settle (read so, 71% of the rows the first level kept here went through every level). Read
/// with two sets, the search is as exact as before and the deeper levels dismiss most of those
/// rows (22% go through).
#[test]
fn a_dominant_component_leaves_the_deeper_levels_work() {
    for metric in [Metric::Cosine, Metric::L2] {
        let (n, d) = (8000, 128);
        let all = dominated(n + 30, d, 5);
        let (rows, queries) = all.split_at(n * d);
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = BuildOptions::default();
        (o.metric, o.levels, o.sketch) = (metric, vec![32, 32, 64], Some(0));
        let words = aligned(&build(&rows, d, &ids, &o).unwrap());
        let seg = segment(&words);
        let mut scratch = Scratch::default();
        for q in queries.chunks_exact(d) {
            let mut truth: Vec<(f64, u64)> = rows.chunks_exact(d).zip(&ids).map(|(r, &id)| (dist2(q, r, metric), id)).collect();
            truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
            for (probes, tail) in [(0, 1.0), (seg.lists() / 4, 1.0), (seg.lists() / 4, 0.5)] {
                let hits = seg.search_with(q, 10, probes, Tolerance::default(), None, tail, &mut scratch);
                let mut scored: Vec<(f64, u64)> = Vec::new();
                for h in &hits {
                    let true_d = dist2(q, &rows[h.id as usize * d..][..d], metric);
                    assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d} ({metric:?}, probes {probes}, tail {tail})", h.lower, h.upper);
                    scored.push((true_d, h.id));
                }
                if probes == 0 {
                    scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    scored.truncate(10);
                    assert_eq!(scored, truth[..10], "top 10 after scoring ({metric:?})");
                }
            }
        }
        let (outlasted, finished) = (scratch.outlasted, scratch.finished);
        assert!(finished * 3 < outlasted, "{finished} of the {outlasted} rows that outlasted the first level went through every level ({metric:?})");
    }
}

#[test]
fn a_nan_tail_proves_and_does_not_drop_every_row() {
    let (n, d) = (4000, 48);
    let rows = data(n, d, 33, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let words = aligned(&build(&rows, d, &ids, &BuildOptions::default()).unwrap());
    // SAFETY: the words' bytes, 8-aligned.
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    let mut scratch = Scratch::default();
    for q in rows.chunks_exact(d).step_by(211) {
        let key = |h: &Vec<calipers::Hit>| h.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>();
        let proving = seg.search_with(q, 10, 0, Tolerance::default(), None, 1.0, &mut scratch);
        let nan = seg.search_with(q, 10, 0, Tolerance::default(), None, f64::NAN, &mut scratch);
        let above = seg.search_with(q, 10, 0, Tolerance::default(), None, 7.0, &mut scratch);
        assert!(!proving.is_empty());
        assert_eq!(key(&nan), key(&proving), "a NaN tail is searched as a proof");
        assert_eq!(key(&above), key(&proving), "a tail above 1 is searched as 1");
    }
}

#[test]
fn the_half_basis_switch_changes_no_proof_and_keeps_bounds_true() {
    // On a machine with an f16 kernel, a search of some lists rotates with the f16 copy of the
    // basis unless told not to; a proof never does. Either way each row handed back holds its
    // true distance, and recall moves by little.
    let (n, d) = (6000, 96);
    let rows = data(n, d, 61, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let words = aligned(&build(&rows, d, &ids, &BuildOptions::default()).unwrap());
    let seg = segment(&words);
    let mut scratch = Scratch::default();
    let key = |h: &Vec<calipers::Hit>| h.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>();
    let (mut with, mut without) = (0usize, 0usize);
    for q in rows.chunks_exact(d).step_by(89) {
        let mut truth: Vec<(f64, u64)> = rows.chunks_exact(d).zip(&ids).map(|(r, &id)| (dist2(q, r, Metric::L2), id)).collect();
        truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (half_basis, found) in [(true, &mut with), (false, &mut without)] {
            let hits = seg.search_with(q, 10, seg.lists() / 4, Tolerance::default(), None, Tail { share: 0.5, hedge: 0.4, half_basis, short_basis: false }, &mut scratch);
            for h in &hits {
                let true_d = dist2(q, &rows[h.id as usize * d..][..d], Metric::L2);
                assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d} (half_basis {half_basis})", h.lower, h.upper);
            }
            *found += truth[..10].iter().filter(|t| hits.iter().any(|h| h.id == t.1)).count();
            let proof = seg.search_with(q, 10, 0, Tolerance::default(), None, Tail { share: 1.0, hedge: 0.4, half_basis, short_basis: false }, &mut scratch);
            assert_eq!(key(&proof), key(&seg.search_with(q, 10, 0, Tolerance::default(), None, 1.0, &mut scratch)), "a proof with half_basis {half_basis}");
        }
    }
    assert!(with.abs_diff(without) * 100 <= without.max(1), "the f16 basis moved recall from {without} to {with} neighbours");
}

#[test]
fn the_short_basis_switch_changes_no_proof_and_keeps_bounds_true() {
    // On a machine with an int16 kernel, a search asked to rotates with the int16 copy of the
    // basis that the build stored (PROVEN10), once the host trusts it, proofs included: the same
    // rows come back from a proof (its bounds a little wider), each row handed back holds its true
    // distance, and recall moves by little.
    for (n, d, metric) in [(6000, 96, Metric::L2), (4000, 200, Metric::Cosine), (3000, 768, Metric::Cosine)] {
        let rows = data(n, d, 67, 1.0);
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = BuildOptions::default();
        o.metric = metric;
        o.short_basis = true;
        let words = aligned(&build(&rows, d, &ids, &o).unwrap());
        let seg = segment(&words);
        assert!(seg.trust_short_basis(), "the build stored a sound int16 copy (d {d})");
        let mut scratch = Scratch::default();
        let (mut with, mut without) = (0usize, 0usize);
        let mut widths = [0f64; 2];
        for q in rows.chunks_exact(d).step_by(n / 60) {
            let mut truth: Vec<(f64, u64)> = rows.chunks_exact(d).zip(&ids).map(|(r, &id)| (dist2(q, r, metric), id)).collect();
            truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mut proofs = Vec::new();
            for (short_basis, found) in [(true, &mut with), (false, &mut without)] {
                let hits = seg.search_with(q, 10, seg.lists() / 4, Tolerance::default(), None, Tail { share: 0.5, hedge: 0.4, half_basis: false, short_basis }, &mut scratch);
                for h in &hits {
                    let true_d = dist2(q, &rows[h.id as usize * d..][..d], metric);
                    assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d} (short_basis {short_basis}, d {d})", h.lower, h.upper);
                }
                *found += truth[..10].iter().filter(|t| hits.iter().any(|h| h.id == t.1)).count();
                let proof = seg.search_with(q, 10, 0, Tolerance::default(), None, Tail { share: 1.0, hedge: 0.4, half_basis: false, short_basis }, &mut scratch);
                for h in &proof {
                    let true_d = dist2(q, &rows[h.id as usize * d..][..d], metric);
                    assert!(h.lower <= true_d && true_d <= h.upper, "a proof's bounds {}..{} miss the distance {true_d} (short_basis {short_basis}, d {d})", h.lower, h.upper);
                }
                widths[short_basis as usize] += proof.iter().filter(|h| h.upper.is_finite()).map(|h| h.upper - h.lower).sum::<f64>();
                let mut got: Vec<u64> = proof.iter().map(|h| h.id).collect();
                got.sort_unstable();
                proofs.push(got);
            }
            // (a proof hands back every row that may be among the 10; each holds the true 10)
            for p in &proofs {
                assert!(truth[..10].iter().all(|t| p.contains(&t.1)), "a proof missed a neighbour (d {d})");
            }
        }
        assert!(with.abs_diff(without) * 100 <= without.max(1), "the int16 basis moved recall from {without} to {with} neighbours (d {d})");
        // (and the copy was used where there is a kernel for it: its error widens the bounds)
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            assert!(widths[1] > widths[0], "the int16 basis left the bounds as they were (d {d}): {widths:?}");
        }
    }
}

#[test]
fn a_wider_hedge_hands_back_more_rows_and_misses_fewer() {
    let (n, d) = (6000, 64);
    let rows = data(n, d, 47, 1.0);
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    o.sketch = Some(192);
    let words = aligned(&build(&rows, d, &ids, &o).unwrap());
    let seg = segment(&words);
    let mut scratch = Scratch::default();
    let key = |h: &Vec<calipers::Hit>| h.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>();
    // (rows handed back, neighbours among them) for each hedge
    let hedges = [0.0, 0.25, 0.5, 1.0];
    let mut tally = [(0usize, 0usize); 4];
    for q in rows.chunks_exact(d).step_by(97) {
        let mut truth: Vec<(f64, u64)> = rows.chunks_exact(d).zip(&ids).map(|(r, &id)| (dist2(q, r, Metric::L2), id)).collect();
        truth.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for (&hedge, (handed, found)) in hedges.iter().zip(&mut tally) {
            let hits = seg.search_with(q, 10, seg.lists() / 3, Tolerance::default(), None, Tail { share: 0.5, hedge, half_basis: true, short_basis: false }, &mut scratch);
            assert!(hits.windows(2).all(|w| w[0].lower <= w[1].lower));
            for h in &hits {
                let true_d = dist2(q, &rows[h.id as usize * d..][..d], Metric::L2);
                assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d} (hedge {hedge})", h.lower, h.upper);
            }
            *handed += hits.len();
            *found += truth[..10].iter().filter(|t| hits.iter().any(|h| h.id == t.1)).count();
        }
        // An f64 is the default hedge; a NaN hedge is the widest; a proof does not use the hedge.
        let plain = seg.search_with(q, 10, seg.lists() / 3, Tolerance::default(), None, 0.5, &mut scratch);
        let default = seg.search_with(q, 10, seg.lists() / 3, Tolerance::default(), None, Tail { share: 0.5, hedge: 0.4, half_basis: true, short_basis: false }, &mut scratch);
        assert_eq!(key(&plain), key(&default), "an f64 tail hedges at 0.4");
        let nan = seg.search_with(q, 10, seg.lists() / 3, Tolerance::default(), None, Tail { share: 0.5, hedge: f64::NAN, half_basis: true, short_basis: false }, &mut scratch);
        let whole = seg.search_with(q, 10, seg.lists() / 3, Tolerance::default(), None, Tail { share: 0.5, hedge: 1.0, half_basis: true, short_basis: false }, &mut scratch);
        assert_eq!(key(&nan), key(&whole), "a NaN hedge is searched as 1");
        let proving = seg.search_with(q, 10, 0, Tolerance::default(), None, 1.0, &mut scratch);
        for hedge in [0.0, 0.6, f64::NAN] {
            let hedged = seg.search_with(q, 10, 0, Tolerance::default(), None, Tail { share: 1.0, hedge, half_basis: true, short_basis: false }, &mut scratch);
            assert_eq!(key(&hedged), key(&proving), "a proof with hedge {hedge}");
        }
    }
    for w in tally.windows(2) {
        assert!(w[0].0 <= w[1].0 && w[0].1 <= w[1].1, "a wider hedge handed back {} rows with {} neighbours, a narrower {} with {}", w[1].0, w[1].1, w[0].0, w[0].1);
    }
    assert!(tally[0].0 < tally[3].0, "the hedge changed nothing: {tally:?}");
}

/// Rows whose bounds are loose for their spacing: pg_calipers's check.sql rows (`calipers_hedge`, a
/// curve of rank 3 in 16 dimensions), 6,000 of them and 10,000. What the codes get wrong there is
/// a large share of the bounds, and a search that kept a fixed quarter of each row's bounds found
/// 0.857 (0.6925 of the 10,000) of the true 10 nearest at any number of lists short of all of
/// them. Searched as pg_calipers measures its recall (rows as queries, their own match set aside),
/// recall at the default tail and hedge rises with the lists read, reaches 0.99 well before all
/// of them, and a search of every list proves whatever its tail.
#[test]
fn approximate_recall_rises_with_the_lists_read() {
    for n in [6000usize, 10_000] {
        let d = 16;
        let rows: Vec<f32> = (1..=n).flat_map(|i| (1..=d).map(move |j| ((i as f64 * 0.53 + j as f64 * 0.9).sin() + (i % 13) as f64 * 0.25 * (j as f64 * 1.3).cos()) as f32)).collect();
        let ids: Vec<u64> = (0..n as u64).collect();
        let words = aligned(&build(&rows, d, &ids, &BuildOptions::default()).unwrap());
        let seg = segment(&words);
        let mut scratch = Scratch::default();
        let lists = seg.lists();
        let ladder: Vec<usize> = [1, 2, 4, 8, 16, 32, 64].into_iter().filter(|&p| p < lists).chain([lists / 2, lists - 1]).collect();
        let mut found = vec![0usize; ladder.len()];
        let mut asked = 0;
        let key = |h: &Vec<calipers::Hit>| h.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>();
        for q in (0..n).step_by(n / 200) {
            let query = &rows[q * d..][..d];
            // the 10 nearest other rows, and how far the 10th is (a row as near counts: ties)
            let mut truth: Vec<f64> = (0..n).filter(|&r| r != q).map(|r| dist2(query, &rows[r * d..][..d], Metric::L2)).collect();
            truth.select_nth_unstable_by(9, |a, b| a.partial_cmp(b).unwrap());
            let tenth = truth[..10].iter().fold(0f64, |m, &x| m.max(x));
            asked += 10;
            for (i, &probes) in ladder.iter().enumerate() {
                let mut got: Vec<f64> = seg.search_with(query, 11, probes, Tolerance::default(), None, 0.5, &mut scratch).iter().filter(|h| h.id != q as u64).map(|h| dist2(query, &rows[h.id as usize * d..][..d], Metric::L2)).collect();
                got.sort_by(|a, b| a.partial_cmp(b).unwrap());
                found[i] += got.iter().take(10).filter(|&&x| x <= tenth).count();
            }
            let proof = seg.search(query, 11, 0, Tolerance::default(), None, &mut scratch);
            for probes in [0, lists] {
                let all = seg.search_with(query, 11, probes, Tolerance::default(), None, Tail { share: 0.5, hedge: 0.0, half_basis: true, short_basis: false }, &mut scratch);
                assert_eq!(key(&all), key(&proof), "a search of all {lists} lists at tail 0.5 is the proof ({n} rows, probes {probes})");
            }
        }
        let recall: Vec<f64> = found.iter().map(|&f| f as f64 / asked as f64).collect();
        let shown: Vec<String> = ladder.iter().zip(&recall).map(|(p, r)| format!("{p}:{r:.4}")).collect();
        for w in recall.windows(2) {
            assert!(w[1] >= w[0] - 0.005, "recall fell with more lists ({n} rows): {shown:?}");
        }
        assert!(recall[recall.len() - 1] >= 0.999, "recall short of the proof at {} of {lists} lists ({n} rows): {shown:?}", lists - 1);
        let first = ladder.iter().zip(&recall).find(|(_, &r)| r >= 0.99).map(|(&p, _)| p);
        assert!(first.is_some_and(|p| p <= lists / 8), "recall reached 0.99 only at {first:?} of {lists} lists ({n} rows): {shown:?}");
    }
}

/// Rows in tight clusters: 20,000 in 40 clusters of 32 dimensions (centres 5 apart in each
/// coordinate, rows 0.05 about them, both Gaussian), in the default 312 lists, about eight a
/// cluster. A row's neighbours differ from it by less than its codes do, and
/// past the first level a query's unread part and its neighbours' point the same way, along
/// their cluster's centre. A search that weighed that part at its share of the worst case
/// (`Tail`) dismissed most neighbours at any number of lists short of all of them (recall 0.35
/// from 16 to 64 of the 312 lists, 0.88 at 256); weighed by how far the list's centre leans
/// toward the query there, it finds what a proof of the same lists finds, at no more rows for
/// the host to score. (Lists that hold two clusters are another matter: see the next test.)
#[test]
fn approximate_recall_on_tight_clusters_in_lists_of_one_cluster_is_the_proofs() {
    let (n, d, clusters) = (20_000usize, 32usize, 40usize);
    let mut r = Rng(20_000);
    let mut gauss = || {
        let (u, v) = ((r.next() as f64 + 1.0) / 2.0, (r.next() as f64 + 1.0) / 2.0);
        (-2.0 * (1.0 - u).ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    };
    let centres: Vec<f64> = (0..clusters * d).map(|_| 5.0 * gauss()).collect();
    let of: Vec<usize> = (0..n).map(|i| (i * 7919) % clusters).collect();
    let rows: Vec<f32> = (0..n).flat_map(|i| (0..d).map(move |j| (i, j))).map(|(i, j)| (centres[of[i] * d + j] + 0.05 * gauss()) as f32).collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    let words = aligned(&build(&rows, d, &ids, &BuildOptions::default()).unwrap());
    let seg = segment(&words);
    let mut scratch = Scratch::default();
    let lists = seg.lists();
    let ladder = [2usize, 8, 16, 32, 64, 256];
    // per list count: neighbours found by the search and by a proof of the same lists, and rows handed back by each
    let (mut found, mut proven, mut handed, mut proof_handed, mut asked) = ([0usize; 6], [0usize; 6], [0usize; 6], [0usize; 6], 0);
    // (a hundred rows, of every cluster, as queries)
    for q in (0..100).map(|m| m * 199) {
        let query = &rows[q * d..][..d];
        let mut truth: Vec<f64> = (0..n).filter(|&r| r != q).map(|r| dist2(query, &rows[r * d..][..d], Metric::L2)).collect();
        truth.select_nth_unstable_by(9, |a, b| a.partial_cmp(b).unwrap());
        let tenth = truth[..10].iter().fold(0f64, |m, &x| m.max(x));
        asked += 10;
        for (i, &probes) in ladder.iter().enumerate() {
            for (tail, count, rows_handed) in [(0.5, &mut found[i], &mut handed[i]), (1.0, &mut proven[i], &mut proof_handed[i])] {
                let hits = seg.search_with(query, 11, probes, Tolerance::default(), None, tail, &mut scratch);
                for h in &hits {
                    let true_d = dist2(query, &rows[h.id as usize * d..][..d], Metric::L2);
                    assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d}", h.lower, h.upper);
                }
                let mut got: Vec<f64> = hits.iter().filter(|h| h.id != q as u64).map(|h| dist2(query, &rows[h.id as usize * d..][..d], Metric::L2)).collect();
                got.sort_by(|a, b| a.partial_cmp(b).unwrap());
                *count += got.iter().take(10).filter(|&&x| x <= tenth).count();
                *rows_handed += hits.len();
            }
        }
    }
    let recall = |f: &[usize; 6]| f.iter().map(|&f| f as f64 / asked as f64).collect::<Vec<f64>>();
    let shown: Vec<String> = ladder.iter().zip(recall(&found)).zip(recall(&proven)).zip(handed.iter().zip(&proof_handed)).map(|(((p, r), pr), (h, ph))| format!("{p}: {r:.4} ({} rows) against {pr:.4} ({} rows)", h / 100, ph / 100)).collect();
    for i in 0..ladder.len() {
        assert!(found[i] >= proven[i], "short of the proof of the same lists (of {lists}): {shown:?}");
        assert!(handed[i] <= proof_handed[i], "more rows than the proof of the same lists (of {lists}): {shown:?}");
    }
    assert!(recall(&found)[1..].iter().all(|&r| r >= 0.999), "recall short from 8 of {lists} lists on: {shown:?}");
}

/// The same tight clusters in as many lists as clusters (40): k-means then puts rows of two
/// clusters in one list, and that list's centre leans toward neither, while each of its rows'
/// unread part points along its own cluster's, the query's. `leaning` reads the centre, so those
/// lists keep the plain share and their rows are dismissed as without it: 780 of 1,000
/// neighbours at 8 of the 40 lists, against the proof's 977 (f7d1000, which leans no list: 221).
/// On 64 dimensions 461 against 985 (f7d1000: 13); 16,000 rows in the default 250 lists, at 64
/// of them, 912 against 1,000 (256), and 735 on 64 dimensions (32). Ignored: it records where
/// leaning stops short of the proof, not what the kernel does now.
#[test]
#[ignore]
fn approximate_recall_on_tight_clusters_in_lists_that_straddle_them() {
    let (n, d, clusters) = (20_000usize, 32usize, 40usize);
    let mut r = Rng(20_000);
    let mut gauss = || {
        let (u, v) = ((r.next() as f64 + 1.0) / 2.0, (r.next() as f64 + 1.0) / 2.0);
        (-2.0 * (1.0 - u).ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    };
    let centres: Vec<f64> = (0..clusters * d).map(|_| 5.0 * gauss()).collect();
    let of: Vec<usize> = (0..n).map(|i| (i * 7919) % clusters).collect();
    let rows: Vec<f32> = (0..n).flat_map(|i| (0..d).map(move |j| (i, j))).map(|(i, j)| (centres[of[i] * d + j] + 0.05 * gauss()) as f32).collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    o.lists = clusters;
    let words = aligned(&build(&rows, d, &ids, &o).unwrap());
    let seg = segment(&words);
    let mut scratch = Scratch::default();
    let (mut found, mut proven) = (0usize, 0usize);
    for q in (0..100).map(|m| m * 199) {
        let query = &rows[q * d..][..d];
        let mut truth: Vec<f64> = (0..n).filter(|&r| r != q).map(|r| dist2(query, &rows[r * d..][..d], Metric::L2)).collect();
        truth.select_nth_unstable_by(9, |a, b| a.partial_cmp(b).unwrap());
        let tenth = truth[..10].iter().fold(0f64, |m, &x| m.max(x));
        for (tail, count) in [(0.5, &mut found), (1.0, &mut proven)] {
            let hits = seg.search_with(query, 11, 8, Tolerance::default(), None, tail, &mut scratch);
            let mut got: Vec<f64> = hits.iter().filter(|h| h.id != q as u64).map(|h| dist2(query, &rows[h.id as usize * d..][..d], Metric::L2)).collect();
            got.sort_by(|a, b| a.partial_cmp(b).unwrap());
            *count += got.iter().take(10).filter(|&&x| x <= tenth).count();
        }
    }
    assert!(found >= proven, "{found} neighbours at 8 of {} lists against the proof's {proven}", seg.lists());
}

/// A few points, each repeated, in many lists leave most lists empty (a centre no row chose
/// keeps its place) and the others with hundreds of rows, and a query far from the data can rank
/// the empty ones nearest. A search of a few lists still returns k rows: it does not spend its
/// lists on empty ones. (Spent on them, every one of these searches came up short.)
#[test]
fn a_far_query_of_few_lists_still_finds_k_rows() {
    for metric in [Metric::L2, Metric::Cosine] {
        let (n, d, clusters) = (2000, 32, 6);
        let mut r = Rng(71);
        let centres: Vec<f32> = (0..clusters * d).map(|_| r.next()).collect();
        let rows: Vec<f32> = (0..n).flat_map(|i| centres[(i % clusters) * d..][..d].iter().copied()).collect();
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = BuildOptions::default();
        (o.metric, o.lists) = (metric, 64);
        let words = aligned(&build(&rows, d, &ids, &o).unwrap());
        let seg = segment(&words);
        let mut scratch = Scratch::default();
        let mut far: Vec<Vec<f32>> = (0..40).map(|_| (0..d).map(|_| 50.0 * r.next()).collect()).collect();
        far.extend(centres.chunks_exact(d).map(|c| c.iter().map(|x| -3.0 * x).collect()));
        let mut short = 0;
        for q in &far {
            for probes in [1, 2, 3, 5, 8] {
                for tail in [1.0, 0.5] {
                    let hits = seg.search_with(q, 10, probes, Tolerance::default(), None, tail, &mut scratch);
                    let bounded = hits.iter().filter(|h| h.upper.is_finite()).count();
                    short += (bounded < 10) as usize;
                    for h in &hits {
                        let true_d = dist2(q, &rows[h.id as usize * d..][..d], metric);
                        assert!(h.lower <= true_d && true_d <= h.upper, "bounds {}..{} miss the distance {true_d}", h.lower, h.upper);
                    }
                }
            }
        }
        assert_eq!(short, 0, "{short} searches of a few lists found fewer than 10 rows ({metric:?})");
    }
}

thread_local! {
    /// What `note` was handed: (address, length) of each range a search asked for ahead.
    static ADVISED: std::cell::RefCell<Vec<(usize, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn note(bytes: &[u8]) {
    ADVISED.with(|a| a.borrow_mut().push((bytes.as_ptr() as usize, bytes.len())));
}

/// A host that asks the system for the rows a search reads next (`Scratch::advise`) gets the same
/// answers as one that does not, and is handed only bytes of the sections `read_by_row` names,
/// which lie inside the segment: never rows added since the build, which the host holds. With four
/// levels, the rows that pass the third are asked for at the fourth, and for their ids, ahead.
#[test]
fn advice_changes_no_answer_and_names_only_rows_read_one_at_a_time() {
    // (the default levels at 64 dimensions; then four, as 768 dimensions have by default)
    for (d, levels) in [(64, vec![]), (256, vec![64; 4])] {
        let (n, built) = (6000, 4500);
        let rows = data(n, d, 33, 1.0);
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = BuildOptions::default();
        o.levels = levels;
        let words = aligned(&build(&rows[..built * d], d, &ids[..built], &o).unwrap());
        let seg = segment(&words);
        let encoded: Vec<calipers::Encoded> = rows[built * d..].chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect();
        let extra = calipers::Extra::new(&seg, n - built, |i| added(&encoded[i], ids[built + i]));
        let also = [(&extra, None)];
        let (start, end) = (words.as_ptr() as usize, words.as_ptr() as usize + words.len() * 8);
        // (read_by_row: the ids, the copies' ids, then each level past the first: its codes, its
        // numbers; then, where rows have sketches, the first level's codes and numbers)
        let by_row: Vec<(usize, usize)> = seg.read_by_row().iter().chain(&seg.first_level_past_sketches()).map(|s| (s.as_ptr() as usize, s.as_ptr() as usize + s.len())).collect();
        assert!(by_row.len() >= 2 && by_row.iter().all(|&(a, b)| start <= a && a <= b && b <= end), "a section outside the segment");
        let (mut plain, mut advised) = (Scratch::default(), Scratch::default());
        advised.advise = Some(note);
        let key = |hits: Vec<calipers::Hit>| hits.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>();
        for (i, q) in rows.chunks_exact(d).enumerate().step_by(131) {
            for (probes, tail) in [(2, 1.0), (seg.lists() / 4, 1.0), (0, 1.0), (2, 0.5), (seg.lists() / 4, 0.5)] {
                let a = key(seg.search_also(q, 10, probes, Tolerance::default(), None, tail, &also, &mut plain));
                let b = key(seg.search_also(q, 10, probes, Tolerance::default(), None, tail, &also, &mut advised));
                assert_eq!(a, b, "advice changed the answer at {probes} lists, share {tail} ({d} dimensions)");
                assert!(i < built || probes > 0 || a.iter().any(|h| h.0 == i as u64), "an exact search misses row {i}, added since the build");
            }
        }
        let asked = ADVISED.with(|a| a.take());
        assert!(!asked.is_empty(), "no search asked for a row ahead");
        assert!(asked.iter().all(|&(p, len)| len > 0 && by_row.iter().any(|&(a, b)| a <= p && p + len <= b)), "advice for bytes not read row by row");
        let into = |s: usize| asked.iter().any(|&(p, _)| by_row[s].0 <= p && p < by_row[s].1);
        let levels = seg.shape().0;
        assert!(d == 64 || levels == 4, "{d} dimensions: {levels} levels, not the four asked for");
        if seg.records().is_some() {
            // (rows with sketches keep their levels in records: the ids, the copies' ids, the
            // records; their first level again in sections of its own, which only sweeps of whole
            // lists read, is not named)
            assert!(seg.sketch_bytes() > 0 && seg.first_level_past_sketches().is_empty() && by_row.len() == 3 + 2 * (levels - 1));
            assert!(into(0) && into(2), "rows in records, and none was asked for ahead, or its id");
        } else {
            if levels >= 4 {
                assert!(into(0) && into(6) && into(7), "with {levels} levels, no row was asked for ahead at the fourth, or for its id");
            }
            if seg.sketch_bytes() > 0 {
                let first = by_row.len() - 2;
                assert!(into(first) && into(first + 1), "rows have sketches, and none was asked for ahead at the first level");
            }
        }
    }
}

/// Rows kept in records (a row's levels together, and the first level again in sections of its
/// own) and in sections (a level's rows together) give the same answers, bit for bit, at every
/// setting: exact, some lists, a share below 1, a filter, rows added since the build, and once
/// folded. A fold keeps the layout. The records' bytes are the sections' bytes, moved; the first
/// level's own sections are the sections' first level, byte for byte.
#[test]
fn records_and_sections_give_the_same_answers() {
    for (d, levels, four) in [(64, vec![], false), (256, vec![64; 4], false), (256, vec![64, 64, 128], true)] {
        let (n, built) = (6000, 4500);
        let rows = data(n, d, 57, 1.0);
        let ids: Vec<u64> = (0..n as u64).map(|i| 3 * i + 1).collect();
        // (records with read checks, as by default; sections, which keep none; records without)
        let segs: Vec<Vec<u64>> = [(true, true), (false, true), (true, false)].iter().map(|&(records, checks)| {
            let mut o = BuildOptions::default();
            (o.levels, o.four_bit_tail, o.records, o.metric, o.checks) = (levels.clone(), four, records, Metric::Cosine, checks);
            aligned(&build(&rows[..built * d], d, &ids[..built], &o).unwrap())
        }).collect();
        let (a, b, c) = (segment(&segs[0]), segment(&segs[1]), segment(&segs[2]));
        assert!(a.sketch_bytes() > 0, "the default sketches at {d} dimensions");
        assert!(a.records().is_some() && b.records().is_none(), "records as asked");
        let rec = a.records().unwrap().len() / built;
        assert!(rec * built == a.records().unwrap().len() && rec % 16 == 0 && rec >= 16 * a.shape().0 + a.shape().1 / 2, "a record a row ({rec} bytes)");
        // (the first level again, its codes and its numbers, outside the records: the sections'
        // first level, byte for byte)
        let (bytes_a, bytes_b) = (as_bytes(&segs[0]), as_bytes(&segs[1]));
        let (sa, sb) = (Segment::row_sections(bytes_a), Segment::row_sections(bytes_b));
        let named = |s: &[(String, usize, usize)], name: &str| s.iter().find(|x| x.0 == name).map(|x| x.1..x.1 + x.2).unwrap();
        let records = named(&sa, "records");
        assert!(records.start == a.records().unwrap().as_ptr() as usize - bytes_a.as_ptr() as usize && records.len() == rec * built);
        for name in ["codes0", "numbers0"] {
            let (x, y) = (named(&sa, name), named(&sb, name));
            assert!(bytes_a[x.clone()] == bytes_b[y] && (x.end <= records.start || x.start >= records.end), "{name}: not the sections' first level, outside the records");
        }
        let encoded: Vec<calipers::Encoded> = rows[built * d..].chunks_exact(d).map(|v| a.encode(v).unwrap()).collect();
        let extra = calipers::Extra::new(&a, n - built, |i| added(&encoded[i], ids[built + i]));
        let also = [(&extra, None)];
        let filter: Vec<u64> = (0..built.div_ceil(64)).map(|i| 0x5555_5555_5555_5555u64.rotate_left(i as u32)).collect();
        let key = |hits: Vec<calipers::Hit>| hits.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>();
        let mut scratch = Scratch::default();
        for q in rows.chunks_exact(d).step_by(173) {
            for (probes, tail) in [(0, 1.0), (2, 1.0), (a.lists() / 4, 1.0), (2, 0.5), (a.lists() / 4, 0.35)] {
                for f in [None, Some(&filter[..])] {
                    let x = key(a.search_also(q, 10, probes, Tolerance::default(), f, tail, &also, &mut scratch));
                    let y = key(b.search_also(q, 10, probes, Tolerance::default(), f, tail, &also, &mut scratch));
                    assert_eq!(x, y, "records and sections differ at {probes} lists, share {tail}, filter {} ({d} dimensions)", f.is_some());
                }
            }
        }
        // folded, each with the added rows: both into records, the same bytes
        let fold = |s: &Segment| {
            let extra = calipers::Extra::new(s, n - built, |i| added(&encoded[i], ids[built + i]));
            let f = s.fold(None, &[(&extra, None)]);
            // (into words: a segment with read checks is written aligned to 8)
            let mut words = vec![0u64; f.len().div_ceil(8)];
            // SAFETY: the words' bytes, as many as there are, while the words live.
            let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), f.len()) };
            f.write(bytes).unwrap();
            bytes.to_vec()
        };
        // (a fold keeps its segment's read checks: those of records without them and of sections are
        // the same bytes, and the fold of records with them keeps them)
        let (fa, fb, fc) = (fold(&a), fold(&b), fold(&c));
        assert!(fc == fb, "a fold of records and one of sections differ ({d} dimensions)");
        assert!(fa[..8] == *b"PROVEN09" && fb[..8] == *b"PROVEN08", "a fold keeps the read checks it had");
        for bytes in [&fa, &fb] {
            let folded = aligned(bytes);
            let f = segment(&folded);
            assert!(f.records().is_some() && Segment::row_sections(bytes).iter().any(|s| s.0 == "codes0") && f.rows() == n, "a fold keeps records, and the first level again in sections of its own");
            assert_eq!(f.check_kind(), if bytes == &fa { a.check_kind() } else { calipers::CheckKind::None });
        }
        let (folded_a, folded_b) = (aligned(&fa), aligned(&fb));
        let (f, g) = (segment(&folded_a), segment(&folded_b));
        for q in rows.chunks_exact(d).step_by(691) {
            let x = key(f.search(q, 10, f.lists() / 4, Tolerance::default(), None, &mut scratch));
            assert!(scratch.damage().is_none());
            let y = key(g.search(q, 10, g.lists() / 4, Tolerance::default(), None, &mut scratch));
            assert_eq!(x, y, "folds with and without read checks answer the same ({d} dimensions)");
        }
    }
}

