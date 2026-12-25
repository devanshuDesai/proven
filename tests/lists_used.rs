//! `Scratch::lists_used`: the lists a search of some of them read, and those it passed over as
//! empty. Rows added to any other list, no farther from the mean than the segment's rows, change
//! nothing it returns, bit for bit; a row added to a list it read can. A database host locks those
//! lists under serializable transactions in place of the whole index.

use calipers::{build, Added, BuildOptions, Encoded, Extra, Metric, Scratch, Segment, Tolerance};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// Rows in 200 clusters with a decaying spectrum.
fn data(n: usize, d: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    let centres: Vec<f32> = (0..200 * d).map(|_| r.next()).collect();
    (0..n).flat_map(|i| { let c = (i * 7919) % 200; (0..d).map(move |j| (c, j)) }).map(|(c, j)| centres[c * d + j] + 0.4 * r.next() / (1.0 + j as f32 * 0.1)).collect()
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

fn extra(seg: &Segment, rows: &[(u64, &Encoded)]) -> Extra {
    Extra::new(seg, rows.len(), |i| {
        let (id, e) = rows[i];
        Added { id, list: e.list, norm: e.norm, codes: &e.codes, numbers: &e.numbers, sketch: &e.sketch, sketch_numbers: e.sketch_numbers }
    })
}

#[test]
fn rows_added_to_lists_a_search_did_not_read_change_nothing() {
    for metric in [Metric::L2, Metric::Cosine] {
        // 1,200 lists: past the build's flat k-means, so lists near each other are numbered together
        let (n, added, d) = (12_000, 6_000, 64);
        let rows = data(n + added + 40, d, 0x9e37_79b9_7f4a_7c15);
        let ids: Vec<u64> = (0..(n + added) as u64).collect();
        let mut options = BuildOptions::default();
        (options.lists, options.metric) = (1200, metric);
        let words = aligned(&build(&rows[..n * d], d, &ids[..n], &options).unwrap());
        let seg = segment(&words);
        let (off, lists) = (seg.off(), seg.lists());
        let holds = |l: usize| off[l + 1] > off[l];
        // The rows added: from the data, and every 15th one made to land in a list that holds no
        // built row (midway between rows of two clusters), so that some lists hold added rows only.
        let mut vecs: Vec<f32> = rows[n * d..(n + added) * d].to_vec();
        let midway = (0..n - 1).map(|i| (0..d).map(|j| (rows[i * d + j] + rows[(i + 1) * d + j]) / 2.0).collect::<Vec<f32>>());
        let made: Vec<Vec<f32>> = midway.filter(|v| seg.encode(v).is_some_and(|e| !holds(e.list as usize) && e.norm as f64 <= seg.bmax())).take(added / 15).collect();
        assert!(made.len() >= 40, "{metric:?}: {} rows made for empty lists", made.len());
        made.iter().enumerate().for_each(|(k, v)| vecs[15 * k * d..][..d].copy_from_slice(v));
        let encoded: Vec<Encoded> = vecs.chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect();
        // rows added before the searches (half of them), and candidates for rows added after
        let (before, after) = encoded.split_at(added / 2);
        let first: Vec<(u64, &Encoded)> = before.iter().enumerate().map(|(i, e)| ((n + i) as u64, e)).collect();
        let x1 = extra(&seg, &first);
        let mut scratch = Scratch::default();
        // the lists that hold no row, built or added: passed over by every search of some lists
        let mut added_to = vec![false; lists];
        before.iter().for_each(|e| added_to[e.list as usize] = true);
        let empty: Vec<u32> = (0..lists as u32).filter(|&l| !holds(l as usize) && !added_to[l as usize]).collect();
        let (mut searches, mut moved_in, mut grown) = (0, 0, 0);
        for (qi, q) in rows[(n + added) * d..].chunks_exact(d).enumerate() {
            for probes in [4, 16, 64] {
                for tail in [0.5, 1.0] {
                    let tol = Tolerance::default();
                    let hits = seg.search_also(q, 10, probes, tol, None, tail, &[(&x1, None)], &mut scratch);
                    let used: Vec<u32> = scratch.lists_used().expect("a search of some lists names them").to_vec();
                    let mut set = vec![false; lists];
                    used.iter().for_each(|&l| set[l as usize] = true);
                    let read = used.len() - empty.len();
                    assert!(read >= probes && used.len() < lists, "{metric:?} query {qi}: {read} lists read for {probes}");
                    assert!(used[..read].iter().all(|&l| !empty.contains(&l)) && used[read..] == empty[..], "{metric:?}: the lists read, then every empty one");
                    // rows added to lists it did not use (some of which hold only added rows), no
                    // farther out than the segment's rows
                    let later: Vec<(u64, &Encoded)> = after
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| !set[e.list as usize] && e.norm as f64 <= seg.bmax())
                        .map(|(i, e)| ((n + added / 2 + i) as u64, e))
                        .collect();
                    grown += later.iter().filter(|(_, e)| !holds(e.list as usize)).count();
                    assert!(later.len() > after.len() / 2, "{metric:?}: {} of {} rows go elsewhere", later.len(), after.len());
                    let x2 = extra(&seg, &later);
                    let again = seg.search_also(q, 10, probes, tol, None, tail, &[(&x1, None), (&x2, None)], &mut scratch);
                    assert_eq!(again, hits, "{metric:?} query {qi}, {probes} lists, tail {tail}: rows added elsewhere changed the search");
                    assert_eq!(scratch.lists_used(), Some(&used[..]), "{metric:?}: the same lists used");
                    // the query itself, added: its list is read, and the search returns it first
                    let own = seg.encode(q).unwrap();
                    if set[own.list as usize] {
                        moved_in += 1;
                        let x3 = extra(&seg, &[(u64::MAX, &own)]);
                        let found = seg.search_also(q, 10, probes, tol, None, tail, &[(&x1, None), (&x3, None)], &mut scratch);
                        assert!(found.iter().any(|h| h.id == u64::MAX), "{metric:?}: a row added to a list read is found");
                    }
                    searches += 1;
                }
            }
        }
        assert!(moved_in * 10 >= searches * 9, "{metric:?}: the query's own list was read in {moved_in} of {searches} searches");
        assert!(!empty.is_empty() && grown > 0, "{metric:?}: {} empty lists; {grown} rows added to lists with added rows only", empty.len());
        // A row added to an empty list moves the list among the nearest: a search for the row reads
        // the list and finds it, where the same search without it passed the list over (which is
        // why a host locks the empty lists too).
        let (i, lone) = after.iter().enumerate().find(|(_, e)| empty.contains(&e.list)).expect("a row bound for an empty list");
        let q = &vecs[(added / 2 + i) * d..][..d];
        seg.search_also(q, 10, 4, Tolerance::default(), None, 0.5, &[(&x1, None)], &mut scratch);
        let used = scratch.lists_used().unwrap().to_vec();
        let read = used.len() - empty.len();
        assert!(!used[..read].contains(&lone.list) && used[read..].contains(&lone.list), "{metric:?}: the row's list passed over as empty");
        let x4 = extra(&seg, &[(u64::MAX, lone)]);
        let found = seg.search_also(q, 10, 4, Tolerance::default(), None, 0.5, &[(&x1, None), (&x4, None)], &mut scratch);
        assert_eq!(found.first().map(|h| h.id), Some(u64::MAX), "{metric:?}: the row in its once empty list is found first");
        // A filter that keeps at least one row in eight reads lists as a search with none does, and
        // names them (a host's mask of the rows vacuum removed is such a filter); a sparser one reads
        // rows, not lists, and names none.
        seg.search_also(q, 10, 16, Tolerance::default(), None, 0.5, &[(&x1, None)], &mut scratch);
        let unfiltered = scratch.lists_used().map(<[u32]>::to_vec);
        let all = vec![u64::MAX; n.div_ceil(64)];
        seg.search_also(q, 10, 16, Tolerance::default(), Some(&all), 0.5, &[(&x1, None)], &mut scratch);
        assert!(unfiltered.is_some() && scratch.lists_used().map(<[u32]>::to_vec) == unfiltered, "{metric:?}: a filter that keeps every row names the lists a search with none does");
        let few: Vec<u64> = (0..n.div_ceil(64)).map(|w| (w % 16 == 0) as u64).collect();
        seg.search_also(q, 10, 16, Tolerance::default(), Some(&few), 0.5, &[(&x1, None)], &mut scratch);
        assert_eq!(scratch.lists_used(), None, "a sparse filter");
        // Every list, or a radius: no list named.
        seg.search_also(q, 10, 0, Tolerance::default(), None, 1.0, &[(&x1, None)], &mut scratch);
        assert_eq!(scratch.lists_used(), None, "every list");
        seg.search_also(q, 10, lists, Tolerance::default(), None, 0.5, &[(&x1, None)], &mut scratch);
        assert_eq!(scratch.lists_used(), None, "as many lists as there are");
        seg.within_also(q, 0.5, Tolerance::default(), None, &[(&x1, None)], &mut scratch);
        assert_eq!(scratch.lists_used(), None, "a radius");
    }
}
