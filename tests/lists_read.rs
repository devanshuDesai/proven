//! `Scratch::lists_read`: the lists a search of some of them read. Rows added to any other list
//! (one that holds built rows, with rows no farther from the mean than the built rows) change
//! nothing it returns, bit for bit; a row added to a list it read can. A database host locks those
//! lists under serializable transactions in place of the whole index.

use proven::{build, Added, BuildOptions, Encoded, Extra, Metric, Scratch, Segment, Tolerance};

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
        let encoded: Vec<Encoded> = rows[n * d..(n + added) * d].chunks_exact(d).map(|v| seg.encode(v).unwrap()).collect();
        // rows added before the searches (half of them), and candidates for rows added after
        let (before, after) = encoded.split_at(added / 2);
        let first: Vec<(u64, &Encoded)> = before.iter().enumerate().map(|(i, e)| ((n + i) as u64, e)).collect();
        let x1 = extra(&seg, &first);
        let mut scratch = Scratch::default();
        let (mut searches, mut moved_in) = (0, 0);
        for (qi, q) in rows[(n + added) * d..].chunks_exact(d).enumerate() {
            for probes in [4, 16, 64] {
                for tail in [0.5, 1.0] {
                    let tol = Tolerance::default();
                    let hits = seg.search_also(q, 10, probes, tol, None, tail, &[(&x1, None)], &mut scratch);
                    let read: Vec<u32> = scratch.lists_read().expect("a search of some lists names them").to_vec();
                    let mut set = vec![false; lists];
                    read.iter().for_each(|&l| set[l as usize] = true);
                    assert!(read.len() >= probes && read.len() < lists, "{metric:?} query {qi}: {} lists read for {probes}", read.len());
                    assert!(read.iter().all(|&l| holds(l as usize)), "{metric:?}: only lists with rows are read");
                    // rows added to lists it did not read, that hold rows, no farther out than the built rows
                    let later: Vec<(u64, &Encoded)> = after
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| !set[e.list as usize] && holds(e.list as usize) && e.norm as f64 <= seg.bmax())
                        .map(|(i, e)| ((n + added / 2 + i) as u64, e))
                        .collect();
                    assert!(later.len() > after.len() / 2, "{metric:?}: {} of {} rows go elsewhere", later.len(), after.len());
                    let x2 = extra(&seg, &later);
                    let again = seg.search_also(q, 10, probes, tol, None, tail, &[(&x1, None), (&x2, None)], &mut scratch);
                    assert_eq!(again, hits, "{metric:?} query {qi}, {probes} lists, tail {tail}: rows added elsewhere changed the search");
                    assert_eq!(scratch.lists_read(), Some(&read[..]), "{metric:?}: the same lists read");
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
        // Every list, a radius, or a filter: no list named.
        let q = &rows[(n + added) * d..][..d];
        seg.search_also(q, 10, 0, Tolerance::default(), None, 1.0, &[(&x1, None)], &mut scratch);
        assert_eq!(scratch.lists_read(), None, "every list");
        seg.search_also(q, 10, lists, Tolerance::default(), None, 0.5, &[(&x1, None)], &mut scratch);
        assert_eq!(scratch.lists_read(), None, "as many lists as there are");
        let all = vec![u64::MAX; n.div_ceil(64)];
        seg.search_also(q, 10, 16, Tolerance::default(), Some(&all), 0.5, &[(&x1, None)], &mut scratch);
        assert_eq!(scratch.lists_read(), None, "a filter");
        seg.within_also(q, 0.5, Tolerance::default(), None, &[(&x1, None)], &mut scratch);
        assert_eq!(scratch.lists_read(), None, "a radius");
    }
}
