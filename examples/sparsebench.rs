//! sparsebench [rows] [dims] [queries] [rounds]: the time of a search under a sparse filter.
//!
//! Builds a segment of synthetic rows (clustered, with a decaying spectrum, as embeddings are;
//! 1,000,000 rows of 768 dimensions by default: 12 minutes on four busy cores, where 200,000 rows
//! took 13 s), then times searches for the 10 nearest under filters that keep one row in 1,000 and
//! one in 10,000: of every list (a proof), of an eighth of them and of 64 (each at a share of 0.5),
//! query by query. The machine's speed drifts, so the queries go round by round and the medians
//! are of every query of every round. (To compare two versions of the kernel, run each in turn,
//! several times.)
use calipers::{build, BuildOptions, Scratch, Segment, Tolerance};
use std::time::Instant;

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

fn quantile(x: &mut [f64], q: f64) -> f64 {
    x.sort_by(|a, b| a.partial_cmp(b).unwrap());
    x[((x.len() - 1) as f64 * q) as usize]
}

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let (n, d, nq, rounds) = (a.first().copied().unwrap_or(1_000_000), a.get(1).copied().unwrap_or(768), a.get(2).copied().unwrap_or(200), a.get(3).copied().unwrap_or(5));
    let clusters = 1000;
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let fall = |j: usize| 1.0 / (1.0 + j as f32 * 0.02);
    let centres: Vec<f32> = (0..clusters * d).map(|i| r.next() * fall(i % d)).collect();
    let t = Instant::now();
    let rows: Vec<f32> = (0..n * d).map(|i| centres[(i / d * 7919) % clusters * d + i % d] + 0.3 * r.next() * fall(i % d)).collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    let bytes = build(&rows, d, &ids, &BuildOptions::default()).unwrap();
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: the words hold at least bytes.len() bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    drop(bytes);
    // SAFETY: the words' bytes, 8-aligned.
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    eprintln!("{n} rows of {d} dimensions in {} lists, built in {:.0} s", seg.lists(), t.elapsed().as_secs_f64());
    let queries: Vec<f32> = (0..nq).flat_map(|i| rows[(i * 104_729) % n * d..][..d].to_vec()).map(|x| x + 0.05 * r.next()).collect();
    drop(rows);
    let hash = |id: u64| {
        let x = id.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        (x ^ (x >> 29)).wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 20
    };
    let mut scratch = Scratch::default();
    for one_in in [1_000u64, 10_000] {
        let mut bits = vec![0u64; n.div_ceil(64)];
        seg.ids().iter().enumerate().filter(|(_, &id)| hash(id) % one_in == 0).for_each(|(p, _)| bits[p / 64] |= 1 << (p % 64));
        let kept: usize = bits.iter().map(|w| w.count_ones() as usize).sum();
        for (probes, tail) in [(0, 1.0), (seg.lists() / 8, 0.5), (64, 0.5)] {
            // each query's time in µs, every round
            let mut times = Vec::new();
            for _ in 0..rounds {
                for q in queries.chunks_exact(d) {
                    let t = Instant::now();
                    let hits = seg.search_also(q, 10, probes, Tolerance::default(), Some(&bits), tail, &[], &mut scratch);
                    times.push(t.elapsed().as_secs_f64() * 1e6);
                    std::hint::black_box(hits);
                }
            }
            let (median, slow) = (quantile(&mut times, 0.5), quantile(&mut times, 0.9));
            println!("one row in {one_in:>6} ({kept} kept), {probes:>5} lists, share {tail}: median {median:7.1} µs, 90th percentile {slow:7.1} µs");
        }
    }
}
