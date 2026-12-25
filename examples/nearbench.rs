//! Times `nearest_rows` on the first N rows of a file of f32 rows: 200 rows as queries, cosine,
//! with a filter that keeps one row in 100 (as pg_calipers's measurement of recall does).
//!
//! Usage: nearbench FILE DIMS N

use calipers::{nearest_rows, Metric, Rows};
use std::io::Read;
use std::time::Instant;

struct Flat {
    v: Vec<f32>,
    d: usize,
}

impl Rows for Flat {
    fn len(&self) -> usize {
        self.v.len() / self.d
    }
    fn dim(&self) -> usize {
        self.d
    }
    fn row(&self, r: usize, out: &mut [f32]) {
        out.copy_from_slice(&self.v[r * self.d..][..self.d]);
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (path, d, n) = (&a[1], a[2].parse::<usize>().unwrap(), a[3].parse::<usize>().unwrap());
    let mut raw = vec![0u8; n * d * 4];
    std::fs::File::open(path).unwrap().read_exact(&mut raw).unwrap();
    let v: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    drop(raw);
    let rows = Flat { v, d };
    let queries: Vec<usize> = (0..n).step_by(n / 200).take(200).collect();
    let mut keep = vec![0u64; n.div_ceil(64)];
    (0..n).filter(|r| r.wrapping_mul(0x9e37_79b9) % 100 == 0).for_each(|r| keep[r / 64] |= 1 << (r % 64));
    for filter in [None, Some(&keep[..])] {
        let t = Instant::now();
        let (all, kept) = nearest_rows(&rows, &queries, 10, Metric::Cosine, filter, None).unwrap();
        let hash = all.iter().chain(&kept).flatten().fold(0xcbf2_9ce4_8422_2325u64, |h, &r| (h ^ r as u64).wrapping_mul(0x0100_0000_01b3));
        println!("rows {n}  filter {}  {:.2} s  fnv {hash:016x}", filter.is_some(), t.elapsed().as_secs_f64());
    }
}
