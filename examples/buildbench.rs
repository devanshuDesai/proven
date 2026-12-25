//! Times a build of the first N rows of a file of f32 rows (cosine, the default options), and
//! prints an FNV-1a hash of the segment's bytes, so that two commits can be checked to build the
//! same bytes.
//!
//! Usage: buildbench FILE DIMS N [OUT]   (OUT: also write the segment there; WINDOW=bytes sets
//! `BuildOptions::window`)

use calipers::{build, BuildOptions, Metric};
use std::io::Read;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (path, d, n) = (&a[1], a[2].parse::<usize>().unwrap(), a[3].parse::<usize>().unwrap());
    let mut raw = vec![0u8; n * d * 4];
    std::fs::File::open(path).unwrap().read_exact(&mut raw).unwrap();
    let v: Vec<f32> = raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    drop(raw);
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    o.metric = Metric::Cosine;
    o.window = std::env::var("WINDOW").map_or(0, |w| w.parse().unwrap());
    let t = Instant::now();
    let seg = build(&v, d, &ids, &o).unwrap();
    let s = t.elapsed().as_secs_f64();
    let hash = seg.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3));
    println!("rows {n}  build {s:.2} s  bytes {}  fnv {hash:016x}", seg.len());
    if let Some(out) = a.get(4) {
        std::fs::write(out, &seg).unwrap();
    }
}
