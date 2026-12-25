//! encodebench SEGMENT VECTORS [rows] [rounds] [batch]: the time `Segment::encode` takes to file one
//! row (or `Segment::encode_many`, `batch` rows at a time, where `batch` is above 1).
//!
//! SEGMENT is a segment's bytes (a host's cache file of one, say); VECTORS little-endian f32 rows
//! of its dimension, of which `rows` (20,000 by default) spread over the file are encoded once a
//! round. Prints each round's mean in µs a row and a hash of the lists the rows were filed under
//! (the same hash from two versions of the kernel: the same lists). The machine's speed drifts:
//! to compare two versions, run each in turn, several times.
use calipers::Segment;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (rows, rounds) = (a.get(2).map_or(20_000, |s| s.parse().unwrap()), a.get(3).map_or(5, |s| s.parse().unwrap()));
    let batch: usize = a.get(4).map_or(1, |s| s.parse().unwrap());
    let bytes = std::fs::read(&a[0]).unwrap();
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: the words hold at least bytes.len() bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    drop(bytes);
    // SAFETY: the words' bytes, 8-aligned.
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    let d = seg.dims();
    let mut f = std::fs::File::open(&a[1]).unwrap();
    let total = f.metadata().unwrap().len() as usize / (4 * d);
    let vectors: Vec<Vec<f32>> = (0..rows)
        .map(|i| {
            let mut b = vec![0u8; 4 * d];
            f.seek(SeekFrom::Start((i * total / rows * 4 * d) as u64)).unwrap();
            f.read_exact(&mut b).unwrap();
            b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        })
        .collect();
    eprintln!("{} rows of {d} dimensions in {} lists; encoding {rows} of {total}", seg.rows(), seg.lists());
    for round in 0..rounds {
        let t = Instant::now();
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        if batch <= 1 {
            for v in &vectors {
                let e = seg.encode(v).unwrap();
                hash = (hash ^ e.list as u64).wrapping_mul(0x0100_0000_01b3);
            }
        } else {
            for group in vectors.chunks(batch) {
                let refs: Vec<&[f32]> = group.iter().map(|v| &v[..]).collect();
                for e in seg.encode_many(&refs) {
                    hash = (hash ^ e.unwrap().list as u64).wrapping_mul(0x0100_0000_01b3);
                }
            }
        }
        println!("round {round}: {:.1} us a row, lists hash {hash:016x}", t.elapsed().as_secs_f64() / rows as f64 * 1e6);
    }
}
