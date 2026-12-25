//! pg_calipers's measure_recall on check.sql's calipers_hedge rows: recall of a search of 1..64 lists, per (share:hedge) argument.
//! Usage: cargo run --release --example recallhedge -- 0.5:0.25 0.5:1
use calipers::{build, BuildOptions, Scratch, Segment, Tail, Tolerance};
fn main() {
    let (n, d) = (6000usize, 16usize);
    let rows: Vec<f32> = (1..=n).flat_map(|i| (1..=d).map(move |j| ((i as f64 * 0.53 + j as f64 * 0.9).sin() + (i % 13) as f64 * 0.25 * (j as f64 * 1.3).cos()) as f32)).collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    let bytes = build(&rows, d, &ids, &BuildOptions::default()).unwrap();
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    let dist = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>();
    let mut s = Scratch::default();
    let tails: Vec<(f64, f64)> = std::env::args().skip(1).map(|a| { let (t, h) = a.split_once(':').unwrap(); (t.parse().unwrap(), h.parse().unwrap()) }).collect();
    let mut nearest = |q: usize, probes: usize, tail: (f64, f64), s: &mut Scratch| -> Vec<u64> {
        let query = &rows[q * d..][..d];
        let mut scored: Vec<(f64, u64)> = seg.search_with(query, 11, probes, Tolerance::default(), None, Tail { share: tail.0, hedge: tail.1, half_basis: true, short_basis: false }, s).iter().filter(|h| h.id != q as u64).map(|h| (dist(&rows[h.id as usize * d..][..d], query), h.id)).collect();
        scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
        scored.truncate(10);
        scored.into_iter().map(|x| x.1).collect()
    };
    let ladder: Vec<usize> = (0..16).map(|i| 1usize << i).take_while(|&p| p < seg.lists()).collect();
    println!("lists {}", seg.lists());
    for &tail in &tails {
        let mut found = vec![0usize; ladder.len()];
        let mut asked = 0;
        for q in (0..n).step_by(n / 200).take(200) {
            let truth = nearest(q, 0, (1.0, 0.25), &mut s);
            asked += truth.len();
            for (i, &p) in ladder.iter().enumerate() {
                found[i] += nearest(q, p, tail, &mut s).iter().filter(|id| truth.contains(id)).count();
            }
        }
        println!("tail {tail:?}: {:?}", ladder.iter().zip(&found).map(|(p, f)| format!("{p}:{:.4}", *f as f64 / asked as f64)).collect::<Vec<_>>());
    }
}
