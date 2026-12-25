//! probe <dir> <query row> <k> <probes> [keep] [tail] [hedge]: the hits of one search with true distances
use calipers::{build, BuildOptions, Scratch, Segment, Tail, Tolerance};
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&a[1]);
    let meta = std::fs::read_to_string(dir.join("meta.json")).unwrap();
    let d: usize = meta.split("\"d\": ").nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap();
    let b = std::fs::read(dir.join("base.f32")).unwrap();
    let rows: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = rows.len() / d;
    let (q, k, probes): (usize, usize, usize) = (a[2].parse().unwrap(), a[3].parse().unwrap(), a[4].parse().unwrap());
    let keep: f64 = a.get(5).map_or(1.0, |s| s.parse().unwrap());
    let tail: f64 = a.get(6).map_or(0.5, |s| s.parse().unwrap());
    let hedge: f64 = a.get(7).map_or(0.4, |s| s.parse().unwrap());
    let seed = 1u64;
    let hash = |r: u64| { let mut x = r.wrapping_add(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15)); x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9); x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb); x ^ (x >> 31) };
    let kept: Vec<bool> = (0..n as u64).map(|r| keep >= 1.0 || (hash(r) as f64 / u64::MAX as f64) < keep).collect();
    let mut bits = vec![0u64; n.div_ceil(64)];
    let ids: Vec<u64> = (0..n as u64).collect();
    let bytes = build(&rows, d, &ids, &BuildOptions::default()).unwrap();
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
    for (p, &id) in seg.ids().iter().enumerate() { if kept[id as usize] { bits[p / 64] |= 1 << (p % 64) } }
    let query = &rows[q * d..][..d];
    let dist = |r: usize| rows[r * d..][..d].iter().zip(query).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum::<f64>();
    let mut t: Vec<(f64, usize)> = (0..n).filter(|&r| r != q && kept[r]).map(|r| (dist(r), r)).collect();
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("truth: {:?}", &t[..k.min(t.len())].iter().map(|&(x, r)| format!("{r}:{x:.4}")).collect::<Vec<_>>());
    let mut s = Scratch::default();
    let hits = seg.search_with(query, k + 1, probes, Tolerance::default(), Some(&bits), Tail { share: tail, hedge, half_basis: true, short_basis: false }, &mut s);
    for h in &hits { println!("hit {} {:.4}..{:.4} true {:.4} kept {} bit {}", h.id, h.lower, h.upper, dist(h.id as usize), kept[h.id as usize], kept[h.id as usize] as u8); }
}
