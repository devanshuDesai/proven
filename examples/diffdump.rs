//! Review harness: builds a few segments once (`build DIR`), then dumps every search's ids and
//! bound bits (`dump DIR OUT`), so that two commits of the kernel can be compared on the same
//! bytes. Uses only the API both d20f1ff and d2bda55 have (an f64 tail).
//!
//! Each line of OUT: `<segment> <call> <params> | id:lowerbits:upperbits ...`. Lines whose call
//! is `exact` must be identical between commits; `partial` (tail 1, some lists) may differ only on
//! segments with empty lists; `approx` (tail < 1) is expected to differ.

use calipers::{build, BuildOptions, Extra, Metric, Scratch, Segment, Tolerance};
use std::io::Write;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

fn data(n: usize, d: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut r = Rng(seed);
    let centres: Vec<f32> = (0..20 * d).map(|_| r.next()).collect();
    (0..n).flat_map(|i| { let c = (i * 7) % 20; (0..d).map(move |j| (c, j)) }).map(|(c, j)| scale * (centres[c * d + j] + r.next() / (1.0 + j as f32 * 0.2))).collect()
}

/// (name, rows, d, options)
fn sets() -> Vec<(&'static str, Vec<f32>, usize, BuildOptions)> {
    let mut out = Vec::new();
    let mut o = BuildOptions::default();
    o.sketch = Some(64);
    out.push(("l2", data(8000, 64, 3, 1.0), 64, o));
    let mut o = BuildOptions::default();
    (o.metric, o.copies, o.lists) = (Metric::Cosine, 0.1, 100);
    out.push(("cos-copies", data(8000, 96, 5, 1.0), 96, o));
    let mut o = BuildOptions::default();
    o.levels = vec![32, 32, 64, 64, 16];
    out.push(("levels", data(5000, 200, 7, 30.0), 200, o));
    // a few points repeated: most of 64 lists are left empty
    let (d, clusters) = (32, 6);
    let mut r = Rng(71);
    let centres: Vec<f32> = (0..clusters * d).map(|_| r.next()).collect();
    let rows: Vec<f32> = (0..3000).flat_map(|i| centres[(i % clusters) * d..][..d].to_vec()).collect();
    let mut o = BuildOptions::default();
    o.lists = 64;
    out.push(("empty", rows.clone(), d, o));
    let mut o = BuildOptions::default();
    (o.lists, o.copies, o.metric) = (64, 0.2, Metric::Cosine);
    out.push(("empty-copies", rows, d, o));
    out
}

fn aligned(bytes: &[u8]) -> Vec<u64> {
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    words
}

fn line(hits: &[calipers::Hit]) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    hits.iter().for_each(|x| (x.id, x.lower.to_bits(), x.upper.to_bits()).hash(&mut h));
    let head: Vec<String> = hits.iter().take(12).map(|h| format!("{}:{:x}:{:x}", h.id, h.lower.to_bits(), h.upper.to_bits())).collect();
    if std::env::var_os("FULL").is_some() {
        return hits.iter().map(|h| format!("{}:{:x}:{:x}", h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>().join(" ");
    }
    format!("{} {:016x} {}", hits.len(), h.finish(), head.join(" "))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let dir = std::path::Path::new(&args[2]);
    match args[1].as_str() {
        "build" => {
            std::fs::create_dir_all(dir).unwrap();
            for (name, rows, d, o) in sets() {
                let ids: Vec<u64> = (0..(rows.len() / d) as u64).map(|i| i * 3 + 1).collect();
                std::fs::write(dir.join(format!("{name}.seg")), build(&rows, d, &ids, &o).unwrap()).unwrap();
                std::fs::write(dir.join(format!("{name}.rows")), rows.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            }
        }
        "dump" => {
            let mut out = std::io::BufWriter::new(std::fs::File::create(&args[3]).unwrap());
            for (name, _, d, _) in sets() {
                if std::env::var("SEG").is_ok_and(|s| s != name) {
                    continue;
                }
                let words = aligned(&std::fs::read(dir.join(format!("{name}.seg"))).unwrap());
                let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
                let rows: Vec<f32> = std::fs::read(dir.join(format!("{name}.rows"))).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                let (n, lists) = (seg.rows(), seg.lists());
                let mut r = Rng(0x5eed ^ d as u64);
                // queries: rows nudged, fresh points, and points far away
                let mut queries: Vec<Vec<f32>> = (0..12).map(|i| rows[(i * 397 % n) * d..][..d].iter().map(|&x| x + 0.01 * r.next()).collect()).collect();
                queries.extend((0..6).map(|_| (0..d).map(|_| r.next()).collect::<Vec<f32>>()));
                queries.extend((0..6).map(|_| (0..d).map(|_| 40.0 * r.next()).collect::<Vec<f32>>()));
                let half: Vec<u64> = (0..n.div_ceil(64)).map(|_| ((r.next().to_bits() as u64) << 32) | r.next().to_bits() as u64).collect();
                let sparse: Vec<u64> = (0..n.div_ceil(64)).map(|i| if i % 3 == 0 { 1u64 << (i % 64) } else { 0 }).collect();
                // rows added since: some like the data, some far (filed under whatever list is nearest)
                let mut more: Vec<Vec<f32>> = (0..300).map(|i| rows[(i * 131 % n) * d..][..d].iter().map(|&x| x + 0.3 * r.next()).collect()).collect();
                more.extend((0..40).map(|_| (0..d).map(|_| 40.0 * r.next()).collect::<Vec<f32>>()));
                let enc: Vec<calipers::Encoded> = more.iter().map(|v| seg.encode(v).unwrap()).collect();
                let extra = Extra::new(&seg, enc.len(), |i| calipers::Added { id: 1_000_000 + i as u64, list: enc[i].list, norm: enc[i].norm, codes: &enc[i].codes, numbers: &enc[i].numbers, sketch: &enc[i].sketch, sketch_numbers: enc[i].sketch_numbers });
                let extra_bits: Vec<u64> = (0..enc.len().div_ceil(64)).map(|i| 0x5555_5555_5555_5555u64.rotate_left(i as u32)).collect();
                let tols = [Tolerance::default(), Tolerance { relative: 0.0, absolute: 4.0 * (d as f64 + 8.0) / (1u64 << 24) as f64 }];
                let mut s = Scratch::default();
                for (qi, q) in queries.iter().enumerate() {
                    for (ti, &tol) in tols.iter().enumerate() {
                        for k in [1usize, 10, 50, n + 5].into_iter().filter(|&k| if std::env::var_os("BIG").is_some() { k > n } else { k <= 50 || std::env::var_os("FULL").is_none() }) {
                            for (fi, inc) in [None, Some(&half[..]), Some(&sparse[..])].into_iter().enumerate() {
                                for probes in [0usize, lists, lists + 3, lists - 1, 1, 4, lists / 3] {
                                    let call = if probes == 0 || probes >= lists { "exact" } else { "partial" };
                                    let h = seg.search(q, k, probes, tol, inc, &mut s);
                                    writeln!(out, "{name} {call} search q{qi} t{ti} k{k} f{fi} p{probes} | {}", line(&h)).unwrap();
                                    let h = seg.search_with(q, k, probes, tol, inc, f64::NAN, &mut s);
                                    writeln!(out, "{name} {call} nan q{qi} t{ti} k{k} f{fi} p{probes} | {}", line(&h)).unwrap();
                                    let h = seg.search_with(q, k, probes, tol, inc, 1.7, &mut s);
                                    writeln!(out, "{name} {call} above q{qi} t{ti} k{k} f{fi} p{probes} | {}", line(&h)).unwrap();
                                    for (ai, bits) in [None, Some(&extra_bits[..])].into_iter().enumerate() {
                                        let h = seg.search_also(q, k, probes, tol, inc, 1.0, &[(&extra, bits)], &mut s);
                                        writeln!(out, "{name} {call} also{ai} q{qi} t{ti} k{k} f{fi} p{probes} | {}", line(&h)).unwrap();
                                    }
                                    if k == 10 && ti == 0 {
                                        for tail in [0.5, 0.0, 0.9] {
                                            let h = seg.search_with(q, k, probes, tol, inc, tail, &mut s);
                                            writeln!(out, "{name} approx tail{tail} q{qi} k{k} f{fi} p{probes} | {}", line(&h)).unwrap();
                                        }
                                    }
                                }
                            }
                        }
                        // by radius: the 30th row's exact distance, roughly
                        let mut ds: Vec<f64> = rows.chunks_exact(d).map(|x| x.iter().zip(q).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum()).collect();
                        ds.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        for radius in [ds[0], ds[29.min(n - 1)], ds[n / 2]] {
                            let h = seg.within(q, radius, tol, None, &mut s);
                            writeln!(out, "{name} exact within q{qi} t{ti} r{radius} | {}", line(&h)).unwrap();
                            let h = seg.within_also(q, radius, tol, Some(&half), &[(&extra, Some(&extra_bits))], &mut s);
                            writeln!(out, "{name} exact within_also q{qi} t{ti} r{radius} | {}", line(&h)).unwrap();
                        }
                    }
                }
            }
        }
        "stats" => {
            // rows read and returned by tail-0.5 searches, and short results, per segment and lists
            for (name, _, d, _) in sets() {
                let words = aligned(&std::fs::read(dir.join(format!("{name}.seg"))).unwrap());
                let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), words.len() * 8) }).unwrap();
                let rows: Vec<f32> = std::fs::read(dir.join(format!("{name}.rows"))).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                let n = seg.rows();
                let mut r = Rng(0x77 ^ d as u64);
                let mut queries: Vec<Vec<f32>> = (0..60).map(|i| rows[(i * 397 % n) * d..][..d].iter().map(|&x| x + 0.05 * r.next()).collect()).collect();
                queries.extend((0..40).map(|_| (0..d).map(|_| 50.0 * r.next()).collect::<Vec<f32>>()));
                for probes in [1usize, 2, 5, seg.lists() / 8, seg.lists() / 2] {
                    let mut s = Scratch::default();
                    let (mut handed, mut short, mut bounded) = (0, 0, 0);
                    for q in &queries {
                        let h = seg.search_with(q, 10, probes, Tolerance::default(), None, 0.5, &mut s);
                        handed += h.len();
                        let b = h.iter().filter(|h| h.upper.is_finite()).count();
                        bounded += b;
                        short += (b < 10) as usize;
                    }
                    println!("{name} p{probes}: handed {handed} bounded {bounded} short {short} swept {} passed {} outlasted {} finished {}", s.swept, s.passed, s.outlasted, s.finished);
                }
            }
        }
        _ => panic!("build DIR | dump DIR OUT | stats DIR"),
    }
}
