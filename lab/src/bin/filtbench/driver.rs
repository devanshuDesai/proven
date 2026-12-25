//! The driver of `filtbench`: searches under filters that keep one row in N (`id % N = 7`, the
//! benchmark's filter), on one segment, with one kernel or several searched in turn in one
//! process (an A/B harness includes this file and `kernel.rs` once per kernel).
//!
//! For each case it first runs every query once on each kernel (not timed): the recall at k of
//! each (against the true k nearest kept rows: the dataset's ground truth with no filter, else
//! found by brute force; the returned rows scored with exact distances, as a host does), and
//! whether each kernel returns the same hits as the first, bit for bit (ids, lower and upper
//! bounds), and the same k rows once scored. Then `--rounds` rounds, each a pass of every query
//! on each kernel, in one order and then the other (A B, B A, ...): per pass the median and the
//! mean of the queries' times, and per round the ratio of each kernel's to the first's.
//!
//! Usage: filtbench <dataset dir> --seg FILE [--nq 500] [--k 10] [--rounds 5] [--tail 0.5]
//!        [--cases 100:0,100:4096,...] [--only NAME] [--truth DIR]
//!
//! `--seg FILE` is read if it exists; else a segment is built as pg_calipers builds one (default
//! options, cosine) and written there. A case is F:P, F the filter (`none`, or N: one row in N
//! kept) and P the lists (0 every list, at a tail of 1, as pg_calipers searches every list; else
//! at `--tail`). `--only NAME` times that kernel alone (for a profiler). `--truth DIR` keeps the
//! brute-force truths there between runs.

use memmap2::Mmap;
use rayon::prelude::*;
use std::{env, fs, fs::File, path::Path};

pub trait Kernel {
    fn lists(&self) -> usize;
    fn ids(&self) -> Vec<u64>;
    /// (µs, hits as (id, lower, upper)): one search, timed by itself.
    fn search(&mut self, q: &[f32], k: usize, probes: usize, tail: f64, bits: Option<&[u64]>) -> (f64, Vec<(u64, f64, f64)>);
    /// Rows swept, passed their sketch, outlasted the first level, finished, so far.
    fn counts(&self) -> [u64; 4];
}

pub type Open = fn(&'static [u8]) -> Box<dyn Kernel>;
pub type Build = fn(&[f32], usize) -> Vec<u8>;

fn floats(m: &[u8]) -> &[f32] {
    // SAFETY: page-aligned (or Vec-allocated) bytes of little-endian f32s.
    unsafe { std::slice::from_raw_parts(m.as_ptr().cast::<f32>(), m.len() / 4) }
}

fn sqdist(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64) * (x as f64 - y as f64)).sum()
}

fn sqdist32(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 16];
    for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) {
        for i in 0..16 {
            let t = x[i] - y[i];
            s[i] += t * t;
        }
    }
    s.iter().sum::<f32>() + a.chunks_exact(16).remainder().iter().zip(b.chunks_exact(16).remainder()).map(|(x, y)| (x - y) * (x - y)).sum::<f32>()
}

fn quantile(v: &[f64], q: f64) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * q).round() as usize]
}

pub fn main(kernels: &[(&str, Open, Build)]) {
    let args: Vec<String> = env::args().collect();
    let opt = |name: &str, default: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.into());
    let dir = Path::new(&args[1]);
    let (k, nq, rounds): (usize, usize, usize) = (opt("--k", "10").parse().unwrap(), opt("--nq", "500").parse().unwrap(), opt("--rounds", "5").parse().unwrap());
    let tail: f64 = opt("--tail", "0.5").parse().unwrap();
    let only = opt("--only", "");
    let meta = fs::read_to_string(dir.join("meta.json")).unwrap();
    let num = |key: &str| -> usize { meta.split(&format!("\"{key}\": ")).nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap() };
    let (n, d, gt_k) = (num("n"), num("d"), num("gt_k"));
    // SAFETY: a read-only map of a file nothing rewrites while the lab runs.
    let base = unsafe { Mmap::map(&File::open(dir.join("base.f32")).unwrap()).unwrap() };
    let (base, queries, gt) = (floats(&base), fs::read(dir.join("queries.f32")).unwrap(), fs::read(dir.join("gt.i32")).unwrap());
    let queries = floats(&queries);
    let gt: Vec<i32> = gt.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
    let nq = nq.min(queries.len() / d);
    let q = |i: usize| &queries[i * d..][..d];

    let seg_path = opt("--seg", "");
    assert!(!seg_path.is_empty(), "--seg FILE");
    if !Path::new(&seg_path).exists() {
        let t = std::time::Instant::now();
        let bytes = (kernels[kernels.len() - 1].2)(base, d);
        fs::write(&seg_path, &bytes).unwrap();
        println!("built {seg_path}: {} bytes in {:.1} s", bytes.len(), t.elapsed().as_secs_f64());
    }
    let bytes = fs::read(&seg_path).unwrap();
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: the words hold the bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), words.as_mut_ptr().cast::<u8>(), bytes.len()) };
    let len = bytes.len();
    drop(bytes);
    let words: &'static [u64] = Vec::leak(words);
    // SAFETY: the words' bytes, as many as the file had.
    let view: &'static [u8] = unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), len) };
    let mut ks: Vec<(String, Box<dyn Kernel>)> = kernels.iter().filter(|(name, ..)| only.is_empty() || *name == only).map(|(name, open, _)| (name.to_string(), open(view))).collect();
    let ids = ks[0].1.ids();
    let lists = ks[0].1.lists();
    println!("segment {seg_path} n={n} d={d} lists={lists} bytes_per_row={:.0} nq={nq} k={k} kernels={:?}", len as f64 / n as f64, ks.iter().map(|k| &k.0).collect::<Vec<_>>());

    let cases: Vec<(Option<u64>, usize)> = opt("--cases", "100:0,100:1024,100:2048,100:4096,none:0,none:1024,10:0,10:4096,1000:0,1000:4096,10000:0")
        .split(',')
        .map(|c| {
            let (f, p) = c.split_once(':').unwrap();
            (if f == "none" { None } else { Some(f.parse().unwrap()) }, p.parse().unwrap())
        })
        .collect();
    let truth_dir = opt("--truth", "");
    let mut truths: Vec<(Option<u64>, Vec<Vec<u64>>)> = Vec::new();
    // the host's part: the returned rows scored, the best k
    let best = |hits: &[(u64, f64, f64)], i: usize| -> Vec<u64> {
        let mut scored: Vec<(f64, u64)> = hits.iter().map(|h| (sqdist(&base[h.0 as usize * d..][..d], q(i)), h.0)).collect();
        scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
        scored.into_iter().take(k).map(|s| s.1).collect()
    };
    for &(every, probes) in &cases {
        // the filter's bits, in the segment's row order: the rows whose id % N is 7
        let bits: Option<Vec<u64>> = every.map(|m| {
            let mut bits = vec![0u64; n.div_ceil(64)];
            ids.iter().enumerate().filter(|(_, &id)| id % m == 7).for_each(|(p, _)| bits[p / 64] |= 1 << (p % 64));
            bits
        });
        let kept = bits.as_ref().map_or(n, |b| b.iter().map(|w| w.count_ones() as usize).sum());
        if !truths.iter().any(|t| t.0 == every) && only.is_empty() {
            let file = Path::new(&truth_dir).join(format!("truth-{}-{nq}-{k}.u64", every.map_or("none".into(), |m| m.to_string())));
            let truth: Vec<Vec<u64>> = match every {
                None => (0..nq).map(|i| gt[i * gt_k..][..k].iter().map(|&r| r as u64).collect()).collect(),
                Some(_) if !truth_dir.is_empty() && file.exists() => fs::read(&file).unwrap().chunks_exact(8 * k).map(|c| c.chunks_exact(8).map(|b| u64::from_le_bytes(b.try_into().unwrap())).collect()).collect(),
                Some(m) => {
                    let rows: Vec<usize> = (0..n).filter(|&r| r as u64 % m == 7).collect();
                    let t: Vec<Vec<u64>> = (0..nq).into_par_iter().map(|i| {
                        // (the nearest 2k in f32, then those in f64)
                        let mut c: Vec<(f32, usize)> = rows.iter().map(|&r| (sqdist32(&base[r * d..][..d], q(i)), r)).collect();
                        let m = (2 * k).min(c.len());
                        if m < c.len() {
                            c.select_nth_unstable_by(m - 1, |a, b| a.partial_cmp(b).unwrap());
                        }
                        let mut c: Vec<(f64, usize)> = c[..m].iter().map(|&(_, r)| (sqdist(&base[r * d..][..d], q(i)), r)).collect();
                        c.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        c.iter().take(k).map(|&(_, r)| r as u64).collect()
                    }).collect();
                    if !truth_dir.is_empty() {
                        fs::write(&file, t.iter().flatten().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                    }
                    t
                }
            };
            truths.push((every, truth));
        }
        let tail = if probes == 0 { 1.0 } else { tail };
        let name = format!("filter={} probes={probes} tail={tail}", every.map_or("none".to_string(), |m| format!("1/{m}")));
        println!("case {name} kept={kept}");
        // Not timed: every query once on each kernel, for recall, sameness, and to warm.
        let mut first: Vec<Vec<(u64, f64, f64)>> = Vec::new();
        for (ki, (kname, kern)) in ks.iter_mut().enumerate() {
            let before = kern.counts();
            let hits: Vec<Vec<(u64, f64, f64)>> = (0..nq).map(|i| kern.search(q(i), k, probes, tail, bits.as_deref()).1).collect();
            let after = kern.counts();
            let per = |j: usize| (after[j] - before[j]) as f64 / nq as f64;
            let mut line = format!("  {kname}: hits={:.1} swept={:.0} passed={:.0} outlasted={:.0} finished={:.1}", hits.iter().map(|h| h.len()).sum::<usize>() as f64 / nq as f64, per(0), per(1), per(2), per(3));
            if let Some((_, truth)) = truths.iter().find(|t| t.0 == every) {
                let found: usize = (0..nq).map(|i| best(&hits[i], i).iter().filter(|id| truth[i].contains(id)).count()).sum();
                line += &format!(" recall={:.4}", found as f64 / (nq * k) as f64);
            }
            if ki == 0 {
                first = hits;
            } else {
                let differ = (0..nq).filter(|&i| hits[i].iter().map(|h| (h.0, h.1.to_bits(), h.2.to_bits())).ne(first[i].iter().map(|h| (h.0, h.1.to_bits(), h.2.to_bits())))).count();
                let differ_rows = (0..nq).filter(|&i| {
                    let (mut a, mut b) = (best(&hits[i], i), best(&first[i], i));
                    a.sort_unstable();
                    b.sort_unstable();
                    a != b
                }).count();
                // (hits that differ only in the closing row: the last, with no upper bound)
                let differ_open = (0..nq).filter(|&i| {
                    let open = |h: &Vec<(u64, f64, f64)>| h.iter().filter(|x| x.2.is_finite()).map(|x| (x.0, x.1.to_bits(), x.2.to_bits())).collect::<Vec<_>>();
                    open(&hits[i]) != open(&first[i])
                }).count();
                line += &format!(" differ_hits={differ}/{nq} differ_bounded_hits={differ_open}/{nq} differ_rows={differ_rows}/{nq}");
            }
            println!("{line}");
        }
        // Timed: rounds of a pass on each kernel, in one order and then the other.
        let nk = ks.len();
        let (mut med, mut mean) = (vec![Vec::new(); nk], vec![Vec::new(); nk]);
        for round in 0..rounds {
            let order: Vec<usize> = if round % 2 == 0 { (0..nk).collect() } else { (0..nk).rev().collect() };
            for &ki in &order {
                let kern = &mut ks[ki].1;
                let times: Vec<f64> = (0..nq).map(|i| {
                    let (us, hits) = kern.search(q(i), k, probes, tail, bits.as_deref());
                    std::hint::black_box(hits);
                    us
                }).collect();
                med[ki].push(quantile(&times, 0.5));
                mean[ki].push(times.iter().sum::<f64>() / nq as f64);
            }
        }
        for ki in 0..nk {
            let lo_hi = |v: &[f64]| (v.iter().cloned().fold(f64::INFINITY, f64::min), v.iter().cloned().fold(0f64, f64::max));
            let ((ml, mh), (al, ah)) = (lo_hi(&med[ki]), lo_hi(&mean[ki]));
            let mut line = format!("  {}: median_us {:.1} ({ml:.1}..{mh:.1}) mean_us {:.1} ({al:.1}..{ah:.1}) passes_median={:?}", ks[ki].0, quantile(&med[ki], 0.5), quantile(&mean[ki], 0.5), med[ki].iter().map(|x| x.round()).collect::<Vec<_>>());
            if ki > 0 {
                let r_med: Vec<f64> = (0..rounds).map(|r| med[ki][r] / med[0][r]).collect();
                let r_mean: Vec<f64> = (0..rounds).map(|r| mean[ki][r] / mean[0][r]).collect();
                let (rl, rh) = lo_hi(&r_med);
                line += &format!(" ratio_to_{}: median {:.3} ({rl:.3}..{rh:.3}) of means {:.3} ({:.3}..{:.3})", ks[0].0, quantile(&r_med, 0.5), quantile(&r_mean, 0.5), lo_hi(&r_mean).0, lo_hi(&r_mean).1);
            }
            println!("{line}");
        }
    }
}
