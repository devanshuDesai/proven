//! Segments of the same rows in different layouts searched in turn in one process (records,
//! sections, records with the first level again in sections; with read checks or the same bytes
//! without them), so that a slow spell of a shared machine falls on all of them: each round times
//! a pass of every query on each segment, in one order and then the other (A B C C B A),
//! `--rounds` times. A pass's time is its mean per query. Each case first checks that every
//! segment returns the same hits, bit for bit, as the first, and says the first's recall at k
//! (against the dataset's true neighbours, the returned rows scored with exact distances).
//!
//! Usage: layoutbench <dataset dir> --segs NAME=FILE[:unchecked],... [--cases 0:1,64:0.5,256:1]
//!        [--nq 200] [--k 10] [--rounds 5]
//!
//! A case is P:T, P the lists (0 every list) and T the tail's share. `:unchecked` reads a segment
//! with read checks under the magic of the same layout without them.

use memmap2::Mmap;
use calipers::{Hit, Scratch, Segment, Tail, Tolerance};
use std::{env, fs, fs::File, path::Path, time::Instant};

fn floats(m: &[u8]) -> &[f32] {
    // SAFETY: page-aligned (or Vec-allocated) bytes of little-endian f32s.
    unsafe { std::slice::from_raw_parts(m.as_ptr().cast::<f32>(), m.len() / 4) }
}

fn sqdist(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64) * (x as f64 - y as f64)).sum()
}

/// A segment file's bytes in a buffer aligned to 8, its magic changed to the same layout's
/// without read checks if asked.
fn load(path: &str, unchecked: bool) -> (Vec<u64>, usize) {
    let bytes = fs::read(path).unwrap();
    let mut w = vec![0u64; bytes.len().div_ceil(8)];
    // SAFETY: the words hold the bytes.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), w.as_mut_ptr().cast::<u8>(), bytes.len()) };
    if unchecked {
        w[0] = match &w[0].to_le_bytes() {
            b"PROVEN09" => u64::from_le_bytes(*b"PROVEN08"),
            b"PROVEN07" => u64::from_le_bytes(*b"PROVEN06"),
            _ => panic!("{path}: the segment keeps no read checks"),
        };
    }
    (w, bytes.len())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let opt = |name: &str, default: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.into());
    let dir = Path::new(&args[1]);
    let (k, nq, rounds): (usize, usize, usize) = (opt("--k", "10").parse().unwrap(), opt("--nq", "200").parse().unwrap(), opt("--rounds", "5").parse().unwrap());
    let meta = fs::read_to_string(dir.join("meta.json")).unwrap();
    let num = |key: &str| -> usize { meta.split(&format!("\"{key}\": ")).nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap() };
    let (d, gt_k) = (num("d"), num("gt_k"));
    // SAFETY: a read-only map of a file nothing rewrites while the lab runs.
    let base = unsafe { Mmap::map(&File::open(dir.join("base.f32")).unwrap()).unwrap() };
    let (base, queries, gt) = (floats(&base), fs::read(dir.join("queries.f32")).unwrap(), fs::read(dir.join("gt.i32")).unwrap());
    let queries = floats(&queries);
    let gt: Vec<i32> = gt.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
    let nq = nq.min(queries.len() / d);

    let specs: Vec<(String, String, bool)> = opt("--segs", "")
        .split(',')
        .map(|s| {
            let (name, file) = s.split_once('=').unwrap();
            let (file, unchecked) = file.strip_suffix(":unchecked").map_or((file, false), |f| (f, true));
            (name.to_string(), file.to_string(), unchecked)
        })
        .collect();
    let loaded: Vec<(Vec<u64>, usize)> = specs.iter().map(|(_, f, u)| load(f, *u)).collect();
    // SAFETY: the words' bytes, as many as the file had.
    let segs: Vec<Segment> = loaded.iter().map(|(w, len)| Segment::from_bytes(unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), *len) }).unwrap()).collect();
    for (((name, file, _), seg), (w, len)) in specs.iter().zip(&segs).zip(&loaded) {
        // (records: bytes of a row's record, 0 where rows lie in sections; the first level in
        // sections of its own: in sections, and where it is kept there besides the records)
        // SAFETY: the words' bytes, as many as the file had.
        let bytes = unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), *len) };
        let in_section = Segment::row_sections(bytes).iter().any(|s| s.0 == "codes0");
        println!("segment {name} {file} lists={} checked={} records={} first_level_in_section={in_section}", seg.lists(), seg.checked(), seg.records().map_or(0, |r| r.len() / seg.rows()));
    }

    let q = |i: usize| &queries[i * d..][..d];
    for case in opt("--cases", "0:1,64:0.5,256:1").split(',') {
        let (probes, tail) = case.split_once(':').unwrap();
        let (probes, tail): (usize, f64) = (probes.parse().unwrap(), tail.parse().unwrap());
        let search = |seg: &Segment, i: usize, s: &mut Scratch| -> Vec<Hit> { seg.search_with(q(i), k, probes, Tolerance::default(), None, Tail::from(tail), s) };
        let mut scratch: Vec<Scratch> = segs.iter().map(|_| Scratch::default()).collect();
        // (warms each segment; the same hits from each as from the first, and none damaged)
        let key = |hits: &[Hit]| hits.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>();
        let (mut found, mut differ) = (0usize, vec![0usize; segs.len()]);
        for i in 0..nq {
            let first = search(&segs[0], i, &mut scratch[0]);
            for (j, seg) in segs.iter().enumerate().skip(1) {
                let hits = search(seg, i, &mut scratch[j]);
                differ[j] += (key(&hits) != key(&first)) as usize;
            }
            let mut scored: Vec<(f64, u64)> = first.iter().map(|h| (sqdist(&base[h.id as usize * d..][..d], q(i)), h.id)).collect();
            scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
            found += scored.iter().take(k).filter(|s| gt[i * gt_k..][..k].contains(&(s.1 as i32))).count();
        }
        assert!(scratch.iter().all(|s| s.damage().is_none()), "damage reported on good bytes");
        let mut timed = |j: usize| -> f64 {
            let t = Instant::now();
            for i in 0..nq {
                std::hint::black_box(search(&segs[j], i, &mut scratch[j]));
            }
            t.elapsed().as_secs_f64() * 1e3 / nq as f64
        };
        let mut ms = vec![Vec::new(); segs.len()];
        for _ in 0..rounds {
            for j in (0..segs.len()).chain((0..segs.len()).rev()) {
                ms[j].push(timed(j));
            }
        }
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        for (j, (name, _, _)) in specs.iter().enumerate() {
            // (each round's own ratio to the first segment, as they ran side by side: their median)
            let mut ratios: Vec<f64> = ms[j].chunks(2).zip(ms[0].chunks(2)).map(|(a, b)| (a[0] + a[1]) / (b[0] + b[1])).collect();
            ratios.sort_by(|x, y| x.partial_cmp(y).unwrap());
            println!(
                "probes={probes} tail={tail} seg={name} recall={:.4} differ={} ms={:.4} vs_{}={:.3} median_round={:.3} rounds={:?}",
                found as f64 / (nq * k) as f64,
                differ[j],
                mean(&ms[j]),
                specs[0].0,
                mean(&ms[j]) / mean(&ms[0]),
                ratios[ratios.len() / 2],
                ms[j].iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
            );
        }
    }
}
