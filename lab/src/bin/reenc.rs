//! PROTOTYPE (store-once design study): how long it takes to encode a segment's rows again from
//! their vectors with the segment's own model, whether the bytes come out the same, and what a
//! segment re-encoded the insert's way (f32 rotation, nearest list) costs a search.
//!
//! Usage: reenc <dataset dir> [--load seg] [--save seg] [--threads 1,4] [--nq 200] [--probes 0,64,256] [--passes 2]

use memmap2::Mmap;
use calipers::{build, Added, BuildOptions, Encoded, Extra, Metric, Rows, Scratch, Segment, Tail, Tolerance};
use rayon::prelude::*;
use std::{env, fs, fs::File, path::Path, time::Instant};

fn floats(b: &[u8]) -> &[f32] {
    // SAFETY: page-aligned (or allocator-aligned) bytes of little-endian f32s.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<f32>(), b.len() / 4) }
}

/// An 8-aligned zeroed buffer of `len` bytes.
fn aligned(len: usize) -> Vec<u64> {
    vec![0u64; len.div_ceil(8)]
}
struct Al(Vec<u64>, usize);
impl AsMut<[u8]> for Al {
    fn as_mut(&mut self) -> &mut [u8] {
        // SAFETY: plain data viewed as bytes.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast::<u8>(), self.1) }
    }
}
fn bytes(v: &[u64], len: usize) -> &[u8] {
    // SAFETY: plain data viewed as bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), len) }
}

struct ByPlace<'a> {
    base: &'a [f32],
    ids: &'a [u64],
    d: usize,
}
impl Rows for ByPlace<'_> {
    fn len(&self) -> usize {
        self.ids.len()
    }
    fn dim(&self) -> usize {
        self.d
    }
    fn row(&self, p: usize, out: &mut [f32]) {
        out.copy_from_slice(&self.base[self.ids[p] as usize * self.d..][..self.d]);
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let opt = |name: &str, default: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.into());
    let dir = Path::new(&args[1]);
    let d = 768;
    // SAFETY: read-only maps of files nothing rewrites meanwhile.
    let base_map = unsafe { Mmap::map(&File::open(dir.join("base.f32")).unwrap()).unwrap() };
    let base = floats(&base_map);
    let n = base.len() / d;
    let qraw = fs::read(dir.join("queries.f32")).unwrap();
    let queries = floats(&qraw).to_vec();
    let gt: Vec<i32> = fs::read(dir.join("gt.i32")).unwrap().chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    let t = Instant::now();
    let orig_bytes: Vec<u8> = match args.iter().position(|a| a == "--load") {
        Some(i) => fs::read(&args[i + 1]).unwrap(),
        None => {
            let mut o = BuildOptions::default();
            o.metric = Metric::Cosine;
            build(base, d, &ids, &o).unwrap()
        }
    };
    println!("segment: {} bytes, {:.1} s (build or load)", orig_bytes.len(), t.elapsed().as_secs_f64());
    if let Some(i) = args.iter().position(|a| a == "--save") {
        fs::write(&args[i + 1], &orig_bytes).unwrap();
    }
    let orig_al = {
        let mut v = aligned(orig_bytes.len());
        // SAFETY: as `bytes`, mutably.
        unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), orig_bytes.len()) }.copy_from_slice(&orig_bytes);
        v
    };
    drop(orig_bytes);
    let orig = bytes(&orig_al, orig_al.len() * 8);
    let seg = Segment::from_bytes(orig).unwrap();
    let (lists, (nl, dp)) = (seg.lists(), seg.shape());
    println!("rows={} lists={lists} levels={nl} coded={dp} sketch_bytes={} bytes/row={:.1} model_bytes={} ({:.2} MB) ids={} MB", seg.rows(), seg.sketch_bytes(), orig.len() as f64 / n as f64, seg.model_bytes(), seg.model_bytes() as f64 / 1e6, 8 * n >> 20);
    let rows = ByPlace { base, ids: seg.ids(), d };
    let sections = Segment::row_sections(orig);

    // 1. The build's arithmetic (f64 rotation, blocks of 4096 rows), rows in segment order, each kept in its list.
    let mut re64 = Vec::new();
    for threads in opt("--threads", "1,4").split(',').map(|s| s.parse::<usize>().unwrap()) {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        // (rows read once beforehand so the page cache holds them: this times the arithmetic)
        let t = Instant::now();
        let mut len = 0;
        let out = pool.install(|| seg.reencode_to(&rows, |l| { len = l; Ok(Al(aligned(l), l)) })).unwrap().0;
        let secs = t.elapsed().as_secs_f64();
        let re = bytes(&out, len);
        let same = re == orig;
        let mut diffs = Vec::new();
        for (name, off, l) in &sections {
            let differ = re[*off..off + l].iter().zip(&orig[*off..off + l]).filter(|(a, b)| a != b).count();
            diffs.push(format!("{name}:{differ}/{l}"));
        }
        let head_same = re[..8 * 24] == orig[..8 * 24];
        println!("reencode f64 threads={threads}: {secs:.2} s ({:.0} rows/s), identical={same} header_identical={head_same} differing bytes: {}", n as f64 / secs, diffs.join(" "));
        re64 = out;
    }
    let re64_len = orig.len();
    if args.iter().any(|a| a == "--only-f64") {
        return;
    }

    // 2. The insert's arithmetic (`Segment::encode`: f32 rotation, the nearest list), rows in segment order.
    let mut encoded: Vec<Encoded> = Vec::new();
    for threads in opt("--f32-threads", "4").split(',').map(|s| s.parse::<usize>().unwrap()) {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let t = Instant::now();
        encoded = pool.install(|| (0..n).into_par_iter().map_init(|| vec![0f32; d], |v, p| { rows.row(p, v); seg.encode(v).unwrap() }).collect());
        let secs = t.elapsed().as_secs_f64();
        println!("encode f32 threads={threads}: {secs:.2} s ({:.0} rows/s)", n as f64 / secs);
    }
    // how it compares with the build's encoding, row by row
    let list_of = |p: usize| -> u32 {
        let off_sec = 5;
        let h = |i: usize| u64::from_le_bytes(orig[8 * i..8 * i + 8].try_into().unwrap()) as usize;
        let at = h(24 + 2 * off_sec);
        let off = |l: usize| u64::from_le_bytes(orig[at + 8 * l..at + 8 * l + 8].try_into().unwrap()) as usize;
        let (mut lo, mut hi) = (0usize, lists);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if off(mid) <= p { lo = mid } else { hi = mid }
        }
        lo as u32
    };
    let (mut same_list, mut same_codes, mut code_bytes_differ) = (0usize, 0usize, 0usize);
    for (p, e) in encoded.iter().enumerate() {
        same_list += (e.list == list_of(p)) as usize;
        let mut lo = 0;
        let mut all = true;
        for (name, off, _) in sections.iter().filter(|s| s.0.starts_with("codes")) {
            let i: usize = name[5..].parse().unwrap();
            let w = { let h = |k: usize| u64::from_le_bytes(orig[8 * k..8 * k + 8].try_into().unwrap()) as usize; h(8 + i) };
            let built = &orig[off + p * w..][..w];
            let mine: &[u8] = bytemuck(&e.codes[lo..lo + w]);
            let differ = built.iter().zip(mine).filter(|(a, b)| a != b).count();
            code_bytes_differ += differ;
            all &= differ == 0;
            lo += w;
        }
        same_codes += all as usize;
    }
    println!("encode f32 vs build: same list {same_list}/{n}, identical codes {same_codes}/{n}, code bytes differing {code_bytes_differ}/{}", n * dp);
    // laid out as a segment (as a fold would lay them out: each under the list encode chose)
    let extra = Extra::new(&seg, n, |i| { let e = &encoded[i]; Added { id: seg.ids()[i], list: e.list, norm: e.norm, codes: &e.codes, numbers: &e.numbers, sketch: &e.sketch, sketch_numbers: e.sketch_numbers } });
    let none = vec![0u64; n.div_ceil(64)];
    let fold = seg.fold(Some(&none), &[(&extra, None)]);
    let mut re32 = aligned(fold.len());
    let re32_len = fold.len();
    // SAFETY: as `bytes`, mutably.
    fold.write(unsafe { std::slice::from_raw_parts_mut(re32.as_mut_ptr().cast::<u8>(), re32_len) });
    drop(fold);
    drop(extra);
    drop(encoded);

    // 3. Searches over each: the build's segment, the f64 re-encoding, the f32 one.
    let segs = [("build", Segment::from_bytes(orig).unwrap()), ("reenc64", Segment::from_bytes(bytes(&re64, re64_len)).unwrap()), ("reenc32", Segment::from_bytes(bytes(&re32, re32_len)).unwrap())];
    let nq: usize = opt("--nq", "200").parse().unwrap();
    let passes: usize = opt("--passes", "2").parse().unwrap();
    let tol = Tolerance { relative: 0.0, absolute: 4.0 * (d as f64 + 8.0) / (1u64 << 24) as f64 };
    let cos = |a: &[f32], b: &[f32]| -> f64 {
        let (mut ab, mut aa, mut bb) = (0f64, 0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            ab += *x as f64 * *y as f64;
            aa += *x as f64 * *x as f64;
            bb += *y as f64 * *y as f64;
        }
        1.0 - ab / (aa.sqrt() * bb.sqrt())
    };
    for probes in opt("--probes", "0,64,256").split(',').map(|s| s.parse::<usize>().unwrap()) {
        let tail = if probes == 0 { Tail::from(1.0) } else { Tail { hedge: 0.4, ..Tail::from(0.5) } };
        let mut ms: Vec<Vec<f64>> = vec![Vec::new(); segs.len()];
        let mut found = vec![0usize; segs.len()];
        let mut counts = vec![(0u64, 0u64, 0u64, 0u64, 0usize); segs.len()];
        for pass in 0..=passes {
            // alternate the order each pass
            let order: Vec<usize> = if pass % 2 == 0 { (0..segs.len()).collect() } else { (0..segs.len()).rev().collect() };
            for &si in &order {
                let seg = &segs[si].1;
                let mut times = Vec::with_capacity(nq);
                for qi in 0..nq {
                    let q = &queries[qi * d..][..d];
                    let mut s = Scratch::default();
                    let t = Instant::now();
                    let hits = seg.search_with(q, 10, probes, tol, None, tail, &mut s);
                    times.push(t.elapsed().as_secs_f64() * 1e3);
                    if pass == 0 {
                        let mut scored: Vec<(f64, u64)> = hits.iter().map(|h| (cos(q, &base[h.id as usize * d..][..d]), h.id)).collect();
                        scored.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let top: Vec<u64> = scored.iter().take(10).map(|x| x.1).collect();
                        found[si] += gt[qi * 100..qi * 100 + 10].iter().filter(|&&g| top.contains(&(g as u64))).count();
                        let c = &mut counts[si];
                        (c.0, c.1, c.2, c.3, c.4) = (c.0 + s.swept as u64, c.1 + s.passed as u64, c.2 + s.outlasted as u64, c.3 + s.finished as u64, c.4 + hits.len());
                    }
                }
                if pass > 0 {
                    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    ms[si].push(times[nq / 2]);
                }
            }
        }
        for (si, (name, _)) in segs.iter().enumerate() {
            let c = counts[si];
            println!("probes={probes} {name}: recall@10={:.4} median_ms={:?} per query: swept={} passed={} outlasted={} finished={} returned={:.1}", found[si] as f64 / (10 * nq) as f64, ms[si].iter().map(|m| (m * 1000.0).round() / 1000.0).collect::<Vec<_>>(), c.0 / nq as u64, c.1 / nq as u64, c.2 / nq as u64, c.3 / nq as u64, c.4 as f64 / nq as f64);
        }
    }
}

fn bytemuck(v: &[i8]) -> &[u8] {
    // SAFETY: i8 as u8.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len()) }
}
