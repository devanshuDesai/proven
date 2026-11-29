//! Kernel lab: certified exact top-k over int8 level codes in the PCA basis.
//!
//! Every row keeps, per level (a run of PCA coordinates), an int8 code and three numbers: the norm
//! of what the code got wrong, the sum of the code's absolute values, and the norm of the
//! coordinates no level has covered yet. From those, for any query,
//!     <q, y>  <=  sum over read levels (t * dot(qcode, code) + t/2 * l1 + |q_level| * err)  +  |q_rest| * rho
//! so |q - y|^2 >= |q|^2 + |y|^2 - 2 * (that). A row is dropped only when this lower bound is above
//! the current k-th exact distance; rows that outlast every level are scored exactly from the
//! original vectors. Lists are visited nearest centroid first so the k-th distance tightens early.
//!
//! A level can also be split into two planes: the high nibble of each code first (`h192`), then the
//! low nibble (`l192`) only for rows the high nibbles could not dismiss.
//!
//! Usage: veclab <dataset dir> [--levels h192,l192,192,384] [--clip 4] [--k 10] [--nq 200] [--probe N]

use memmap2::Mmap;
use std::{collections::BinaryHeap, env, fs, fs::File, path::Path, time::Instant};

// ponytail: an absolute allowance on the inner-product bound for the f32 rotation not being exactly
// orthogonal. The real kernel measures |P'P - I| at build and charges it per row instead.
const GUARD: f32 = 1e-5;

/// A draft plane's cell, in int8 steps. With int8 codes reaching 4 sigma at 127, cells of 0.335 sigma
/// (the MSE-optimal 4-bit uniform quantizer for a Gaussian) are 10.6 steps wide.
const DRAFT: f32 = 10.6;

fn read<T: Copy>(path: &Path) -> Vec<T> {
    let bytes = fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let n = bytes.len() / size_of::<T>();
    let mut v = Vec::<T>::with_capacity(n);
    // SAFETY: n elements of plain data fit in the capacity; the file holds exactly their bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), v.as_mut_ptr().cast::<u8>(), n * size_of::<T>());
        v.set_len(n);
    }
    v
}

struct F32File(Mmap);
impl F32File {
    fn open(path: &Path) -> Self {
        // SAFETY: a read-only map of a file nothing rewrites while the lab runs.
        F32File(unsafe { Mmap::map(&File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap() })
    }
    fn get(&self) -> &[f32] {
        // SAFETY: page-aligned bytes of little-endian f32s.
        unsafe { std::slice::from_raw_parts(self.0.as_ptr().cast::<f32>(), self.0.len() / 4) }
    }
}

/// Which bits of the int8 codes a level holds.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Plane {
    Full, // the whole code, a byte a coordinate
    Hi,   // floor(code / 16), -8..=7, two coordinates a byte (even coordinate in the low nibble)
    Lo,   // code - 16 * floor(code / 16), 0..=15, packed the same way; follows its Hi
    // A 4-bit code of its own (finer cells than a high nibble, narrower range), packed like Hi. It
    // only screens rows: the levels after it cover the same coordinates again in full.
    Draft,
}

struct Level {
    lo: usize,
    hi: usize,
    plane: Plane,
    bytes: usize,   // code bytes a row
    codes: Vec<i8>, // rows x bytes, in list order
    // Level 0 is scanned whole, so its per-row numbers are parallel arrays:
    l1: Vec<f32>,  // sum of |what the plane stores|
    err: Vec<f32>, // |y[lo..hi] - what the planes so far decode to|, rounded up
    rho: Vec<f32>, // |y[hi..]|, rounded up
    // Deeper levels are visited a row at a time, so theirs sit together: [l1, err, rho, |y|^2 / 2].
    meta: Vec<[f32; 4]>,
}

impl Level {
    fn meta_rho(&self, r: usize) -> f32 {
        if self.rho.is_empty() { self.meta[r][2] } else { self.rho[r] }
    }
}

struct Index {
    d: usize,
    lists: usize,
    off: Vec<usize>, // rows of list i are off[i]..off[i + 1]
    ids: Vec<u32>,   // original row of each sorted row
    step: Vec<f32>,  // y[j] ~ step[j] * code[j]
    levels: Vec<Level>,
    half: Vec<f32>, // per row: |y|^2 / 2, rounded down
    cent: Vec<f32>,
}

fn build(y: &[f32], assign: &[i32], cent: Vec<f32>, sigma: &[f32], d: usize, spec: &str, clip: f32) -> Index {
    let (n, lists) = (assign.len(), cent.len() / d);
    let mut off = vec![0usize; lists + 1];
    for &a in assign {
        off[a as usize + 1] += 1;
    }
    for i in 0..lists {
        off[i + 1] += off[i];
    }
    let (mut next, mut ids) = (off.clone(), vec![0u32; n]);
    for (row, &a) in assign.iter().enumerate() {
        ids[next[a as usize]] = row as u32;
        next[a as usize] += 1;
    }
    let step: Vec<f32> = sigma.iter().map(|s| s * clip / 127.0).collect();
    let mut levels: Vec<Level> = Vec::new();
    let mut at = 0;
    for token in spec.split(',') {
        let (plane, width): (Plane, usize) = match token.as_bytes()[0] {
            b'h' => (Plane::Hi, token[1..].parse().unwrap()),
            b'l' => (Plane::Lo, token[1..].parse().unwrap()),
            b'd' => (Plane::Draft, token[1..].parse().unwrap()),
            _ => (Plane::Full, token.parse().unwrap()),
        };
        let (lo, hi) = if plane == Plane::Lo {
            let hi_level = levels.last().expect("a low-nibble level follows its high-nibble level");
            assert!(hi_level.plane == Plane::Hi && hi_level.hi - hi_level.lo == width, "l{width} must follow h{width}");
            (hi_level.lo, hi_level.hi)
        } else {
            (at, (at + width).min(d))
        };
        at = if plane == Plane::Draft { lo } else { hi };
        let bytes = if plane == Plane::Full { hi - lo } else { (hi - lo) / 2 };
        assert!(bytes % 16 == 0, "a level's code is a multiple of 16 bytes");
        let first = levels.is_empty();
        let col = |on: bool| vec![0f32; if on { n } else { 0 }];
        levels.push(Level { lo, hi, plane, bytes, codes: vec![0; n * bytes], l1: col(first), err: col(first), rho: col(first), meta: vec![[0.0; 4]; if first { 0 } else { n }] });
    }
    let mut half = vec![0f32; n];
    let mut code = vec![0i32; d];
    for (r, &id) in ids.iter().enumerate() {
        let v = &y[id as usize * d..][..d];
        let total: f64 = v.iter().map(|&x| x as f64 * x as f64).sum();
        half[r] = ((total / 2.0) as f32).next_down();
        let mut tail = vec![0f64; d + 1]; // |v[j..]|^2
        for j in (0..d).rev() {
            tail[j] = tail[j + 1] + v[j] as f64 * v[j] as f64;
            code[j] = (v[j] / step[j]).round().clamp(-127.0, 127.0) as i32;
        }
        for l in &mut levels {
            let (mut e2, mut l1) = (0f64, 0u32);
            let out = &mut l.codes[r * l.bytes..][..l.bytes];
            for j in l.lo..l.hi {
                let (c, k) = (code[j], j - l.lo);
                let (h, low) = (c.div_euclid(16), c.rem_euclid(16));
                // what this plane stores, and what the planes read so far say the coordinate is
                let draft = (v[j] / (step[j] * DRAFT)).floor().clamp(-8.0, 7.0) as i32;
                let (stored, decoded) = match l.plane {
                    Plane::Full => (c, c as f64),
                    Plane::Hi => (h, 16.0 * h as f64 + 7.5),
                    Plane::Lo => (low, c as f64),
                    Plane::Draft => (draft, (draft as f64 + 0.5) * DRAFT as f64),
                };
                if l.plane == Plane::Full {
                    out[k] = stored as i8;
                } else {
                    out[k / 2] = (out[k / 2] as u8 | ((stored as u8 & 15) << (4 * (k % 2)))) as i8;
                }
                let e = v[j] as f64 - decoded * step[j] as f64;
                e2 += e * e;
                l1 += stored.unsigned_abs();
            }
            let (l1, err, rho) = (l1 as f32, (e2.sqrt() as f32).next_up(), (tail[l.hi].sqrt() as f32).next_up());
            if l.l1.is_empty() {
                l.meta[r] = [l1, err, rho, half[r]];
            } else {
                (l.l1[r], l.err[r], l.rho[r]) = (l1, err, rho);
            }
        }
    }
    Index { d, lists, off, ids, step, levels, half, cent }
}

/// The dot product of a query's weights with one 16-byte piece of a row's code, added to `s`.
/// For the nibble planes a piece holds 32 coordinates and the weights come as (even, odd).
#[inline(always)]
unsafe fn piece<const P: u8>(s: &mut [std::arch::aarch64::int32x4_t; 2], code: *const i8, even: std::arch::aarch64::int8x16_t, odd: std::arch::aarch64::int8x16_t, c: usize) {
    use std::arch::aarch64::*;
    // SAFETY (caller): 16 readable bytes at `code`.
    unsafe {
        let v = vld1q_s8(code);
        match P {
            0 => s[c % 2] = vdotq_s32(s[c % 2], v, even),
            1 => {
                s[0] = vdotq_s32(s[0], vshrq_n_s8(vshlq_n_s8(v, 4), 4), even);
                s[1] = vdotq_s32(s[1], vshrq_n_s8(v, 4), odd);
            }
            _ => {
                s[0] = vdotq_s32(s[0], vandq_s8(v, vdupq_n_s8(15)), even);
                s[1] = vdotq_s32(s[1], vreinterpretq_s8_u8(vshrq_n_u8(vreinterpretq_u8_s8(v), 4)), odd);
            }
        }
    }
}

/// Dot products of the query's weights with each row packed in `codes` (C * 16 bytes a row).
#[inline(always)]
fn dots_c<const C: usize, const P: u8>(codes: &[i8], q: &[i8], out: &mut [i32]) {
    use std::arch::aarch64::*;
    assert!(q.len() >= C * 16 * if P == 0 { 1 } else { 2 } && codes.len() == out.len() * C * 16);
    // SAFETY: the assert covers every 16-byte load.
    unsafe {
        let even: [int8x16_t; C] = std::array::from_fn(|c| vld1q_s8(q.as_ptr().add(c * 16)));
        let odd: [int8x16_t; C] = if P == 0 { even } else { std::array::from_fn(|c| vld1q_s8(q.as_ptr().add((C + c) * 16))) };
        let mut p = codes.as_ptr();
        for o in out {
            let mut s = [vdupq_n_s32(0); 2];
            for c in 0..C {
                piece::<P>(&mut s, p.add(c * 16), even[c], odd[c], c);
            }
            *o = vaddvq_s32(vaddq_s32(s[0], s[1]));
            p = p.add(C * 16);
        }
    }
}

fn dots(plane: Plane, codes: &[i8], q: &[i8], out: &mut [i32]) {
    let pieces = if out.is_empty() { return } else { codes.len() / out.len() / 16 };
    macro_rules! pick {
        ($($c:literal)*) => {
            match (pieces, plane) {
                $(($c, Plane::Full) => dots_c::<$c, 0>(codes, q, out), ($c, Plane::Hi | Plane::Draft) => dots_c::<$c, 1>(codes, q, out), ($c, Plane::Lo) => dots_c::<$c, 2>(codes, q, out),)*
                _ => panic!("no kernel for {pieces} pieces"),
            }
        };
    }
    pick!(1 2 3 4 5 6 7 8 10 12 16 24);
}

/// Level 0 for a whole list: writes each row's certain part to `known` and, to `ub`, the upper
/// bound on <q, y> - |y|^2/2 that follows from it.
fn first_level(ix: &Index, q: &QLevel, rows: std::ops::Range<usize>, dot: &mut [i32], known: &mut [f32], ub: &mut [f32]) {
    let l = &ix.levels[0];
    dots(l.plane, &l.codes[rows.start * l.bytes..rows.end * l.bytes], &q.w, dot);
    let (l1, err, rho, half) = (&l.l1[rows.clone()], &l.err[rows.clone()], &l.rho[rows.clone()], &ix.half[rows]);
    let (keep, carry) = (q.keep as u8 as f32, q.carry as u8 as f32);
    for i in 0..dot.len() {
        let certain = q.scale * dot[i] as f32 + q.half * l1[i];
        let slack = q.norm * err[i] + q.konst;
        ub[i] = certain + slack + q.rest * rho[i] - half[i];
        known[i] = keep * certain + carry * slack;
    }
}

/// A deeper level for one row: the bound after it, and the certain part so far.
#[inline(always)]
fn deeper_level(l: &Level, q: &QLevel, r: usize, known: f32) -> (f32, f32) {
    use std::arch::aarch64::*;
    let (code, [l1, err, rho, half]) = (&l.codes[r * l.bytes..][..l.bytes], l.meta[r]);
    let pieces = l.bytes / 16;
    // SAFETY: `code` holds `pieces` 16-byte pieces and the query's weights one or two runs of as many.
    let dot = unsafe {
        let mut s = [vdupq_n_s32(0); 2];
        for c in 0..pieces {
            let even = vld1q_s8(q.w.as_ptr().add(c * 16));
            match l.plane {
                Plane::Full => piece::<0>(&mut s, code.as_ptr().add(c * 16), even, even, c),
                Plane::Hi | Plane::Draft => piece::<1>(&mut s, code.as_ptr().add(c * 16), even, vld1q_s8(q.w.as_ptr().add((pieces + c) * 16)), c),
                Plane::Lo => piece::<2>(&mut s, code.as_ptr().add(c * 16), even, vld1q_s8(q.w.as_ptr().add((pieces + c) * 16)), c),
            }
        }
        vaddvq_s32(vaddq_s32(s[0], s[1]))
    };
    let certain = known + q.scale * dot as f32 + q.half * l1;
    let slack = q.norm * err + q.konst;
    (certain + slack + q.rest * rho - half, if q.carry { certain + slack } else if q.keep { certain } else { known })
}

/// <q, decoded row> from every level's final codes with unrounded weights, and the allowance that
/// goes with it: what the codes got wrong, and the coordinates no level covers.
fn precise(ix: &Index, ql: &[QLevel], weights: &[f32], r: usize) -> (f64, f64) {
    let (mut est, mut slack) = (0f64, 0f64);
    let nibble = |code: &[i8], k: usize| (code[k / 2] as u8 >> (4 * (k % 2))) & 15;
    for (li, (l, q)) in ix.levels.iter().zip(ql).enumerate() {
        let code = &l.codes[r * l.bytes..][..l.bytes];
        match l.plane {
            Plane::Hi | Plane::Draft => continue,
            Plane::Full => est += (l.lo..l.hi).map(|j| weights[j] as f64 * code[j - l.lo] as f64).sum::<f64>(),
            Plane::Lo => {
                let hi = &ix.levels[li - 1].codes[r * l.bytes..][..l.bytes];
                est += (l.lo..l.hi).map(|j| weights[j] as f64 * (16.0 * ((nibble(hi, j - l.lo) as i8) << 4 >> 4) as f64 + nibble(code, j - l.lo) as f64)).sum::<f64>();
            }
        }
        slack += q.norm as f64 * if l.err.is_empty() { l.meta[r][1] } else { l.err[r] } as f64;
    }
    let (last, q) = (ix.levels.last().unwrap(), ql.last().unwrap());
    (est, slack + q.rest as f64 * last.meta_rho(r) as f64 + GUARD as f64)
}

/// Asks for the cache lines of a deeper level's row before they are needed.
#[inline(always)]
fn prefetch(l: &Level, r: usize) {
    let w = l.bytes;
    // SAFETY: prfm only hints; the addresses are inside the level's arrays.
    unsafe {
        let (c, m) = (l.codes.as_ptr().add(r * w), l.meta.as_ptr().add(r));
        let mut o = 0;
        while o < w {
            std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) c.add(o), options(nostack, preserves_flags, readonly));
            o += 64;
        }
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) m, options(nostack, preserves_flags, readonly));
    }
}

/// Squared distance in f64, in eight running sums so it vectorizes.
fn sqdist(a: &[f32], b: &[f32]) -> f64 {
    let mut s = [0f64; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f64 = ca.remainder().iter().zip(cb.remainder()).map(|(&x, &y)| (x as f64 - y as f64) * (x as f64 - y as f64)).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            let t = x[i] as f64 - y[i] as f64;
            s[i] += t * t;
        }
    }
    s.iter().sum::<f64>() + tail
}

/// Buffers a search reuses: one slot per row of the longest list, and the rows still in play.
struct Scratch {
    dot: Vec<i32>,
    known: Vec<f32>,
    ub: Vec<f32>,
    alive: Vec<(f32, usize, f32)>, // (bound, row, certain part)
}

/// What a query needs per level: its int8 weights and the multipliers of the row's numbers.
struct QLevel {
    w: Vec<i8>,  // the level's weights; for nibble planes, even coordinates then odd
    scale: f32,  // times the integer dot product
    half: f32,   // times the row's l1: what rounding the weights can add
    norm: f32,   // |q[lo..hi]|, times the row's err
    konst: f32,  // the centre of a high nibble's cell, summed over the weights
    rest: f32,   // |q[hi..]|, times the row's rho
    carry: bool, // whether err stays owed after this level (not for Hi: its Lo replaces it)
    keep: bool,  // whether the dot product counts toward later levels (not for Draft)
}

fn query_level(l: &Level, q: &[f32], step: &[f32]) -> QLevel {
    let cell = if l.plane == Plane::Draft { DRAFT as f64 } else { 1.0 };
    let w: Vec<f64> = (l.lo..l.hi).map(|j| q[j] as f64 * step[j] as f64 * cell).collect();
    let t = (w.iter().fold(0f64, |m, x| m.max(x.abs())) / 127.0).max(1e-30);
    let int: Vec<i8> = w.iter().map(|x| (x / t).round() as i8).collect();
    let up = |x: f64| (x as f32).next_up();
    let norm = |s: &[f32]| up(s.iter().map(|&x| x as f64 * x as f64).sum::<f64>().sqrt());
    let (norm, rest) = (norm(&q[l.lo..l.hi]), norm(&q[l.hi..]));
    let split: Vec<i8> = int.iter().step_by(2).chain(int.iter().skip(1).step_by(2)).copied().collect();
    let sum: f64 = w.iter().sum();
    match l.plane {
        Plane::Full => QLevel { w: int, scale: t as f32, half: up(t / 2.0), norm, konst: 0.0, rest, carry: true, keep: true },
        Plane::Hi => QLevel { w: split, scale: (16.0 * t) as f32, half: up(8.0 * t), norm, konst: up(7.5 * sum), rest, carry: false, keep: true },
        Plane::Lo => QLevel { w: split, scale: t as f32, half: up(t / 2.0), norm, konst: 0.0, rest, carry: true, keep: true },
        Plane::Draft => QLevel { w: split, scale: t as f32, half: up(t / 2.0), norm, konst: up(0.5 * sum), rest, carry: false, keep: false },
    }
}

#[derive(Default, Clone)]
struct Stats {
    rows: Vec<u64>, // rows scored at each level
    exact: u64,
    lists: u64,
}

/// (distance, id) ordered so the heap's top is the worst kept result; ties go to the lower id.
#[derive(PartialEq, PartialOrd)]
struct Hit(f64, u32);
impl Eq for Hit {}
impl Ord for Hit {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.partial_cmp(o).unwrap()
    }
}

/// Top `k` of the first `probe` lists (all of them: exact).
///
/// With `base`, rows that outlast every level are scored from the original vectors and the result
/// is the top k, best first. Without it the kernel never sees a full vector: it returns every row
/// whose lower bound is at or below the k-th smallest upper bound, as (lower bound on the squared
/// distance, id), nearest bound first. That set contains the true top k; the host scores it.
fn search(ix: &Index, q: &[f32], q_orig: &[f32], base: Option<&[f32]>, k: usize, probe: usize, st: &mut Stats, scratch: &mut Scratch) -> Vec<(f64, u32)> {
    let d = ix.d;
    let qn: f64 = q.iter().map(|&x| x as f64 * x as f64).sum();
    let ql: Vec<QLevel> = ix.levels.iter().map(|l| query_level(l, q, &ix.step)).collect();
    let weights: Vec<f32> = q.iter().zip(&ix.step).map(|(a, b)| a * b).collect();
    let mut order: Vec<(f32, usize)> = (0..ix.lists).map(|i| (sqdist(&ix.cent[i * d..][..d], q) as f32, i)).collect();
    order.sort_by(|a, b| a.partial_cmp(b).unwrap());

    // The k best so far: by exact distance, or by upper bound when the kernel has no vectors.
    let mut heap: BinaryHeap<Hit> = BinaryHeap::with_capacity(k + 1);
    let mut cands: Vec<(f64, u32)> = Vec::new();
    // A row is dropped when ub - half < bar, where ub bounds <q, y> from above.
    let bar = |heap: &BinaryHeap<Hit>| if heap.len() < k { f32::NEG_INFINITY } else { ((qn - heap.peek().unwrap().0) / 2.0) as f32 - GUARD };
    let Scratch { dot, known, ub, alive } = scratch;
    for &(_, list) in order.iter().take(probe) {
        st.lists += 1;
        let (rows, cut) = (ix.off[list]..ix.off[list + 1], bar(&heap));
        let len = rows.len();
        first_level(ix, &ql[0], rows.clone(), &mut dot[..len], &mut known[..len], &mut ub[..len]);
        st.rows[0] += len as u64;
        alive.clear();
        for i in (0..len).filter(|&i| ub[i] >= cut) {
            alive.push((ub[i], rows.start + i, known[i]));
            if ix.levels.len() > 1 {
                prefetch(&ix.levels[1], rows.start + i);
            }
        }
        if heap.len() < k {
            alive.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap()); // until k rows are scored, most promising first
        }
        'row: for &(mut ub, r, mut known) in alive.iter() {
            if ub < bar(&heap) {
                continue;
            }
            for (li, (l, ql)) in ix.levels.iter().zip(&ql).enumerate().skip(1) {
                (ub, known) = deeper_level(l, ql, r, known);
                st.rows[li] += 1;
                if ub < bar(&heap) {
                    continue 'row;
                }
            }
            let id = ix.ids[r];
            st.exact += 1;
            let hit = match base {
                Some(base) => Hit(sqdist(&base[id as usize * d..][..d], q_orig), id),
                None => {
                    // The same codes bound the distance from both sides once the weights are not rounded.
                    let (half, (est, slack)) = (ix.half[r] as f64, precise(ix, &ql, &weights, r));
                    let lower = qn + 2.0 * half - 2.0 * (est + slack);
                    if heap.len() == k && lower > heap.peek().unwrap().0 {
                        continue;
                    }
                    cands.push((lower, id));
                    Hit(qn + 2.0 * half * (1.0 + 1e-6) - 2.0 * (est - slack), id)
                }
            };
            if heap.len() < k {
                heap.push(hit);
            } else if hit < *heap.peek().unwrap() {
                heap.pop();
                heap.push(hit);
            }
        }
    }
    if base.is_some() {
        return heap.into_sorted_vec().into_iter().map(|h| (h.0, h.1)).collect();
    }
    let kth = if heap.len() < k { f64::INFINITY } else { heap.peek().unwrap().0 };
    cands.retain(|c| c.0 <= kth);
    cands.sort_by(|a, b| a.partial_cmp(b).unwrap());
    cands
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let opt = |name: &str, default: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone()).unwrap_or(default.into());
    let dir = Path::new(&args[1]);
    let spec = opt("--levels", "128,128,256,256");
    let (clip, k, nq): (f32, usize, usize) = (opt("--clip", "4").parse().unwrap(), opt("--k", "10").parse().unwrap(), opt("--nq", "200").parse().unwrap());

    let meta = fs::read_to_string(dir.join("kernel/meta.json")).unwrap();
    let num = |key: &str| -> usize { meta.split(&format!("\"{key}\": ")).nth(1).unwrap().split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap() };
    let (n, d) = (num("n"), num("d"));
    let (y, base) = (F32File::open(&dir.join("kernel/y.f32")), F32File::open(&dir.join("base.f32")));
    let (yq, queries): (Vec<f32>, Vec<f32>) = (read(&dir.join("kernel/yq.f32")), read(&dir.join("queries.f32")));
    let gt: Vec<i32> = read(&dir.join("gt.i32"));
    let gt_k = gt.len() / (queries.len() / d);

    let t = Instant::now();
    let ix = build(y.get(), &read::<i32>(&dir.join("kernel/assign.i32")), read(&dir.join("kernel/cent.f32")), &read::<f32>(&dir.join("kernel/sigma.f32")), d, &spec, clip);
    let build_s = t.elapsed().as_secs_f64();
    let probe: usize = opt("--probe", &ix.lists.to_string()).parse().unwrap();
    let bytes: usize = ix.levels.iter().map(|l| l.codes.len() + 16 * n).sum();

    let bounds_only = args.iter().any(|a| a == "--bounds");
    if args.iter().any(|a| a == "--terms") {
        // mean size of each allowance in the bound, per level, over the first queries and all rows
        for (li, l) in ix.levels.iter().enumerate() {
            let (mut round, mut code, mut tail, mut konst) = (0f64, 0f64, 0f64, 0f64);
            for qi in 0..20 {
                let q = query_level(l, &yq[qi * d..][..d], &ix.step);
                for r in (0..n).step_by(97) {
                    let (l1, err, rho) = if l.l1.is_empty() { (l.meta[r][0], l.meta[r][1], l.meta[r][2]) } else { (l.l1[r], l.err[r], l.rho[r]) };
                    round += (q.half * l1) as f64;
                    code += (q.norm * err) as f64;
                    tail += (q.rest * rho) as f64;
                    konst += q.konst.abs() as f64;
                }
            }
            let m = 20.0 * (n / 97 + 1) as f64;
            println!("level {li} {:?} {}..{}: weight rounding {:.5}  code error {:.5}  unread tail {:.5}  |konst| {:.5}", l.plane, l.lo, l.hi, round / m, code / m, tail / m, konst / m);
        }
    }
    let longest = (0..ix.lists).map(|i| ix.off[i + 1] - ix.off[i]).max().unwrap();
    let mut scratch = Scratch { dot: vec![0; longest], known: vec![0.0; longest], ub: vec![0.0; longest], alive: Vec::new() };
    let mut st = Stats { rows: vec![0; ix.levels.len()], ..Default::default() };
    let (mut ms, mut found, mut same, mut fetched) = (Vec::with_capacity(nq), 0usize, 0usize, 0usize);
    for _pass in 0..2 {
        // the first pass warms the page cache and is not counted
        st = Stats { rows: vec![0; ix.levels.len()], ..Default::default() };
        (found, same, fetched) = (0, 0, 0);
        ms.clear();
        for qi in 0..nq {
            let (q, q_orig) = (&yq[qi * d..][..d], &queries[qi * d..][..d]);
            let t = Instant::now();
            let mut got = search(&ix, q, q_orig, (!bounds_only).then_some(base.get()), k, probe, &mut st, &mut scratch);
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            if bounds_only {
                // what the host does: score every candidate from its own copy, keep the best k
                fetched += got.len();
                for c in &mut got {
                    let exact = sqdist(&base.get()[c.1 as usize * d..][..d], q_orig);
                    assert!(c.0 <= exact, "a lower bound of {} above the distance {exact}", c.0);
                    c.0 = exact;
                }
                got.sort_by(|a, b| a.partial_cmp(b).unwrap());
                got.truncate(k);
            }
            let want = &gt[qi * gt_k..][..k];
            found += got.iter().filter(|g| want.contains(&(g.1 as i32))).count();
            same += (got.iter().map(|g| g.1 as i32).eq(want.iter().copied())) as usize;
        }
    }
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let per = |x: u64| x as f64 / nq as f64;
    let read_bytes: f64 = ix.levels.iter().zip(&st.rows).map(|(l, &r)| per(r) * (l.bytes + 16) as f64).sum();
    println!(
        "levels={} clip={clip} k={k} probe={probe}/{} recall={:.4} identical={}/{nq} ms_median={:.3} ms_mean={:.3} ms_p95={:.3} rows_per_level={:?} past_all_levels={:.1} host_fetches={:.1} index_bytes_per_row={:.0} read_bytes_per_row={:.1} build_s={build_s:.1}",
        spec,
        ix.lists,
        found as f64 / (nq * k) as f64,
        same,
        ms[nq / 2],
        ms.iter().sum::<f64>() / nq as f64,
        ms[nq * 95 / 100],
        st.rows.iter().map(|&r| per(r).round() as u64).collect::<Vec<_>>(),
        per(st.exact),
        fetched as f64 / nq as f64,
        bytes as f64 / n as f64,
        read_bytes / n as f64,
    );
}
