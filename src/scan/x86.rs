//! The scan's kernels for x86-64, chosen when the program runs: a host built for the baseline
//! (SSE2 only, as a Postgres extension is) still gets the machine's own instructions. Each kernel
//! runs a whole sweep inside one function compiled for its instructions, picked once per sweep,
//! never per row.
//!
//! The integer dot products are exact, so they equal the plain loop's whatever the order; the
//! float arithmetic after them is the plain code's, operation for operation (`fma` as this build
//! rounds it), so every bound and every kept row is bit for bit what the plain code gives.

use super::{grow, Level, QLevel};
use std::arch::x86_64::*;
use std::ops::Range;
use std::sync::OnceLock;

/// What the machine offers the scan, each level implying the ones before it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(super) enum Isa {
    Base,
    /// pshufb: the sketch's table lookups.
    Ssse3,
    /// 256-bit integer multiply-adds.
    Avx2,
    /// AVX-512 with the u8 x s8 dot product (vpdpbusd).
    Vnni,
}

/// This machine's, found once.
pub(super) fn isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(|| {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vnni") {
            Isa::Vnni
        } else if is_x86_feature_detected!("avx2") {
            Isa::Avx2
        } else if is_x86_feature_detected!("ssse3") {
            Isa::Ssse3
        } else {
            Isa::Base
        }
    })
}

/// a + b c on four lanes, rounded as `fma` rounds it in this build.
#[inline(always)]
unsafe fn fma4(a: __m128, b: __m128, c: __m128) -> __m128 {
    #[cfg(target_feature = "fma")]
    return _mm_fmadd_ps(b, c, a);
    #[cfg(not(target_feature = "fma"))]
    return _mm_add_ps(a, _mm_mul_ps(b, c));
}

/// A query's int8 weights (16 P of them, none -128) made ready for one kind of kernel, and
/// <w, row> for four rows of 16 P bytes at once.
trait Dots<const P: usize> {
    unsafe fn new(w: &[i8]) -> Self;
    /// # Safety
    /// Each pointer is to 16 P readable bytes.
    unsafe fn dots4(&self, rows: [*const i8; 4]) -> __m128i;
}

/// vpdpbusd multiplies unsigned bytes by signed ones, so a row's codes are moved up by 128 (their
/// top bit flipped) and 128 sum(w) is taken off the end. Exact for any bytes.
struct Vnni<const P: usize> {
    w: [__m512i; 8], // 64 bytes at a time, zeros past the last
    tail: __mmask64, // the bytes of the last 64 that are the row's, if P is not a multiple of 4
    bias: __m128i,   // 128 sum(w)
}

impl<const P: usize> Vnni<P> {
    /// One row's sixteen partial sums (moved up by 128 sum(w)).
    #[inline(always)]
    unsafe fn row(&self, p: *const i8) -> __m512i {
        let flip = _mm512_set1_epi8(-128);
        let mut s = _mm512_setzero_si512();
        for c in 0..P / 4 {
            s = _mm512_dpbusd_epi32(s, _mm512_xor_si512(_mm512_loadu_si512(p.add(64 * c).cast()), flip), self.w[c]);
        }
        if P % 4 != 0 {
            // (a masked load reads nothing past the row; the bytes it leaves meet zero weights)
            s = _mm512_dpbusd_epi32(s, _mm512_xor_si512(_mm512_maskz_loadu_epi8(self.tail, p.add(64 * (P / 4))), flip), self.w[P / 4]);
        }
        s
    }
}

impl<const P: usize> Dots<P> for Vnni<P> {
    #[inline(always)]
    unsafe fn new(w: &[i8]) -> Self {
        assert!(w.len() == 16 * P && P <= 32);
        let mut padded = [0i8; 512];
        padded[..w.len()].copy_from_slice(w);
        Vnni {
            w: std::array::from_fn(|c| _mm512_loadu_si512(padded.as_ptr().add(64 * c).cast())),
            tail: if P % 4 == 0 { !0 } else { (1u64 << (16 * (P % 4))) - 1 },
            bias: _mm_set1_epi32(128 * w.iter().map(|&x| x as i32).sum::<i32>()),
        }
    }

    #[inline(always)]
    unsafe fn dots4(&self, rows: [*const i8; 4]) -> __m128i {
        let (a, b, c, d) = (self.row(rows[0]), self.row(rows[1]), self.row(rows[2]), self.row(rows[3]));
        // Fold the four rows' sixteen sums into a 128-bit lane each, then each lane into one sum.
        let ab = _mm512_add_epi32(_mm512_shuffle_i64x2::<0b01_00_01_00>(a, b), _mm512_shuffle_i64x2::<0b11_10_11_10>(a, b));
        let cd = _mm512_add_epi32(_mm512_shuffle_i64x2::<0b01_00_01_00>(c, d), _mm512_shuffle_i64x2::<0b11_10_11_10>(c, d));
        let v = _mm512_add_epi32(_mm512_shuffle_i64x2::<0b10_00_10_00>(ab, cd), _mm512_shuffle_i64x2::<0b11_01_11_01>(ab, cd));
        let v = _mm512_add_epi32(v, _mm512_shuffle_epi32::<0b01_00_11_10>(v));
        let v = _mm512_add_epi32(v, _mm512_shuffle_epi32::<0b10_11_00_01>(v));
        let sums = _mm512_castsi512_si128(_mm512_permutexvar_epi32(_mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), v));
        _mm_sub_epi32(sums, self.bias)
    }
}

/// vpmaddubsw multiplies unsigned bytes by signed ones and adds pairs into 16 bits, saturating:
/// it gets |code| and the weight with the code's sign, so a pair is at most 2 x 128 x 127 = 32512
/// and nothing saturates, even for a code of -128 (|-128| is 128 as an unsigned byte). The
/// weights must not be -128, which a query's never are (rounded from at most 127 in size).
struct Avx2<const P: usize> {
    w: [__m256i; 16], // 32 bytes at a time; an odd P's last sixteen in the low half
}

impl<const P: usize> Avx2<P> {
    /// One row's eight partial sums.
    #[inline(always)]
    unsafe fn row(&self, p: *const i8) -> __m256i {
        let ones = _mm256_set1_epi16(1);
        let mut s = _mm256_setzero_si256();
        for c in 0..P / 2 {
            let x = _mm256_loadu_si256(p.add(32 * c).cast());
            s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(x), _mm256_sign_epi8(self.w[c], x)), ones));
        }
        if P % 2 != 0 {
            let (x, w) = (_mm_loadu_si128(p.add(32 * (P / 2)).cast()), _mm256_castsi256_si128(self.w[P / 2]));
            let half = _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(x), _mm_sign_epi8(w, x)), _mm_set1_epi16(1));
            s = _mm256_add_epi32(s, _mm256_zextsi128_si256(half));
        }
        s
    }
}

impl<const P: usize> Dots<P> for Avx2<P> {
    #[inline(always)]
    unsafe fn new(w: &[i8]) -> Self {
        assert!(w.len() == 16 * P && P <= 32 && !w.contains(&i8::MIN));
        let mut padded = [0i8; 512];
        padded[..w.len()].copy_from_slice(w);
        Avx2 { w: std::array::from_fn(|c| _mm256_loadu_si256(padded.as_ptr().add(32 * c).cast())) }
    }

    #[inline(always)]
    unsafe fn dots4(&self, rows: [*const i8; 4]) -> __m128i {
        let (a, b, c, d) = (self.row(rows[0]), self.row(rows[1]), self.row(rows[2]), self.row(rows[3]));
        let s = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
        _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s))
    }
}

/// Four rows' numbers, transposed: l1, err, rho and |b|^2/2 of rows g..g + 4.
///
/// # Safety
/// `meta` points at four rows' numbers.
#[inline(always)]
unsafe fn numbers4(meta: *const [f32; 4]) -> [__m128; 4] {
    let r: [__m128; 4] = std::array::from_fn(|i| _mm_loadu_ps(meta.add(i).cast()));
    let (t0, t1, t2, t3) = (_mm_unpacklo_ps(r[0], r[1]), _mm_unpacklo_ps(r[2], r[3]), _mm_unpackhi_ps(r[0], r[1]), _mm_unpackhi_ps(r[2], r[3]));
    [_mm_movelh_ps(t0, t1), _mm_movehl_ps(t1, t0), _mm_movelh_ps(t2, t3), _mm_movehl_ps(t3, t2)]
}

/// `first_level_c` four rows at a time, as the NEON kernel does it: a run's last few rows are done
/// as its last four, the ones already reported left out; runs shorter than four go a row at a time.
#[inline(always)]
unsafe fn first_level_with<const P: usize, K: Dots<P>>(l: &Level, runs: &[Range<usize>], q: &QLevel, cut: f32, keep: &mut impl FnMut(usize, f32, f32)) {
    assert!(q.w.len() == 16 * P && l.codes.len() == l.meta.len() * 16 * P);
    let k = K::new(&q.w);
    let (scale, half, norm, rest, cuts) = (_mm_set1_ps(q.scale), _mm_set1_ps(q.half), _mm_set1_ps(q.norm), _mm_set1_ps(q.rest), _mm_set1_ps(cut));
    for run in runs {
        assert!(run.start <= run.end && run.end <= l.meta.len());
        let mut r = run.start; // rows below r are done
        while r < run.end && run.len() >= 4 {
            let g = r.min(run.end - 4); // the four rows g..g + 4 are in the run
            // SAFETY (the caller's, and): rows g..g + 4 exist, 16 P bytes of codes and four floats each.
            let dots = k.dots4(std::array::from_fn(|i| l.codes.as_ptr().add((g + i) * 16 * P)));
            let [l1, err, rho, halves] = numbers4(l.meta.as_ptr().add(g));
            let known = fma4(fma4(_mm_mul_ps(scale, _mm_cvtepi32_ps(dots)), half, l1), norm, err);
            let ub = _mm_sub_ps(fma4(known, rest, rho), halves);
            let pass = _mm_movemask_ps(_mm_cmpge_ps(ub, cuts));
            if pass != 0 {
                let (mut u, mut kn) = ([0f32; 4], [0f32; 4]);
                _mm_storeu_ps(u.as_mut_ptr(), ub);
                _mm_storeu_ps(kn.as_mut_ptr(), known);
                for i in (r - g..4).filter(|&i| pass >> i & 1 == 1) {
                    keep(g + i, u[i], kn[i]);
                }
            }
            r = g + 4;
        }
        for r in r..run.end {
            let (ub, known) = super::first_of(l, q, r, q.rest);
            if ub >= cut {
                keep(r, ub, known);
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn first_level_avx2<const P: usize>(l: &Level, runs: &[Range<usize>], q: &QLevel, cut: f32, keep: &mut impl FnMut(usize, f32, f32)) {
    first_level_with::<P, Avx2<P>>(l, runs, q, cut, keep)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn first_level_vnni<const P: usize>(l: &Level, runs: &[Range<usize>], q: &QLevel, cut: f32, keep: &mut impl FnMut(usize, f32, f32)) {
    first_level_with::<P, Vnni<P>>(l, runs, q, cut, keep)
}

/// `first_level_c` on the kernel `isa` picks; false if it has none (the plain loop is left to do it).
/// `isa` must not be above the machine's.
pub(super) fn first_level<const P: usize>(isa: Isa, l: &Level, runs: &[Range<usize>], q: &QLevel, cut: f32, keep: &mut impl FnMut(usize, f32, f32)) -> bool {
    assert!(isa <= self::isa());
    // SAFETY: the machine has what the kernel is compiled for (asserted).
    unsafe {
        match isa {
            Isa::Vnni => first_level_vnni::<P>(l, runs, q, cut, keep),
            Isa::Avx2 => first_level_avx2::<P>(l, runs, q, cut, keep),
            _ => return false,
        }
    }
    true
}

/// `rank_c` four centres at a time (the last four overlapping the ones before if need be).
#[inline(always)]
unsafe fn rank_with<const P: usize, K: Dots<P>>(cent: &Level, w: &[i8], scale: f32, out: &mut [f32]) {
    assert!(w.len() == 16 * P && cent.codes.len() == cent.meta.len() * 16 * P && out.len() == cent.meta.len() && out.len() >= 4);
    let (k, scales) = (K::new(w), _mm_set1_ps(scale));
    let mut done = 0;
    while done < out.len() {
        let g = done.min(out.len() - 4);
        // SAFETY: centres g..g + 4 exist (16 P bytes and four floats each), as do out[g..g + 4].
        let dots = k.dots4(std::array::from_fn(|i| cent.codes.as_ptr().add((g + i) * 16 * P)));
        let m = cent.meta.as_ptr().add(g);
        let halves = _mm_setr_ps((*m)[3], (*m.add(1))[3], (*m.add(2))[3], (*m.add(3))[3]);
        _mm_storeu_ps(out.as_mut_ptr().add(g), _mm_sub_ps(_mm_mul_ps(scales, _mm_cvtepi32_ps(dots)), halves));
        done = g + 4;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn rank_avx2<const P: usize>(cent: &Level, w: &[i8], scale: f32, out: &mut [f32]) {
    rank_with::<P, Avx2<P>>(cent, w, scale, out)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn rank_vnni<const P: usize>(cent: &Level, w: &[i8], scale: f32, out: &mut [f32]) {
    rank_with::<P, Vnni<P>>(cent, w, scale, out)
}

/// `rank_c` on the kernel `isa` picks; false if it has none or there are fewer than four centres.
pub(super) fn rank<const P: usize>(isa: Isa, cent: &Level, w: &[i8], scale: f32, out: &mut [f32]) -> bool {
    assert!(isa <= self::isa());
    if out.len() < 4 {
        return false;
    }
    // SAFETY: the machine has what the kernel is compiled for (asserted).
    unsafe {
        match isa {
            Isa::Vnni => rank_vnni::<P>(cent, w, scale, out),
            Isa::Avx2 => rank_avx2::<P>(cent, w, scale, out),
            _ => return false,
        }
    }
    true
}

/// `next_level_with`, the survivors' dot products four at a time (the last group padded with
/// its own last row) and each survivor then grown by `grow` as the plain loop grows it.
#[inline(always)]
unsafe fn next_level_with<const P: usize, K: Dots<P>>(l: &Level, q: &QLevel, cut: f32, alive: &mut Vec<(f32, usize, f32)>) {
    assert!(q.w.len() == 16 * P && l.codes.len() == l.meta.len() * 16 * P);
    let k = K::new(&q.w);
    let (n, mut kept, mut i) = (alive.len(), 0, 0);
    while i < n {
        let m = (n - i).min(4);
        let group: [(f32, usize, f32); 4] = std::array::from_fn(|j| alive[i + j.min(m - 1)]);
        assert!(group.iter().all(|a| a.1 < l.meta.len()));
        // SAFETY: each row is one of the level's (asserted): 16 P bytes of codes.
        let mut dots = [0i32; 4];
        _mm_storeu_si128(dots.as_mut_ptr().cast(), k.dots4(group.map(|a| l.codes.as_ptr().add(a.1 * 16 * P))));
        for j in 0..m {
            let (_, r, known) = group[j];
            let (ub, known) = grow(l, q, r, known, dots[j]);
            alive[kept] = (ub, r, known); // (kept <= i + j: no survivor not yet read is written over)
            kept += (ub >= cut) as usize;
        }
        i += m;
    }
    alive.truncate(kept);
}

#[target_feature(enable = "avx2")]
unsafe fn next_level_avx2<const P: usize>(l: &Level, q: &QLevel, cut: f32, alive: &mut Vec<(f32, usize, f32)>) {
    next_level_with::<P, Avx2<P>>(l, q, cut, alive)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn next_level_vnni<const P: usize>(l: &Level, q: &QLevel, cut: f32, alive: &mut Vec<(f32, usize, f32)>) {
    next_level_with::<P, Vnni<P>>(l, q, cut, alive)
}

/// `next_level` for a level of 16 P coordinates on the kernel `isa` picks; false if it has none.
pub(super) fn next_level<const P: usize>(isa: Isa, l: &Level, q: &QLevel, cut: f32, alive: &mut Vec<(f32, usize, f32)>) -> bool {
    assert!(isa <= self::isa());
    // SAFETY: the machine has what the kernel is compiled for (asserted).
    unsafe {
        match isa {
            Isa::Vnni => next_level_vnni::<P>(l, q, cut, alive),
            Isa::Avx2 => next_level_avx2::<P>(l, q, cut, alive),
            _ => return false,
        }
    }
    true
}
