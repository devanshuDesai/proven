//! The scan's kernels for x86-64, chosen when the program runs: a host built for the baseline
//! (SSE2 only, as a Postgres extension is) still gets the machine's own instructions. Each kernel
//! runs a whole sweep inside one function compiled for its instructions, picked once per sweep,
//! never per row.
//!
//! The integer dot products are exact, so they equal the plain loop's whatever the order; the
//! float arithmetic after them is the plain code's, operation for operation (`fma` as this build
//! rounds it), so every bound and every kept row is bit for bit what the plain code gives.

use super::{grow, Level, QLevel, QSketch};
use crate::check::{self, Sums};
use crate::{Sketch, NIBBLE};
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

/// a + b c on eight lanes, rounded as `fma` rounds it in this build.
#[inline(always)]
unsafe fn fma8(a: __m256, b: __m256, c: __m256) -> __m256 {
    #[cfg(target_feature = "fma")]
    return _mm256_fmadd_ps(b, c, a);
    #[cfg(not(target_feature = "fma"))]
    return _mm256_add_ps(a, _mm256_mul_ps(b, c));
}

/// a + b c on sixteen lanes, rounded as `fma` rounds it in this build.
#[inline(always)]
unsafe fn fma16(a: __m512, b: __m512, c: __m512) -> __m512 {
    #[cfg(target_feature = "fma")]
    return _mm512_fmadd_ps(b, c, a);
    #[cfg(not(target_feature = "fma"))]
    return _mm512_add_ps(a, _mm512_mul_ps(b, c));
}

/// A query's int8 weights (16 P of them, none -128) made ready for one kind of kernel, and
/// <w, row> for four rows of `ROW` bytes at once (16 P int8 codes, or 16 P codes of 4 bits).
trait Dots<const P: usize> {
    /// Bytes of a row's codes.
    const ROW: usize;
    unsafe fn new(w: &[i8]) -> Self;
    /// # Safety
    /// Each pointer is to `ROW` readable bytes.
    unsafe fn dots4(&self, rows: [*const i8; 4]) -> __m128i;
}

/// Four rows' sixteen 32-bit sums each, folded into one sum a row.
#[inline(always)]
unsafe fn fold4(a: __m512i, b: __m512i, c: __m512i, d: __m512i) -> __m128i {
    // Fold the four rows' sixteen sums into a 128-bit lane each, then each lane into one sum.
    let ab = _mm512_add_epi32(_mm512_shuffle_i64x2::<0b01_00_01_00>(a, b), _mm512_shuffle_i64x2::<0b11_10_11_10>(a, b));
    let cd = _mm512_add_epi32(_mm512_shuffle_i64x2::<0b01_00_01_00>(c, d), _mm512_shuffle_i64x2::<0b11_10_11_10>(c, d));
    let v = _mm512_add_epi32(_mm512_shuffle_i64x2::<0b10_00_10_00>(ab, cd), _mm512_shuffle_i64x2::<0b11_01_11_01>(ab, cd));
    let v = _mm512_add_epi32(v, _mm512_shuffle_epi32::<0b01_00_11_10>(v));
    let v = _mm512_add_epi32(v, _mm512_shuffle_epi32::<0b10_11_00_01>(v));
    _mm512_castsi512_si128(_mm512_permutexvar_epi32(_mm512_setr_epi32(0, 4, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), v))
}

/// `len` weights from `p` as 64-byte vectors, the last masked to them (zeros past the last), then
/// vectors of zeros: as a kernel takes a query's weights, made where it starts (a search under a
/// sparse filter starts one for every few rows). (Loaded in a loop: built by `array::from_fn`
/// from a zero-padded copy, it was a call a vector where the kernels add sums as they read.)
///
/// # Safety
/// AVX-512 F and BW; `len` bytes readable from p, `len` at most 64 V.
#[inline(always)]
unsafe fn vectors<const V: usize>(p: *const i8, len: usize) -> [__m512i; V] {
    debug_assert!(len <= 64 * V);
    let mut v = [_mm512_setzero_si512(); V];
    let mut c = 0;
    while 64 * c < len && c < V {
        let left = len - 64 * c;
        v[c] = if left >= 64 { _mm512_loadu_si512(p.add(64 * c).cast()) } else { _mm512_maskz_loadu_epi8((1u64 << left) - 1, p.add(64 * c)) };
        c += 1;
    }
    v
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
    const ROW: usize = 16 * P;
    #[inline(always)]
    unsafe fn new(w: &[i8]) -> Self {
        assert!(w.len() == 16 * P && P <= 32);
        Vnni {
            w: vectors(w.as_ptr(), 16 * P),
            tail: if P % 4 == 0 { !0 } else { (1u64 << (16 * (P % 4))) - 1 },
            bias: _mm_set1_epi32(128 * w.iter().map(|&x| x as i32).sum::<i32>()),
        }
    }

    #[inline(always)]
    unsafe fn dots4(&self, rows: [*const i8; 4]) -> __m128i {
        _mm_sub_epi32(fold4(self.row(rows[0]), self.row(rows[1]), self.row(rows[2]), self.row(rows[3])), self.bias)
    }
}

/// A level of 4 bits on vpdpbusd: its nibbles are unsigned bytes already, so each 64 bytes of a
/// row are taken apart by a mask (its low nibbles: coordinates of the first half, in order) and a
/// shift and the mask (its high ones: the second half's), each multiplied by its half of the
/// weights, and `NIBBLE` sum(w) is taken off the end. Exact for any bytes.
struct Vnni4<const P: usize> {
    lo: [__m512i; 4], // the first half's weights, 64 at a time, zeros past the last
    hi: [__m512i; 4], // the second half's
    tail: __mmask64,  // the bytes of the last 64 that are the row's, if 8 P is not a multiple of 64
    bias: __m128i,    // NIBBLE sum(w)
}

impl<const P: usize> Vnni4<P> {
    /// One row's sixteen partial sums (moved up by NIBBLE sum(w)).
    #[inline(always)]
    unsafe fn row(&self, p: *const i8) -> __m512i {
        let low = _mm512_set1_epi8(15);
        let mut s = _mm512_setzero_si512();
        for c in 0..8 * P / 64 {
            let x = _mm512_loadu_si512(p.add(64 * c).cast());
            s = _mm512_dpbusd_epi32(s, _mm512_and_si512(x, low), self.lo[c]);
            s = _mm512_dpbusd_epi32(s, _mm512_and_si512(_mm512_srli_epi16::<4>(x), low), self.hi[c]);
        }
        if 8 * P % 64 != 0 {
            // (a masked load reads nothing past the row; the bytes it leaves meet zero weights)
            let x = _mm512_maskz_loadu_epi8(self.tail, p.add(8 * P / 64 * 64));
            s = _mm512_dpbusd_epi32(s, _mm512_and_si512(x, low), self.lo[8 * P / 64]);
            s = _mm512_dpbusd_epi32(s, _mm512_and_si512(_mm512_srli_epi16::<4>(x), low), self.hi[8 * P / 64]);
        }
        s
    }
}

impl<const P: usize> Dots<P> for Vnni4<P> {
    const ROW: usize = 8 * P;
    #[inline(always)]
    unsafe fn new(w: &[i8]) -> Self {
        assert!(w.len() == 16 * P && P <= 32 && P % 2 == 0);
        Vnni4 {
            lo: vectors(w.as_ptr(), 8 * P),
            hi: vectors(w.as_ptr().add(8 * P), 8 * P),
            tail: if 8 * P % 64 == 0 { !0 } else { (1u64 << (8 * P % 64)) - 1 },
            bias: _mm_set1_epi32(NIBBLE * w.iter().map(|&x| x as i32).sum::<i32>()),
        }
    }

    #[inline(always)]
    unsafe fn dots4(&self, rows: [*const i8; 4]) -> __m128i {
        _mm_sub_epi32(fold4(self.row(rows[0]), self.row(rows[1]), self.row(rows[2]), self.row(rows[3])), self.bias)
    }
}

/// A level of 4 bits on vpmaddubsw: the nibbles (unsigned) times the weights (signed), a pair at
/// most 2 x 15 x 128 = 3840 in 16 bits, then summed in 32. Taken apart as `Vnni4` takes them, 32
/// bytes at a time.
struct Avx2Four<const P: usize> {
    lo: [__m256i; 8], // the first half's weights, 32 at a time (the last 16 in a low half if 8 P is not a multiple of 32)
    hi: [__m256i; 8],
    bias: __m128i,
}

impl<const P: usize> Avx2Four<P> {
    /// One row's eight partial sums (moved up by NIBBLE sum(w)).
    #[inline(always)]
    unsafe fn row(&self, p: *const i8) -> __m256i {
        let (ones, low) = (_mm256_set1_epi16(1), _mm256_set1_epi8(15));
        let mut s = _mm256_setzero_si256();
        for c in 0..8 * P / 32 {
            let x = _mm256_loadu_si256(p.add(32 * c).cast());
            s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(x, low), self.lo[c]), ones));
            s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(x), low), self.hi[c]), ones));
        }
        if 8 * P % 32 != 0 {
            let (x, c, low) = (_mm_loadu_si128(p.add(8 * P / 32 * 32).cast()), 8 * P / 32, _mm_set1_epi8(15));
            let a = _mm_madd_epi16(_mm_maddubs_epi16(_mm_and_si128(x, low), _mm256_castsi256_si128(self.lo[c])), _mm_set1_epi16(1));
            let b = _mm_madd_epi16(_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16::<4>(x), low), _mm256_castsi256_si128(self.hi[c])), _mm_set1_epi16(1));
            s = _mm256_add_epi32(s, _mm256_zextsi128_si256(_mm_add_epi32(a, b)));
        }
        s
    }
}

impl<const P: usize> Dots<P> for Avx2Four<P> {
    const ROW: usize = 8 * P;
    #[inline(always)]
    unsafe fn new(w: &[i8]) -> Self {
        assert!(w.len() == 16 * P && P <= 32 && P % 2 == 0);
        let (mut lo, mut hi) = ([0i8; 256], [0i8; 256]);
        lo[..8 * P].copy_from_slice(&w[..8 * P]);
        hi[..8 * P].copy_from_slice(&w[8 * P..]);
        Avx2Four {
            lo: std::array::from_fn(|c| _mm256_loadu_si256(lo.as_ptr().add(32 * c).cast())),
            hi: std::array::from_fn(|c| _mm256_loadu_si256(hi.as_ptr().add(32 * c).cast())),
            bias: _mm_set1_epi32(NIBBLE * w.iter().map(|&x| x as i32).sum::<i32>()),
        }
    }

    #[inline(always)]
    unsafe fn dots4(&self, rows: [*const i8; 4]) -> __m128i {
        let (a, b, c, d) = (self.row(rows[0]), self.row(rows[1]), self.row(rows[2]), self.row(rows[3]));
        let s = _mm256_hadd_epi32(_mm256_hadd_epi32(a, b), _mm256_hadd_epi32(c, d));
        _mm_sub_epi32(_mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s)), self.bias)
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
    const ROW: usize = 16 * P;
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
    numbers_of(std::array::from_fn(|i| meta.add(i)))
}

/// `numbers4` of four rows wherever they are.
///
/// # Safety
/// Each pointer is to a row's numbers.
#[inline(always)]
unsafe fn numbers_of(meta: [*const [f32; 4]; 4]) -> [__m128; 4] {
    let r: [__m128; 4] = meta.map(|m| _mm_loadu_ps(m.cast()));
    let (t0, t1, t2, t3) = (_mm_unpacklo_ps(r[0], r[1]), _mm_unpacklo_ps(r[2], r[3]), _mm_unpackhi_ps(r[0], r[1]), _mm_unpackhi_ps(r[2], r[3]));
    [_mm_movelh_ps(t0, t1), _mm_movehl_ps(t1, t0), _mm_movelh_ps(t2, t3), _mm_movehl_ps(t3, t2)]
}

/// `first_level_c` four rows at a time, as the NEON kernel does it: a run's last few rows are done
/// as its last four, the ones already reported left out; runs shorter than four go a row at a time.
#[inline(always)]
unsafe fn first_level_with<const P: usize, K: Dots<P>, const TWO: bool>(l: &Level, runs: &[Range<usize>], q: &QLevel, cut: f32, keep: &mut impl FnMut(usize, f32, f32), fresh: &mut impl FnMut(usize)) {
    assert!(q.w.len() == 16 * P && l.bytes() == 16 * P && TWO == !q.fine.is_empty());
    let (k, fine) = (K::new(&q.w), K::new(if TWO { &q.fine } else { &q.w }));
    let (scale, fine_scale, half, norm, rest, cuts) = (_mm_set1_ps(q.scale), _mm_set1_ps(q.fine_scale), _mm_set1_ps(q.half), _mm_set1_ps(q.norm), _mm_set1_ps(q.rest), _mm_set1_ps(cut));
    for run in runs {
        assert!(run.start <= run.end && run.end <= l.n);
        let mut r = run.start; // rows below r are done
        while r < run.end && run.len() >= 4 {
            let g = r.min(run.end - 4); // the four rows g..g + 4 are in the run
            // SAFETY (the caller's, and): rows g..g + 4 exist, 16 P bytes of codes and four floats each.
            let rows: [*const i8; 4] = std::array::from_fn(|i| l.codes.as_ptr().add((g + i) * l.stride));
            let known = _mm_mul_ps(scale, _mm_cvtepi32_ps(k.dots4(rows)));
            let known = if TWO { fma4(known, fine_scale, _mm_cvtepi32_ps(fine.dots4(rows))) } else { known };
            let [l1, err, rho, halves] = if l.mstride == 1 { numbers4(l.meta.as_ptr().add(g)) } else { numbers_of(std::array::from_fn(|i| l.meta.as_ptr().add((g + i) * l.mstride))) };
            let known = fma4(fma4(known, half, l1), norm, err);
            let ub = _mm_sub_ps(fma4(known, rest, rho), halves);
            let pass = _mm_movemask_ps(_mm_cmpge_ps(ub, cuts));
            (r - g..4).for_each(|i| fresh(g + i));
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
            fresh(r);
            let (ub, known) = super::first_of(l, q, r, q.rest);
            if ub >= cut {
                keep(r, ub, known);
            }
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn first_level_avx2<const P: usize>(l: &Level, runs: &[Range<usize>], q: &QLevel, cut: f32, keep: &mut impl FnMut(usize, f32, f32)) {
    let fresh = &mut |_| {};
    if q.fine.is_empty() { first_level_with::<P, Avx2<P>, false>(l, runs, q, cut, keep, fresh) } else { first_level_with::<P, Avx2<P>, true>(l, runs, q, cut, keep, fresh) }
}

/// Adds rows' sums (`check::Sums`) as a kernel reads them, its rows' bytes in the first-level
/// cache then: per row its codes (`N - 1` vectors of 64 bytes, the last masked to `bytes`) and its
/// four numbers (a vector of their own), each vector one vpdpwssd into its place's lanes and one
/// addition a row into Fletcher's second sum (`check::wide::Run`), multiplied out every
/// `check::CHUNK` rows. The rows are a stream (`check::stream`): the k-th row the kernel reads is
/// unit k, whatever runs they lie in.
///
/// With `ID`, a row's id is one more vector of its own after its numbers (a row at the last level,
/// `check::row_spans`).
struct Adder<'s, const N: usize, const ID: bool = false> {
    sums: &'s mut Sums,
    m: *const u32,
    tail: __mmask64,
    run: check::wide::Run<N>,
    /// Rows added so far.
    k: usize,
}

impl<'s, const N: usize, const ID: bool> Adder<'s, N, ID> {
    /// Vectors of codes a row has.
    const CODES: usize = N - 1 - ID as usize;

    #[inline(always)]
    unsafe fn new(sums: &'s mut Sums, bytes: usize) -> Self {
        assert!(bytes.div_ceil(64) == Self::CODES && Self::CODES > 0);
        // (a row's N vectors' multipliers, and one more: `check::mults_for`)
        let m = check::mults(16 * N + 1).as_ptr();
        Adder { sums, m, tail: if bytes % 64 == 0 { !0 } else { (1u64 << (bytes % 64)) - 1 }, run: check::wide::Run::new(), k: 0 }
    }

    /// The next row: its codes at `codes`, its numbers at `meta` (and with `ID` its id at `id`).
    #[inline(always)]
    unsafe fn add(&mut self, codes: *const i8, meta: *const [f32; 4], id: *const u64) {
        self.run.start(self.k, self.sums, self.m);
        self.k += 1;
        for v in 0..Self::CODES {
            let x = if v + 1 < Self::CODES { _mm512_loadu_si512(codes.add(64 * v).cast()) } else { _mm512_maskz_loadu_epi8(self.tail, codes.add(64 * v)) };
            self.run.add_vnni(v, x);
        }
        self.run.add_vnni(Self::CODES, _mm512_zextsi128_si512(_mm_loadu_si128(meta.cast())));
        if ID {
            self.run.add_vnni(N - 1, _mm512_zextsi128_si512(_mm_loadl_epi64(id.cast())));
        }
        self.run.next();
    }

    /// The rows so far into `sums`.
    #[inline(always)]
    unsafe fn flush(&mut self) {
        self.run.flush(self.sums, self.m);
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn first_level_vnni<const P: usize>(l: &Level, runs: &[Range<usize>], q: &QLevel, cut: f32, keep: &mut impl FnMut(usize, f32, f32), sum: Option<&mut Sums>) {
    macro_rules! go {
        ($fresh:expr) => {
            if q.fine.is_empty() { first_level_with::<P, Vnni<P>, false>(l, runs, q, cut, keep, $fresh) } else { first_level_with::<P, Vnni<P>, true>(l, runs, q, cut, keep, $fresh) }
        };
    }
    match sum {
        None => go!(&mut |_| {}),
        Some(sums) => {
            // (16 P bytes of codes, P at most 24: at most 6 vectors, and one of numbers)
            macro_rules! summed {
                ($n:literal) => {{
                    let mut adder = Adder::<$n>::new(sums, 16 * P);
                    go!(&mut |r: usize| adder.add(l.codes.as_ptr().add(r * l.stride), l.meta.as_ptr().add(r * l.mstride), std::ptr::null()));
                    adder.flush();
                }};
            }
            match (16 * P).div_ceil(64) {
                1 => summed!(2),
                2 => summed!(3),
                3 => summed!(4),
                4 => summed!(5),
                5 => summed!(6),
                6 => summed!(7),
                v => unreachable!("a first level of {v} vectors"),
            }
        }
    }
}

/// `first_level_c` on the kernel `isa` picks; false if it has none (the plain loop is left to do it).
/// `isa` must not be above the machine's. Where the kernel is AVX-512's, it also adds the sums of
/// the rows it reads (their codes and numbers, as a stream in the order of `runs`: `check::stream`)
/// to `sum`, and takes it (leaves None).
pub(super) fn first_level<const P: usize>(isa: Isa, l: &Level, runs: &[Range<usize>], q: &QLevel, cut: f32, keep: &mut impl FnMut(usize, f32, f32), sum: &mut Option<&mut Sums>) -> bool {
    assert!(isa <= self::isa());
    // SAFETY: the machine has what the kernel is compiled for (asserted).
    unsafe {
        match isa {
            Isa::Vnni => first_level_vnni::<P>(l, runs, q, cut, keep, sum.take()),
            Isa::Avx2 => first_level_avx2::<P>(l, runs, q, cut, keep),
            _ => return false,
        }
    }
    true
}

/// `super::first_rows` four rows at a time (the last group padded with its own last row), each
/// group's numbers gathered and transposed, the arithmetic `first_level_with`'s.
#[inline(always)]
unsafe fn first_rows_with<const P: usize, K: Dots<P>, const TWO: bool>(l: &Level, rows: &[usize], q: &QLevel, each: &mut impl FnMut(usize, f32, f32), fresh: &mut impl FnMut(usize)) {
    assert!(q.w.len() == 16 * P && l.bytes() == 16 * P && rows.iter().all(|&r| r < l.n) && TWO == !q.fine.is_empty());
    let (k, fine) = (K::new(&q.w), K::new(if TWO { &q.fine } else { &q.w }));
    let (scale, fine_scale, half, norm, rest) = (_mm_set1_ps(q.scale), _mm_set1_ps(q.fine_scale), _mm_set1_ps(q.half), _mm_set1_ps(q.norm), _mm_set1_ps(q.rest));
    for group in rows.chunks(4) {
        let m = group.len();
        let g: [usize; 4] = std::array::from_fn(|j| group[j.min(m - 1)]);
        // SAFETY (the caller's, and): each row is one of the level's (asserted): 16 P bytes of codes and four floats.
        let codes = g.map(|r| l.codes.as_ptr().add(r * l.stride));
        let known = _mm_mul_ps(scale, _mm_cvtepi32_ps(k.dots4(codes)));
        let known = if TWO { fma4(known, fine_scale, _mm_cvtepi32_ps(fine.dots4(codes))) } else { known };
        let [l1, err, rho, halves] = numbers_of(g.map(|r| l.meta.as_ptr().add(r * l.mstride)));
        group.iter().for_each(|&r| fresh(r));
        let known = fma4(fma4(known, half, l1), norm, err);
        let ub = _mm_sub_ps(fma4(known, rest, rho), halves);
        let (mut u, mut kn) = ([0f32; 4], [0f32; 4]);
        _mm_storeu_ps(u.as_mut_ptr(), ub);
        _mm_storeu_ps(kn.as_mut_ptr(), known);
        for j in 0..m {
            each(g[j], u[j], kn[j]);
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn first_rows_avx2<const P: usize>(l: &Level, rows: &[usize], q: &QLevel, each: &mut impl FnMut(usize, f32, f32)) {
    let fresh = &mut |_| {};
    if q.fine.is_empty() { first_rows_with::<P, Avx2<P>, false>(l, rows, q, each, fresh) } else { first_rows_with::<P, Avx2<P>, true>(l, rows, q, each, fresh) }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn first_rows_vnni<const P: usize>(l: &Level, rows: &[usize], q: &QLevel, each: &mut impl FnMut(usize, f32, f32), sum: Option<&mut Sums>) {
    macro_rules! go {
        ($fresh:expr) => {
            if q.fine.is_empty() { first_rows_with::<P, Vnni<P>, false>(l, rows, q, each, $fresh) } else { first_rows_with::<P, Vnni<P>, true>(l, rows, q, each, $fresh) }
        };
    }
    match sum {
        None => go!(&mut |_| {}),
        Some(sums) => {
            // (as `first_level_vnni`: rows as a stream, in the order given)
            macro_rules! summed {
                ($n:literal) => {{
                    let mut adder = Adder::<$n>::new(sums, 16 * P);
                    go!(&mut |r: usize| adder.add(l.codes.as_ptr().add(r * l.stride), l.meta.as_ptr().add(r * l.mstride), std::ptr::null()));
                    adder.flush();
                }};
            }
            match (16 * P).div_ceil(64) {
                1 => summed!(2),
                2 => summed!(3),
                3 => summed!(4),
                4 => summed!(5),
                5 => summed!(6),
                6 => summed!(7),
                v => unreachable!("a first level of {v} vectors"),
            }
        }
    }
}

/// `super::first_rows` on the kernel `isa` picks; false if it has none. Where the kernel is
/// AVX-512's, it also adds the sums of the rows it reads (codes and numbers, a stream in the order
/// given) to `sum`, and takes it.
pub(super) fn first_rows<const P: usize>(isa: Isa, l: &Level, rows: &[usize], q: &QLevel, each: &mut impl FnMut(usize, f32, f32), sum: &mut Option<&mut Sums>) -> bool {
    assert!(isa <= self::isa());
    // SAFETY: the machine has what the kernel is compiled for (asserted).
    unsafe {
        match isa {
            Isa::Vnni => first_rows_vnni::<P>(l, rows, q, each, sum.take()),
            Isa::Avx2 => first_rows_avx2::<P>(l, rows, q, each),
            _ => return false,
        }
    }
    true
}

/// Centres ahead of the four ranked that `rank_with` asks for. (On Cohere's 15,627 centres of 128
/// bytes, from memory: 194 us to rank them without, 146 with; 16 to 256 ahead all did about as well
/// from memory, and from 128 on worse from cache.)
const RANK_AHEAD: usize = 64;

/// `rank_c` four centres at a time (the last four overlapping the ones before if need be).
#[inline(always)]
unsafe fn rank_with<const P: usize, K: Dots<P>>(cent: &Level, w: &[i8], scale: f32, out: &mut [f32], fresh: &mut impl FnMut(usize)) {
    assert!(w.len() == 16 * P && cent.codes.len() == cent.meta.len() * 16 * P && out.len() == cent.meta.len() && out.len() >= 4);
    let (k, scales) = (K::new(w), _mm_set1_ps(scale));
    let (codes, meta) = (cent.codes.as_ptr().cast::<u8>(), cent.meta.as_ptr().cast::<u8>());
    let mut done = 0;
    while done < out.len() {
        let g = done.min(out.len() - 4);
        // (the centres a few KB on asked for now: read in order from memory, the machine's own
        // prefetching left a search waiting on them, the more so with the sums' work between; a
        // prefetch does not fault, and past the end asks for nothing)
        for o in (0..64 * P).step_by(64) {
            _mm_prefetch::<_MM_HINT_T0>(codes.wrapping_add((g + RANK_AHEAD) * 16 * P + o).cast());
        }
        _mm_prefetch::<_MM_HINT_T0>(meta.wrapping_add((g + RANK_AHEAD) * 16).cast());
        // SAFETY: centres g..g + 4 exist (16 P bytes and four floats each), as do out[g..g + 4].
        let dots = k.dots4(std::array::from_fn(|i| cent.codes.as_ptr().add((g + i) * 16 * P)));
        let m = cent.meta.as_ptr().add(g);
        let halves = _mm_setr_ps((*m)[3], (*m.add(1))[3], (*m.add(2))[3], (*m.add(3))[3]);
        _mm_storeu_ps(out.as_mut_ptr().add(g), _mm_sub_ps(_mm_mul_ps(scales, _mm_cvtepi32_ps(dots)), halves));
        (done - g..4).for_each(|i| fresh(g + i));
        done = g + 4;
    }
}

#[target_feature(enable = "avx2")]
unsafe fn rank_avx2<const P: usize>(cent: &Level, w: &[i8], scale: f32, out: &mut [f32]) {
    rank_with::<P, Avx2<P>>(cent, w, scale, out, &mut |_| {})
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn rank_vnni<const P: usize>(cent: &Level, w: &[i8], scale: f32, out: &mut [f32], sum: Option<&mut Sums>) {
    match sum {
        None => rank_with::<P, Vnni<P>>(cent, w, scale, out, &mut |_| {}),
        Some(sums) => {
            // (16 P bytes of codes, P at most 8: at most 2 vectors, and one of numbers)
            macro_rules! summed {
                ($n:literal) => {{
                    let mut adder = Adder::<$n>::new(sums, 16 * P);
                    rank_with::<P, Vnni<P>>(cent, w, scale, out, &mut |c: usize| adder.add(cent.codes.as_ptr().add(c * 16 * P), cent.meta.as_ptr().add(c), std::ptr::null()));
                    adder.flush();
                }};
            }
            if P <= 4 { summed!(2) } else { summed!(3) }
        }
    }
}

/// `rank_c` on the kernel `isa` picks; false if it has none or there are fewer than four centres.
/// Where the kernel is AVX-512's, it also adds the centres' sums to `sum`, and takes it.
pub(super) fn rank<const P: usize>(isa: Isa, cent: &Level, w: &[i8], scale: f32, out: &mut [f32], sum: &mut Option<&mut Sums>) -> bool {
    assert!(isa <= self::isa());
    if out.len() < 4 {
        return false;
    }
    // SAFETY: the machine has what the kernel is compiled for (asserted).
    unsafe {
        match isa {
            Isa::Vnni => rank_vnni::<P>(cent, w, scale, out, sum.take()),
            Isa::Avx2 => rank_avx2::<P>(cent, w, scale, out),
            _ => return false,
        }
    }
    true
}

/// `super::Lead`'s bound for every centre into each row's `ub` (padded to sixteen, as `half` and
/// `rest` are), and for each row the centre whose bound is highest (the first of equals). A row is
/// (w, scale, sw). The centres go by in chunks of 32 blocks (36 KB), each read for every row before
/// the next, so many rows read them from memory once; each row's bounds are computed alike
/// whatever the other rows.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn lead_bounds_vnni(blocks: &[u8], half: &[f32], rest: &[f32], rows: &[(&[i8], f32, f32)], ubs: &mut [Vec<f32>]) -> Vec<usize> {
    const G: usize = super::LEAD / 4;
    const CHUNK: usize = 32;
    let n = half.len();
    assert!(n > 0 && n % 16 == 0 && rest.len() == n && blocks.len() == n * super::LEAD && ubs.len() == rows.len());
    assert!(ubs.iter().all(|ub| ub.len() == n) && rows.iter().all(|r| r.0.len() > super::LEAD));
    let mut state = vec![(_mm512_set1_ps(f32::NEG_INFINITY), _mm512_setzero_si512()); rows.len()];
    for c0 in (0..n / 16).step_by(CHUNK) {
        for ((&(w, scale, sw), ub), (best, at)) in rows.iter().zip(ubs.iter_mut()).zip(state.iter_mut()) {
            // four of w's bytes in every lane, for each four coordinates; and 128 sum(w), which
            // moving the codes up by 128 adds to every sum
            let ws: [__m512i; G] = std::array::from_fn(|g| _mm512_set1_epi32(i32::from_le_bytes(std::array::from_fn(|j| w[4 * g + j] as u8))));
            let bias = _mm512_set1_epi32(128 * w[..super::LEAD].iter().map(|&x| x as i32).sum::<i32>());
            let (scales, sws) = (_mm512_set1_ps(scale), _mm512_set1_ps(sw));
            for b in c0..(c0 + CHUNK).min(n / 16) {
                // SAFETY: block b's 16 LEAD bytes and centres 16 b..16 b + 16 of `half`, `rest` and `ub` exist (asserted).
                let p = blocks.as_ptr().add(b * 16 * super::LEAD);
                let (mut s0, mut s1) = (_mm512_setzero_si512(), _mm512_setzero_si512());
                for g in (0..G).step_by(2) {
                    s0 = _mm512_dpbusd_epi32(s0, _mm512_loadu_si512(p.add(64 * g).cast()), ws[g]);
                    s1 = _mm512_dpbusd_epi32(s1, _mm512_loadu_si512(p.add(64 * g + 64).cast()), ws[g + 1]);
                }
                let dots = _mm512_sub_epi32(_mm512_add_epi32(s0, s1), bias);
                let r = _mm512_sub_ps(_mm512_mul_ps(scales, _mm512_cvtepi32_ps(dots)), _mm512_loadu_ps(half.as_ptr().add(16 * b)));
                let u = _mm512_fmadd_ps(sws, _mm512_loadu_ps(rest.as_ptr().add(16 * b)), r);
                _mm512_storeu_ps(ub.as_mut_ptr().add(16 * b), u);
                let up = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(u, *best);
                *best = _mm512_mask_blend_ps(up, *best, u);
                *at = _mm512_mask_blend_epi32(up, *at, _mm512_set1_epi32(b as i32));
            }
        }
    }
    state
        .iter()
        .map(|&(best, at)| {
            let (mut bv, mut bb) = ([0f32; 16], [0i32; 16]);
            _mm512_storeu_ps(bv.as_mut_ptr(), best);
            _mm512_storeu_si512(bb.as_mut_ptr().cast(), at);
            (0..16).map(|i| (bv[i], 16 * bb[i] as usize + i)).fold((f32::NEG_INFINITY, 0), |m, (v, l)| if v > m.0 || (v == m.0 && l < m.1) { (v, l) } else { m }).1
        })
        .collect()
}

/// Pushes (0, l) for each centre l below `lists` whose bound in `ub` is at least `bar`, in order.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn lead_over_vnni(ub: &[f32], lists: usize, bar: f32, out: &mut Vec<(f32, usize)>) {
    let bars = _mm512_set1_ps(bar);
    for b in 0..ub.len() / 16 {
        // SAFETY: ub[16 b..16 b + 16] exist.
        let mut m = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(_mm512_loadu_ps(ub.as_ptr().add(16 * b)), bars);
        while m != 0 {
            let l = 16 * b + m.trailing_zeros() as usize;
            if l < lists {
                out.push((0.0, l));
            }
            m &= m - 1;
        }
    }
}

/// `lead_bounds_vnni`; only on a machine with the kernel (`isa` is `Vnni`).
pub(super) fn lead_bounds(blocks: &[u8], half: &[f32], rest: &[f32], rows: &[(&[i8], f32, f32)], ubs: &mut [Vec<f32>]) -> Vec<usize> {
    assert!(isa() == Isa::Vnni);
    // SAFETY: the machine has what the kernel is compiled for (asserted).
    unsafe { lead_bounds_vnni(blocks, half, rest, rows, ubs) }
}

/// `lead_over_vnni`; only on a machine with the kernel (`isa` is `Vnni`).
pub(super) fn lead_over(ub: &[f32], lists: usize, bar: f32, out: &mut Vec<(f32, usize)>) {
    assert!(isa() == Isa::Vnni);
    // SAFETY: the machine has what the kernel is compiled for (asserted).
    unsafe { lead_over_vnni(ub, lists, bar, out) }
}

/// `super::rank_some` four centres at a time, wherever they lie (the last group padded with its
/// own last), each as `rank_with` computes it.
#[inline(always)]
unsafe fn rank_some_with<const P: usize, K: Dots<P>>(cent: &Level, w: &[i8], scale: f32, order: &mut [(f32, usize)]) {
    assert!(w.len() == 16 * P && cent.codes.len() == cent.meta.len() * 16 * P && order.iter().all(|o| o.1 < cent.meta.len()));
    let (k, scales) = (K::new(w), _mm_set1_ps(scale));
    for group in order.chunks_mut(4) {
        let m = group.len();
        let g: [usize; 4] = std::array::from_fn(|j| group[j.min(m - 1)].1);
        // SAFETY: each is one of the centres (asserted): 16 P bytes and four floats.
        let dots = k.dots4(g.map(|c| cent.codes.as_ptr().add(c * 16 * P)));
        let halves = _mm_setr_ps(cent.meta[g[0]][3], cent.meta[g[1]][3], cent.meta[g[2]][3], cent.meta[g[3]][3]);
        let mut reach = [0f32; 4];
        _mm_storeu_ps(reach.as_mut_ptr(), _mm_sub_ps(_mm_mul_ps(scales, _mm_cvtepi32_ps(dots)), halves));
        for j in 0..m {
            group[j].0 = -reach[j];
        }
    }
}

#[target_feature(enable = "avx2")]
unsafe fn rank_some_avx2<const P: usize>(cent: &Level, w: &[i8], scale: f32, order: &mut [(f32, usize)]) {
    rank_some_with::<P, Avx2<P>>(cent, w, scale, order)
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn rank_some_vnni<const P: usize>(cent: &Level, w: &[i8], scale: f32, order: &mut [(f32, usize)]) {
    rank_some_with::<P, Vnni<P>>(cent, w, scale, order)
}

/// `super::rank_some` on the kernel `isa` picks; false if it has none.
pub(super) fn rank_some<const P: usize>(isa: Isa, cent: &Level, w: &[i8], scale: f32, order: &mut [(f32, usize)]) -> bool {
    assert!(isa <= self::isa());
    // SAFETY: the machine has what the kernel is compiled for (asserted).
    unsafe {
        match isa {
            Isa::Vnni => rank_some_vnni::<P>(cent, w, scale, order),
            Isa::Avx2 => rank_some_avx2::<P>(cent, w, scale, order),
            _ => return false,
        }
    }
    true
}

/// `next_level_with`, the survivors' dot products four at a time (the last group padded with
/// its own last row) and each survivor then grown by `grow` as the plain loop grows it.
#[inline(always)]
unsafe fn next_level_with<const P: usize, K: Dots<P>, const TWO: bool>(l: &Level, q: &QLevel, cut: f32, alive: &mut Vec<(f32, usize, f32)>, fresh: &mut impl FnMut(usize)) {
    assert!(q.w.len() == 16 * P && l.hi - l.lo == 16 * P && l.bytes() == K::ROW && TWO == !q.fine.is_empty());
    let (k, fine) = (K::new(&q.w), K::new(if TWO { &q.fine } else { &q.w }));
    let (n, mut kept, mut i) = (alive.len(), 0, 0);
    while i < n {
        let m = (n - i).min(4);
        let group: [(f32, usize, f32); 4] = std::array::from_fn(|j| alive[i + j.min(m - 1)]);
        assert!(group.iter().all(|a| a.1 < l.n));
        // SAFETY: each row is one of the level's (asserted): `ROW` bytes of codes.
        let codes = group.map(|a| l.codes.as_ptr().add(a.1 * l.stride));
        let (mut dots, mut fines) = ([0i32; 4], [0i32; 4]);
        _mm_storeu_si128(dots.as_mut_ptr().cast(), k.dots4(codes));
        if TWO {
            _mm_storeu_si128(fines.as_mut_ptr().cast(), fine.dots4(codes));
        }
        group[..m].iter().for_each(|a| fresh(a.1));
        for j in 0..m {
            let (_, r, known) = group[j];
            let (ub, known) = grow(l, q, r, known, dots[j], fines[j]);
            alive[kept] = (ub, r, known); // (kept <= i + j: no survivor not yet read is written over)
            kept += (ub >= cut) as usize;
        }
        i += m;
    }
    alive.truncate(kept);
}

#[target_feature(enable = "avx2")]
unsafe fn next_level_avx2<const P: usize>(l: &Level, q: &QLevel, cut: f32, alive: &mut Vec<(f32, usize, f32)>) {
    let fresh = &mut |_| {};
    match (l.bits == 4, q.fine.is_empty()) {
        (false, true) => next_level_with::<P, Avx2<P>, false>(l, q, cut, alive, fresh),
        (false, false) => next_level_with::<P, Avx2<P>, true>(l, q, cut, alive, fresh),
        (true, true) => next_level_with::<P, Avx2Four<P>, false>(l, q, cut, alive, fresh),
        (true, false) => next_level_with::<P, Avx2Four<P>, true>(l, q, cut, alive, fresh),
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn next_level_vnni<const P: usize>(l: &Level, q: &QLevel, cut: f32, alive: &mut Vec<(f32, usize, f32)>, sum: Option<&mut Sums>) {
    macro_rules! go {
        ($fresh:expr) => {
            match (l.bits == 4, q.fine.is_empty()) {
                (false, true) => next_level_with::<P, Vnni<P>, false>(l, q, cut, alive, $fresh),
                (false, false) => next_level_with::<P, Vnni<P>, true>(l, q, cut, alive, $fresh),
                (true, true) => next_level_with::<P, Vnni4<P>, false>(l, q, cut, alive, $fresh),
                (true, false) => next_level_with::<P, Vnni4<P>, true>(l, q, cut, alive, $fresh),
            }
        };
    }
    match sum {
        None => go!(&mut |_| {}),
        Some(sums) => {
            // (as `first_level_vnni`: the survivors as a stream, in their order before the level;
            // a level's codes are 512 bytes at most, 8 vectors, and one of numbers)
            macro_rules! summed {
                ($n:literal) => {{
                    let mut adder = Adder::<$n>::new(sums, l.bytes());
                    go!(&mut |r: usize| adder.add(l.codes.as_ptr().add(r * l.stride), l.meta.as_ptr().add(r * l.mstride), std::ptr::null()));
                    adder.flush();
                }};
            }
            match l.bytes().div_ceil(64) {
                1 => summed!(2),
                2 => summed!(3),
                3 => summed!(4),
                4 => summed!(5),
                5 => summed!(6),
                6 => summed!(7),
                7 => summed!(8),
                8 => summed!(9),
                v => unreachable!("a level of {v} vectors"),
            }
        }
    }
}

/// `next_level` for a level of 16 P coordinates (int8, or of 4 bits if P is even) on the kernel
/// `isa` picks; false if it has none. Where the kernel is AVX-512's, it also adds the sums of the
/// rows it reads (codes and numbers, a stream in the order `alive` has them first) to `sum`, and
/// takes it.
pub(super) fn next_level<const P: usize>(isa: Isa, l: &Level, q: &QLevel, cut: f32, alive: &mut Vec<(f32, usize, f32)>, sum: &mut Option<&mut Sums>) -> bool {
    assert!(isa <= self::isa());
    if l.bits == 4 && P % 2 != 0 {
        return false;
    }
    // SAFETY: the machine has what the kernel is compiled for (asserted).
    unsafe {
        match isa {
            Isa::Vnni => next_level_vnni::<P>(l, q, cut, alive, sum.take()),
            Isa::Avx2 => next_level_avx2::<P>(l, q, cut, alive),
            _ => return false,
        }
    }
    true
}

/// The dot products (`super::level_dots`) of `rows` on level `l`, into `out`, four rows at a
/// time (the last group padded with its own last row), each row's dots with the weights and with
/// the fine weights (0 where the level has none).
#[inline(always)]
unsafe fn level_dots_with<const P: usize, K: Dots<P>, const TWO: bool>(l: &Level, q: &QLevel, rows: &[usize], out: &mut [(i32, i32)], fresh: &mut impl FnMut(usize)) {
    assert!(q.w.len() == 16 * P && l.hi - l.lo == 16 * P && l.bytes() == K::ROW && TWO == !q.fine.is_empty() && out.len() == rows.len());
    let (k, fine) = (K::new(&q.w), K::new(if TWO { &q.fine } else { &q.w }));
    let (n, mut i) = (rows.len(), 0);
    while i < n {
        let m = (n - i).min(4);
        let group: [usize; 4] = std::array::from_fn(|j| rows[i + j.min(m - 1)]);
        assert!(group.iter().all(|&r| r < l.n));
        // SAFETY: each row is one of the level's (asserted): `ROW` bytes of codes.
        let codes = group.map(|r| l.codes.as_ptr().add(r * l.stride));
        let (mut dots, mut fines) = ([0i32; 4], [0i32; 4]);
        _mm_storeu_si128(dots.as_mut_ptr().cast(), k.dots4(codes));
        if TWO {
            _mm_storeu_si128(fines.as_mut_ptr().cast(), fine.dots4(codes));
        }
        for j in 0..m {
            fresh(group[j]);
            out[i + j] = (dots[j], fines[j]);
        }
        i += m;
    }
}

#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn level_dots_vnni<const P: usize>(l: &Level, q: &QLevel, rows: &[usize], ids: Option<&[u64]>, out: &mut [(i32, i32)], sums: &mut Sums) {
    macro_rules! go {
        ($fresh:expr) => {
            match (l.bits == 4, q.fine.is_empty()) {
                (false, true) => level_dots_with::<P, Vnni<P>, false>(l, q, rows, out, $fresh),
                (false, false) => level_dots_with::<P, Vnni<P>, true>(l, q, rows, out, $fresh),
                (true, true) => level_dots_with::<P, Vnni4<P>, false>(l, q, rows, out, $fresh),
                (true, false) => level_dots_with::<P, Vnni4<P>, true>(l, q, rows, out, $fresh),
            }
        };
    }
    // (as `next_level_vnni`: the rows as a stream, in their order; a level's codes are 512 bytes
    // at most, 8 vectors, then one of numbers, and at the last level one of the id)
    macro_rules! summed {
        ($n:literal) => {{
            match ids {
                None => {
                    let mut adder = Adder::<$n>::new(sums, l.bytes());
                    go!(&mut |r: usize| adder.add(l.codes.as_ptr().add(r * l.stride), l.meta.as_ptr().add(r * l.mstride), std::ptr::null()));
                    adder.flush();
                }
                Some(ids) => {
                    assert!(rows.iter().all(|&r| r < ids.len()));
                    let mut adder = Adder::<{ $n + 1 }, true>::new(sums, l.bytes());
                    go!(&mut |r: usize| adder.add(l.codes.as_ptr().add(r * l.stride), l.meta.as_ptr().add(r * l.mstride), ids.as_ptr().add(r)));
                    adder.flush();
                }
            }
        }};
    }
    match l.bytes().div_ceil(64) {
        1 => summed!(2),
        2 => summed!(3),
        3 => summed!(4),
        4 => summed!(5),
        5 => summed!(6),
        6 => summed!(7),
        7 => summed!(8),
        8 => summed!(9),
        v => unreachable!("a level of {v} vectors"),
    }
}

/// The dot products of `rows` on a level of 16 P coordinates (int8, or of 4 bits if P is even),
/// into `out`, on AVX-512's kernel, which also adds the sums of the rows it reads (codes and
/// numbers, and with `ids` each row's id: a row at the last level) to `sums`, a stream in the
/// order of `rows` whose first row is unit 0; false (and nothing done) if the machine has no
/// such kernel.
pub(super) fn level_dots<const P: usize>(l: &Level, q: &QLevel, rows: &[usize], ids: Option<&[u64]>, out: &mut [(i32, i32)], sums: &mut Sums) -> bool {
    if isa() != Isa::Vnni || (l.bits == 4 && P % 2 != 0) {
        return false;
    }
    // SAFETY: the machine has what the kernel is compiled for (just asked).
    unsafe { level_dots_vnni::<P>(l, q, rows, ids, out, sums) };
    true
}

/// `sketch_sweep_plain` on SSSE3's pshufb, a block of sixteen rows at a time.
#[target_feature(enable = "ssse3")]
unsafe fn sketch_sweep_ssse3(s: &Sketch, list: usize, rows: Range<usize>, q: &QSketch, reach: f32, cut: f32, keep: &mut impl FnMut(usize, f32)) {
    let (vecs, bytes) = (s.dims / 8, s.block_bytes());
    let blocks = s.off[list] as usize..s.off[list + 1] as usize;
    assert!(q.tables.len() == 2 * vecs && blocks.end * bytes <= s.blocks.len() && rows.len() <= 16 * blocks.len());
    let away = (q.head2 - 2.0 * reach).max(0.0).sqrt();
    // SAFETY: every block read is inside `s.blocks` (asserted), 16 vecs bytes of bits and 128 of numbers each.
    let (lift, drop, base, eps, mid, wide, cuts) = (_mm_set1_ps(q.lift), _mm_set1_ps(-q.drop), _mm_set1_ps(q.base), _mm_set1_ps(q.eps * away), _mm_set1_ps(q.mid), _mm_set1_ps(q.wide), _mm_set1_ps(cut - reach));
    let (low, zero, tables) = (_mm_set1_epi8(15), _mm_setzero_si128(), q.tables.as_ptr().cast::<__m128i>());
    for (i, b) in blocks.enumerate() {
        let block = s.blocks.as_ptr().add(b * bytes);
        let (mut lo, mut hi) = (zero, zero);
        for v in 0..vecs {
            let x = _mm_loadu_si128(block.add(16 * v).cast());
            // (there is no shift of bytes: shift 16-bit lanes and mask what crossed over)
            let t = _mm_add_epi8(_mm_shuffle_epi8(_mm_loadu_si128(tables.add(2 * v)), _mm_and_si128(x, low)), _mm_shuffle_epi8(_mm_loadu_si128(tables.add(2 * v + 1)), _mm_and_si128(_mm_srli_epi16(x, 4), low)));
            lo = _mm_add_epi16(lo, _mm_unpacklo_epi8(t, zero));
            hi = _mm_add_epi16(hi, _mm_unpackhi_epi8(t, zero));
        }
        let numbers = block.add(16 * vecs).cast::<__m128i>(); // kappa, base, eps, rho: two registers of eight rows each
        for g in 0..4 {
            // rows 4g..4g + 4 of a register of eight 16-bit values, as four 32-bit ones
            let four = |v: __m128i| if g % 2 == 0 { _mm_unpacklo_epi16(v, zero) } else { _mm_unpackhi_epi16(v, zero) };
            let number = |k: usize| _mm_cvtepi32_ps(four(_mm_loadu_si128(numbers.add(2 * k + g / 2))));
            let b16 = _mm_loadu_si128(numbers.add(2 + g / 2));
            let signed = _mm_cvtepi32_ps(_mm_srai_epi32(if g % 2 == 0 { _mm_unpacklo_epi16(b16, b16) } else { _mm_unpackhi_epi16(b16, b16) }, 16));
            let (x, rho) = (_mm_mul_ps(number(2), eps), number(3));
            let y = _mm_mul_ps(rho, wide);
            let known = fma4(fma4(_mm_mul_ps(number(0), fma4(drop, _mm_cvtepi32_ps(four(if g < 2 { lo } else { hi })), lift)), signed, base), rho, mid);
            let ub = _mm_add_ps(known, _mm_sqrt_ps(fma4(_mm_mul_ps(x, x), y, y)));
            let pass = _mm_movemask_ps(_mm_cmpge_ps(ub, cuts));
            if pass != 0 {
                let mut u = [0f32; 4];
                _mm_storeu_ps(u.as_mut_ptr(), ub);
                for j in (0..4).filter(|&j| pass >> j & 1 == 1 && rows.start + 16 * i + 4 * g + j < rows.end) {
                    keep(rows.start + 16 * i + 4 * g + j, u[j]);
                }
            }
        }
    }
}

/// `sketch_sweep_plain` on AVX2: a block's bytes are broadcast to both halves of a register, the
/// low nibbles kept in one half and the high ones in the other, so one shuffle does both of a
/// byte's lookups (a vec's two tables lie side by side); the halves are added up at the end. The
/// rows' numbers and the comparison go eight rows at a time.
#[target_feature(enable = "avx2")]
unsafe fn sketch_sweep_avx2(s: &Sketch, list: usize, rows: Range<usize>, q: &QSketch, reach: f32, cut: f32, keep: &mut impl FnMut(usize, f32)) {
    let (vecs, bytes) = (s.dims / 8, s.block_bytes());
    let blocks = s.off[list] as usize..s.off[list + 1] as usize;
    assert!(q.tables.len() == 2 * vecs && blocks.end * bytes <= s.blocks.len() && rows.len() <= 16 * blocks.len());
    let away = (q.head2 - 2.0 * reach).max(0.0).sqrt();
    let (lift, drop, base, eps, mid, wide, cuts) = (_mm256_set1_ps(q.lift), _mm256_set1_ps(-q.drop), _mm256_set1_ps(q.base), _mm256_set1_ps(q.eps * away), _mm256_set1_ps(q.mid), _mm256_set1_ps(q.wide), _mm256_set1_ps(cut - reach));
    let (low, zero, tables) = (_mm256_set1_epi8(15), _mm256_setzero_si256(), q.tables.as_ptr().cast::<u8>());
    let shifts = _mm256_setr_epi32(0, 0, 0, 0, 4, 4, 4, 4); // the low half keeps the low nibbles, the high half the high
    // SAFETY: every block read is inside `s.blocks` (asserted), 16 vecs bytes of bits and 128 of
    // numbers each; the tables are 32 vecs bytes (asserted).
    for (i, b) in blocks.enumerate() {
        let block = s.blocks.as_ptr().add(b * bytes);
        let (mut lo, mut hi) = (zero, zero); // rows 0..8 and 8..16, low nibbles' lookups in the low half
        for v in 0..vecs {
            let x = _mm256_broadcastsi128_si256(_mm_loadu_si128(block.add(16 * v).cast()));
            let t = _mm256_shuffle_epi8(_mm256_loadu_si256(tables.add(32 * v).cast()), _mm256_and_si256(_mm256_srlv_epi32(x, shifts), low));
            lo = _mm256_add_epi16(lo, _mm256_unpacklo_epi8(t, zero));
            hi = _mm256_add_epi16(hi, _mm256_unpackhi_epi8(t, zero));
        }
        let sums = [_mm_add_epi16(_mm256_castsi256_si128(lo), _mm256_extracti128_si256::<1>(lo)), _mm_add_epi16(_mm256_castsi256_si128(hi), _mm256_extracti128_si256::<1>(hi))];
        let numbers = block.add(16 * vecs); // kappa, base, eps, rho: sixteen 16-bit values each
        for (g, sums) in sums.into_iter().enumerate() {
            let raw = |k: usize| _mm_loadu_si128(numbers.add(32 * k + 16 * g).cast());
            let number = |k: usize| _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(raw(k)));
            let signed = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(raw(1)));
            let (x, rho) = (_mm256_mul_ps(number(2), eps), number(3));
            let y = _mm256_mul_ps(rho, wide);
            let known = fma8(fma8(_mm256_mul_ps(number(0), fma8(drop, _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(sums)), lift)), signed, base), rho, mid);
            let ub = _mm256_add_ps(known, _mm256_sqrt_ps(fma8(_mm256_mul_ps(x, x), y, y)));
            let pass = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GE_OQ>(ub, cuts));
            if pass != 0 {
                let mut u = [0f32; 8];
                _mm256_storeu_ps(u.as_mut_ptr(), ub);
                for j in (0..8).filter(|&j| pass >> j & 1 == 1 && rows.start + 16 * i + 8 * g + j < rows.end) {
                    keep(rows.start + 16 * i + 8 * g + j, u[j]);
                }
            }
        }
    }
}

/// `sketch_sweep_avx2` four vecs to a 512-bit register, a vec to a 128-bit lane, on sketches of
/// at most 32 vecs: the low and high nibbles' lookups are added in 8 bits (each at most 127),
/// and a block's sixteen rows have their numbers done in one register. The same operations on
/// each row as `sketch_sweep_plain`, so the same bits.
#[target_feature(enable = "avx2,avx512f,avx512bw")]
unsafe fn sketch_sweep_avx512(s: &Sketch, list: usize, rows: Range<usize>, q: &QSketch, reach: f32, cut: f32, keep: &mut impl FnMut(usize, f32)) {
    const QUADS: usize = 8;
    let (vecs, bytes) = (s.dims / 8, s.block_bytes());
    let blocks = s.off[list] as usize..s.off[list + 1] as usize;
    assert!(vecs <= 4 * QUADS && q.tables.len() == 2 * vecs && blocks.end * bytes <= s.blocks.len() && rows.len() <= 16 * blocks.len());
    let quads = vecs.div_ceil(4);
    let away = (q.head2 - 2.0 * reach).max(0.0).sqrt();
    let (lift, drop, base, eps, mid, wide, cuts) = (_mm512_set1_ps(q.lift), _mm512_set1_ps(-q.drop), _mm512_set1_ps(q.base), _mm512_set1_ps(q.eps * away), _mm512_set1_ps(q.mid), _mm512_set1_ps(q.wide), _mm512_set1_ps(cut - reach));
    let (low, zero, tables) = (_mm512_set1_epi8(15), _mm512_setzero_si512(), q.tables.as_ptr().cast::<u8>());
    // Eight-byte pieces of the first n of four sixteen-byte runs.
    let first = |n: usize| ((1u32 << (2 * n.min(4))) - 1) as __mmask8;
    // Quad j's tables, vec 4 j + l's in lane l (zeros past the last vec), low nibbles' and high's.
    let (mut lows, mut highs) = ([zero; QUADS], [zero; QUADS]);
    for j in 0..quads {
        // SAFETY: the masks keep the loads inside the 2 vecs tables (asserted).
        let a = _mm512_maskz_loadu_epi64(first(2 * vecs - 8 * j), tables.add(128 * j).cast());
        let b = _mm512_maskz_loadu_epi64(first((2 * vecs).saturating_sub(8 * j + 4)), tables.add(128 * j + 64).cast());
        (lows[j], highs[j]) = (_mm512_shuffle_i64x2::<0b10_00_10_00>(a, b), _mm512_shuffle_i64x2::<0b11_01_11_01>(a, b));
    }
    // SAFETY: every block read is inside `s.blocks` (asserted), 16 vecs bytes of bits (the masks
    // keep the last quad's load inside them) and 128 of numbers each.
    for (i, b) in blocks.enumerate() {
        let block = s.blocks.as_ptr().add(b * bytes);
        let (mut lo, mut hi) = (zero, zero); // rows 0..8 and 8..16, a lane's vecs to each lane
        for j in 0..quads {
            let x = _mm512_maskz_loadu_epi64(first(vecs - 4 * j), block.add(64 * j).cast());
            let t = _mm512_add_epi8(_mm512_shuffle_epi8(lows[j], _mm512_and_si512(x, low)), _mm512_shuffle_epi8(highs[j], _mm512_and_si512(_mm512_srli_epi16::<4>(x), low)));
            lo = _mm512_add_epi16(lo, _mm512_unpacklo_epi8(t, zero));
            hi = _mm512_add_epi16(hi, _mm512_unpackhi_epi8(t, zero));
        }
        let fold = |v: __m512i| {
            let h = _mm256_add_epi16(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v));
            _mm_add_epi16(_mm256_castsi256_si128(h), _mm256_extracti128_si256::<1>(h))
        };
        let sums = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm256_set_m128i(fold(hi), fold(lo))));
        let numbers = block.add(16 * vecs); // kappa, base, eps, rho: sixteen 16-bit values each
        let raw = |k: usize| _mm256_loadu_si256(numbers.add(32 * k).cast());
        let number = |k: usize| _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(raw(k)));
        let signed = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(raw(1)));
        let (x, rho) = (_mm512_mul_ps(number(2), eps), number(3));
        let y = _mm512_mul_ps(rho, wide);
        let known = fma16(fma16(_mm512_mul_ps(number(0), fma16(drop, sums, lift)), signed, base), rho, mid);
        let ub = _mm512_add_ps(known, _mm512_sqrt_ps(fma16(_mm512_mul_ps(x, x), y, y)));
        let mut pass = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(ub, cuts) as u32;
        if pass != 0 {
            let mut u = [0f32; 16];
            _mm512_storeu_ps(u.as_mut_ptr(), ub);
            while pass != 0 {
                let (j, r) = (pass.trailing_zeros() as usize, rows.start + 16 * i + pass.trailing_zeros() as usize);
                if r >= rows.end {
                    break;
                }
                keep(r, u[j]);
                pass &= pass - 1;
            }
        }
    }
}

/// `sketch_sweep` on the kernel `isa` picks; false if it has none.
pub(super) fn sketch_sweep(isa: Isa, s: &Sketch, list: usize, rows: Range<usize>, q: &QSketch, reach: f32, cut: f32, keep: &mut impl FnMut(usize, f32)) -> bool {
    assert!(isa <= self::isa());
    if !super::sketch_kernel(s.dims) {
        return false;
    }
    // SAFETY: the machine has what the kernel is compiled for (asserted).
    unsafe {
        match isa {
            Isa::Vnni if s.dims <= 256 => sketch_sweep_avx512(s, list, rows, q, reach, cut, keep),
            Isa::Vnni | Isa::Avx2 => sketch_sweep_avx2(s, list, rows, q, reach, cut, keep),
            Isa::Ssse3 => sketch_sweep_ssse3(s, list, rows, q, reach, cut, keep),
            Isa::Base => return false,
        }
    }
    true
}

/// Asks for a cache line into the first-level cache (`T0`) or the second (`T1`).
#[inline(always)]
pub(super) fn prefetch<const HINT: i32>(at: *const u8) {
    // SAFETY: a prefetch only hints; it reads nothing and cannot fault.
    unsafe { _mm_prefetch::<HINT>(at.cast()) }
}

/// A = basis a as `rotate` defines it (each coordinate the f32 sum of its sixteen running sums, in
/// order), four rows at a time so each piece of `a` is loaded once for the four and four sums are
/// in flight: each row's sixteen running sums are one 512-bit register, lane for lane the plain
/// loop's, and are added up as it adds them.
#[target_feature(enable = "avx2,avx512f")]
unsafe fn rotate_avx512(basis: &[f32], a: &[f32], out: &mut Vec<f64>) {
    for block in basis.chunks_exact(4 * a.len()) {
        rotate_block_avx512(block, a, out);
    }
}

/// `rotate_avx512` for several rows, each the same A, bit for bit: a block of four rows of the
/// basis (12 KB at 768 dimensions) is read once from memory for all of them.
#[target_feature(enable = "avx2,avx512f")]
unsafe fn rotate_many_avx512(basis: &[f32], rows: &[&[f32]], outs: &mut [Vec<f64>]) {
    for block in basis.chunks_exact(4 * rows[0].len()) {
        for (a, out) in rows.iter().zip(outs.iter_mut()) {
            rotate_block_avx512(block, a, out);
        }
    }
}

/// One block of `rotate_avx512`: the four sums of four rows of the basis with `a`.
#[inline(always)]
unsafe fn rotate_block_avx512(block: &[f32], a: &[f32], out: &mut Vec<f64>) {
    let d = a.len();
    {
        let (p, q) = (block.as_ptr(), a.as_ptr());
        let mut s = [_mm512_setzero_ps(); 4];
        let mut j = 0;
        // SAFETY: every load is of 16 floats starting at most d - 16 in `a` or a d-long row of the block.
        while j + 16 <= d {
            let av = _mm512_loadu_ps(q.add(j));
            for (r, s) in s.iter_mut().enumerate() {
                *s = fma16(*s, _mm512_loadu_ps(p.add(r * d + j)), av);
            }
            j += 16;
        }
        for (r, s) in s.iter().enumerate() {
            let mut lanes = [0f32; 16];
            _mm512_storeu_ps(lanes.as_mut_ptr(), *s);
            out.push(super::finish_dot(&lanes, &block[r * d + j..(r + 1) * d], &a[j..]) as f64);
        }
    }
}

/// `rotate_avx512` with a row's sixteen running sums in two 256-bit registers.
#[target_feature(enable = "avx2")]
unsafe fn rotate_avx2(basis: &[f32], a: &[f32], out: &mut Vec<f64>) {
    for block in basis.chunks_exact(4 * a.len()) {
        rotate_block_avx2(block, a, out);
    }
}

/// `rotate_many_avx512` on `rotate_avx2`'s sums.
#[target_feature(enable = "avx2")]
unsafe fn rotate_many_avx2(basis: &[f32], rows: &[&[f32]], outs: &mut [Vec<f64>]) {
    for block in basis.chunks_exact(4 * rows[0].len()) {
        for (a, out) in rows.iter().zip(outs.iter_mut()) {
            rotate_block_avx2(block, a, out);
        }
    }
}

/// One block of `rotate_avx2`.
#[inline(always)]
unsafe fn rotate_block_avx2(block: &[f32], a: &[f32], out: &mut Vec<f64>) {
    let d = a.len();
    {
        let (p, q) = (block.as_ptr(), a.as_ptr());
        let mut s = [[_mm256_setzero_ps(); 2]; 4];
        let mut j = 0;
        // SAFETY: every load is of 8 floats starting at most d - 8 in `a` or a d-long row of the block.
        while j + 16 <= d {
            let av = [_mm256_loadu_ps(q.add(j)), _mm256_loadu_ps(q.add(j + 8))];
            for (r, s) in s.iter_mut().enumerate() {
                for h in 0..2 {
                    s[h] = fma8(s[h], _mm256_loadu_ps(p.add(r * d + j + 8 * h)), av[h]);
                }
            }
            j += 16;
        }
        for (r, s) in s.iter().enumerate() {
            let mut lanes = [0f32; 16];
            _mm256_storeu_ps(lanes.as_mut_ptr(), s[0]);
            _mm256_storeu_ps(lanes.as_mut_ptr().add(8), s[1]);
            out.push(super::finish_dot(&lanes, &block[r * d + j..(r + 1) * d], &a[j..]) as f64);
        }
    }
}

/// `rotate_avx512` on the basis's f16 copy (`super::HalfBasis`): each sixteen entries of a row
/// widened to f32 (exactly) as they are loaded, then the same sums in the same order, so each
/// coordinate is bit for bit `super::rotate_half_plain`'s. Half the bytes of the f32 basis.
#[target_feature(enable = "avx2,avx512f")]
unsafe fn rotate_half_avx512(basis: &[u16], a: &[f32], out: &mut Vec<f64>) {
    let d = a.len();
    let mut rest = [0f32; 16];
    for block in basis.chunks_exact(4 * d) {
        let (p, q) = (block.as_ptr(), a.as_ptr());
        let mut s = [_mm512_setzero_ps(); 4];
        let mut j = 0;
        // SAFETY: every load is of 16 floats or 16 halves starting at most d - 16 in `a` or a
        // d-long row of the block.
        while j + 16 <= d {
            let av = _mm512_loadu_ps(q.add(j));
            for (r, s) in s.iter_mut().enumerate() {
                *s = fma16(*s, _mm512_cvtph_ps(_mm256_loadu_si256(p.add(r * d + j).cast())), av);
            }
            j += 16;
        }
        for (r, s) in s.iter().enumerate() {
            let mut lanes = [0f32; 16];
            _mm512_storeu_ps(lanes.as_mut_ptr(), *s);
            let tail = &mut rest[..d - j];
            tail.iter_mut().zip(&block[r * d + j..(r + 1) * d]).for_each(|(x, &h)| *x = super::from_half(h));
            out.push(super::finish_dot(&lanes, tail, &a[j..]) as f64);
        }
    }
}

/// `rotate_half_avx512` with a row's sixteen running sums in two 256-bit registers.
#[target_feature(enable = "avx2,f16c")]
unsafe fn rotate_half_avx2(basis: &[u16], a: &[f32], out: &mut Vec<f64>) {
    let d = a.len();
    let mut rest = [0f32; 16];
    for block in basis.chunks_exact(4 * d) {
        let (p, q) = (block.as_ptr(), a.as_ptr());
        let mut s = [[_mm256_setzero_ps(); 2]; 4];
        let mut j = 0;
        // SAFETY: every load is of 8 floats or 8 halves starting at most d - 8 in `a` or a d-long
        // row of the block.
        while j + 16 <= d {
            let av = [_mm256_loadu_ps(q.add(j)), _mm256_loadu_ps(q.add(j + 8))];
            for (r, s) in s.iter_mut().enumerate() {
                for h in 0..2 {
                    s[h] = fma8(s[h], _mm256_cvtph_ps(_mm_loadu_si128(p.add(r * d + j + 8 * h).cast())), av[h]);
                }
            }
            j += 16;
        }
        for (r, s) in s.iter().enumerate() {
            let mut lanes = [0f32; 16];
            _mm256_storeu_ps(lanes.as_mut_ptr(), s[0]);
            _mm256_storeu_ps(lanes.as_mut_ptr().add(8), s[1]);
            let tail = &mut rest[..d - j];
            tail.iter_mut().zip(&block[r * d + j..(r + 1) * d]).for_each(|(x, &h)| *x = super::from_half(h));
            out.push(super::finish_dot(&lanes, tail, &a[j..]) as f64);
        }
    }
}

/// Whether `rotate_half` has a kernel for `isa` on this machine (AVX2 also needs F16C).
pub(super) fn has_rotate_half(isa: Isa) -> bool {
    isa == Isa::Vnni || (isa == Isa::Avx2 && is_x86_feature_detected!("f16c"))
}

/// `super::rotate_half_plain` on the kernel `isa` picks, if it has one; `None` otherwise.
pub(super) fn rotate_half(isa: Isa, basis: &[u16], a: &[f32]) -> Option<Vec<f64>> {
    assert!(isa <= self::isa());
    if !has_rotate_half(isa) || a.is_empty() || basis.len() % (4 * a.len()) != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(basis.len() / a.len());
    // SAFETY: the machine has what the kernel is compiled for (asserted; `Vnni` implies AVX-512F,
    // and F16C was checked for `Avx2`).
    unsafe {
        match isa {
            Isa::Vnni => rotate_half_avx512(basis, a, &mut out),
            _ => rotate_half_avx2(basis, a, &mut out),
        }
    }
    Some(out)
}

/// `rotate` on the kernel `isa` picks, if it has one; `None` otherwise.
/// `rotate` for several rows of the same length, each the same A, bit for bit; `None` where
/// `rotate` would give `None`.
pub(super) fn rotate_many(isa: Isa, basis: &[f32], rows: &[&[f32]]) -> Option<Vec<Vec<f64>>> {
    assert!(isa <= self::isa());
    let d = rows.first()?.len();
    if isa < Isa::Avx2 || d == 0 || basis.len() % (4 * d) != 0 || rows.iter().any(|a| a.len() != d) {
        return None;
    }
    let mut outs: Vec<Vec<f64>> = rows.iter().map(|_| Vec::with_capacity(basis.len() / d)).collect();
    // SAFETY: the machine has what the kernel is compiled for (asserted; `Vnni` implies AVX-512F).
    unsafe {
        match isa {
            Isa::Vnni => rotate_many_avx512(basis, rows, &mut outs),
            _ => rotate_many_avx2(basis, rows, &mut outs),
        }
    }
    Some(outs)
}

pub(super) fn rotate(isa: Isa, basis: &[f32], a: &[f32]) -> Option<Vec<f64>> {
    assert!(isa <= self::isa());
    if isa < Isa::Avx2 || a.is_empty() || basis.len() % (4 * a.len()) != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(basis.len() / a.len());
    // SAFETY: the machine has what the kernel is compiled for (asserted; `Vnni` implies AVX-512F).
    unsafe {
        match isa {
            Isa::Vnni => rotate_avx512(basis, a, &mut out),
            _ => rotate_avx2(basis, a, &mut out),
        }
    }
    Some(out)
}

/// `super::dot` for one pair of runs of any length (a multiple of 16): each 32 bytes widened to 16
/// bits and multiplied in pairs (vpmaddwd: a pair is at most 2 x 128 x 128 = 32768, exact in 32
/// bits), the sums in 32 bits. Exact, as the plain loop is, so it equals it whatever the order.
#[target_feature(enable = "avx2,avx512f,avx512bw")]
unsafe fn dot_avx512(a: &[i8], b: &[i8]) -> i32 {
    let (n, pa, pb) = (a.len(), a.as_ptr(), b.as_ptr());
    let (mut s, mut i) = (_mm512_setzero_si512(), 0);
    // SAFETY: every load is of 32 (or, last, 16) bytes below n, in both runs (the caller's lengths).
    while i + 32 <= n {
        s = _mm512_add_epi32(s, _mm512_madd_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256(pa.add(i).cast())), _mm512_cvtepi8_epi16(_mm256_loadu_si256(pb.add(i).cast()))));
        i += 32;
    }
    if i < n {
        let half = _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(pa.add(i).cast())), _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(i).cast())));
        s = _mm512_add_epi32(s, _mm512_zextsi256_si512(half));
    }
    _mm512_reduce_add_epi32(s)
}

/// `dot_avx512` sixteen bytes at a time in 256-bit registers.
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(a: &[i8], b: &[i8]) -> i32 {
    let (n, pa, pb) = (a.len(), a.as_ptr(), b.as_ptr());
    let (mut s, mut i) = (_mm256_setzero_si256(), 0);
    // SAFETY: every load is of 16 bytes below n, in both runs (the caller's lengths).
    while i + 16 <= n {
        s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_cvtepi8_epi16(_mm_loadu_si128(pa.add(i).cast())), _mm256_cvtepi8_epi16(_mm_loadu_si128(pb.add(i).cast()))));
        i += 16;
    }
    let s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b01_00_11_10>(s));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
    _mm_cvtsi128_si32(s)
}

/// `super::dot4` for one row of any width (half of it a multiple of 16) on vpdpbusd: 64 bytes at a
/// time, as `Vnni4` takes them, the last few masked. Exact.
#[target_feature(enable = "avx2,avx512f,avx512bw,avx512vnni")]
unsafe fn dot4_vnni(codes: &[i8], w: &[i8], bias: i32) -> i32 {
    let h = codes.len();
    let (pc, pl, ph) = (codes.as_ptr(), w.as_ptr(), w.as_ptr().add(h));
    let (low, mut s, mut i) = (_mm512_set1_epi8(15), _mm512_setzero_si512(), 0);
    // SAFETY: every load is of bytes below h, of the codes and of either half of the weights (the
    // caller's lengths); the last is masked to those.
    while i < h {
        let m: __mmask64 = if h - i >= 64 { !0 } else { (1u64 << (h - i)) - 1 };
        let x = _mm512_maskz_loadu_epi8(m, pc.add(i));
        s = _mm512_dpbusd_epi32(s, _mm512_and_si512(x, low), _mm512_maskz_loadu_epi8(m, pl.add(i)));
        s = _mm512_dpbusd_epi32(s, _mm512_and_si512(_mm512_srli_epi16::<4>(x), low), _mm512_maskz_loadu_epi8(m, ph.add(i)));
        i += 64;
    }
    _mm512_reduce_add_epi32(s) - bias
}

/// `dot4_vnni` on vpmaddubsw, 32 bytes at a time and the last 16 on their own.
#[target_feature(enable = "avx2")]
unsafe fn dot4_avx2(codes: &[i8], w: &[i8], bias: i32) -> i32 {
    let h = codes.len();
    let (pc, pl, ph) = (codes.as_ptr(), w.as_ptr(), w.as_ptr().add(h));
    let (ones, low, mut s, mut i) = (_mm256_set1_epi16(1), _mm256_set1_epi8(15), _mm256_setzero_si256(), 0);
    // SAFETY: every load is of 32 (or, last, 16) bytes below h, of the codes and of either half of
    // the weights (the caller's lengths).
    while i + 32 <= h {
        let x = _mm256_loadu_si256(pc.add(i).cast());
        s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(x, low), _mm256_loadu_si256(pl.add(i).cast())), ones));
        s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16::<4>(x), low), _mm256_loadu_si256(ph.add(i).cast())), ones));
        i += 32;
    }
    let mut t = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
    if i < h {
        let (x, low, ones) = (_mm_loadu_si128(pc.add(i).cast()), _mm_set1_epi8(15), _mm_set1_epi16(1));
        t = _mm_add_epi32(t, _mm_madd_epi16(_mm_maddubs_epi16(_mm_and_si128(x, low), _mm_loadu_si128(pl.add(i).cast())), ones));
        t = _mm_add_epi32(t, _mm_madd_epi16(_mm_maddubs_epi16(_mm_and_si128(_mm_srli_epi16::<4>(x), low), _mm_loadu_si128(ph.add(i).cast())), ones));
    }
    let t = _mm_add_epi32(t, _mm_shuffle_epi32::<0b01_00_11_10>(t));
    let t = _mm_add_epi32(t, _mm_shuffle_epi32::<0b10_11_00_01>(t));
    _mm_cvtsi128_si32(t) - bias
}

/// `super::dot4` of one row on the kernel `isa` picks; `None` if it has none, or the weights are
/// not twice the codes, half of which is a multiple of 16.
#[inline(always)]
pub(super) fn dot4(isa: Isa, codes: &[i8], w: &[i8], bias: i32) -> Option<i32> {
    assert!(isa <= self::isa());
    if w.len() != 2 * codes.len() || !codes.len().is_multiple_of(16) {
        return None;
    }
    // SAFETY: the machine has what the kernel is compiled for; the lengths are checked above.
    unsafe {
        match isa {
            Isa::Vnni => Some(dot4_vnni(codes, w, bias)),
            Isa::Avx2 => Some(dot4_avx2(codes, w, bias)),
            _ => None,
        }
    }
}

/// Sixteen codes of a row of a level, from `codes` (the row's): coordinates 16 i..16 i + 16, from a
/// byte each, or, at 4 bits, from the low or high nibbles of the sixteen bytes that hold them
/// (`half` is the row's bytes: a level of 4 bits keeps its second half in the high nibbles).
#[inline(always)]
unsafe fn sixteen(codes: *const i8, i: usize, four: bool, half: usize) -> __m128i {
    if !four {
        return _mm_loadu_si128(codes.add(16 * i).cast());
    }
    let (at, high) = if 16 * i < half { (16 * i, false) } else { (16 * i - half, true) };
    let x = _mm_loadu_si128(codes.add(at).cast());
    let n = _mm_and_si128(if high { _mm_srli_epi16::<4>(x) } else { x }, _mm_set1_epi8(15));
    _mm_sub_epi8(n, _mm_set1_epi8(NIBBLE as i8))
}

/// `super::along_centre`'s eight running sums of each kind, in a register each: lane for lane the
/// plain loop's, a product and a sum a step (not fused, as the plain loop rounds them), so the same
/// f32s, bit for bit. Over whole groups of eight.
#[target_feature(enable = "avx2")]
unsafe fn along_centre_avx2(codes: &[i8], w: &[f32], s2: &[f32]) -> ([f32; 8], [f32; 8]) {
    let (mut a, mut c, mut i) = (_mm256_setzero_ps(), _mm256_setzero_ps(), 0);
    // SAFETY: every load is of eight codes or eight floats below the codes' length, which the
    // others' lengths are (the caller's).
    while i + 8 <= codes.len() {
        let x = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(codes.as_ptr().add(i).cast())));
        a = _mm256_add_ps(a, _mm256_mul_ps(x, _mm256_loadu_ps(w.as_ptr().add(i))));
        c = _mm256_add_ps(c, _mm256_mul_ps(_mm256_mul_ps(x, x), _mm256_loadu_ps(s2.as_ptr().add(i))));
        i += 8;
    }
    let (mut sa, mut sc) = ([0f32; 8], [0f32; 8]);
    _mm256_storeu_ps(sa.as_mut_ptr(), a);
    _mm256_storeu_ps(sc.as_mut_ptr(), c);
    (sa, sc)
}

/// `super::along_centre`'s running sums on the kernel `isa` picks; `None` if it has none, or the
/// runs are not of one length that is a multiple of 8.
#[inline(always)]
pub(super) fn along_centre(isa: Isa, codes: &[i8], w: &[f32], s2: &[f32]) -> Option<([f32; 8], [f32; 8])> {
    assert!(isa <= self::isa());
    if codes.len() != w.len() || codes.len() != s2.len() || !codes.len().is_multiple_of(8) {
        return None;
    }
    // SAFETY: the machine has what the kernel is compiled for; the runs are of one length (above).
    (isa >= Isa::Avx2).then(|| unsafe { along_centre_avx2(codes, w, s2) })
}

/// `super::dot` of one pair of runs on the kernel `isa` picks; `None` if it has none, or the runs
/// are not of one length that is a multiple of 16.
#[inline(always)]
pub(super) fn dot(isa: Isa, a: &[i8], b: &[i8]) -> Option<i32> {
    assert!(isa <= self::isa());
    if a.len() != b.len() || !a.len().is_multiple_of(16) {
        return None;
    }
    // SAFETY: the machine has what the kernel is compiled for (`isa` is this machine's or less); the
    // runs are of one length, a multiple of 16 (checked above).
    unsafe {
        match isa {
            Isa::Vnni => Some(dot_avx512(a, b)),
            Isa::Avx2 => Some(dot_avx2(a, b)),
            _ => None,
        }
    }
}

/// `super::level_sums`: every level's `dot_codes` of one row at once, each level's sixteen running
/// sums in a register of their own (lane for lane the plain loop's), so the levels' sums are in
/// flight together. Then the registers are turned so that a register holds one running sum of
/// every level, and those are added in the plain loop's order, from where `Iterator::sum` starts:
/// each level's sixteen added up as `dot_codes` adds them, the levels side by side. The same f32s,
/// bit for bit.
#[target_feature(enable = "avx2,avx512f")]
unsafe fn level_sums_avx512(levels: &[Level], r: usize, w: &[f32], out: &mut [f32; crate::MAX_LEVELS]) {
    const _: () = assert!(crate::MAX_LEVELS == 8);
    // (the levels side by side, a step of each in turn: every level's sums wait on their own
    // last step only, so the levels' steps overlap)
    let (mut codes, mut weights, mut steps, mut four, mut half) = ([std::ptr::null::<i8>(); 8], [std::ptr::null::<f32>(); 8], [0usize; 8], [false; 8], [0usize; 8]);
    for (j, l) in levels.iter().enumerate() {
        let b = l.bytes();
        (codes[j], weights[j], steps[j], four[j], half[j]) = (l.row(r).as_ptr(), w[l.lo..l.hi].as_ptr(), (l.hi - l.lo) / 16, l.bits == 4, b);
    }
    let mut s = [_mm512_setzero_ps(); 8];
    for i in 0..steps.iter().copied().max().unwrap_or(0) {
        for j in 0..8 {
            if i < steps[j] {
                // SAFETY: step i of level j reads 16 codes (or the 16 bytes that hold them) and 16
                // weights below its width (a multiple of 16, or of 32 at 4 bits: checked by the caller).
                s[j] = fma16(s[j], _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(sixteen(codes[j], i, four[j], half[j]))), _mm512_loadu_ps(weights[j].add(16 * i)));
            }
        }
    }
    // Within each 128-bit lane k: t holds pairs of levels' sums 4k..4k + 4, u four levels' sum 4k + j.
    let t = [
        _mm512_unpacklo_ps(s[0], s[1]),
        _mm512_unpackhi_ps(s[0], s[1]),
        _mm512_unpacklo_ps(s[2], s[3]),
        _mm512_unpackhi_ps(s[2], s[3]),
        _mm512_unpacklo_ps(s[4], s[5]),
        _mm512_unpackhi_ps(s[4], s[5]),
        _mm512_unpacklo_ps(s[6], s[7]),
        _mm512_unpackhi_ps(s[6], s[7]),
    ];
    let u = [
        _mm512_shuffle_ps::<0x44>(t[0], t[2]),
        _mm512_shuffle_ps::<0xee>(t[0], t[2]),
        _mm512_shuffle_ps::<0x44>(t[1], t[3]),
        _mm512_shuffle_ps::<0xee>(t[1], t[3]),
        _mm512_shuffle_ps::<0x44>(t[4], t[6]),
        _mm512_shuffle_ps::<0xee>(t[4], t[6]),
        _mm512_shuffle_ps::<0x44>(t[5], t[7]),
        _mm512_shuffle_ps::<0xee>(t[5], t[7]),
    ];
    // Levels 0..4 and 4..8 of sum 4k + j side by side: v[j][k / 2], half k % 2.
    let (front, back) = (_mm512_setr_epi32(0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23), _mm512_setr_epi32(8, 9, 10, 11, 24, 25, 26, 27, 12, 13, 14, 15, 28, 29, 30, 31));
    let v: [[__m512; 2]; 4] = std::array::from_fn(|j| [_mm512_permutex2var_ps(u[j], front, u[4 + j]), _mm512_permutex2var_ps(u[j], back, u[4 + j])]);
    let start: f32 = std::iter::empty::<&f32>().sum(); // what a sum starts from
    let mut acc = _mm256_set1_ps(start);
    for k in 0..4 {
        for v in &v {
            let half = if k % 2 == 0 { _mm512_castps512_ps256(v[k / 2]) } else { _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(v[k / 2]))) };
            acc = _mm256_add_ps(acc, half);
        }
    }
    _mm256_storeu_ps(out.as_mut_ptr(), acc);
}

/// `level_sums_avx512` with each level's running sums in two 256-bit registers, added up a level
/// at a time as `dot_codes` adds them.
#[target_feature(enable = "avx2")]
unsafe fn level_sums_avx2(levels: &[Level], r: usize, w: &[f32], out: &mut [f32; crate::MAX_LEVELS]) {
    for (l, o) in levels.iter().zip(out.iter_mut()) {
        let (width, b) = (l.hi - l.lo, l.bytes());
        let (codes, w) = (l.row(r), &w[l.lo..l.hi]);
        let (mut lo, mut hi) = (_mm256_setzero_ps(), _mm256_setzero_ps());
        // SAFETY: as in `level_sums_avx512`, eight at a time.
        for i in (0..width).step_by(16) {
            let x = sixteen(codes.as_ptr(), i / 16, l.bits == 4, b);
            lo = fma8(lo, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(x)), _mm256_loadu_ps(w.as_ptr().add(i)));
            hi = fma8(hi, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(x))), _mm256_loadu_ps(w.as_ptr().add(i + 8)));
        }
        let mut lanes = [0f32; 16];
        _mm256_storeu_ps(lanes.as_mut_ptr(), lo);
        _mm256_storeu_ps(lanes.as_mut_ptr().add(8), hi);
        *o = lanes.iter().sum();
    }
}

/// `super::level_sums` on the kernel `isa` picks; false if it has none (or a level's width is not
/// a multiple of 16, which no segment's is).
pub(super) fn level_sums(isa: Isa, levels: &[Level], r: usize, w: &[f32], out: &mut [f32; crate::MAX_LEVELS]) -> bool {
    assert!(isa <= self::isa() && levels.len() <= crate::MAX_LEVELS);
    if levels.iter().any(|l| (l.hi - l.lo) % if l.bits == 4 { 32 } else { 16 } != 0 || l.hi > w.len()) {
        return false;
    }
    // SAFETY: the machine has what the kernel is compiled for (asserted); widths checked above.
    unsafe {
        match isa {
            Isa::Vnni => level_sums_avx512(levels, r, w, out),
            Isa::Avx2 => level_sums_avx2(levels, r, w, out),
            _ => return false,
        }
    }
    true
}
