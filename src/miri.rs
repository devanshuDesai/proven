//! What stands in, under Miri alone (`cfg(miri)`: no other build compiles this file), for what
//! Miri cannot run, or not in any time worth waiting: the crate's own unsafe code is what Miri
//! is run for (`miri.sh`, `tests/miri.rs`), and it runs as written, but for the instructions
//! below. Nothing here is unsafe code that reads or writes memory.
//!
//! - rayon: the same iterators on one thread. (Its pool stops Miri under Stacked Borrows, in
//!   crossbeam-epoch, and casts integers to pointers, which strict provenance refuses.)
//! - faer: its kernels are inline assembly on x86, which Miri does not run, and on ARM a build of
//!   100 rows was not done in eight minutes. A product in plain loops, and an eigenbasis by
//!   Jacobi's rotations.
//! - Six instructions Miri does not know (four of AVX-512, NEON's sdot, and prefetches, which
//!   the callers leave out). Each takes and gives registers alone: the kernels' loads and stores
//!   are the machine's own.

use faer::{Accum, Mat, MatMut, MatRef, Par};
use std::ops::{AddAssign, Mul, Range};

/// The parts of `rayon::prelude` the build and the read checks use, on one thread.
pub(crate) mod prelude {
    pub(crate) use super::{Each, IntoAll, Slices};
}

pub(crate) trait Slices<T> {
    fn par_iter(&self) -> std::slice::Iter<'_, T>;
    fn par_iter_mut(&mut self) -> std::slice::IterMut<'_, T>;
    fn par_chunks_exact(&self, size: usize) -> std::slice::ChunksExact<'_, T>;
    fn par_chunks_exact_mut(&mut self, size: usize) -> std::slice::ChunksExactMut<'_, T>;
    fn par_chunks_mut(&mut self, size: usize) -> std::slice::ChunksMut<'_, T>;
}

impl<T> Slices<T> for [T] {
    fn par_iter(&self) -> std::slice::Iter<'_, T> {
        self.iter()
    }
    fn par_iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.iter_mut()
    }
    fn par_chunks_exact(&self, size: usize) -> std::slice::ChunksExact<'_, T> {
        self.chunks_exact(size)
    }
    fn par_chunks_exact_mut(&mut self, size: usize) -> std::slice::ChunksExactMut<'_, T> {
        self.chunks_exact_mut(size)
    }
    fn par_chunks_mut(&mut self, size: usize) -> std::slice::ChunksMut<'_, T> {
        self.chunks_mut(size)
    }
}

pub(crate) trait IntoAll {
    type Item;
    fn into_par_iter(self) -> impl Iterator<Item = Self::Item>;
}

impl IntoAll for Range<usize> {
    type Item = usize;
    fn into_par_iter(self) -> impl Iterator<Item = usize> {
        self
    }
}

impl<A: IntoIterator, B: IntoIterator, C: IntoIterator, D: IntoIterator> IntoAll for (A, B, C, D) {
    type Item = (A::Item, B::Item, C::Item, D::Item);
    fn into_par_iter(self) -> impl Iterator<Item = Self::Item> {
        self.0.into_iter().zip(self.1).zip(self.2).zip(self.3).map(|(((a, b), c), d)| (a, b, c, d))
    }
}

impl<A: IntoIterator, B: IntoIterator, C: IntoIterator, D: IntoIterator, E: IntoIterator> IntoAll for (A, B, C, D, E) {
    type Item = (A::Item, B::Item, C::Item, D::Item, E::Item);
    fn into_par_iter(self) -> impl Iterator<Item = Self::Item> {
        self.0.into_iter().zip(self.1).zip(self.2).zip(self.3).zip(self.4).map(|((((a, b), c), d), e)| (a, b, c, d, e))
    }
}

pub(crate) trait Each: Iterator + Sized {
    fn flat_map_iter<U: IntoIterator>(self, f: impl FnMut(Self::Item) -> U) -> impl Iterator<Item = U::Item> {
        self.flat_map(f)
    }
    fn try_for_each_init<S, E>(mut self, init: impl FnOnce() -> S, mut f: impl FnMut(&mut S, Self::Item) -> Result<(), E>) -> Result<(), E> {
        let mut state = init();
        self.try_for_each(|x| f(&mut state, x))
    }
}

impl<I: Iterator> Each for I {}

/// `faer::linalg::matmul::matmul`. (Plain `while` loops over slices: under Miri an iterator's step
/// costs some ten times an index.)
pub(crate) fn matmul<T: Copy + Default + AddAssign + Mul<Output = T>>(mut out: MatMut<'_, T>, accum: Accum, a: MatRef<'_, T>, b: MatRef<'_, T>, by: T, _: Par) {
    let (rows, cols, mid) = (a.nrows(), b.ncols(), a.ncols());
    assert!(out.nrows() == rows && out.ncols() == cols && b.nrows() == mid);
    // (m's rows end to end: whole ones copied where they lie so already)
    let flat = |m: MatRef<'_, T>| -> Vec<T> {
        let mut v = Vec::with_capacity(m.nrows() * m.ncols());
        for i in 0..m.nrows() {
            match m.transpose().try_as_col_major() {
                Some(t) => v.extend_from_slice(t.col(i).as_slice()),
                None => v.extend((0..m.ncols()).map(|j| m[(i, j)])),
            }
        }
        v
    };
    let (a, b) = (flat(a), flat(b.transpose()));
    let (a, b) = (&a[..], &b[..]);
    let mut i = 0;
    while i < rows {
        let mut j = 0;
        while j < cols {
            let (mut sum, mut k) = (T::default(), 0);
            while k < mid {
                sum += a[i * mid + k] * b[j * mid + k];
                k += 1;
            }
            let o = &mut out[(i, j)];
            if accum == Accum::Replace {
                *o = T::default();
            }
            *o += sum * by;
            j += 1;
        }
        i += 1;
    }
}

/// An orthonormal basis (its columns) near the symmetric `m`'s eigenvectors, and how much of `m`
/// lies along each: Jacobi's rotations, four rounds of them, or one for a large `m`. The build
/// needs no more than that: it measures how far its basis is from orthonormal, and its bounds
/// hold for any basis; a rougher one only leaves a search more rows to read.
pub(crate) fn eigen(m: &Mat<f64>) -> (Mat<f64>, Vec<f64>) {
    let n = m.nrows();
    let mut a: Vec<f64> = (0..n * n).map(|x| m[(x / n, x % n)]).collect();
    let mut v: Vec<f64> = (0..n * n).map(|x| (x / n == x % n) as u8 as f64).collect();
    {
        let (a, v) = (&mut a[..], &mut v[..]); // (v's rows are the basis)
        let (rounds, mut round, mut p, mut q) = (if n <= 40 { 4 } else { 1 }, 0, 0, 0);
        while round < rounds {
            // (the pairs p < q in order, and again)
            q += 1;
            if q >= n {
                p += 1;
                q = p;
                if p >= n {
                    (round, p, q) = (round + 1, 0, 0);
                }
                continue;
            }
            let (app, aqq, apq) = (a[p * n + p], a[q * n + q], a[p * n + q]);
            if apq * apq <= 1e-24 * (app * aqq).abs() {
                continue;
            }
            let theta = (aqq - app) / (2.0 * apq);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            let mut k = 0;
            while k < n {
                let (x, y) = (a[p * n + k], a[q * n + k]);
                a[p * n + k] = c * x - s * y;
                a[q * n + k] = s * x + c * y;
                let (x, y) = (v[p * n + k], v[q * n + k]);
                v[p * n + k] = c * x - s * y;
                v[q * n + k] = s * x + c * y;
                k += 1;
            }
            k = 0;
            while k < n {
                let (x, y) = (a[k * n + p], a[k * n + q]);
                a[k * n + p] = c * x - s * y;
                a[k * n + q] = s * x + c * y;
                k += 1;
            }
        }
    }
    (Mat::from_fn(n, n, |j, e| v[e * n + j]), (0..n).map(|e| a[e * n + e]).collect())
}

/// The instructions of AVX-512 that Miri does not know, on registers taken apart (each under the
/// machine's own name, which a kernel's imports put before `std::arch`'s).
#[cfg(target_arch = "x86_64")]
pub(crate) mod avx512 {
    use std::arch::x86_64::*;

    fn floats(x: __m512) -> [f32; 16] {
        // SAFETY: sixteen floats, whichever way they are named.
        unsafe { std::mem::transmute(x) }
    }

    #[target_feature(enable = "avx512f")]
    pub(crate) fn _mm512_cmp_ps_mask<const HOW: i32>(a: __m512, b: __m512) -> __mmask16 {
        let (a, b) = (floats(a), floats(b));
        (0..16).fold(0, |m, i| {
            let yes = match HOW {
                _CMP_GE_OQ => a[i] >= b[i],
                _CMP_GT_OQ => a[i] > b[i],
                _ => unreachable!("a comparison no kernel makes"),
            };
            m | (yes as __mmask16) << i
        })
    }

    #[target_feature(enable = "avx512f")]
    pub(crate) fn _mm512_permutex2var_ps(a: __m512, at: __m512i, b: __m512) -> __m512 {
        // SAFETY: sixteen 32-bit numbers, whichever way they are named.
        let at: [u32; 16] = unsafe { std::mem::transmute(at) };
        let (a, b) = (floats(a), floats(b));
        let out: [f32; 16] = at.map(|i| if i & 16 == 0 { a[i as usize & 15] } else { b[i as usize & 15] });
        // SAFETY: as above.
        unsafe { std::mem::transmute(out) }
    }

    #[target_feature(enable = "avx512f")]
    pub(crate) fn _mm512_cvtph_ps(x: __m256i) -> __m512 {
        // SAFETY: sixteen 16-bit numbers, and sixteen floats, whichever way they are named.
        unsafe {
            let x: [u16; 16] = std::mem::transmute(x);
            std::mem::transmute(x.map(crate::scan::from_half))
        }
    }

    /// (vpmaddwd's pairs are exact but for four times -32768, which wraps as the sum would.)
    #[target_feature(enable = "avx512f,avx512bw")]
    pub(crate) fn _mm512_dpwssd_epi32(sum: __m512i, a: __m512i, b: __m512i) -> __m512i {
        _mm512_add_epi32(sum, _mm512_madd_epi16(a, b))
    }
}

/// NEON's sdot: each lane's four products of signed bytes, added to the lane.
#[cfg(target_arch = "aarch64")]
pub(crate) fn vdotq_s32(sum: std::arch::aarch64::int32x4_t, a: std::arch::aarch64::int8x16_t, b: std::arch::aarch64::int8x16_t) -> std::arch::aarch64::int32x4_t {
    // SAFETY: sixteen bytes, or four 32-bit numbers, whichever way they are named.
    unsafe {
        let (sum, a, b): ([i32; 4], [i8; 16], [i8; 16]) = (std::mem::transmute(sum), std::mem::transmute(a), std::mem::transmute(b));
        let out: [i32; 4] = std::array::from_fn(|i| (0..4).fold(sum[i], |s, j| s.wrapping_add(a[4 * i + j] as i32 * b[4 * i + j] as i32)));
        std::mem::transmute(out)
    }
}
