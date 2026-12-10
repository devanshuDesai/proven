//! Read checks: a CRC32C for every unit of bytes a search reads, stored beside the segment
//! (`MAGIC_07`) and checked where the search reads the unit, before its bytes decide anything.
//!
//! A host maps a segment from a file and trusts what the page cache hands it. Bytes that change
//! below the file system (a damaged block re-read after the page was dropped) would otherwise give
//! wrong answers with no error. So every unit a search reads is checked as it is read:
//! - the sections every search reads whole: the mean, the steps, the centres' codes and numbers,
//!   the basis (where a search rotates with it; the f16 copy is made from it once, checked then);
//!   under a filter also the lists' offsets and the copies' offsets and rows (`SMALL` slots);
//! - per list, its offsets (the three pairs: rows, copies, sketch blocks) and, apart, its sketch
//!   blocks (`lists`);
//! - per row and level, the row's four numbers and codes at that level, and with the last level
//!   the row's id (`rows`; the copies' in `copies`, laid out the same).
//!
//! The header and the section table are checked once, by `Segment::from_bytes` (what it reads of
//! them it keeps). The check sections themselves are not checked: damage there makes a unit fail
//! its check, which is reported as damage, not a wrong answer.
//!
//! A unit's checksum is CRC-32C (Castagnoli) of its bytes in order, as the SSE 4.2 instruction
//! computes it (`_mm_crc32_u64`, 8 bytes an instruction, chosen when the program runs; a table
//! otherwise). Long units are done in three independent runs combined after (as Mark Adler's
//! crc32c.c does it), since the instruction takes three cycles but can start one a cycle.
//!
//! Or, in a segment built with `BuildOptions::check_sums` (`KIND` 1), the units the searches read
//! most of (rows, sketch blocks, centres) have a lane sum instead (`lanes`): each of the unit's
//! pieces padded with zeros to whole 64-byte vectors, its 32-bit words each multiplied by an odd
//! number fixed by its place in the unit, summed modulo 2^32. A sum of units is then the same sum
//! of their words added up place by place, so a search checks all the rows it reads of a level at
//! once: 64 bytes an addition, and one comparison with the sum of their stored sums. Any change of
//! one 32-bit word changes it (the multipliers are odd); what it misses that a CRC catches is two
//! changed units whose changes cancel, and rows swapped whole among the rows checked together.

use crate::{Level, Segment, FIXED};
use std::sync::OnceLock;

/// CRC-32C's polynomial, reflected.
const POLY: u32 = 0x82F6_3B78;

/// The check sections' place in the table: after the 12 + 4 nl sections of `MAGIC_06`.
pub(crate) const SECTIONS: usize = 4;

/// Slots of the `small` section (u64 each, the CRC in the low 32 bits).
pub(crate) const MEAN: usize = 0;
pub(crate) const BASIS: usize = 1;
pub(crate) const STEP: usize = 2;
pub(crate) const CENT_CODES: usize = 3;
pub(crate) const CENT_META: usize = 4;
pub(crate) const COPY_SRC: usize = 5;
pub(crate) const HEAD: usize = 6;
pub(crate) const OFF: usize = 7;
pub(crate) const COPY_OFF: usize = 8;
pub(crate) const SK_OFF: usize = 9;
pub(crate) const IDS: usize = 10;
/// Which checksum the rows, sketch blocks and centres have: 0 CRC-32C, 1 lane sums (`lanes`; the
/// centres' codes and numbers then one sum, in `CENT_CODES`).
pub(crate) const KIND: usize = 15;
pub(crate) const SMALL: usize = 16;
pub(crate) const SLOT_NAMES: [&str; 11] = ["mean", "basis", "steps", "centres' codes", "centres' numbers", "copies' rows", "header", "lists' offsets", "copies' offsets", "sketches' offsets", "ids"];

/// A segment's stored checksums (`MAGIC_07`).
pub(crate) struct Checks<'a> {
    /// The sections read whole, by slot.
    pub small: &'a [u64],
    /// Per list: its offsets' CRC, its sketch blocks' CRC, two words spare.
    pub lists: &'a [[u32; 4]],
    /// Per row, a CRC a level: rows[r * nl + level].
    pub rows: &'a [u32],
    /// The same for the copies.
    pub copies: &'a [u32],
    /// Whether rows, sketch blocks and centres have lane sums (`KIND`) rather than CRCs.
    pub sum: bool,
}

const TABLE: [u32; 256] = {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { (c >> 1) ^ POLY } else { c >> 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
};

/// The register after `data`, a byte at a time (no inversion at either end).
fn soft(mut c: u32, data: &[u8]) -> u32 {
    for &b in data {
        c = TABLE[((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    c
}

/// Whether the machine has the CRC-32C instruction.
#[inline(always)]
pub(crate) fn hardware() -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse4.2"))]
    return true;
    #[cfg(all(target_arch = "x86_64", not(target_feature = "sse4.2")))]
    {
        static HW: OnceLock<bool> = OnceLock::new();
        return *HW.get_or_init(|| is_x86_feature_detected!("sse4.2"));
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// `soft` on the instruction, 8 bytes at a time.
///
/// # Safety
/// The machine has SSE 4.2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
#[inline]
unsafe fn hard(c: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    let mut c = c as u64;
    let mut words = data.chunks_exact(8);
    for w in &mut words {
        c = _mm_crc32_u64(c, u64::from_le_bytes(w.try_into().unwrap()));
    }
    let mut c = c as u32;
    for &b in words.remainder() {
        c = _mm_crc32_u8(c, b);
    }
    c
}

/// a b modulo the polynomial, both reflected (zlib's multmodp). `a` is not zero.
fn multmodp(a: u32, mut b: u32) -> u32 {
    let (mut m, mut p) = (1u32 << 31, 0u32);
    loop {
        if a & m != 0 {
            p ^= b;
            if a & (m - 1) == 0 {
                break;
            }
        }
        m >>= 1;
        b = if b & 1 != 0 { (b >> 1) ^ POLY } else { b >> 1 };
    }
    p
}

/// What `len` zero bytes do to a register, as four tables of a byte each.
struct Shift([[u32; 256]; 4]);

impl Shift {
    fn new(len: usize) -> Shift {
        // x^(8 len) modulo the polynomial, by squaring
        let (mut p, mut sq, mut e) = (1u32 << 31, 1u32 << 30, 8 * len);
        while e != 0 {
            if e & 1 != 0 {
                p = multmodp(sq, p);
            }
            sq = multmodp(sq, sq);
            e >>= 1;
        }
        Shift(std::array::from_fn(|j| std::array::from_fn(|v| multmodp(p, (v as u32) << (8 * j)))))
    }
    #[inline(always)]
    fn apply(&self, c: u32) -> u32 {
        self.0[0][(c & 0xff) as usize] ^ self.0[1][((c >> 8) & 0xff) as usize] ^ self.0[2][((c >> 16) & 0xff) as usize] ^ self.0[3][(c >> 24) as usize]
    }
}

const SHORT: usize = 256;
const LONG: usize = 8192;

fn shifts() -> &'static (Shift, Shift) {
    static S: OnceLock<Box<(Shift, Shift)>> = OnceLock::new();
    S.get_or_init(|| Box::new((Shift::new(SHORT), Shift::new(LONG))))
}

/// `hard` in three runs at once, for data of `3 * SHORT` bytes or more.
///
/// # Safety
/// The machine has SSE 4.2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn hard3(mut c: u32, mut data: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    let (short, long) = shifts();
    for (len, shift) in [(LONG, long), (SHORT, short)] {
        while data.len() >= 3 * len {
            let (mut c0, mut c1, mut c2) = (c as u64, 0u64, 0u64);
            let p = data.as_ptr();
            let mut i = 0;
            while i < len {
                // SAFETY: i + 8 <= len, and the data holds 3 len bytes.
                c0 = _mm_crc32_u64(c0, p.add(i).cast::<u64>().read_unaligned());
                c1 = _mm_crc32_u64(c1, p.add(len + i).cast::<u64>().read_unaligned());
                c2 = _mm_crc32_u64(c2, p.add(2 * len + i).cast::<u64>().read_unaligned());
                i += 8;
            }
            c = shift.apply(c0 as u32) ^ c1 as u32;
            c = shift.apply(c) ^ c2 as u32;
            data = &data[3 * len..];
        }
    }
    hard(c, data)
}

/// The register after `data` (no inversion at either end).
#[inline]
pub(crate) fn update(c: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if hardware() {
        // SAFETY: the machine has SSE 4.2 (just asked).
        return unsafe { if data.len() >= 3 * SHORT { hard3(c, data) } else { hard(c, data) } };
    }
    soft(c, data)
}

/// CRC-32C of the spans one after another.
#[inline]
pub(crate) fn crc(spans: &[&[u8]]) -> u32 {
    !spans.iter().fold(!0u32, |c, s| update(c, s))
}

/// The bytes of plain data.
#[inline(always)]
pub(crate) fn bytes<T>(v: &[T]) -> &[u8] {
    crate::build::bytes_of(v)
}

/// Row r's unit at a level: its numbers, its codes, and with the last level its id.
#[inline]
pub(crate) fn row_unit(l: &Level, r: usize, id: Option<&u64>) -> u32 {
    let c = update(!0, bytes(std::slice::from_ref(l.num(r))));
    let c = update(c, bytes(l.row(r)));
    !id.map_or(c, |id| update(c, bytes(std::slice::from_ref(id))))
}

/// A list's offsets: of its rows, its copies and its sketch blocks.
#[inline]
pub(crate) fn dir_unit(seg: &Segment, list: usize) -> u32 {
    let sk = seg.sketch.as_ref().map_or(&[][..], |s| s.off);
    let at = |o: &[u64], i: usize| o.get(i).copied().unwrap_or(0);
    let words = [seg.off[list], seg.off[list + 1], seg.copies.off[list], seg.copies.off[list + 1], at(sk, list), at(sk, list + 1)];
    crc(&[bytes(&words)])
}

/// A list's sketch blocks (none if the segment keeps no sketches).
#[inline]
pub(crate) fn sketch_bytes<'a>(seg: &Segment<'a>, list: usize) -> &'a [u8] {
    seg.sketch.as_ref().map_or(&[][..], |s| &s.blocks[s.off[list] as usize * s.block_bytes()..s.off[list + 1] as usize * s.block_bytes()])
}

/// Most 64-byte vectors a unit of lane sums has: a row's codes (at most 384 bytes) and numbers
/// and id, or a sketch block (at most 640 bytes).
pub(crate) const VECS: usize = 12;

/// The multiplier of each 32-bit word of a unit, by its vector and lane: odd, otherwise as
/// splitmix64 gives them.
const COEF: [[u32; 16]; VECS] = {
    let mut c = [[0u32; 16]; VECS];
    let mut i = 0;
    while i < 16 * VECS {
        let mut z = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        c[i / 16][i % 16] = z as u32 | 1;
        i += 1;
    }
    c
};

/// Lane sums of units, added up: per vector of a unit, its sixteen words summed over the units.
/// The units' pieces are given in order; each starts a vector. (The scan's kernels add the rows
/// they read into one of these as they read them, `scan::x86`.)
#[derive(Clone, Copy)]
pub(crate) struct Lanes(pub(crate) [[u32; 16]; VECS]);

impl Lanes {
    pub(crate) fn new() -> Lanes {
        Lanes([[0; 16]; VECS])
    }

    #[inline(always)]
    fn add(&mut self, mut v: usize, spans: &[&[u8]]) -> usize {
        for span in spans {
            for chunk in span.chunks(64) {
                assert!(v < VECS, "a unit of at most {VECS} vectors");
                for (j, w) in chunk.chunks(4).enumerate() {
                    let mut b = [0u8; 4];
                    b[..w.len()].copy_from_slice(w);
                    self.0[v][j] = self.0[v][j].wrapping_add(u32::from_le_bytes(b));
                }
                v += 1;
            }
        }
        v
    }

    pub(crate) fn value(&self) -> u32 {
        self.0.iter().zip(&COEF).flat_map(|(a, c)| a.iter().zip(c)).fold(0u32, |s, (&a, &c)| s.wrapping_add(a.wrapping_mul(c)))
    }
}

#[cfg(target_arch = "x86_64")]
mod wide {
    use super::{Lanes, VECS};
    use std::arch::x86_64::*;

    /// `Lanes` sixteen words an addition.
    pub(super) struct Wide([__m512i; VECS]);

    impl Wide {
        #[inline(always)]
        pub(super) unsafe fn load(l: &Lanes) -> Wide {
            Wide(std::array::from_fn(|v| _mm512_loadu_si512(l.0[v].as_ptr().cast())))
        }

        #[inline(always)]
        pub(super) unsafe fn store(&self, l: &mut Lanes) {
            (0..VECS).for_each(|v| _mm512_storeu_si512(l.0[v].as_mut_ptr().cast(), self.0[v]));
        }

        #[inline(always)]
        pub(super) unsafe fn add(&mut self, mut v: usize, spans: &[&[u8]]) -> usize {
            for span in spans {
                let (p, n) = (span.as_ptr(), span.len());
                let mut o = 0;
                while o < n {
                    assert!(v < VECS, "a unit of at most {VECS} vectors");
                    let left = n - o;
                    let x = if left >= 64 { _mm512_loadu_si512(p.add(o).cast()) } else { _mm512_maskz_loadu_epi8((1u64 << left) - 1, p.add(o).cast()) };
                    self.0[v] = _mm512_add_epi32(self.0[v], x);
                    (o, v) = (o + 64, v + 1);
                }
            }
            v
        }
    }
}

/// Whether the lane sums go sixteen words at a time (AVX-512).
#[inline(always)]
fn wide() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static W: OnceLock<bool> = OnceLock::new();
        return *W.get_or_init(|| is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw"));
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// The units `unit(i)` gives, their lane sums added to `acc`.
#[inline(always)]
fn lanes_into<'u, I: Iterator, const N: usize>(acc: &mut Lanes, units: I, unit: impl Fn(I::Item) -> [&'u [u8]; N]) {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn go<'u, I: Iterator, const N: usize>(acc: &mut Lanes, units: I, unit: impl Fn(I::Item) -> [&'u [u8]; N]) {
            let mut w = wide::Wide::load(acc);
            for u in units {
                w.add(0, &unit(u));
            }
            w.store(acc);
        }
        // SAFETY: the machine has AVX-512 F and BW (just asked).
        return unsafe { go(acc, units, unit) };
    }
    for u in units {
        acc.add(0, &unit(u));
    }
}

/// The units `unit(i)` gives, their lane sums added up. (With AVX-512 each vector is multiplied
/// as it is read and summed into one register: no sum a place to keep, nothing to do after.)
#[inline(always)]
fn lanes_of<'u, I: Iterator, const N: usize>(units: I, unit: impl Fn(I::Item) -> [&'u [u8]; N]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn go<'u, I: Iterator, const N: usize>(units: I, unit: impl Fn(I::Item) -> [&'u [u8]; N]) -> u32 {
            use std::arch::x86_64::*;
            let mut s = _mm512_setzero_si512();
            for u in units {
                let mut v = 0;
                for span in unit(u) {
                    let (p, n) = (span.as_ptr(), span.len());
                    let mut o = 0;
                    while o < n {
                        assert!(v < VECS, "a unit of at most {VECS} vectors");
                        let left = n - o;
                        let x = if left >= 64 { _mm512_loadu_si512(p.add(o).cast()) } else { _mm512_maskz_loadu_epi8((1u64 << left) - 1, p.add(o).cast()) };
                        s = _mm512_add_epi32(s, _mm512_mullo_epi32(x, _mm512_loadu_si512(COEF[v].as_ptr().cast())));
                        (o, v) = (o + 64, v + 1);
                    }
                }
            }
            _mm512_reduce_add_epi32(s) as u32
        }
        // SAFETY: the machine has AVX-512 F and BW (just asked).
        return unsafe { go(units, unit) };
    }
    let mut acc = Lanes::new();
    lanes_into(&mut acc, units, unit);
    acc.value()
}

/// `rows` of level `l` (their codes, numbers, and ids if given: the last level's), their lane
/// sums added to `acc`.
#[inline]
pub(crate) fn add_rows(acc: &mut Lanes, l: &Level, ids: Option<&[u64]>, rows: impl Iterator<Item = usize>) {
    match ids {
        None => lanes_into(acc, rows, |r| [bytes(l.row(r)), bytes(std::slice::from_ref(l.num(r)))]),
        Some(ids) => lanes_into(acc, rows, |r| [bytes(l.row(r)), bytes(std::slice::from_ref(l.num(r))), bytes(std::slice::from_ref(&ids[r]))]),
    }
}

/// The lane sums of `rows` of level `l` (`add_rows`), added up.
#[inline]
pub(crate) fn lanes(l: &Level, ids: Option<&[u64]>, rows: impl Iterator<Item = usize>) -> u32 {
    match ids {
        None => lanes_of(rows, |r| [bytes(l.row(r)), bytes(std::slice::from_ref(l.num(r)))]),
        Some(ids) => lanes_of(rows, |r| [bytes(l.row(r)), bytes(std::slice::from_ref(l.num(r))), bytes(std::slice::from_ref(&ids[r]))]),
    }
}

/// The lane sums of a list's sketch blocks, added up.
#[inline]
pub(crate) fn sketch_lanes(seg: &Segment, list: usize) -> u32 {
    let b = sketch_bytes(seg, list);
    let size = seg.sketch.as_ref().map_or(1, |s| s.block_bytes());
    lanes_of(b.chunks_exact(size), |block| [block])
}

/// Row r's checksum at level `l` (its id with the last level's), of the segment's kind.
#[inline]
pub(crate) fn row_sum(sum: bool, l: &Level, r: usize, id: Option<&u64>) -> u32 {
    if sum {
        match id {
            None => lanes_of(std::iter::once(r), |r| [bytes(l.row(r)), bytes(std::slice::from_ref(l.num(r)))]),
            Some(id) => lanes_of(std::iter::once(r), |r| [bytes(l.row(r)), bytes(std::slice::from_ref(l.num(r))), bytes(std::slice::from_ref(id))]),
        }
    } else {
        row_unit(l, r, id)
    }
}

impl<'a> Segment<'a> {
    /// The bytes of a `small` slot's section.
    pub(crate) fn slot_bytes(&self, slot: usize) -> &'a [u8] {
        match slot {
            MEAN => bytes(self.mean),
            BASIS => bytes(self.basis),
            STEP => bytes(self.step),
            CENT_CODES => bytes(self.cent.codes),
            CENT_META => bytes(self.cent.meta),
            COPY_SRC => bytes(self.copies.src),
            OFF => bytes(self.off),
            COPY_OFF => bytes(self.copies.off),
            SK_OFF => self.sketch.as_ref().map_or(&[][..], |s| bytes(s.off)),
            IDS => bytes(self.ids),
            _ => &[],
        }
    }
}

/// The checksums of a segment `seal` writes: computed from a view of its finished bytes.
pub(crate) struct Sealed {
    small: Vec<u64>,
    lists: Vec<[u32; 4]>,
    rows: Vec<u32>,
    copies: Vec<u32>,
}

/// Every unit's checksum of `seg` (whose check sections are not read).
pub(crate) fn sums(seg: &Segment, sum: bool) -> Sealed {
    use rayon::prelude::*;
    let nl = seg.levels.len();
    let mut small = vec![0u64; SMALL];
    for slot in [MEAN, BASIS, STEP, CENT_CODES, CENT_META, COPY_SRC, OFF, COPY_OFF, SK_OFF, IDS] {
        small[slot] = crc(&[seg.slot_bytes(slot)]) as u64;
    }
    if sum {
        small[KIND] = 1;
        (small[CENT_CODES], small[CENT_META]) = (lanes(&seg.cent, None, 0..seg.lists()) as u64, 0);
    }
    let sketch = |l: usize| if sum { sketch_lanes(seg, l) } else { crc(&[sketch_bytes(seg, l)]) };
    let lists: Vec<[u32; 4]> = (0..seg.lists()).into_par_iter().map(|l| [dir_unit(seg, l), sketch(l), 0, 0]).collect();
    let units = |levels: &[Level], ids: &[u64], n: usize| -> Vec<u32> {
        let mut out = vec![0u32; n * nl];
        out.par_chunks_mut(nl.max(1)).enumerate().for_each(|(r, o)| {
            for (li, (l, o)) in levels.iter().zip(o.iter_mut()).enumerate() {
                *o = row_sum(sum, l, r, (li == nl - 1).then(|| &ids[r]));
            }
        });
        out
    };
    let rows = units(&seg.levels, seg.ids, seg.n);
    let copies = units(&seg.copies.levels, seg.copies.ids, seg.copies.ids.len());
    Sealed { small, lists, rows, copies }
}

/// Writes the checksums of the segment in `out` (finished but for them, laid out with check
/// sections by `layout`), and last the header's and table's: lane sums (`KIND` 1) if `sum`.
pub(crate) fn seal(out: &mut [u8], sum: bool) -> std::io::Result<()> {
    let sealed = {
        let seg = Segment::parse(out, false)?;
        sums(&seg, sum)
    };
    let word = |out: &[u8], i: usize| u64::from_ne_bytes(out[8 * i..8 * i + 8].try_into().unwrap()) as usize;
    let nl = word(out, 6);
    let base = 12 + 4 * nl;
    let [small_at, lists_at, rows_at, copies_at] = std::array::from_fn(|s| word(out, FIXED + 2 * (base + s)));
    out[lists_at..][..16 * sealed.lists.len()].copy_from_slice(bytes(&sealed.lists));
    out[rows_at..][..4 * sealed.rows.len()].copy_from_slice(bytes(&sealed.rows));
    out[copies_at..][..4 * sealed.copies.len()].copy_from_slice(bytes(&sealed.copies));
    let mut small = sealed.small;
    small[HEAD] = crc(&[&out[..8 * (FIXED + 2 * (base + SECTIONS))]]) as u64;
    out[small_at..][..8 * SMALL].copy_from_slice(bytes(&small));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build, BuildOptions, Damage, Metric, Scratch, Tail, Tolerance};

    /// Clustered rows with a decaying spectrum (as tests/exact.rs makes them).
    fn data(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut x = seed;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        };
        let centres: Vec<f32> = (0..20 * d).map(|_| next()).collect();
        (0..n).flat_map(|i| (0..d).map(move |j| ((i * 7) % 20, j))).collect::<Vec<_>>().into_iter().map(|(c, j)| centres[c * d + j] + next() / (1.0 + j as f32 * 0.2)).collect()
    }

    fn words(bytes: &[u8]) -> Vec<u64> {
        let mut w = vec![0u64; bytes.len().div_ceil(8)];
        // SAFETY: the words hold the bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), w.as_mut_ptr().cast::<u8>(), bytes.len()) };
        w
    }

    fn view(w: &[u64]) -> &[u8] {
        // SAFETY: the words' bytes.
        unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), w.len() * 8) }
    }

    /// Byte offset of `p` in `base`.
    fn at<T>(base: &[u8], p: *const T) -> usize {
        p as usize - base.as_ptr() as usize
    }

    #[test]
    fn ids_written_in_after_the_build_are_sealed_by_reseal() {
        for sums in [false, true] {
            let (n, d) = (3000, 48);
            let rows = data(n, d, 11);
            let places: Vec<u64> = (0..n as u64).collect();
            let mut o = BuildOptions::default();
            (o.metric, o.lists, o.check_sums) = (Metric::Cosine, 30, sums);
            let mut built = words(&build(&rows, d, &places, &o).unwrap());
            // The host's ids, written in where the places are.
            let bytes = view_mut(&mut built);
            let (at, count) = crate::ids_at(&bytes[..crate::HEAD_BYTES]).unwrap();
            assert_eq!(count, n);
            for p in 0..n {
                let slot = &mut bytes[at + 8 * p..][..8];
                let i = u64::from_ne_bytes(slot.try_into().unwrap());
                slot.copy_from_slice(&(1_000_000 + 7 * i).to_ne_bytes());
            }
            let query = |q: usize| &rows[q * d..][..d];
            {
                let seg = Segment::from_bytes(view(&built)).unwrap();
                let mut sc = Scratch::default();
                assert!(seg.search(query(5), 3, 0, Tolerance::default(), None, &mut sc).is_empty());
                assert!(matches!(sc.damage(), Some(Damage::Row { .. })), "ids changed and not sealed: {:?}", sc.damage());
            }
            crate::reseal(view_mut(&mut built)).unwrap();
            let seg = Segment::from_bytes(view(&built)).unwrap();
            assert!(seg.checked() && seg.checks.as_ref().unwrap().sum == sums);
            let mut sc = Scratch::default();
            for q in (0..n).step_by(97) {
                let hits = seg.search(query(q), 3, 0, Tolerance::default(), None, &mut sc);
                assert_eq!(sc.damage(), None);
                assert_eq!(hits[0].id, 1_000_000 + 7 * q as u64, "row {q} is its own nearest");
            }
        }
    }

    #[test]
    fn a_damaged_byte_in_any_unit_a_search_reads_is_reported() {
        damage_is_reported(false);
    }

    #[test]
    fn a_damaged_byte_in_any_unit_a_search_reads_is_reported_with_lane_sums() {
        damage_is_reported(true);
    }

    fn damage_is_reported(sums: bool) {
        let (n, d) = (6000, 160); // (more coordinates than the centres keep: no list leans, every list a guess reads is read by its sketches)
        let rows = data(n, d, 7);
        let ids: Vec<u64> = (0..n as u64).map(|i| 1000 + i).collect();
        let mut o = BuildOptions::default();
        o.metric = Metric::Cosine;
        o.copies = 0.1;
        o.lists = 60;
        o.sketch = Some(32);
        o.check_sums = sums;
        let built = words(&build(&rows, d, &ids, &o).unwrap());
        let seg = Segment::from_bytes(view(&built)).unwrap();
        assert!(seg.checks.as_ref().unwrap().sum == sums);
        assert!(seg.checked() && seg.sketch.is_some() && !seg.copies.ids.is_empty() && seg.levels.len() >= 3, "a segment with records, sketches, copies and checks");
        let (lists, nl) = (seg.lists(), seg.levels.len());
        // The query: row q of the data, at place p of the segment; a copy of some row is also damaged.
        let p = 123;
        let q = (seg.ids[p] - 1000) as usize;
        let query = &rows[q * d..][..d];
        let list = (0..lists).find(|&l| seg.off[l] as usize <= p && p < seg.off[l + 1] as usize).unwrap();
        let exact = |s: &Segment, sc: &mut Scratch| s.search(query, 5, 0, Tolerance::default(), None, sc);
        // (a third of the lists with rows: the search guesses, and reads sketches)
        let guess = |s: &Segment, sc: &mut Scratch| s.search_with(query, 5, 15, Tolerance::default(), None, Tail::from(0.5), sc);
        let base = view(&built);
        // Undamaged: answers as the same bytes read without checks (the format before), and no damage.
        let mut sc = Scratch::default();
        let mut old = built.clone();
        old[0] = u64::from_le_bytes(*b"PROVEN06");
        let unchecked = Segment::from_bytes(view(&old)).unwrap();
        assert!(!unchecked.checked());
        let mut sc2 = Scratch::default();
        for (search, name) in [(&exact as &dyn Fn(&Segment, &mut Scratch) -> Vec<crate::Hit>, "exact"), (&guess, "guess")] {
            let (a, b) = (search(&seg, &mut sc), search(&unchecked, &mut sc2));
            assert_eq!(a, b, "{name}: the same answer with checks as without");
            assert!(!a.is_empty() && a[0].id == seg.ids[p] && sc.damage().is_none(), "{name}");
        }
        assert!(sc.checked > 0 && sc2.checked == 0 && sc.passed > 0, "the guess reads sketches");
        // The lists the guess reads: past the first with rows (read whole, before there is a bar),
        // a list with rows is read by its sketches. A copy under one of them is read too.
        let used = sc.lists_used().unwrap().to_vec();
        let sk = seg.sketch.as_ref().unwrap();
        let sketched = used.iter().map(|&l| l as usize).filter(|&l| sk.off[l] < sk.off[l + 1]).nth(1).unwrap();
        let with_copy = used.iter().map(|&l| l as usize).find(|&l| seg.copies.off[l] < seg.copies.off[l + 1]).unwrap();
        let copy = seg.copies.off[with_copy] as usize;
        let cases: Vec<(&str, usize, bool, Box<dyn Fn(&Damage) -> bool>)> = vec![
            ("mean", at(base, seg.mean.as_ptr()) + 5, false, Box::new(|d| *d == Damage::Section("mean"))),
            ("steps", at(base, seg.step.as_ptr()) + 9, false, Box::new(|d| *d == Damage::Section("steps"))),
            ("basis", at(base, seg.basis.as_ptr()) + 4 * d + 3, false, Box::new(|d| *d == Damage::Section("basis"))),
            ("basis (guess: its f16 copy is made from it)", at(base, seg.basis.as_ptr()) + 4 * d + 3, true, Box::new(|d| *d == Damage::Section("basis"))),
            ("centres' codes", at(base, seg.cent.codes.as_ptr()) + 77, true, Box::new(|d| *d == Damage::Section("centres' codes"))),
            ("centres' numbers", at(base, seg.cent.meta.as_ptr()) + 16 * 3 + 12, true, Box::new(move |d| *d == Damage::Section(if sums { "centres' codes" } else { "centres' numbers" }))),
            ("list offsets", at(base, &seg.off[list + 1]), false, Box::new(move |d| matches!(d, Damage::List { sketches: false, .. }))),
            ("copies' offsets", at(base, &seg.copies.off[list + 1]), false, Box::new(move |d| *d == Damage::List { list, sketches: false })),
            ("sketch offsets", at(base, &seg.sketch.as_ref().unwrap().off[list + 1]), false, Box::new(move |d| matches!(d, Damage::List { sketches: false, .. }))),
            ("sketch blocks", at(base, check_block(&seg, sketched)), true, Box::new(move |d| *d == Damage::List { list: sketched, sketches: true })),
            ("row numbers, level 0", at(base, seg.levels[0].num(p)) + 2, false, Box::new(move |d| *d == Damage::Row { row: p, level: 0, copy: false })),
            ("row codes, level 0", at(base, seg.levels[0].row(p).as_ptr()) + seg.levels[0].row(p).len() - 1, true, Box::new(move |d| *d == Damage::Row { row: p, level: 0, copy: false })),
            ("row codes, level 1", at(base, seg.levels[1].row(p).as_ptr()) + 1, false, Box::new(move |d| *d == Damage::Row { row: p, level: 1, copy: false })),
            ("row numbers, last level", at(base, seg.levels[nl - 1].num(p)) + 7, true, Box::new(move |d| *d == Damage::Row { row: p, level: nl - 1, copy: false })),
            ("row codes, last level", at(base, seg.levels[nl - 1].row(p).as_ptr()), false, Box::new(move |d| *d == Damage::Row { row: p, level: nl - 1, copy: false })),
            ("row id", at(base, &seg.ids[p]) + 1, false, Box::new(move |d| *d == Damage::Row { row: p, level: nl - 1, copy: false })),
            ("copy codes, level 0", at(base, seg.copies.levels[0].row(copy).as_ptr()) + 3, true, Box::new(move |d| *d == Damage::Row { row: copy, level: 0, copy: true })),
            ("copy numbers, level 0", at(base, seg.copies.levels[0].num(copy)) + 1, true, Box::new(move |d| *d == Damage::Row { row: copy, level: 0, copy: true })),
        ];
        for (name, byte, guessing, expect) in &cases {
            let mut damaged = built.clone();
            view_mut(&mut damaged)[*byte] ^= 0x10;
            // (the bytes changed after the segment was read, as under a host's map: `from_bytes`
            // checks that the offsets fit together, which damage done before it may not pass)
            let seg = rebase(&seg, base, view(&damaged));
            let mut sc = Scratch::default();
            let hits = if *guessing {
                guess(&seg, &mut sc)
            } else {
                exact(&seg, &mut sc)
            };
            let damage = sc.damage().unwrap_or_else(|| panic!("{name}: no damage reported ({} hits)", hits.len()));
            assert!(expect(&damage), "{name}: reported {damage:?}");
            assert!(hits.is_empty(), "{name}: rows returned from damaged bytes");
            // read without checks, the same bytes answer (wrongly or not) with no error
            let mut unchecked = damaged.clone();
            unchecked[0] = u64::from_le_bytes(*b"PROVEN06");
            let mut sc = Scratch::default();
            let mut plain = rebase(&Segment::from_bytes(view(&old)).unwrap(), view(&old), view(&unchecked));
            plain.checks = None;
            if !name.contains("offsets") {
                // (damaged offsets can send a search out of its arrays: a panic, not an answer)
                let _ = plain.search(query, 5, 0, Tolerance::default(), None, &mut sc);
                assert!(sc.damage().is_none());
            }
        }
        // A query too far for bounds (L2) gets every row's id back: the ids are checked whole.
        let mut o2 = BuildOptions::default();
        (o2.lists, o2.sketch, o2.check_sums) = (20, Some(32), sums);
        let small = words(&build(&rows[..2000 * d], d, &ids[..2000], &o2).unwrap());
        let far: Vec<f32> = (0..d).map(|j| if j == 0 { 1e30 } else { 0.0 }).collect();
        let mut sc = Scratch::default();
        assert_eq!(Segment::from_bytes(view(&small)).unwrap().search(&far, 5, 0, Tolerance::default(), None, &mut sc).len(), 2000);
        let mut damaged = small.clone();
        let s2 = Segment::from_bytes(view(&small)).unwrap();
        view_mut(&mut damaged)[at(view(&small), &s2.ids[1500]) + 2] ^= 1;
        let hits = Segment::from_bytes(view(&damaged)).unwrap().search(&far, 5, 0, Tolerance::default(), None, &mut sc);
        assert!(hits.is_empty() && sc.damage() == Some(Damage::Section("ids")), "{:?}", sc.damage());
        // The header and section table: checked when the segment is read.
        let mut damaged = built.clone();
        view_mut(&mut damaged)[8 * FIXED + 8 * 7 + 1] ^= 4;
        assert!(Segment::from_bytes(view(&damaged)).is_err());
    }

    /// `seg` (a view of `a`) as a view of `b`, which holds the same layout: every array at its
    /// offset in `b`, nothing checked again.
    fn rebase<'b>(seg: &Segment, a: &[u8], b: &'b [u8]) -> Segment<'b> {
        fn mv<'b, T>(s: &[T], a: &[u8], b: &'b [u8]) -> &'b [T] {
            if s.is_empty() {
                return &[];
            }
            let at = s.as_ptr() as usize - a.as_ptr() as usize;
            assert!(at + size_of_val(s) <= b.len());
            // SAFETY: in bounds (asserted), aligned as in `a` (both 8-aligned), plain data.
            unsafe { std::slice::from_raw_parts(b.as_ptr().add(at).cast::<T>(), s.len()) }
        }
        let level = |l: &Level| Level { codes: mv(l.codes, a, b), meta: mv(l.meta, a, b), ..*l };
        Segment {
            n: seg.n,
            d: seg.d,
            cd: seg.cd,
            metric: seg.metric,
            kappa: seg.kappa,
            bmax: seg.bmax,
            levels: seg.levels.iter().map(level).collect(),
            mean: mv(seg.mean, a, b),
            basis: mv(seg.basis, a, b),
            step: mv(seg.step, a, b),
            cent: level(&seg.cent),
            off: mv(seg.off, a, b),
            ids: mv(seg.ids, a, b),
            copies: crate::Copies { levels: seg.copies.levels.iter().map(level).collect(), off: mv(seg.copies.off, a, b), ids: mv(seg.copies.ids, a, b), src: mv(seg.copies.src, a, b) },
            sketch: seg.sketch.as_ref().map(|s| crate::Sketch { dims: s.dims, off: mv(s.off, a, b), blocks: mv(s.blocks, a, b), units: s.units }),
            empty: seg.empty.clone(),
            half: std::sync::OnceLock::new(),
            lead: std::sync::OnceLock::new(),
            checks: seg.checks.as_ref().map(|c| Checks { small: mv(c.small, a, b), lists: mv(c.lists, a, b), rows: mv(c.rows, a, b), copies: mv(c.copies, a, b), sum: c.sum }),
        }
    }

    fn view_mut(w: &mut [u64]) -> &mut [u8] {
        // SAFETY: the words' bytes.
        unsafe { std::slice::from_raw_parts_mut(w.as_mut_ptr().cast::<u8>(), w.len() * 8) }
    }

    /// A byte inside list `list`'s first sketch block (its bits).
    fn check_block(seg: &Segment, list: usize) -> *const u8 {
        let s = seg.sketch.as_ref().unwrap();
        &s.blocks[s.off[list] as usize * s.block_bytes() + 5]
    }

    /// The lane sums: sixteen words at a time as one at a time; a sum of units as the sum of each
    /// unit's; and any one word changed, in any place, changes it.
    #[test]
    fn lane_sums_are_the_same_on_every_path_and_see_any_changed_word() {
        let mut x = 99u64;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let data: Vec<u8> = (0..8192).map(|_| next() as u8).collect();
        for shape in [[128usize, 16, 0], [384, 16, 8], [80, 16, 8], [640, 0, 0], [8, 0, 0], [0, 0, 0]] {
            let units: Vec<[&[u8]; 3]> = (0..7).map(|u| std::array::from_fn(|k| &data[u * 700 + [0, 400, 500][k]..][..shape[k]])).collect();
            let plain = |units: &[[&[u8]; 3]]| {
                let mut p = Lanes::new();
                units.iter().for_each(|u| _ = p.add(0, u));
                p.value()
            };
            let all = plain(&units);
            assert_eq!(all, units.iter().fold(0u32, |s, u| s.wrapping_add(plain(std::slice::from_ref(u)))), "{shape:?}");
            assert_eq!(lanes_of(units.iter(), |u| *u), all, "{shape:?}: the machine's path");
            let mut one = data.clone();
            for at in (0..shape[0] + shape[1] + shape[2]).step_by(3) {
                let (k, o) = if at < shape[0] { (0, at) } else if at < shape[0] + shape[1] { (1, at - shape[0]) } else { (2, at - shape[0] - shape[1]) };
                let i = 3 * 700 + [0, 400, 500][k] + o;
                for flip in [1u8, 0x80, 0xff] {
                    one[i] ^= flip;
                    let changed: Vec<[&[u8]; 3]> = (0..7).map(|u| std::array::from_fn(|k| &one[u * 700 + [0, 400, 500][k]..][..shape[k]])).collect();
                    assert_ne!(lanes_of(changed.iter(), |u| *u), all, "{shape:?}: byte {at} ^ {flip}");
                    one[i] ^= flip;
                }
            }
        }
    }

    #[test]
    fn crc32c_is_the_standard_one_on_every_path() {
        // RFC 3720's check value, and 32 bytes of zeros (iSCSI's test vector)
        assert_eq!(crc(&[b"123456789"]), 0xE306_9283);
        assert_eq!(crc(&[&[0u8; 32]]), 0x8A91_36AA);
        let data: Vec<u8> = (0..100_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        for len in [0, 1, 7, 8, 9, 255, 767, 768, 769, 3 * 8192 - 1, 3 * 8192, 3 * 8192 + 777, 100_000] {
            let want = !soft(!0, &data[..len]);
            assert_eq!(crc(&[&data[..len]]), want, "{len} bytes");
            // in pieces anywhere
            let cut = len / 3;
            assert_eq!(crc(&[&data[..cut], &data[cut..len]]), want, "{len} bytes in two");
        }
    }
}
