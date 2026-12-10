//! Read checks: a checksum for every unit of bytes a search reads, stored beside the segment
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
//! Two kinds (`KIND`, chosen at the build and kept by folds and the model's reencoder):
//!
//! CRC-32C (Castagnoli) of every unit's bytes in order, as the SSE 4.2 instruction computes it
//! (`_mm_crc32_u64`, 8 bytes an instruction, chosen when the program runs; a table otherwise). Long
//! units are done in three independent runs combined after (as Mark Adler's crc32c.c does it),
//! since the instruction takes three cycles but can start one a cycle.
//!
//! Or sums (`KIND_SUMS`, `BuildOptions::check_sums`) for the units the searches read most of: the
//! rows, the sketch blocks and the centres (the rest keep CRCs). A unit's words are its 32-bit
//! words, each of its pieces padded with zeros to whole 64-byte vectors; word p (counted over the
//! padded pieces) has the multiplier k_p = 2 m(p) + 1, m a one-to-one map of the numbers below
//! 2^31 (`coef`), so every multiplier is odd and no two places share one. The unit's sum is
//! h = sum k_p w_p modulo 2^64, each product the whole 64 bits of 32 x 32 (`vpmuludq`). A group of
//! units read together (the rows of a level a search reads, the centres, a list's sketch blocks),
//! unit u being row u (centre u, block u), is checked by two numbers (`Sums`): A = sum h_u and
//! B = sum u h_u, modulo 2^64, against the same of the stored h_u. What that catches, in a group:
//! - any one or two flipped bits. A flip changes a word by +-2^j (j < 32), and its unit's sum by
//!   +-k_p 2^j, which is not 0 and under 2^63 in size; two flips in different places change A by
//!   +-k_p 2^i +- k_q 2^j, under 2^64 in size, so 0 modulo 2^64 only if 0, only if
//!   k_p 2^i = k_q 2^j, which for odd multipliers needs i = j and k_p = k_q: the same place;
//! - the same bit flipped up in one unit and down in another at the same place (A as it was): B
//!   moves by +-k_p 2^j (u - v), whose factors of two number j + (those of u - v) < 64 in groups of
//!   fewer than 2^32 units: not 0;
//! - two units swapped (A as it was): B moves by (u - v)(h_v - h_u), 0 only if the two sums agree
//!   in their low 64 - (factors of two of u - v) bits; never when the units differ in one word
//!   (their sums then differ by k_p times a number under 2^32), else about one time in 2^32 for
//!   units 2^32 apart, far less for nearer ones.
//! Damage the sums miss must leave both A and B as they were; for random bytes that is about one
//! time in 2^64. A CRC-32C catches all of the above too, and more (every 3-bit error in a unit),
//! but each unit is a chain of dependent steps, where a kernel adds a group's sums up as it reads
//! the rows (`scan::x86`): each 64 bytes a shift, two multiplies and two additions, and one
//! addition a row (B over a run of consecutive rows is end A - F, F Fletcher's second sum:
//! `Sums::add_run`).

use crate::{CheckKind, Level, Segment, FIXED};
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
/// Which checksums the rows, sketch blocks and centres have: `KIND_CRC` or `KIND_SUMS` (the
/// centres' sums then in `CENT_CODES`, A, and `CENT_META`, B).
pub(crate) const KIND: usize = 15;
pub(crate) const KIND_CRC: u64 = 0;
/// (1 was a draft's sums of 32 bits, which missed errors these catch: a reader refuses it.)
pub(crate) const KIND_SUMS: u64 = 2;
pub(crate) const SMALL: usize = 16;
pub(crate) const SLOT_NAMES: [&str; 11] = ["mean", "basis", "steps", "centres' codes", "centres' numbers", "copies' rows", "header", "lists' offsets", "copies' offsets", "sketches' offsets", "ids"];

/// A segment's stored checksums (`MAGIC_07`).
pub(crate) struct Checks<'a> {
    /// The sections read whole, by slot.
    pub small: &'a [u64],
    pub stored: Stored<'a>,
}

/// The per-list and per-row checksums, of the segment's kind.
#[derive(Clone, Copy)]
pub(crate) enum Stored<'a> {
    /// Per list its offsets' CRC, its sketch blocks' CRC and two words spare; per row a CRC a
    /// level, rows[r * nl + level]; the copies' the same.
    Crc { lists: &'a [[u32; 4]], rows: &'a [u32], copies: &'a [u32] },
    /// Per list its offsets' CRC, its sketch blocks' sums (A, B) and a word spare; per row a sum a
    /// level, rows[r * nl + level]; the copies' the same.
    Sums { lists: &'a [[u64; 4]], rows: &'a [u64], copies: &'a [u64] },
}

impl Checks<'_> {
    /// Whether the rows, sketch blocks and centres have sums (`Sums`) rather than CRCs.
    #[inline(always)]
    pub(crate) fn sums(&self) -> bool {
        matches!(self.stored, Stored::Sums { .. })
    }

    pub(crate) fn kind(&self) -> CheckKind {
        if self.sums() { CheckKind::Sums } else { CheckKind::Crc }
    }

    /// A list's offsets' stored CRC.
    #[inline]
    pub(crate) fn dir(&self, list: usize) -> u32 {
        match self.stored {
            Stored::Crc { lists, .. } => lists[list][0],
            Stored::Sums { lists, .. } => lists[list][0] as u32,
        }
    }

    /// Store `s`'s stored checksum of row r at level li (0 the rows, 1 the copies), as a u64.
    #[inline]
    pub(crate) fn row(&self, s: usize, nl: usize, li: usize, r: usize) -> u64 {
        match (self.stored, s) {
            (Stored::Crc { rows, .. }, 0) => rows[r * nl + li] as u64,
            (Stored::Crc { copies, .. }, _) => copies[r * nl + li] as u64,
            (Stored::Sums { rows, .. }, 0) => rows[r * nl + li],
            (Stored::Sums { copies, .. }, _) => copies[r * nl + li],
        }
    }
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

/// The multiplier of a unit's word p (`Sums`): 2 m(p) + 1, m three rounds of an odd multiply and
/// a shifted xor on the numbers below 2^31, each round one-to-one there. Odd, and no two places
/// below 2^31 alike.
#[inline]
pub(crate) const fn coef(p: usize) -> u32 {
    const M: u32 = (1 << 31) - 1;
    let mut x = p as u32 & M;
    x = x.wrapping_mul(0x5BD1_E995) & M;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2C1B_3C6D) & M;
    x ^= x >> 12;
    x = x.wrapping_mul(0x297A_2D39) & M;
    x ^= x >> 15;
    x << 1 | 1
}

/// The multipliers of places 0, 1, ...: at least `len` of them (made once for each power of two).
pub(crate) fn coefs(len: usize) -> &'static [u32] {
    static TABLES: [OnceLock<Box<[u32]>>; 32] = [const { OnceLock::new() }; 32];
    let class = len.max(1 << 10).next_power_of_two().trailing_zeros() as usize;
    assert!(class < 32, "a unit of fewer than 2^31 words");
    TABLES[class].get_or_init(|| (0..1usize << class).map(coef).collect())
}

/// The 64-byte vectors of a unit's pieces, each padded to whole vectors.
#[inline(always)]
fn vecs(spans: &[&[u8]]) -> usize {
    spans.iter().map(|s| s.len().div_ceil(64)).sum()
}

/// The multipliers a unit of these pieces' shape reads (`wide::vector` reads one past the last).
#[inline(always)]
pub(crate) fn coefs_for(spans: &[&[u8]]) -> &'static [u32] {
    coefs(16 * vecs(spans) + 1)
}

/// A group of units' sums added up (`check`'s notes): A = sum h_u and B = sum u h_u, modulo 2^64.
/// Units are added in any order, and two groups' sums add up to their union's.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub(crate) struct Sums {
    pub a: u64,
    pub b: u64,
}

impl Sums {
    /// Unit u, of sum h.
    #[inline(always)]
    pub(crate) fn add(&mut self, u: usize, h: u64) {
        self.a = self.a.wrapping_add(h);
        self.b = self.b.wrapping_add((u as u64).wrapping_mul(h));
    }

    /// The units of a run end - m..end, given their A and F = sum (m - k) h_{end - m + k} over
    /// k = 0..m (Fletcher's second sum, which a running sum of the running sum gives with additions
    /// alone): their B is sum (end - m + k) h = end A - F.
    #[inline(always)]
    pub(crate) fn add_run(&mut self, end: usize, a: u64, f: u64) {
        self.a = self.a.wrapping_add(a);
        self.b = self.b.wrapping_add((end as u64).wrapping_mul(a).wrapping_sub(f));
    }
}

/// `unit` a word at a time; `k` holds its multipliers.
fn unit_soft(spans: &[&[u8]], k: &[u32]) -> u64 {
    let (mut h, mut p) = (0u64, 0usize);
    for span in spans {
        for chunk in span.chunks(64) {
            for (j, w) in chunk.chunks(4).enumerate() {
                let mut b = [0u8; 4];
                b[..w.len()].copy_from_slice(w);
                h = h.wrapping_add(k[p + j] as u64 * u32::from_le_bytes(b) as u64);
            }
            p += 16;
        }
    }
    h
}

#[cfg(target_arch = "x86_64")]
pub(crate) mod wide {
    use std::arch::x86_64::*;

    /// `acc` (eight sums modulo 2^64) plus the products of x's sixteen words with the multipliers
    /// at `k`: the even words by vpmuludq as they lie, the odd ones shifted down, their multipliers
    /// read one word on (so k[16] is read too).
    ///
    /// # Safety
    /// AVX-512 F; k[0..17] readable.
    #[inline(always)]
    pub(crate) unsafe fn vector(acc: __m512i, x: __m512i, k: *const u32) -> __m512i {
        let even = _mm512_mul_epu32(x, _mm512_loadu_si512(k.cast()));
        let odd = _mm512_mul_epu32(_mm512_srli_epi64::<32>(x), _mm512_loadu_si512(k.add(1).cast()));
        _mm512_add_epi64(acc, _mm512_add_epi64(even, odd))
    }

    /// A unit's products (`super::unit`) added to `acc`.
    ///
    /// # Safety
    /// AVX-512 F and BW; `k` holds the unit's multipliers (`super::coefs_for`).
    #[inline(always)]
    pub(crate) unsafe fn unit(mut acc: __m512i, k: *const u32, spans: &[&[u8]]) -> __m512i {
        let mut p = 0;
        for span in spans {
            let (at, n) = (span.as_ptr(), span.len());
            let mut o = 0;
            while o < n {
                let left = n - o;
                let x = if left >= 64 { _mm512_loadu_si512(at.add(o).cast()) } else { _mm512_maskz_loadu_epi8((1u64 << left) - 1, at.add(o).cast()) };
                acc = vector(acc, x, k.add(p));
                (o, p) = (o + 64, p + 16);
            }
        }
        acc
    }

    /// The eight sums of `x`, added up modulo 2^64.
    ///
    /// # Safety
    /// AVX-512 F.
    #[inline(always)]
    pub(crate) unsafe fn total(x: __m512i) -> u64 {
        _mm512_reduce_add_epi64(x) as u64
    }
}

/// Whether the sums go sixteen words at a time (AVX-512).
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

/// A unit's sum: its pieces' 32-bit words, each piece padded with zeros to whole 64-byte vectors,
/// each word times its place's multiplier (`coef`), the 64-bit products added up modulo 2^64.
#[inline]
pub(crate) fn unit(spans: &[&[u8]]) -> u64 {
    let k = coefs_for(spans);
    #[cfg(target_arch = "x86_64")]
    if wide() {
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn go(spans: &[&[u8]], k: &[u32]) -> u64 {
            wide::total(wide::unit(std::arch::x86_64::_mm512_setzero_si512(), k.as_ptr(), spans))
        }
        // SAFETY: the machine has AVX-512 F and BW (just asked); k fits the unit.
        return unsafe { go(spans, k) };
    }
    unit_soft(spans, k)
}

/// The units `unit(u)` of a group, u in `units` (in any order), their sums added to `acc`. The
/// units have the same shape. (With AVX-512, a run of consecutive units is added up in registers,
/// as a kernel does it: `Sums::add_run`.)
#[inline]
pub(crate) fn group<'u, const N: usize>(acc: &mut Sums, units: impl Iterator<Item = usize>, unit: impl Fn(usize) -> [&'u [u8]; N]) {
    #[cfg(target_arch = "x86_64")]
    if wide() {
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn go<'u, const N: usize>(acc: &mut Sums, units: impl Iterator<Item = usize>, unit: impl Fn(usize) -> [&'u [u8]; N]) {
            use std::arch::x86_64::*;
            let (mut a, mut f, mut next) = (_mm512_setzero_si512(), _mm512_setzero_si512(), usize::MAX);
            let mut k: &[u32] = &[];
            for u in units {
                let spans = unit(u);
                if u != next {
                    acc.add_run(next, wide::total(a), wide::total(f));
                    (a, f) = (_mm512_setzero_si512(), _mm512_setzero_si512());
                }
                if k.len() < 16 * vecs(&spans) + 1 {
                    k = coefs_for(&spans);
                }
                a = wide::unit(a, k.as_ptr(), &spans);
                f = _mm512_add_epi64(f, a);
                next = u + 1;
            }
            acc.add_run(next, wide::total(a), wide::total(f));
        }
        // SAFETY: the machine has AVX-512 F and BW (just asked).
        return unsafe { go(acc, units, unit) };
    }
    for u in units {
        let spans = unit(u);
        acc.add(u, unit_soft(&spans, coefs_for(&spans)));
    }
}

/// Row r's pieces at level `l` (its codes, its numbers, and its id if given: the last level's).
#[inline(always)]
pub(crate) fn row_spans<'a>(l: &Level<'a>, r: usize, id: Option<&'a u64>) -> [&'a [u8]; 3] {
    [bytes(l.row(r)), bytes(std::slice::from_ref(l.num(r))), id.map_or(&[][..], |id| bytes(std::slice::from_ref(id)))]
}

/// `rows` of level `l` (their codes, numbers, and ids if given: the last level's), their sums
/// added to `acc`.
#[inline]
pub(crate) fn add_rows(acc: &mut Sums, l: &Level, ids: Option<&[u64]>, rows: impl Iterator<Item = usize>) {
    group(acc, rows, |r| row_spans(l, r, ids.map(|ids| &ids[r])));
}

/// The sums of the centres (each a unit: its codes, then its numbers).
pub(crate) fn centres(seg: &Segment) -> Sums {
    let mut s = Sums::default();
    add_rows(&mut s, &seg.cent, None, 0..seg.lists());
    s
}

/// The sums of a list's sketch blocks (each a unit, numbered as the segment's blocks are).
pub(crate) fn sketch_sums(seg: &Segment, list: usize) -> Sums {
    let mut s = Sums::default();
    if let Some(sk) = &seg.sketch {
        let size = sk.block_bytes();
        group(&mut s, sk.off[list] as usize..sk.off[list + 1] as usize, |b| [&sk.blocks[b * size..][..size]]);
    }
    s
}

/// Row r's checksum at level `l` (its id with the last level's), of the segment's kind.
#[inline]
pub(crate) fn row_sum(sums: bool, l: &Level, r: usize, id: Option<&u64>) -> u64 {
    if sums {
        unit(&row_spans(l, r, id))
    } else {
        row_unit(l, r, id) as u64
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

    /// The kind of read checks the segment keeps.
    pub fn check_kind(&self) -> CheckKind {
        self.checks.as_ref().map_or(CheckKind::None, |c| c.kind())
    }

    /// Checks every unit `encode` and `encode_many` read: the mean, the steps, the basis and the
    /// centres (codes and numbers), as a search checks them; the first that does not match its
    /// checksum, if any (none for a segment without read checks, `checked`). Reads the model's
    /// bytes only, not the rows': its cost is that of the model, whatever the rows. A host that
    /// encodes rows to add (`Extra`) calls this first, as encoding checks nothing itself.
    pub fn check_model(&self) -> Option<crate::Damage> {
        let c = self.checks.as_ref()?;
        let crc = |slot: usize| (crc(&[self.slot_bytes(slot)]) as u64 != c.small[slot]).then_some(crate::Damage::Section(SLOT_NAMES[slot]));
        let centres = if c.sums() {
            let s = centres(self);
            (s.a != c.small[CENT_CODES] || s.b != c.small[CENT_META]).then_some(crate::Damage::Section(SLOT_NAMES[CENT_CODES]))
        } else {
            crc(CENT_CODES).or_else(|| crc(CENT_META))
        };
        crc(MEAN).or_else(|| crc(STEP)).or_else(|| crc(BASIS)).or(centres)
    }
}

/// The checksums of a segment `seal` writes: computed from a view of its finished bytes.
pub(crate) struct Sealed {
    small: Vec<u64>,
    lists: Vec<u8>,
    rows: Vec<u8>,
    copies: Vec<u8>,
}

/// Every unit's checksum of `seg` (whose check sections are not read), of kind `sums` or CRC.
pub(crate) fn sums(seg: &Segment, sums: bool) -> Sealed {
    use rayon::prelude::*;
    let nl = seg.levels.len();
    let mut small = vec![0u64; SMALL];
    for slot in [MEAN, BASIS, STEP, CENT_CODES, CENT_META, COPY_SRC, OFF, COPY_OFF, SK_OFF, IDS] {
        small[slot] = crc(&[seg.slot_bytes(slot)]) as u64;
    }
    let lists = if sums {
        small[KIND] = KIND_SUMS;
        let c = centres(seg);
        (small[CENT_CODES], small[CENT_META]) = (c.a, c.b);
        let lists: Vec<[u64; 4]> = (0..seg.lists()).into_par_iter().map(|l| {
            let s = sketch_sums(seg, l);
            [dir_unit(seg, l) as u64, s.a, s.b, 0]
        }).collect();
        bytes(&lists).to_vec()
    } else {
        let lists: Vec<[u32; 4]> = (0..seg.lists()).into_par_iter().map(|l| [dir_unit(seg, l), crc(&[sketch_bytes(seg, l)]), 0, 0]).collect();
        bytes(&lists).to_vec()
    };
    let units = |levels: &[Level], ids: &[u64], n: usize| -> Vec<u8> {
        let mut out = vec![0u64; n * nl];
        out.par_chunks_mut(nl.max(1)).enumerate().for_each(|(r, o)| {
            for (li, (l, o)) in levels.iter().zip(o.iter_mut()).enumerate() {
                *o = row_sum(sums, l, r, (li == nl - 1).then(|| &ids[r]));
            }
        });
        if sums {
            bytes(&out).to_vec()
        } else {
            bytes(&out.iter().map(|&c| c as u32).collect::<Vec<u32>>()).to_vec()
        }
    };
    let rows = units(&seg.levels, seg.ids, seg.n);
    let copies = units(&seg.copies.levels, seg.copies.ids, seg.copies.ids.len());
    Sealed { small, lists, rows, copies }
}

/// Writes the checksums of the segment in `out` (finished but for them, laid out with check
/// sections of `kind` by `layout`), and last the header's and table's. The checksums are made
/// from a view of `out`, which must therefore be aligned to 8 bytes: an error otherwise (and for
/// a buffer that does not hold a segment of read checks).
pub(crate) fn seal(out: &mut [u8], kind: CheckKind) -> std::io::Result<()> {
    if out.as_ptr() as usize % 8 != 0 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "a segment with read checks is written to a buffer aligned to 8 bytes (its checks are made from a view of it)"));
    }
    if kind == CheckKind::None || out.get(..8) != Some(&crate::MAGIC_07.to_le_bytes()[..]) {
        return Err(crate::bad("not a segment laid out for read checks"));
    }
    let sealed = {
        let seg = Segment::parse(out, false)?;
        sums(&seg, kind == CheckKind::Sums)
    };
    let word = |out: &[u8], i: usize| u64::from_ne_bytes(out[8 * i..8 * i + 8].try_into().unwrap()) as usize;
    let nl = word(out, 6);
    let base = 12 + 4 * nl;
    let [small_at, lists_at, rows_at, copies_at] = std::array::from_fn(|s| word(out, FIXED + 2 * (base + s)));
    let fits = |at: usize, b: &[u8]| at.checked_add(b.len()).is_some_and(|end| end <= out.len());
    if !fits(lists_at, &sealed.lists) || !fits(rows_at, &sealed.rows) || !fits(copies_at, &sealed.copies) || !fits(small_at, &[0; 8 * SMALL]) {
        return Err(crate::bad("the check sections do not fit the buffer"));
    }
    out[lists_at..][..sealed.lists.len()].copy_from_slice(&sealed.lists);
    out[rows_at..][..sealed.rows.len()].copy_from_slice(&sealed.rows);
    out[copies_at..][..sealed.copies.len()].copy_from_slice(&sealed.copies);
    let mut small = sealed.small;
    small[HEAD] = crc(&[&out[..8 * (FIXED + 2 * (base + SECTIONS))]]) as u64;
    out[small_at..][..8 * SMALL].copy_from_slice(bytes(&small));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{build, BuildOptions, CheckKind, Damage, Metric, Scratch, Tail, Tolerance};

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
            assert!(seg.checked() && seg.checks.as_ref().unwrap().sums() == sums);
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
        assert!(seg.checks.as_ref().unwrap().sums() == sums);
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
            checks: seg.checks.as_ref().map(|c| Checks {
                small: mv(c.small, a, b),
                stored: match c.stored {
                    Stored::Crc { lists, rows, copies } => Stored::Crc { lists: mv(lists, a, b), rows: mv(rows, a, b), copies: mv(copies, a, b) },
                    Stored::Sums { lists, rows, copies } => Stored::Sums { lists: mv(lists, a, b), rows: mv(rows, a, b), copies: mv(copies, a, b) },
                },
            }),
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

    /// A xorshift generator.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn below(&mut self, n: usize) -> usize {
            (self.next() % n as u64) as usize
        }
    }

    /// Sums: sixteen words at a time as one at a time, in a run or unit by unit; any width; and
    /// two groups' sums add up to their union's.
    #[test]
    fn sums_are_the_same_on_every_path_at_any_width() {
        let mut rng = Rng(99);
        let data: Vec<u8> = (0..1 << 16).map(|_| rng.next() as u8).collect();
        // (shapes of a unit's three pieces: codes, numbers, id; past 768 bytes too)
        for shape in [[128usize, 16, 0], [384, 16, 8], [80, 16, 8], [640, 0, 0], [1024, 16, 8], [3072, 16, 0], [6272, 0, 0], [8, 0, 0], [0, 0, 0], [5, 3, 1]] {
            let stride = shape.iter().sum::<usize>() + 13;
            let unit_of = |u: usize| -> [&[u8]; 3] {
                let at = u * stride;
                [&data[at..][..shape[0]], &data[at + shape[0]..][..shape[1]], &data[at + shape[0] + shape[1]..][..shape[2]]]
            };
            let count = (data.len() / stride).min(9);
            for u in 0..count {
                let spans = unit_of(u);
                assert_eq!(unit(&spans), unit_soft(&spans, coefs_for(&spans)), "{shape:?}: unit {u}");
            }
            let by_unit = |units: &[usize]| units.iter().fold(Sums::default(), |mut s, &u| (s.add(u, unit_soft(&unit_of(u), coefs_for(&unit_of(u)))), s).1);
            // in runs, with gaps, in any order
            for units in [(0..count).collect::<Vec<_>>(), vec![0, 1, 2, 5, 6, 8], vec![7, 3, 4, 0], vec![4]] {
                let mut s = Sums::default();
                group(&mut s, units.iter().copied(), unit_of);
                assert_eq!(s, by_unit(&units), "{shape:?}: {units:?}");
            }
            let (mut s, mut t) = (Sums::default(), Sums::default());
            group(&mut s, 0..3, unit_of);
            group(&mut s, 3..count, unit_of);
            group(&mut t, 0..count, unit_of);
            assert_eq!(s, t, "{shape:?}: two groups as one");
        }
        // the multipliers: odd, and distinct over the first 2^20 places
        let k = coefs(1 << 20);
        assert!(k.iter().all(|&c| c & 1 == 1) && k[..1000].iter().zip(0..).all(|(&c, p)| c == coef(p)));
        let mut sorted = k[..1 << 20].to_vec();
        sorted.sort_unstable();
        assert!(sorted.windows(2).all(|w| w[0] != w[1]), "no two places share a multiplier");
    }

    /// The damage the sums are made to catch, at random, in a group of rows laid out as a segment
    /// lays them out (records of a row's numbers then its codes, the ids after them), checked as a
    /// search checks them: `group` over the damaged bytes against the sums of the stored ones.
    /// Every 1-bit error, and 2-bit errors (anywhere; at bit 31 of two words; the same bit of the
    /// same place of two rows, up in one and down in the other, or both the same way), rows
    /// swapped and 4 KiB pages swapped: none may be missed. 3-bit and 4-bit errors and runs of 512
    /// bytes and 4 KiB of random bytes: the misses are counted (none were seen).
    #[test]
    fn sums_catch_every_one_and_two_bit_error_and_swapped_rows() {
        // (`cargo test --release` for the counts in the notes; a debug build takes a twentieth)
        let scale = if cfg!(debug_assertions) { 20 } else { 1 };
        for (rows, codes, seed) in [(64usize, 128usize, 1u64), (40, 256, 2), (200, 128, 3)] {
            let stride = 16 + codes;
            let ids_at = rows * stride;
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ seed);
            let good: Vec<u8> = (0..ids_at + 8 * rows).map(|_| rng.next() as u8).collect();
            fn spans<F: for<'a> Fn(&'a [u8], usize) -> [&'a [u8]; 3]>(f: F) -> F {
                f
            }
            let unit_of = spans(move |buf, u| [&buf[u * stride + 16..][..codes], &buf[u * stride..][..16], &buf[ids_at + 8 * u..][..8]]);
            let stored = (0..rows).fold(Sums::default(), |mut s, u| (s.add(u, unit(&unit_of(&good, u))), s).1);
            let check = |buf: &[u8]| {
                let mut s = Sums::default();
                group(&mut s, 0..rows, |u| unit_of(buf, u));
                s
            };
            assert_eq!(check(&good), stored);
            let mut bad = good.clone();
            let mut tally = |name: &str, tries: usize, damage: &mut dyn FnMut(&mut [u8], &mut Rng)| -> usize {
                let mut missed = 0;
                for _ in 0..tries {
                    bad.copy_from_slice(&good);
                    damage(&mut bad, &mut rng);
                    if bad != good && check(&bad) == stored {
                        missed += 1;
                    }
                }
                eprintln!("{rows} rows of {codes} bytes: {name}: {missed} missed of {tries}");
                missed
            };
            let len = good.len();
            let flip = |b: &mut [u8], at: usize, bit: usize| b[at] ^= 1 << bit;
            // every 1-bit error
            let mut at = 0;
            let ones = tally("every 1-bit error", 8 * len, &mut |b, _| {
                flip(b, at / 8, at % 8);
                at += 1;
            });
            let two = tally("2 bits anywhere", 200_000 / scale, &mut |b, r| {
                let (x, y) = (r.below(8 * len), r.below(8 * len));
                if x != y {
                    flip(b, x / 8, x % 8);
                    flip(b, y / 8, y % 8);
                }
            });
            let top = tally("bit 31 of two words", 50_000 / scale, &mut |b, r| {
                let (x, y) = (r.below(len / 4), r.below(len / 4));
                if x != y {
                    flip(b, 4 * x + 3, 7);
                    flip(b, 4 * y + 3, 7);
                }
            });
            // the same place of two rows: a byte of the record, or of the id
            let place = |r: &mut Rng| if r.below(4) == 0 { (ids_at + r.below(8), 8) } else { (r.below(stride), stride) };
            let opposite = tally("one bit up in a row, the same down in another", 50_000 / scale, &mut |b, r| loop {
                let ((at, step), (u, v)) = (place(r), (r.below(rows), r.below(rows)));
                let bit = if r.below(2) == 0 { 7 } else { r.below(8) }; // (often bit 31 of its word, where `at` is the word's last byte)
                let at = if bit == 7 && r.below(2) == 0 { at / 4 * 4 + 3 } else { at };
                if u != v && (b[at + u * step] ^ b[at + v * step]) >> bit & 1 == 1 {
                    flip(b, at + u * step, bit);
                    flip(b, at + v * step, bit);
                    break;
                }
            });
            let same = tally("one bit the same way in two rows", 50_000 / scale, &mut |b, r| loop {
                let ((at, step), (u, v), bit) = (place(r), (r.below(rows), r.below(rows)), r.below(8));
                if u != v && (b[at + u * step] ^ b[at + v * step]) >> bit & 1 == 0 {
                    flip(b, at + u * step, bit);
                    flip(b, at + v * step, bit);
                    break;
                }
            });
            let mut pairs = (0..rows).flat_map(|u| (u + 1..rows).map(move |v| (u, v)));
            let swaps = tally("two rows swapped", rows * (rows - 1) / 2, &mut |b, _| {
                let (u, v) = pairs.next().unwrap();
                for (at, size) in [(u * stride, stride), (ids_at + 8 * u, 8)] {
                    let other = at + (v - u) * size;
                    let row: Vec<u8> = b[at..][..size].to_vec();
                    b.copy_within(other..other + size, at);
                    b[other..][..size].copy_from_slice(&row);
                }
            });
            assert_eq!((ones, two, top, opposite, same, swaps), (0, 0, 0, 0, 0, 0), "1-bit and 2-bit errors and swaps are always caught");
            for bits in [3, 4] {
                tally(&format!("{bits} bits anywhere"), 200_000 / scale, &mut |b, r| (0..bits).for_each(|_| { let x = r.below(8 * len); flip(b, x / 8, x % 8) }));
            }
            for run in [512, 4096] {
                if run < len {
                    tally(&format!("{run} random bytes"), 20_000 / scale, &mut |b, r| {
                        let at = r.below(len - run + 1);
                        b[at..at + run].iter_mut().for_each(|x| *x = r.next() as u8);
                    });
                }
            }
        }
    }

    /// Two 4 KiB pages of a group of rows swapped (rows as `sums_catch_every_one_and_two_bit_error_and_swapped_rows`
    /// lays them out, 1,200 of them, 44 pages): every pair, none missed.
    #[test]
    fn sums_catch_swapped_pages() {
        let (rows, codes) = (1200, 128);
        let stride = 16 + codes;
        let ids_at = rows * stride;
        let mut rng = Rng(77);
        let good: Vec<u8> = (0..ids_at + 8 * rows).map(|_| rng.next() as u8).collect();
        let sums = |buf: &[u8]| {
            let mut s = Sums::default();
            group(&mut s, 0..rows, |u| [&buf[u * stride + 16..][..codes], &buf[u * stride..][..16], &buf[ids_at + 8 * u..][..8]]);
            s
        };
        let stored = sums(&good);
        let pages = good.len() / 4096;
        let mut missed = 0;
        for i in 0..pages {
            for j in i + 1..pages {
                let mut bad = good.clone();
                bad.copy_within(4096 * j..4096 * (j + 1), 4096 * i);
                bad[4096 * j..][..4096].copy_from_slice(&good[4096 * i..][..4096]);
                missed += (sums(&bad) == stored) as usize;
            }
        }
        eprintln!("{rows} rows of {codes} bytes: two 4 KiB pages swapped: {missed} missed of {}", pages * (pages - 1) / 2);
        assert_eq!(missed, 0);
    }

    /// The model of a segment, written and read back.
    fn model_of(seg: &Segment) -> Vec<u64> {
        let mut m = vec![0u64; seg.model_len().div_ceil(8)];
        seg.write_model(&mut view_mut(&mut m)[..seg.model_len()]).unwrap();
        m
    }

    /// Rows given in place order.
    struct Placed<'a>(&'a [f32], usize, Vec<usize>);

    impl crate::Rows for Placed<'_> {
        fn len(&self) -> usize {
            self.2.len()
        }
        fn dim(&self) -> usize {
            self.1
        }
        fn row(&self, r: usize, out: &mut [f32]) {
            out.copy_from_slice(&self.0[self.2[r] * self.1..][..self.1]);
        }
    }

    /// A segment's check kind (none, CRC, sums) is the build's, and its folds and the model's
    /// reencoder keep it: a segment of the format before (PROVEN06) made again from its model is
    /// the same bytes, folded it is PROVEN06 again; one with checks of either kind made again is
    /// the same bytes, folded it keeps its kind. The model says the kind (a model of a segment
    /// with no checks is written as before, version 1).
    #[test]
    fn folds_and_the_reencoder_keep_the_check_kind() {
        let (n, d) = (3000, 48);
        let rows = data(n, d, 21);
        let ids: Vec<u64> = (0..n as u64).map(|i| 50 + i).collect();
        for kind in [CheckKind::None, CheckKind::Crc, CheckKind::Sums] {
            let mut o = BuildOptions::default();
            (o.lists, o.sketch, o.checks, o.check_sums) = (30, Some(32), kind != CheckKind::None, kind == CheckKind::Sums);
            let built = words(&build(&rows, d, &ids, &o).unwrap());
            let magic: &[u8] = if kind == CheckKind::None { b"PROVEN06" } else { b"PROVEN07" };
            assert_eq!(&view(&built)[..8], magic);
            let seg = Segment::from_bytes(view(&built)).unwrap();
            assert_eq!(seg.check_kind(), kind);
            let m = model_of(&seg);
            // (the tail's version: 1, as before, for a segment without checks)
            let tail = m.iter().position(|&w| w == u64::from_le_bytes(*b"PRVMODEL")).unwrap();
            assert_eq!(m[tail + 1], if kind == CheckKind::None { 1 } else { 2 });
            let model = crate::Model::from_bytes(&view(&m)[..seg.model_len()]).unwrap();
            assert_eq!(model.check_kind(), kind);
            let input = Placed(&rows, d, seg.ids.iter().map(|&id| (id - 50) as usize).collect());
            struct Words(Vec<u64>, usize);
            impl AsMut<[u8]> for Words {
                fn as_mut(&mut self) -> &mut [u8] {
                    &mut view_mut(&mut self.0)[..self.1]
                }
            }
            let again = model.reencode_to(seg.ids, &input, |len| Ok(Words(vec![0u64; len.div_ceil(8)], len))).unwrap().0;
            assert!(view(&again)[..view(&built).len()] == *view(&built), "{kind:?}: made again from its model, the same bytes");
            let fold = seg.fold(None, &[]);
            let mut out = vec![0u64; fold.len().div_ceil(8)];
            fold.write(&mut view_mut(&mut out)[..fold.len()]).unwrap();
            assert_eq!(&view(&out)[..8], magic, "{kind:?}: a fold keeps the format");
            let folded = Segment::from_bytes(&view(&out)[..fold.len()]).unwrap();
            assert_eq!(folded.check_kind(), kind);
            let mut sc = Scratch::default();
            let hits = folded.search(&rows[7 * d..][..d], 3, 0, Tolerance::default(), None, &mut sc);
            assert!(sc.damage().is_none() && hits[0].id == 57, "{kind:?}: the fold searches");
        }
    }

    /// A buffer for a segment with read checks that is not aligned to 8: an error, never a panic.
    #[test]
    fn a_fold_into_an_unaligned_buffer_is_an_error() {
        let (n, d) = (2000, 32);
        let rows = data(n, d, 4);
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = BuildOptions::default();
        (o.lists, o.sketch) = (20, Some(32));
        let built = words(&build(&rows, d, &ids, &o).unwrap());
        let seg = Segment::from_bytes(view(&built)).unwrap();
        let fold = seg.fold(None, &[]);
        let mut out = vec![0u64; fold.len().div_ceil(8) + 1];
        let err = fold.write(&mut view_mut(&mut out)[4..4 + fold.len()]).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        fold.write(&mut view_mut(&mut out)[..fold.len()]).unwrap();
        // (reseal too: the same segment, four bytes on)
        view_mut(&mut out).copy_within(..fold.len(), 4);
        assert_eq!(crate::reseal(&mut view_mut(&mut out)[4..4 + fold.len()]).unwrap_err().kind(), std::io::ErrorKind::InvalidInput);
    }

    /// `check_model`: what encoding reads, checked; damage to each part of it found, and nothing
    /// else read (a damaged row is not its business).
    #[test]
    fn check_model_checks_what_encoding_reads() {
        let (n, d) = (3000, 64);
        let rows = data(n, d, 8);
        let ids: Vec<u64> = (0..n as u64).collect();
        for sums in [false, true] {
            let mut o = BuildOptions::default();
            (o.lists, o.sketch, o.check_sums) = (30, Some(32), sums);
            let built = words(&build(&rows, d, &ids, &o).unwrap());
            let seg = Segment::from_bytes(view(&built)).unwrap();
            assert_eq!(seg.check_model(), None);
            let base = view(&built);
            let cent = if sums { "centres' codes" } else { "centres' numbers" };
            for (at, want) in [
                (at(base, seg.mean.as_ptr()) + 3, Some("mean")),
                (at(base, seg.step.as_ptr()) + 4 * (d - 1), Some("steps")),
                (at(base, seg.basis.as_ptr()) + 4 * d * 7 + 1, Some("basis")),
                (at(base, seg.cent.codes.as_ptr()) + 5, Some("centres' codes")),
                (at(base, seg.cent.meta.as_ptr()) + 16 * 9 + 12, Some(cent)),
                (at(base, seg.levels[0].row(17).as_ptr()), None),
            ] {
                let mut damaged = built.clone();
                view_mut(&mut damaged)[at] ^= 0x20;
                let seg = rebase(&seg, base, view(&damaged));
                assert_eq!(seg.check_model(), want.map(Damage::Section), "byte {at}");
            }
        }
    }

    /// Units wider than a draft's sums allowed (a 384-bit or 512-bit sketch's blocks at 1,536
    /// dimensions; levels of 512 and 1,024 coordinates at 3,072): built, then searched exactly and
    /// by guessing, with no damage reported; for both kinds. And a damaged byte of a wide unit is
    /// reported.
    #[test]
    fn units_of_any_width_are_built_searched_and_checked() {
        // (more rows than dimensions at 3,072, or the basis has fewer than 3,072 coordinates to code)
        for (d, sketch, n) in [(1536, Some(384), 1200), (1536, Some(512), 1200), (3072, None, 4000)] {
            // (a spectrum that falls slowly, as embeddings' does: the default options code nearly
            // every coordinate, so the levels are wide)
            let mut x = 5 + d as u64;
            let mut next = move || {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            };
            let centres: Vec<f32> = (0..20 * d).map(|_| next()).collect();
            let rows: Vec<f32> = (0..n * d).map(|i| centres[(i / d * 7) % 20 * d + i % d] + next() / (1.0 + (i % d) as f32 / 512.0)).collect();
            let ids: Vec<u64> = (0..n as u64).collect();
            for sums in [false, true] {
                let mut o = BuildOptions::default();
                (o.sketch, o.check_sums) = (sketch, sums);
                let built = words(&build(&rows, d, &ids, &o).unwrap());
                let seg = Segment::from_bytes(view(&built)).unwrap();
                assert_eq!(seg.check_kind(), if sums { CheckKind::Sums } else { CheckKind::Crc });
                let widest = seg.levels.iter().map(|l| l.bytes()).max().unwrap().max(seg.sketch.as_ref().map_or(0, |s| s.block_bytes()));
                // (a draft's sums took units of 12 vectors at most: 768 bytes, codes, numbers and id)
                assert!(widest + 16 > 768, "{d}: units past 768 bytes ({widest})");
                eprintln!("{d} sketch {:?} {}: levels {:?} bytes, sketch blocks {:?} bytes", sketch, if sums { "sums" } else { "CRC" }, seg.levels.iter().map(|l| l.bytes()).collect::<Vec<_>>(), seg.sketch.as_ref().map(|s| s.block_bytes()));
                let mut sc = Scratch::default();
                for q in (0..n).step_by(n / 6) {
                    let query = &rows[q * d..][..d];
                    let hits = seg.search(query, 5, 0, Tolerance::default(), None, &mut sc);
                    assert!(sc.damage().is_none() && hits[0].id == q as u64, "{d} {sketch:?} {sums}: exact, row {q}: {:?}", sc.damage());
                    let hits = seg.search_with(query, 5, seg.lists().div_ceil(3), Tolerance::default(), None, Tail::from(0.5), &mut sc);
                    assert!(sc.damage().is_none() && !hits.is_empty(), "{d} {sketch:?} {sums}: guessed, row {q}: {:?}", sc.damage());
                }
                // a byte of row p's widest level, damaged: reported by the exact search for it
                let p = 11;
                let li = (0..seg.levels.len()).max_by_key(|&i| seg.levels[i].bytes()).unwrap();
                let mut damaged = built.clone();
                view_mut(&mut damaged)[at(view(&built), seg.levels[li].row(p).as_ptr()) + seg.levels[li].bytes() - 2] ^= 0x80;
                let bad = rebase(&seg, view(&built), view(&damaged));
                let hits = bad.search(&rows[seg.ids[p] as usize * d..][..d], 5, 0, Tolerance::default(), None, &mut sc);
                assert!(hits.is_empty() && sc.damage() == Some(Damage::Row { row: p, level: li, copy: false }), "{d} {sums}: {:?}", sc.damage());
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
