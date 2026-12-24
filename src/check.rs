//! Read checks: a checksum for every unit of bytes a search reads, stored beside the segment
//! (`MAGIC_09`, and in the format before `MAGIC_07`) and checked where the search reads the unit,
//! before its bytes decide anything.
//!
//! A host maps a segment from a file and trusts what the page cache hands it. Bytes that change
//! below the file system (a damaged block re-read after the page was dropped) would otherwise give
//! wrong answers with no error. So every unit a search reads is checked as it is read:
//! - the sections every search reads whole: the mean, the steps, the centres' codes and numbers,
//!   the basis (where a search rotates with it, a few rows at a time as it rotates, so that it is
//!   read once; the f16 copy is made from it once, checked then; and where the host has locked its
//!   pages in memory, so that they are never read again, checked once, `Segment::trust_basis`);
//!   under a filter also the lists' offsets, and where there are copies the copies' offsets and
//!   rows (`SMALL` slots: a segment without copies has copies' offsets of 0, which no search reads);
//! - per list, its offsets (the three pairs: rows, copies, sketch blocks), once a search, where
//!   they are not checked whole (a search under a filter that reads no sketch blocks, as one under
//!   a sparse filter, has checked whole every offset it reads) and, apart, its sketch blocks
//!   (`lists`);
//! - per row and level, the row's four numbers and codes at that level, and with the last level
//!   the row's id (`rows`; the copies' in `copies`, laid out the same). A row's first level, which
//!   `MAGIC_08` keeps twice (in the row's record, and in the first level's own sections, which
//!   sweeps of whole lists read), is one unit: the same bytes in both places, one checksum,
//!   checked wherever a search reads it.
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
//! since the instruction takes three cycles but can start one a cycle; or, where the machine has
//! 512-bit carry-less products (VPCLMULQDQ), from 256 bytes on by folding (`folded`: 64 bytes a
//! few instructions, none waiting for the last, where the instruction does 8 bytes a cycle at
//! best): the same CRC, of the same bytes, for the larger sections a search checks whole (the
//! lists' offsets under a filter, the basis where it rotates with it).
//!
//! Or sums (`KIND_SUMS`, `BuildOptions::check_sums`) for the units the searches read most of: the
//! rows, the sketch blocks and the centres (the rest keep CRCs). A unit's words are its 32-bit
//! words, each of its pieces padded with zeros to whole 64-byte vectors; word p is counted over the
//! padded pieces. A word is read as two signed 16-bit halves, lo and hi (little-endian), and its
//! lane is s = lo + 45 hi (`lane`; |s| < 46 * 2^15 < 2^21), as vpmaddwd or vpdpwssd computes it for
//! sixteen words into 32-bit lanes. Word p has the multiplier m_p, a prime between 2^30 and 2^31,
//! no two places the same (`mults`). The unit's sum is h = sum m_p s_p modulo 2^64. A group of
//! units read together (the rows of a level a search reads, the centres, a list's sketch blocks),
//! unit u being row u (centre u, block u), is checked by two numbers (`Sums`): A = sum h_u and
//! B = sum u h_u, modulo 2^64, against the same of the stored h_u (or, for the first level of a
//! list's rows and copies, against the list's stored (A, B): `Stored::Sums`).
//!
//! A kernel adds a group's lanes up per place before it multiplies (`wide::Run`): per 64-byte place
//! a vector of lane sums S and of Fletcher's second sums T (T += S a unit), exact in 32 bits for
//! `CHUNK` units (|S| < 2^26, |T| < 2^30), then multiplied by the place's primes (vpmuldq) into A
//! and B once a chunk and where a run of consecutive units ends (B over a run is end A - F, F from
//! T: `Sums::add_run`). So a row costs one vpdpwssd per 64 bytes and one addition per 64 bytes; the
//! multiplies are a chunk's. A CRC-32C is a chain of dependent steps per unit; these are not. The
//! kernels that rank the centres and read the first two levels (lists whole, or rows here and
//! there) add the rows' sums in the same pass, from the registers their loads filled, the rows a
//! stream (`stream`: the k-th row read is unit k, the stored sums moved to match by
//! `Sums::shifted`); sketch blocks are added up right after their sweep, still in cache (`blocks`);
//! rows read one at a time past the second level are checked one at a time (`unit`).
//!
//! What the sums catch, in a group (the lane is linear in the word's bits: bit i of lo moves s by
//! +-2^i, bit i of hi by +-45 2^i, the sign bits 15 and 31 included):
//! - any change of one word that flips one to four of its bits: its lane changes. Checked over
//!   every set of up to four of the 32 bits and every value they had before (a test); for one bit
//!   it is plain, for two it needs 45 not a power of two nor 2^x +- 1, for three and four that 45
//!   is not a signed sum of three powers of two nor 45 (2^y +- 1) one of two;
//! - any error confined to two words whose lanes change by a and b, not both 0 (so: every 1-bit
//!   and 2-bit error, bit 31 of two words included, and two flips at the same place of two units,
//!   the same way or opposite ways; |a|, |b| < 2^22 and m_p a is under 2^53 in size). At two
//!   places p and q (of one unit or two): A moves by m_p a + m_q b, under 2^54 in size, so 0
//!   modulo 2^64 only if 0, only if m_p divides m_q b, only if m_p divides b (distinct primes),
//!   only if b = 0 (|b| < m_p), and then a = 0. At one place p of units u and v: A moves by
//!   m_p (a + b), 0 only if b = -a; B then moves by m_p a (u - v), whose factors of two number at
//!   most 21 + (those of u - v) < 64 in groups of fewer than 2^32 units: not 0;
//! - two units swapped (A as it was): B moves by (u - v)(h_v - h_u), 0 only if the two sums agree
//!   in their low 64 - (factors of two of u - v) bits. Units that differ in one word whose lanes
//!   differ are always told apart (their sums differ by m_p times a number under 2^22 in size, so
//!   by at most 21 factors of two). Units whose words differ only where their lanes agree (lo +
//!   45 hi the same: (45, 0) and (0, 1), say) have the same sum, and a swap of them is always
//!   missed; other units' sums agree in those bits about one time in 2^32 for units 2^32 apart,
//!   far less for nearer ones.
//! What the sums miss must leave A and B as they were. A word's lane keeps 21 of its 32 bits'
//! worth, so a word replaced by random bits keeps its lane about one time in 2^21.5 (five or more
//! bits flipped in the one word); random bytes over two words or more, about one time in 2^43 or
//! less, and damage to several units must also keep B. The tests count none missed of 3-bit and
//! 4-bit errors anywhere or in one unit, runs of 512 and 4096 random bytes and swapped 4 KiB pages.
//! A CRC-32C catches every error of up to 3 bits in a unit and misses random bytes one time in 2^32.

use crate::{CheckKind, Level, Segment, FIXED};
use std::sync::OnceLock;

/// CRC-32C's polynomial, reflected.
const POLY: u32 = 0x82F6_3B78;

/// The check sections' place in the table: after the 14 + 4 nl sections of `MAGIC_08`, or the
/// 12 + 4 nl of `MAGIC_06` (`build::Layout::sections`).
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
/// The int16 copy of the basis (`MAGIC_10`; 0 in a segment without one), checked once a process
/// where its host locked its pages (`Segment::trust_short_basis`), and read only then.
pub(crate) const SHORT_BASIS: usize = 11;
/// Which checksums the rows, sketch blocks and centres have: `KIND_CRC` or `KIND_SUMS` (the
/// centres' sums then in `CENT_CODES`, A, and `CENT_META`, B).
pub(crate) const KIND: usize = 15;
pub(crate) const KIND_CRC: u64 = 0;
pub(crate) const KIND_SUMS: u64 = 3;
/// Kinds of earlier development layouts of the read checks, which a reader refuses (`EARLIER`):
/// 1, a draft's sums of 32 bits, which missed errors these catch; 2, sums of whole words times odd
/// multipliers, with 32 bytes a list, which this reader would take for 64 and read past.
pub(crate) const KINDS_EARLIER: [u64; 2] = [1, 2];
/// What a reader says of a segment of an earlier kind (`KINDS_EARLIER`); hosts show it.
pub(crate) const EARLIER: &str = "the segment was built by an earlier development layout of the read checks, which this version does not read: it must be rebuilt (REINDEX)";
pub(crate) const SMALL: usize = 16;
/// A list's words with sums (`Stored::Sums`): its offsets' CRC, its sketch blocks' sums (A then B),
/// its rows' first level's (A, B) and its copies' (A, B).
pub(crate) const LIST_DIR: usize = 0;
pub(crate) const LIST_SKETCH: usize = 1;
pub(crate) const LIST_FIRST: usize = 3;
pub(crate) const SLOT_NAMES: [&str; 12] = ["mean", "basis", "steps", "centres' codes", "centres' numbers", "copies' rows", "header", "lists' offsets", "copies' offsets", "sketches' offsets", "ids", "int16 basis"];

/// A segment's stored checksums (`MAGIC_09`, `MAGIC_07`).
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
    /// Per list (`LIST_*`) its offsets' CRC, its sketch blocks' sums (A, B), its rows' sums at the
    /// first level (A, B), its copies' the same and a word spare; per row a sum a level,
    /// rows[r * nl + level]; the copies' the same.
    Sums { lists: &'a [[u64; 8]], rows: &'a [u64], copies: &'a [u64] },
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
            Stored::Sums { lists, .. } => lists[list][LIST_DIR] as u32,
        }
    }

    /// A list's rows' (store `s`: 0 the rows, 1 the copies) stored sums at the first level.
    #[inline]
    pub(crate) fn first(&self, s: usize, list: usize) -> Sums {
        match self.stored {
            Stored::Sums { lists, .. } => Sums { a: lists[list][LIST_FIRST + 2 * s], b: lists[list][LIST_FIRST + 2 * s + 1] },
            Stored::Crc { .. } => Sums::default(),
        }
    }

    /// Where store `s`'s stored checksum of row r at level li is (`prefetch` it ahead).
    #[inline(always)]
    pub(crate) fn row_at(&self, s: usize, nl: usize, li: usize, r: usize) -> *const u8 {
        match (self.stored, s) {
            (Stored::Crc { rows, .. }, 0) => rows.as_ptr().wrapping_add(r * nl + li).cast(),
            (Stored::Crc { copies, .. }, _) => copies.as_ptr().wrapping_add(r * nl + li).cast(),
            (Stored::Sums { rows, .. }, 0) => rows.as_ptr().wrapping_add(r * nl + li).cast(),
            (Stored::Sums { copies, .. }, _) => copies.as_ptr().wrapping_add(r * nl + li).cast(),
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
const fn multmodp(a: u32, mut b: u32) -> u32 {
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

/// x^e modulo the polynomial, reflected (bit 31 is x^0), by squaring.
const fn xpow(mut e: u64) -> u32 {
    let (mut p, mut sq) = (1u32 << 31, 1u32 << 30);
    while e != 0 {
        if e & 1 != 0 {
            p = multmodp(sq, p);
        }
        sq = multmodp(sq, sq);
        e >>= 1;
    }
    p
}

impl Shift {
    fn new(len: usize) -> Shift {
        let p = xpow(8 * len as u64);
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

/// The two words that move a 128-bit piece of data `bits` bits on, as `folded` multiplies them: a
/// piece is its first 64 bits, a, and its last 64, b (as loaded: a in the low word), the data
/// a x^64 + b with its first bit the highest power (as CRC-32C reads it, reflected); moved on, it
/// is a x^(bits + 64) + b x^bits, which is the same modulo the polynomial as a K + b L, K and L
/// those powers reduced. A carry-less product of two words reflected comes out one place short
/// (bit i of each counts x^(63 - i), and bit m of the product x^(126 - m)), so the words are those
/// powers less one, each a 32-bit remainder in the high half of its word (bit 32 + i counts
/// x^(31 - i), as bit i of the remainder does). The product, under 96 bits, adds into the piece
/// `bits` on.
#[cfg(target_arch = "x86_64")]
const fn fold_words(bits: u64) -> [u64; 2] {
    [(xpow(bits + 63) as u64) << 32, (xpow(bits - 1) as u64) << 32]
}

/// `fold_words` for a vector's four pieces moved on four vectors (2,048 bits), and one (512).
#[cfg(target_arch = "x86_64")]
const FOLD_FOUR: [u64; 2] = fold_words(2048);
#[cfg(target_arch = "x86_64")]
const FOLD_ONE: [u64; 2] = fold_words(512);

/// Data from this many bytes is folded (`folded`) where the machine can.
#[cfg(target_arch = "x86_64")]
const FOLD_FROM: usize = 256;

/// Whether the machine has 512-bit carry-less products (and AVX-512 F) for `folded` (`NARROW` in
/// tests: without, as a machine without AVX-512).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_clmul() -> bool {
    #[cfg(test)]
    if NARROW.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("vpclmulqdq"))
}

/// `x` moved on as `k` says (`fold_words`, in each 128-bit piece), plus `next`.
///
/// # Safety
/// AVX-512 F and VPCLMULQDQ.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn fold_on(x: std::arch::x86_64::__m512i, k: std::arch::x86_64::__m512i, next: std::arch::x86_64::__m512i) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    _mm512_ternarylogic_epi64::<0x96>(_mm512_clmulepi64_epi128::<0x00>(x, k), _mm512_clmulepi64_epi128::<0x11>(x, k), next)
}

/// `hard` by folding, for data of `FOLD_FROM` bytes or more: the register is added into the first
/// 32 bits (they meet the same powers), four vectors of data are moved on over the next four at a
/// time (`fold_words`), carry-less products of 64 by 32 bits that are independent of each other
/// (where a CRC instruction waits for the last), then the four onto the last and on over the
/// vectors left one at a time. What is left stands for all the data before it, in place of the
/// last whole vector: the register is that vector's CRC from 0, then the bytes after it.
///
/// # Safety
/// The machine has SSE 4.2, AVX-512 F and VPCLMULQDQ.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2,avx512f,vpclmulqdq")]
unsafe fn folded(c: u32, data: &[u8]) -> u32 {
    use std::arch::x86_64::*;
    debug_assert!(data.len() >= FOLD_FROM);
    let (p, len) = (data.as_ptr(), data.len());
    let four = _mm512_broadcast_i32x4(_mm_set_epi64x(FOLD_FOUR[1] as i64, FOLD_FOUR[0] as i64));
    let one = _mm512_broadcast_i32x4(_mm_set_epi64x(FOLD_ONE[1] as i64, FOLD_ONE[0] as i64));
    // SAFETY (each load): 64 bytes from o, with o + 64 <= len.
    macro_rules! load {
        ($o:expr) => {
            _mm512_loadu_si512(p.add($o).cast())
        };
    }
    let mut x = [_mm512_xor_si512(load!(0), _mm512_zextsi128_si512(_mm_cvtsi32_si128(c as i32))), load!(64), load!(128), load!(192)];
    let mut o = 256;
    while o + 256 <= len {
        x[0] = fold_on(x[0], four, load!(o));
        x[1] = fold_on(x[1], four, load!(o + 64));
        x[2] = fold_on(x[2], four, load!(o + 128));
        x[3] = fold_on(x[3], four, load!(o + 192));
        o += 256;
    }
    let mut y = fold_on(fold_on(fold_on(x[0], one, x[1]), one, x[2]), one, x[3]);
    while o + 64 <= len {
        y = fold_on(y, one, load!(o));
        o += 64;
    }
    let mut last = [0u8; 64];
    _mm512_storeu_si512(last.as_mut_ptr().cast(), y);
    hard(hard(0, &last), &data[o..])
}

/// The register after `data` (no inversion at either end).
#[inline]
pub(crate) fn update(c: u32, data: &[u8]) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if hardware() {
        // SAFETY: the machine has SSE 4.2 (just asked), and for `folded` AVX-512 F and VPCLMULQDQ.
        return unsafe {
            if data.len() >= FOLD_FROM && has_clmul() {
                folded(c, data)
            } else if data.len() >= 3 * SHORT {
                hard3(c, data)
            } else {
                hard(c, data)
            }
        };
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

/// A list's offsets: of its rows, its copies and its sketch blocks. (A segment without copies has
/// copies' offsets of 0, which `Segment::from_bytes` sees: they are taken as such, not read, as a
/// search never reads them then.)
#[inline]
pub(crate) fn dir_unit(seg: &Segment, list: usize) -> u32 {
    let sk = seg.sketch.as_ref().map_or(&[][..], |s| s.off);
    let at = |o: &[u64], i: usize| o.get(i).copied().unwrap_or(0);
    let copies = if seg.copies.ids.is_empty() { [0, 0] } else { [seg.copies.off[list], seg.copies.off[list + 1]] };
    let words = [seg.off[list], seg.off[list + 1], copies[0], copies[1], at(sk, list), at(sk, list + 1)];
    crc(&[bytes(&words)])
}

/// A list's sketch blocks (none if the segment keeps no sketches).
#[inline]
pub(crate) fn sketch_bytes<'a>(seg: &Segment<'a>, list: usize) -> &'a [u8] {
    seg.sketch.as_ref().map_or(&[][..], |s| &s.blocks[s.off[list] as usize * s.block_bytes()..s.off[list + 1] as usize * s.block_bytes()])
}

/// A one-to-one map of the numbers below 2^31 (three rounds of an odd multiply and a shifted xor,
/// each one-to-one there), times 2 plus 1: where word p's multiplier (`mults`) starts its search.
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

/// a^e modulo n (n below 2^32).
fn pow_mod(a: u64, mut e: u64, n: u64) -> u64 {
    let (mut x, mut b) = (1u64, a % n);
    while e > 0 {
        if e & 1 == 1 {
            x = x * b % n;
        }
        b = b * b % n;
        e >>= 1;
    }
    x
}

/// Whether n (below 2^32) is prime: Miller and Rabin's test to the bases 2, 7 and 61, which is
/// exact below 4,759,123,141 (Jaeschke).
pub(crate) fn prime(n: u64) -> bool {
    if n < 2 || n % 2 == 0 {
        return n == 2;
    }
    let (mut d, mut r) = (n - 1, 0);
    while d % 2 == 0 {
        (d, r) = (d / 2, r + 1);
    }
    'base: for a in [2u64, 7, 61] {
        if a % n == 0 {
            continue;
        }
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..r {
            x = x * x % n;
            if x == n - 1 {
                continue 'base;
            }
        }
        return false;
    }
    true
}

/// The multipliers of words 0, 1, ... (`Sums`): at least `len` of them, made once for each power
/// of two. Word p's is the first prime from 2^30 + (the low 30 bits of `coef(p)` / 2) up (past
/// 2^31 going on from 2^30) that no word before it has: distinct primes between 2^30 and 2^31,
/// spread at random over them, the same for word p in every table.
pub(crate) fn mults(len: usize) -> &'static [u32] {
    static TABLES: [OnceLock<Box<[u32]>>; 32] = [const { OnceLock::new() }; 32];
    // (under Miri no more than are asked for: a read past them is then one it sees)
    let class = len.max(if cfg!(miri) { 1 } else { 1 << 10 }).next_power_of_two().trailing_zeros() as usize;
    assert!(class < 24, "a unit of fewer than 2^24 words");
    TABLES[class].get_or_init(|| {
        let mut used = std::collections::HashSet::with_capacity(1 << class);
        (0..1usize << class)
            .map(|p| {
                let mut m = (1u64 << 30) | (coef(p) as u64 >> 1 & ((1 << 30) - 1)) | 1;
                while !(prime(m) && used.insert(m)) {
                    m += 2;
                    if m >= 1 << 31 {
                        m = (1 << 30) + 1;
                    }
                }
                m as u32
            })
            .collect()
    })
}

/// The 64-byte vectors of a unit's pieces, each padded to whole vectors.
#[inline(always)]
fn vecs(spans: &[&[u8]]) -> usize {
    spans.iter().map(|s| s.len().div_ceil(64)).sum()
}

/// The multipliers a unit of these pieces' shape reads (`wide::times` reads one past the last).
#[inline(always)]
pub(crate) fn mults_for(spans: &[&[u8]]) -> &'static [u32] {
    mults(16 * vecs(spans) + 1)
}

/// What a word's high half is weighed at in its lane (`lane`).
pub(crate) const HI: i64 = 45;

/// A word's lane: its two halves as signed 16-bit numbers (little-endian), lo + 45 hi. Under
/// 46 * 2^15 in size. Any one to four bits flipped in the word change it: the halves change by
/// sums of distinct powers of two, neither zero alone, and 45 is none of the ratios that would
/// let them cancel (not 2^x +- 1, not a sum of three signed powers of two, and 45 (2^y +- 1) is
/// never 2^x +- 1 for x, y below 16).
#[inline(always)]
pub(crate) fn lane(b: [u8; 4]) -> i64 {
    i16::from_le_bytes([b[0], b[1]]) as i64 + HI * i16::from_le_bytes([b[2], b[3]]) as i64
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

    /// Two groups' sums as one's.
    #[inline(always)]
    pub(crate) fn join(&mut self, other: Sums) {
        self.a = self.a.wrapping_add(other.a);
        self.b = self.b.wrapping_add(other.b);
    }

    /// The sums of the same units each d places on (unit u weighed by u + d in B): B + d A.
    #[inline(always)]
    pub(crate) fn shifted(self, d: i64) -> Sums {
        Sums { a: self.a, b: self.b.wrapping_add((d as u64).wrapping_mul(self.a)) }
    }
}

/// `unit` a word at a time; `m` holds its multipliers.
pub(crate) fn unit_soft(spans: &[&[u8]], m: &[u32]) -> u64 {
    let (mut h, mut p) = (0u64, 0usize);
    for span in spans {
        for chunk in span.chunks(64) {
            for (j, w) in chunk.chunks(4).enumerate() {
                let mut b = [0u8; 4];
                b[..w.len()].copy_from_slice(w);
                h = h.wrapping_add((m[p + j] as i64).wrapping_mul(lane(b)) as u64);
            }
            p += 16;
        }
    }
    h
}

/// Units a group adds up as lanes (`wide::Run`) before they are multiplied out: a unit's lane is
/// under 46 * 2^15 in size, so 32 units' running sum is under 2^25.6 and Fletcher's second sum
/// (528 units' worth) under 2^29.6, both exact in 32 bits.
pub(crate) const CHUNK: usize = 32;

#[cfg(target_arch = "x86_64")]
pub(crate) mod wide {
    use super::{Sums, CHUNK, HI};
    #[cfg(miri)]
    use crate::miri::avx512::_mm512_dpwssd_epi32;
    use std::arch::x86_64::*;

    /// The weights of a lane's two halves, as vpmaddwd and vpdpwssd take them (`super::lane`).
    pub(crate) const PAIR: i32 = 1 | (HI as i32) << 16;

    /// The sixteen lanes of x (`super::lane`), each a signed 32-bit number.
    ///
    /// # Safety
    /// AVX-512 BW.
    #[inline(always)]
    pub(crate) unsafe fn lanes(x: __m512i) -> __m512i {
        _mm512_madd_epi16(x, _mm512_set1_epi32(PAIR))
    }

    /// `acc` (eight sums modulo 2^64) plus the 64-bit products of the sixteen signed lanes of `s`
    /// with the multipliers at `m`: the even lanes by vpmuldq as they lie, the odd ones shifted
    /// down, their multipliers read one word on (so m[16] is read too).
    ///
    /// # Safety
    /// AVX-512 F; m[0..17] readable.
    #[inline(always)]
    pub(crate) unsafe fn times(acc: __m512i, s: __m512i, m: *const u32) -> __m512i {
        let even = _mm512_mul_epi32(s, _mm512_loadu_si512(m.cast()));
        let odd = _mm512_mul_epi32(_mm512_srli_epi64::<32>(s), _mm512_loadu_si512(m.add(1).cast()));
        _mm512_add_epi64(acc, _mm512_add_epi64(even, odd))
    }

    /// `acc` plus x's sixteen words' products (`super::unit`).
    ///
    /// # Safety
    /// AVX-512 F and BW; m[0..17] readable.
    #[inline(always)]
    pub(crate) unsafe fn vector(acc: __m512i, x: __m512i, m: *const u32) -> __m512i {
        times(acc, lanes(x), m)
    }

    /// The bytes of a 64-byte vector, `left` of them at most, by a masked load (zeros past them).
    ///
    /// # Safety
    /// AVX-512 BW; `left` bytes readable at `at` (or 64 if more).
    #[inline(always)]
    pub(crate) unsafe fn load(at: *const u8, left: usize) -> __m512i {
        if left >= 64 { _mm512_loadu_si512(at.cast()) } else { _mm512_maskz_loadu_epi8((1u64 << left) - 1, at.cast()) }
    }

    /// A unit's products (`super::unit`) added to `acc`.
    ///
    /// # Safety
    /// AVX-512 F and BW; `m` holds the unit's multipliers (`super::mults_for`).
    #[inline(always)]
    pub(crate) unsafe fn unit(mut acc: __m512i, m: *const u32, spans: &[&[u8]]) -> __m512i {
        let mut p = 0;
        for span in spans {
            let (at, n) = (span.as_ptr(), span.len());
            let mut o = 0;
            while o < n {
                acc = vector(acc, load(at.add(o), n - o), m.add(p));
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

    /// A run of consecutive units of `N` vectors each, added up as lanes: per vector of a unit
    /// (its place v) the running sum `s[v]` of its lanes and the running sum of that `t[v]`
    /// (Fletcher's), multiplied out (`times`) only every `CHUNK` units and where the run ends. A
    /// kernel adds a vector by `add` (or `add_vnni`, one vpdpwssd), then `next` after each unit.
    pub(crate) struct Run<const N: usize> {
        s: [__m512i; N],
        t: [__m512i; N],
        /// Units since the last multiplying out.
        count: usize,
        /// The unit after the last.
        end: usize,
    }

    impl<const N: usize> Run<N> {
        /// # Safety
        /// AVX-512 F.
        #[inline(always)]
        pub(crate) unsafe fn new() -> Self {
            Run { s: [_mm512_setzero_si512(); N], t: [_mm512_setzero_si512(); N], count: 0, end: usize::MAX }
        }

        /// Unit u is next: the run so far is multiplied out into `acc` first if u does not follow
        /// the last unit, or `CHUNK` units are in.
        ///
        /// # Safety
        /// AVX-512 F; m holds 16 N + 1 multipliers.
        #[inline(always)]
        pub(crate) unsafe fn start(&mut self, u: usize, acc: &mut Sums, m: *const u32) {
            if u != self.end || self.count == CHUNK {
                self.flush(acc, m);
            }
            (self.end, self.count) = (u + 1, self.count + 1);
        }

        /// The unit's vector at place v.
        ///
        /// # Safety
        /// AVX-512 BW.
        #[inline(always)]
        pub(crate) unsafe fn add(&mut self, v: usize, x: __m512i) {
            self.s[v] = _mm512_add_epi32(self.s[v], lanes(x));
        }

        /// `add` by one vpdpwssd.
        ///
        /// # Safety
        /// AVX-512 VNNI.
        #[inline(always)]
        pub(crate) unsafe fn add_vnni(&mut self, v: usize, x: __m512i) {
            self.s[v] = _mm512_dpwssd_epi32(self.s[v], x, _mm512_set1_epi32(PAIR));
        }

        /// The unit is in (Fletcher's sums take its running sums).
        ///
        /// # Safety
        /// AVX-512 F.
        #[inline(always)]
        pub(crate) unsafe fn next(&mut self) {
            for v in 0..N {
                self.t[v] = _mm512_add_epi32(self.t[v], self.s[v]);
            }
        }

        /// The units since the last time, multiplied out into `acc` (`Sums::add_run`).
        ///
        /// # Safety
        /// AVX-512 F; m holds 16 N + 1 multipliers.
        #[inline(always)]
        pub(crate) unsafe fn flush(&mut self, acc: &mut Sums, m: *const u32) {
            if self.count == 0 {
                return;
            }
            let (mut a, mut f) = (_mm512_setzero_si512(), _mm512_setzero_si512());
            for v in 0..N {
                a = times(a, self.s[v], m.add(16 * v));
                f = times(f, self.t[v], m.add(16 * v));
                (self.s[v], self.t[v]) = (_mm512_setzero_si512(), _mm512_setzero_si512());
            }
            acc.add_run(self.end, total(a), total(f));
            self.count = 0;
        }
    }

    /// A run of `units` consecutive units of `N` vectors each (`at(k, v)`: where unit k's vector
    /// v is; `masks`: the bytes each vector holds, all of them `u64::MAX`), added up as `Run`
    /// does, as `Sums::add_run` takes them: their A and F. Nothing is called between the loads,
    /// so the sums stay in registers (32 of them hold N = 12).
    ///
    /// # Safety
    /// AVX-512 F and BW, and VNNI if `VNNI`; each vector readable (as `masks` says); at most
    /// `CHUNK` units; m holds 16 N + 1 multipliers.
    #[inline(always)]
    pub(crate) unsafe fn chunk<const N: usize, const VNNI: bool>(units: usize, at: impl Fn(usize, usize) -> *const u8, masks: &[u64; N], m: *const u32) -> (u64, u64) {
        debug_assert!(units <= CHUNK);
        let pair = _mm512_set1_epi32(PAIR);
        let (mut s, mut t) = ([_mm512_setzero_si512(); N], [_mm512_setzero_si512(); N]);
        for k in 0..units {
            for v in 0..N {
                let p = at(k, v);
                let x = if masks[v] == u64::MAX { _mm512_loadu_si512(p.cast()) } else { _mm512_maskz_loadu_epi8(masks[v], p.cast()) };
                s[v] = if VNNI { _mm512_dpwssd_epi32(s[v], x, pair) } else { _mm512_add_epi32(s[v], _mm512_madd_epi16(x, pair)) };
            }
            for v in 0..N {
                t[v] = _mm512_add_epi32(t[v], s[v]);
            }
        }
        let (mut a, mut f) = (_mm512_setzero_si512(), _mm512_setzero_si512());
        for v in 0..N {
            a = times(a, s[v], m.add(16 * v));
            f = times(f, t[v], m.add(16 * v));
        }
        (total(a), total(f))
    }
}

/// Whether the machine has AVX-512 VNNI (vpdpwssd), for `group` (`NARROW_VNNI` in tests: without).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_vnni() -> bool {
    #[cfg(test)]
    if NARROW_VNNI.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| is_x86_feature_detected!("avx512vnni"))
}

/// Tests set this to take the AVX-512 paths without VNNI (`has_vnni`).
#[cfg(test)]
pub(crate) static NARROW_VNNI: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tests set this to take the paths of a machine without AVX-512 (`wide`; for CRCs, `has_clmul`).
#[cfg(test)]
pub(crate) static NARROW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The paths the sums take, held by one test at a time: the flags (`NARROW`, `NARROW_VNNI`) are
/// global, and a test that set them beside another could have them put back under it (both still
/// pass, one of them on the wrong path). Tests set them only through this; dropped, the widest.
#[cfg(test)]
pub(crate) struct Paths {
    _held: std::sync::MutexGuard<'static, ()>,
}

#[cfg(test)]
impl Paths {
    /// Waits till no other test holds the paths.
    pub(crate) fn hold() -> Self {
        static HELD: std::sync::Mutex<()> = std::sync::Mutex::new(());
        Paths { _held: HELD.lock().unwrap_or_else(|e| e.into_inner()) }
    }

    /// From now on, the paths of a machine without AVX-512 (`narrow`) or of one with AVX-512 but
    /// without VNNI (`no_vnni`); neither, the widest.
    pub(crate) fn set(&self, narrow: bool, no_vnni: bool) {
        NARROW.store(narrow, std::sync::atomic::Ordering::Relaxed);
        NARROW_VNNI.store(no_vnni, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(test)]
impl Drop for Paths {
    fn drop(&mut self) {
        self.set(false, false);
    }
}

/// Whether the sums go sixteen words at a time (AVX-512).
#[inline(always)]
fn wide() -> bool {
    #[cfg(test)]
    if NARROW.load(std::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        static W: OnceLock<bool> = OnceLock::new();
        return *W.get_or_init(|| is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw"));
    }
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// A unit's sum (`check`'s notes): its pieces' 32-bit words, each piece padded with zeros to whole
/// 64-byte vectors, each word's lane (`lane`) times its place's multiplier (`mults`), the 64-bit
/// products added up modulo 2^64.
#[inline]
pub(crate) fn unit(spans: &[&[u8]]) -> u64 {
    let m = mults_for(spans);
    #[cfg(target_arch = "x86_64")]
    if wide() {
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn go(spans: &[&[u8]], m: &[u32]) -> u64 {
            wide::total(wide::unit(std::arch::x86_64::_mm512_setzero_si512(), m.as_ptr(), spans))
        }
        // SAFETY: the machine has AVX-512 F and BW (just asked); m fits the unit.
        return unsafe { go(spans, m) };
    }
    unit_soft(spans, m)
}

/// Units of a group wider than this many vectors are multiplied out one by one.
const RUN_VECS: usize = 12;

/// The units `unit(u)` of a group, u in `units` (in any order), their sums added to `acc`. The
/// units have the same shape. (With AVX-512, a run of consecutive units is added up as lanes, as a
/// kernel does it: `wide::Run`.)
#[inline]
pub(crate) fn group<'u, const S: usize>(acc: &mut Sums, units: impl Iterator<Item = usize>, mut unit: impl FnMut(usize) -> [&'u [u8]; S]) {
    let mut units = units.peekable();
    let Some(&first) = units.peek() else { return };
    let shape: [usize; S] = unit(first).map(|s| s.len());
    // (the kernels below read each unit by the first's shape: a unit of another shape is refused,
    // not read past its end)
    let mut unit = move |u: usize| {
        let spans = unit(u);
        assert!(spans.iter().zip(&shape).all(|(s, &len)| s.len() == len), "every unit of a group has the first's shape");
        spans
    };
    let n = shape.iter().map(|l| l.div_ceil(64)).sum::<usize>();
    if n == 0 {
        return; // (units of no bytes: sums of 0)
    }
    let m = mults(16 * n + 1);
    #[cfg(target_arch = "x86_64")]
    if wide() {
        // Each vector's piece and place in it, and the bytes it holds.
        let mut at = [(0usize, 0usize, 0usize); RUN_VECS];
        let mut v = 0;
        for (i, &len) in shape.iter().enumerate() {
            for o in (0..len).step_by(64) {
                if v < RUN_VECS {
                    at[v] = (i, o, (len - o).min(64));
                }
                v += 1;
            }
        }
        #[inline(always)]
        unsafe fn body<'u, const N: usize, const S: usize, const VNNI: bool>(acc: &mut Sums, units: impl Iterator<Item = usize>, mut unit: impl FnMut(usize) -> [&'u [u8]; S], at: &[(usize, usize, usize); RUN_VECS], m: *const u32) {
            let mut run = wide::Run::<N>::new();
            for u in units {
                let spans = unit(u);
                run.start(u, acc, m);
                for (v, &(i, o, len)) in at.iter().enumerate().take(N) {
                    let x = wide::load(spans[i].as_ptr().add(o), len);
                    if VNNI { run.add_vnni(v, x) } else { run.add(v, x) }
                }
                run.next();
            }
            run.flush(acc, m);
        }
        // (with VNNI a vector is one vpdpwssd; without, vpmaddwd and an addition: the same lanes)
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn madd<'u, const N: usize, const S: usize>(acc: &mut Sums, units: impl Iterator<Item = usize>, unit: impl FnMut(usize) -> [&'u [u8]; S], at: &[(usize, usize, usize); RUN_VECS], m: *const u32) {
            body::<N, S, false>(acc, units, unit, at, m)
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
        unsafe fn vnni<'u, const N: usize, const S: usize>(acc: &mut Sums, units: impl Iterator<Item = usize>, unit: impl FnMut(usize) -> [&'u [u8]; S], at: &[(usize, usize, usize); RUN_VECS], m: *const u32) {
            body::<N, S, true>(acc, units, unit, at, m)
        }
        #[inline(always)]
        unsafe fn run<'u, const N: usize, const S: usize>(acc: &mut Sums, units: impl Iterator<Item = usize>, unit: impl FnMut(usize) -> [&'u [u8]; S], at: &[(usize, usize, usize); RUN_VECS], m: *const u32) {
            if has_vnni() { vnni::<N, S>(acc, units, unit, at, m) } else { madd::<N, S>(acc, units, unit, at, m) }
        }
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn each<'u, const S: usize>(acc: &mut Sums, units: impl Iterator<Item = usize>, mut unit: impl FnMut(usize) -> [&'u [u8]; S], m: *const u32) {
            for u in units {
                acc.add(u, wide::total(wide::unit(std::arch::x86_64::_mm512_setzero_si512(), m, &unit(u))));
            }
        }
        let m = m.as_ptr();
        // SAFETY: the machine has AVX-512 F and BW (just asked); every unit has the first's shape
        // (asserted as `unit` gives it), and m holds its multipliers.
        unsafe {
            match n {
                1 => run::<1, S>(acc, units, unit, &at, m),
                2 => run::<2, S>(acc, units, unit, &at, m),
                3 => run::<3, S>(acc, units, unit, &at, m),
                4 => run::<4, S>(acc, units, unit, &at, m),
                5 => run::<5, S>(acc, units, unit, &at, m),
                6 => run::<6, S>(acc, units, unit, &at, m),
                7 => run::<7, S>(acc, units, unit, &at, m),
                8 => run::<8, S>(acc, units, unit, &at, m),
                9 => run::<9, S>(acc, units, unit, &at, m),
                10 => run::<10, S>(acc, units, unit, &at, m),
                11 => run::<11, S>(acc, units, unit, &at, m),
                12 => run::<12, S>(acc, units, unit, &at, m),
                _ => each(acc, units, unit, m),
            }
        }
        return;
    }
    for u in units {
        acc.add(u, unit_soft(&unit(u), m));
    }
}

/// Row r's pieces at level `l` (its codes, its numbers, and its id if given: the last level's).
#[inline(always)]
pub(crate) fn row_spans<'a>(l: &Level<'a>, r: usize, id: Option<&'a u64>) -> [&'a [u8]; 3] {
    [bytes(l.row(r)), bytes(std::slice::from_ref(l.num(r))), id.map_or(&[][..], |id| bytes(std::slice::from_ref(id)))]
}

/// The units `unit(x)` of `items` as one group, the k-th item unit k whatever its place in the
/// segment: rows read here and there, or lists' units one list after another, are one run of
/// consecutive units (`group`), multiplied out once a `CHUNK`. Their stored sums, unit u weighed
/// by u, are moved to where they stand by `Sums::shifted`.
#[inline]
pub(crate) fn stream<'u, const S: usize, X: Copy>(acc: &mut Sums, items: impl Iterator<Item = X> + Clone, mut unit: impl FnMut(X) -> [&'u [u8]; S]) {
    let count = items.clone().count();
    let (mut each, mut at, mut item) = (items, usize::MAX, None);
    // (`group` asks for the units in order, the first twice: the items move on as k does)
    group(acc, 0..count, |k| {
        while at != k {
            item = each.next();
            at = at.wrapping_add(1);
        }
        unit(item.expect("as many items as counted"))
    });
}

/// Units of `size` bytes laid end to end in each of `spans` (whole units each), their sums added
/// to `acc` as `group` adds them: the first span's first unit is unit `at`, and each unit after
/// it, in that span or the next, the next unit. (Lists' sketch blocks, one list after another:
/// with AVX-512 the units' vectors are found by adding, not asked for one by one.)
#[inline]
pub(crate) fn blocks<'u>(acc: &mut Sums, at: usize, size: usize, spans: impl Iterator<Item = &'u [u8]>) {
    let n = size.div_ceil(64);
    if n == 0 {
        return;
    }
    let m = mults(16 * n + 1);
    #[cfg(target_arch = "x86_64")]
    if wide() && n <= RUN_VECS {
        // CHUNK units at a time (`wide::chunk`), their vectors 64 bytes apart, the last one's
        // bytes `last` (a mask).
        let last = size - 64 * (n - 1);
        let last = if last == 64 { u64::MAX } else { (1u64 << last) - 1 };
        #[inline(always)]
        unsafe fn body<'u, const N: usize, const VNNI: bool>(acc: &mut Sums, mut k: usize, size: usize, spans: impl Iterator<Item = &'u [u8]>, last: u64, m: *const u32) {
            let masks: [u64; N] = std::array::from_fn(|v| if v + 1 == N { last } else { u64::MAX });
            let (mut bases, mut c) = ([std::ptr::null::<u8>(); CHUNK], 0);
            for span in spans {
                debug_assert!(span.len() % size == 0);
                let mut p = span.as_ptr();
                for _ in 0..span.len() / size {
                    bases[c] = p;
                    (p, c) = (p.add(size), c + 1);
                    if c == CHUNK {
                        let (a, f) = wide::chunk::<N, VNNI>(c, |k, v| bases[k].add(64 * v), &masks, m);
                        (k, c) = (k + CHUNK, 0);
                        acc.add_run(k, a, f);
                    }
                }
            }
            if c > 0 {
                let (a, f) = wide::chunk::<N, VNNI>(c, |k, v| bases[k].add(64 * v), &masks, m);
                acc.add_run(k + c, a, f);
            }
        }
        #[target_feature(enable = "avx512f,avx512bw")]
        unsafe fn madd<'u, const N: usize>(acc: &mut Sums, k: usize, size: usize, spans: impl Iterator<Item = &'u [u8]>, last: u64, m: *const u32) {
            body::<N, false>(acc, k, size, spans, last, m)
        }
        #[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
        unsafe fn vnni<'u, const N: usize>(acc: &mut Sums, k: usize, size: usize, spans: impl Iterator<Item = &'u [u8]>, last: u64, m: *const u32) {
            body::<N, true>(acc, k, size, spans, last, m)
        }
        #[inline(always)]
        unsafe fn run<'u, const N: usize>(acc: &mut Sums, k: usize, size: usize, spans: impl Iterator<Item = &'u [u8]>, last: u64, m: *const u32) {
            if has_vnni() { vnni::<N>(acc, k, size, spans, last, m) } else { madd::<N>(acc, k, size, spans, last, m) }
        }
        let m = m.as_ptr();
        // SAFETY: the machine has AVX-512 F and BW (just asked); each unit is `size` bytes, n
        // vectors, the last `last`'s bytes; m holds their multipliers.
        unsafe {
            match n {
                1 => run::<1>(acc, at, size, spans, last, m),
                2 => run::<2>(acc, at, size, spans, last, m),
                3 => run::<3>(acc, at, size, spans, last, m),
                4 => run::<4>(acc, at, size, spans, last, m),
                5 => run::<5>(acc, at, size, spans, last, m),
                6 => run::<6>(acc, at, size, spans, last, m),
                7 => run::<7>(acc, at, size, spans, last, m),
                8 => run::<8>(acc, at, size, spans, last, m),
                9 => run::<9>(acc, at, size, spans, last, m),
                10 => run::<10>(acc, at, size, spans, last, m),
                11 => run::<11>(acc, at, size, spans, last, m),
                _ => run::<12>(acc, at, size, spans, last, m),
            }
        }
        return;
    }
    let mut k = at;
    for span in spans {
        for u in span.chunks_exact(size) {
            acc.add(k, unit(&[u]));
            k += 1;
        }
    }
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
        blocks(&mut s, sk.off[list] as usize, size, std::iter::once(sketch_bytes(seg, list)));
    }
    s
}

/// The sums of a list's rows at the first level, of store `s` (0 the segment's rows, 1 their
/// copies), as a search reads them (with their ids if the first level is the last).
pub(crate) fn first_sums(seg: &Segment, s: usize, list: usize) -> Sums {
    let (levels, off, ids) = if s == 0 { (&seg.levels, seg.off, seg.ids) } else { (&seg.copies.levels, seg.copies.off, seg.copies.ids) };
    let mut sums = Sums::default();
    if let Some(l) = levels.first() {
        add_rows(&mut sums, l, (levels.len() == 1).then_some(ids), off[list] as usize..off[list + 1] as usize);
    }
    sums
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
            SHORT_BASIS => self.short.as_ref().map_or(&[][..], |s| s.raw),
            _ => &[],
        }
    }

    /// The kind of read checks the segment keeps.
    pub fn check_kind(&self) -> CheckKind {
        self.checks.as_ref().map_or(CheckKind::None, |c| c.kind())
    }

    /// The stored basis's bytes: what a search that rotates with it reads whole, and checks as it
    /// reads them, unless the basis is trusted (`trust_basis`).
    pub fn basis_bytes(&self) -> &'a [u8] {
        self.slot_bytes(BASIS)
    }

    /// Checks the stored basis once against its checksum and, if it matches, lets this process's
    /// later searches read it without checking it again (`check_model`, which a host calls once to
    /// copy the model, still checks it). Read checks find bytes
    /// that change under a map after they were checked: a page the system dropped and read again
    /// from a damaged block. So a host calls this only where the basis's bytes cannot change for as
    /// long as this process uses the segment: its pages locked in this process's memory (`mlock`,
    /// which keeps the system from dropping them, so from reading them again). The basis is the
    /// largest unit such a search reads whole (a row a vector long for each coded coordinate: 1.5 MB
    /// for Cohere's 768 dimensions at 512), and in Postgres its check was 12% of a backend's samples
    /// under a filter that kept one row in 1,000. A child process does
    /// not keep its parent's locks: the trust is this process's (by its id), and searches in any
    /// other check the basis as before. Returns whether it matched (true for a segment without read
    /// checks); where it did not, nothing changes: searches check the basis, and report the damage.
    pub fn trust_basis(&self) -> bool {
        let Some(c) = self.checks.as_ref() else { return true };
        let ok = crc(&[self.slot_bytes(BASIS)]) as u64 == c.small[BASIS];
        if ok {
            self.trusted.store(std::process::id(), std::sync::atomic::Ordering::Relaxed);
        }
        ok
    }

    /// Whether this process checked the basis once where it cannot change (`trust_basis`).
    #[inline]
    pub(crate) fn basis_trusted(&self) -> bool {
        let p = self.trusted.load(std::sync::atomic::Ordering::Relaxed);
        p != 0 && p == std::process::id()
    }

    /// The bytes of the basis's int16 copy (`MAGIC_10`; empty for a segment without one): what a
    /// host locks in memory before it calls `trust_short_basis`.
    pub fn short_basis_bytes(&self) -> &'a [u8] {
        self.slot_bytes(SHORT_BASIS)
    }

    /// Checks the basis's int16 copy once against its checksum and, if it matches (and its numbers
    /// are a build's), lets this process's later searches rotate with it (`Tail::short_basis`) and
    /// read it without checking it again. As for `trust_basis`, a host calls this only where those
    /// bytes cannot change for as long as this process uses the segment: its pages locked in this
    /// process's memory (`short_basis_bytes`). Without that, searches never read the copy: they
    /// rotate with the f32 basis, as before it, and check that as they read it. The trust is this
    /// process's (by its id). Returns whether the copy is now trusted: false for a segment without
    /// one, and for one that does not match its checksum (searches then use the f32 basis; the
    /// copy is not read, so it gives no answer, and its damage is for the host to report).
    pub fn trust_short_basis(&self) -> bool {
        let (Some(c), Some(short)) = (self.checks.as_ref(), self.short.as_ref()) else { return false };
        let ok = crc(&[short.raw]) as u64 == c.small[SHORT_BASIS] && short.sane();
        if ok {
            self.trusted_short.store(std::process::id(), std::sync::atomic::Ordering::Relaxed);
        }
        ok
    }

    /// Whether this process checked the int16 copy once where it cannot change
    /// (`trust_short_basis`).
    #[inline]
    pub(crate) fn short_trusted(&self) -> bool {
        let p = self.trusted_short.load(std::sync::atomic::Ordering::Relaxed);
        p != 0 && p == std::process::id()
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

    /// Checks the ids section (`ids`) whole against its checksum: for a host that reads every id
    /// itself (a search checks only the ids of the rows it reads, with their rows). Damage there
    /// is `Damage::Section("ids")`; none for a segment without read checks. Reads the ids only.
    pub fn check_ids(&self) -> Option<crate::Damage> {
        let c = self.checks.as_ref()?;
        (crc(&[self.slot_bytes(IDS)]) as u64 != c.small[IDS]).then_some(crate::Damage::Section(SLOT_NAMES[IDS]))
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
    #[cfg(miri)]
    use crate::miri::prelude::*;
    #[cfg(not(miri))]
    use rayon::prelude::*;
    let nl = seg.levels.len();
    let mut small = vec![0u64; SMALL];
    for slot in [MEAN, BASIS, STEP, CENT_CODES, CENT_META, COPY_SRC, OFF, COPY_OFF, SK_OFF, IDS] {
        small[slot] = crc(&[seg.slot_bytes(slot)]) as u64;
    }
    // (0 where there is no int16 copy, as before it)
    if seg.short.is_some() {
        small[SHORT_BASIS] = crc(&[seg.slot_bytes(SHORT_BASIS)]) as u64;
    }
    let lists = if sums {
        small[KIND] = KIND_SUMS;
        let c = centres(seg);
        (small[CENT_CODES], small[CENT_META]) = (c.a, c.b);
        let lists: Vec<[u64; 8]> = (0..seg.lists()).into_par_iter().map(|l| {
            let (s, r, c) = (sketch_sums(seg, l), first_sums(seg, 0, l), first_sums(seg, 1, l));
            [dir_unit(seg, l) as u64, s.a, s.b, r.a, r.b, c.a, c.b, 0]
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

/// Whether the check sections (from `at` in the section table `table`: offset and count each), of
/// `bytes` bytes each in turn (`SMALL` words, the lists', the rows', the copies'), fit their rooms:
/// each from its offset to the next offset any section starts at, or to `len`, the end of the
/// buffer, after the last. A section that would run into the next is an error: its layout is not
/// the one these sizes come from (an earlier kind's, or a damaged table).
pub(crate) fn in_rooms(table: &[u64], len: usize, at: usize, bytes: [usize; SECTIONS]) -> std::io::Result<()> {
    for (s, &b) in bytes.iter().enumerate() {
        let off = table[2 * (at + s)];
        let room = table.chunks_exact(2).map(|e| e[0]).filter(|&o| o > off).min().map_or(len, |o| (o as usize).min(len));
        if (off as usize).checked_add(b).is_none_or(|end| end > room) || off > len as u64 {
            return Err(crate::bad("a check section runs past its room in the section table (a layout of another kind of read checks, or a damaged table)"));
        }
    }
    Ok(())
}

/// Writes the checksums of the segment in `out` (finished but for them, laid out with check
/// sections of `kind` by `layout`), and last the header's and table's. The checksums are made
/// from a view of `out`, which must therefore be aligned to 8 bytes: an error otherwise (and for
/// a buffer that does not hold a segment of read checks).
pub(crate) fn seal(out: &mut [u8], kind: CheckKind) -> std::io::Result<()> {
    if out.as_ptr() as usize % 8 != 0 {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "a segment with read checks is written to a buffer aligned to 8 bytes (its checks are made from a view of it)"));
    }
    if kind == CheckKind::None || !crate::checks_at(out) {
        return Err(crate::bad("not a segment laid out for read checks"));
    }
    let sealed = {
        let seg = Segment::parse(out, false)?;
        sums(&seg, kind == CheckKind::Sums)
    };
    let word = |out: &[u8], i: usize| u64::from_ne_bytes(out[8 * i..8 * i + 8].try_into().unwrap()) as usize;
    let base = crate::build::Layout::of(word(out, 0) as u64).sections(word(out, 6));
    // (the whole table: the int16 basis's section after the checks' too, in `MAGIC_10`)
    let all = crate::table_sections(word(out, 0) as u64, word(out, 6));
    // (each part where the table puts it, and no longer than its room there, all checked before
    // anything is written: what does not fit is an error, never a part written)
    let table: Vec<u64> = (0..2 * all).map(|i| word(out, FIXED + i) as u64).collect();
    let [small_at, lists_at, rows_at, copies_at] = std::array::from_fn(|s| table[2 * (base + s)] as usize);
    in_rooms(&table, out.len(), base, [8 * SMALL, sealed.lists.len(), sealed.rows.len(), sealed.copies.len()])?;
    out[lists_at..][..sealed.lists.len()].copy_from_slice(&sealed.lists);
    out[rows_at..][..sealed.rows.len()].copy_from_slice(&sealed.rows);
    out[copies_at..][..sealed.copies.len()].copy_from_slice(&sealed.copies);
    let mut small = sealed.small;
    small[HEAD] = crc(&[&out[..8 * (FIXED + 2 * all)]]) as u64;
    out[small_at..][..8 * SMALL].copy_from_slice(bytes(&small));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::build::{self, build, Layout};
    use crate::{BuildOptions, CheckKind, Damage, Metric, Scratch, Tail, Tolerance};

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
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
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

    /// A segment of an earlier development layout of the read checks (`KINDS_EARLIER`) is refused
    /// where it is read, saying so (`EARLIER`), and by `reseal`, which writes nothing. So is one
    /// whose check sections do not fit the rooms its section table gives them (kind 2's 32 bytes a
    /// list under this kind), and a seal of sums into a layout made for CRCs.
    #[test]
    fn earlier_kinds_and_check_sections_past_their_rooms_are_refused() {
        let (n, d, lists) = if cfg!(miri) { (24, 16, 3) } else { (3000, 64, 40) };
        let rows = data(n, d, 12);
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = BuildOptions::default();
        o.lists = lists;
        let built = words(&build(&rows, d, &ids, &o).unwrap());
        let seg = Segment::from_bytes(view(&built)).unwrap();
        assert_eq!(seg.check_kind(), CheckKind::Sums);
        let base = Layout::of(built[0]).sections(seg.levels.len());
        let entry = |s: usize| FIXED + 2 * (base + s); // (the table's word for check section s)
        let small = built[entry(0)] as usize / 8;
        for kind in KINDS_EARLIER {
            let mut old = built.clone();
            old[small + KIND] = kind;
            let err = Segment::from_bytes(view(&old)).err().expect("an earlier kind is refused");
            assert!(err.to_string().contains(EARLIER), "kind {kind}: {err}");
            let before = old.clone();
            let err = crate::reseal(view_mut(&mut old)).unwrap_err();
            assert!(err.to_string().contains(EARLIER), "kind {kind}: {err}");
            assert!(old == before, "kind {kind}: reseal wrote nothing");
        }
        // The lists' section with the room of 32 bytes a list (kind 2's), the rows' moved up to it.
        let mut short = built.clone();
        let lists_at = short[entry(1)] as usize;
        assert_eq!(short[entry(1) + 1] as usize, lists);
        short[entry(2)] = (lists_at + 32 * lists).next_multiple_of(64) as u64;
        let before = short.clone();
        let err = crate::reseal(view_mut(&mut short)).unwrap_err();
        assert!(err.to_string().contains("runs past its room"), "{err}");
        assert!(short == before, "reseal wrote nothing");
        // (with the header's checksum made to match: refused where it is read too)
        short[small + HEAD] = crc(&[&view(&short)[..8 * entry(SECTIONS)]]) as u64;
        let err = Segment::from_bytes(view(&short)).err().expect("refused");
        assert!(err.to_string().contains("runs past its room"), "{err}");
        // Sums sealed into a layout made for CRCs (16 bytes a list, 4 a row and level).
        o.check_sums = false;
        let mut crcs = words(&build(&rows, d, &ids, &o).unwrap());
        let before = crcs.clone();
        let err = seal(view_mut(&mut crcs), CheckKind::Sums).unwrap_err();
        assert!(err.to_string().contains("runs past its room"), "{err}");
        assert!(crcs == before, "seal wrote nothing");
        seal(view_mut(&mut crcs), CheckKind::Crc).unwrap();
        assert!(crcs == before, "sealed again as it was built");
    }

    /// Under a filter, a search that goes through the lists checks the lists' offsets whole (and
    /// the copies' where there are copies), and one that reads no sketch blocks (a sparse filter)
    /// checks no list's offsets on their own: damage to the offsets it reads is reported; offsets
    /// it does not read (the sketches', the copies' of a segment without copies) change nothing.
    /// A search of every list under a sparse filter reads the kept rows in the order they are
    /// stored, not the lists (`scan_kept`): it reads neither the offsets nor the centres, so
    /// damage to them changes nothing; the same answer as without checks, with many kept rows or
    /// a few. A search of some lists ranks the centres, and damage to a centre is reported.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn under_a_filter_offsets_are_checked_whole_and_damage_is_reported() {
        let (n, d) = (6000, 160);
        let rows = data(n, d, 9);
        let ids: Vec<u64> = (0..n as u64).collect();
        for sums in [false, true] {
            for copies in [0.0, 0.1] {
                let mut o = BuildOptions::default();
                (o.metric, o.copies, o.lists, o.sketch, o.check_sums) = (Metric::Cosine, copies, 60, Some(32), sums);
                let built = words(&build(&rows, d, &ids, &o).unwrap());
                let seg = Segment::from_bytes(view(&built)).unwrap();
                assert!(seg.sketch.is_some() && seg.copies.ids.is_empty() == (copies == 0.0));
                let base = view(&built);
                let mut unchecked = built.clone();
                unchecked[0] = unchecked_magic(built[0]);
                let plain = Segment::from_bytes(view(&unchecked)).unwrap();
                // one row in 20 kept (sparse: fewer than one in 8), and three rows
                let keep = |every: usize| {
                    let mut bits = vec![0u64; n.div_ceil(64)];
                    (0..n).filter(|r| r % every == 3).for_each(|r| bits[r / 64] |= 1 << (r % 64));
                    bits
                };
                let (many, few) = (keep(20), keep(2000));
                let q = &rows[17 * d..][..d];
                type Search<'b> = Box<dyn Fn(&Segment, &mut Scratch) -> Vec<crate::Hit> + 'b>;
                // (and whether it goes through the lists: reads their offsets and centres)
                let searches: Vec<(&str, bool, Search)> = vec![
                    ("every list, many lists", false, Box::new(|s: &Segment, sc: &mut Scratch| s.search(q, 5, 0, Tolerance::default(), Some(&many), sc))),
                    ("every list, few lists", false, Box::new(|s: &Segment, sc: &mut Scratch| s.search(q, 5, 0, Tolerance::default(), Some(&few), sc))),
                    ("some lists", true, Box::new(|s: &Segment, sc: &mut Scratch| s.search_with(q, 5, 20, Tolerance::default(), Some(&many), Tail::from(0.5), sc))),
                ];
                let mut want = Vec::new();
                for (name, _, search) in &searches {
                    let (mut sc, mut sc2) = (Scratch::default(), Scratch::default());
                    let (a, b) = (search(&seg, &mut sc), search(&plain, &mut sc2));
                    assert!(!a.is_empty() && sc.damage().is_none() && sc.checked > 0, "{name}");
                    assert_eq!(a, b, "{name} ({sums} {copies}): the same answer with checks as without");
                    want.push(a);
                }
                let (list, sk) = (7, seg.sketch.as_ref().unwrap());
                let copies_off = if copies > 0.0 { Some(Damage::Section(SLOT_NAMES[COPY_OFF])) } else { None };
                let cases = [
                    ("lists' offsets", at(base, &seg.off[list + 1]), Some(Damage::Section(SLOT_NAMES[OFF]))),
                    ("copies' offsets", at(base, &seg.copies.off[list + 1]), copies_off),
                    ("sketch offsets", at(base, &sk.off[list + 1]), None),
                    ("centres' codes", at(base, seg.cent.codes.as_ptr()) + 77, Some(Damage::Section(SLOT_NAMES[CENT_CODES]))),
                ];
                for (what, byte, expect) in cases {
                    let mut damaged = built.clone();
                    view_mut(&mut damaged)[byte] ^= 0x10;
                    let bad = rebase(&seg, base, view(&damaged));
                    for ((name, lists, search), want) in searches.iter().zip(&want) {
                        let mut sc = Scratch::default();
                        let hits = search(&bad, &mut sc);
                        let expect = expect.filter(|_| *lists);
                        assert_eq!(sc.damage(), expect, "{what}, {name} ({sums} {copies})");
                        if expect.is_some() {
                            assert!(hits.is_empty(), "{what}, {name}: rows returned from damaged bytes");
                        } else {
                            assert_eq!(&hits, want, "{what}, {name}: bytes not read change nothing");
                        }
                    }
                }
                // Damage to the row each search returns first, past its first level, is reported
                // (at the next level, at the last, or in the row's id, checked with the last level):
                // never an answer.
                let nl = seg.levels.len();
                for ((name, _, search), want) in searches.iter().zip(&want) {
                    let r = (0..n).find(|&r| seg.ids[r] == want[0].id).unwrap();
                    for (what, byte, level) in [
                        ("codes, level 1", at(base, seg.levels[1].row(r).as_ptr()) + 2, 1),
                        ("codes, last level", at(base, seg.levels[nl - 1].row(r).as_ptr()) + 1, nl - 1),
                        ("id", at(base, &seg.ids[r]) + 1, nl - 1),
                    ] {
                        let mut damaged = built.clone();
                        view_mut(&mut damaged)[byte] ^= 0x10;
                        let bad = rebase(&seg, base, view(&damaged));
                        let mut sc = Scratch::default();
                        let hits = search(&bad, &mut sc);
                        assert_eq!(sc.damage(), Some(Damage::Row { row: r, level, copy: false }), "row {what}, {name} ({sums} {copies})");
                        assert!(hits.is_empty(), "row {what}, {name}: rows returned from damaged bytes");
                    }
                }
                if copies == 0.0 {
                    // (nor does a search without a filter read the copies' offsets of a segment
                    // without copies: each list's offsets are checked with them taken as 0)
                    let mut damaged = built.clone();
                    view_mut(&mut damaged)[at(base, &seg.copies.off[list + 1])] ^= 0x10;
                    let bad = rebase(&seg, base, view(&damaged));
                    for probes in [0, 20] {
                        let (mut sc, mut sc2) = (Scratch::default(), Scratch::default());
                        let a = seg.search_with(q, 5, probes, Tolerance::default(), None, Tail::from(0.5), &mut sc);
                        let b = bad.search_with(q, 5, probes, Tolerance::default(), None, Tail::from(0.5), &mut sc2);
                        assert!(!a.is_empty() && a == b && sc2.damage().is_none() && sc2.checked > 0, "no copies, {probes} lists");
                    }
                }
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn a_damaged_byte_in_any_unit_a_search_reads_is_reported() {
        damage_is_reported(false, Layout::FirstTwice);
    }

    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn a_damaged_byte_in_any_unit_a_search_reads_is_reported_with_lane_sums() {
        damage_is_reported(true, Layout::FirstTwice);
    }

    /// In a segment of the format before (PROVEN07: the first level in the records alone), as in
    /// the new one: every unit's damage reported, of either kind.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn a_damaged_byte_in_the_format_before_is_reported() {
        damage_is_reported(false, Layout::Records);
        damage_is_reported(true, Layout::Records);
    }

    /// A basis trusted where it was sound (`trust_basis`): searches give the same answers as with
    /// the check, read the basis unchecked, and so do not see damage done to it after (the host has
    /// promised there is none); one trusted by another process (a fork that does not keep the
    /// locks) is checked as before; and a damaged basis is not trusted.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn a_trusted_basis_is_checked_once() {
        let (n, d) = (3000, 96);
        let rows = data(n, d, 11);
        let ids: Vec<u64> = (0..n as u64).map(|i| 1000 + i).collect();
        let mut o = BuildOptions::default();
        (o.metric, o.lists) = (Metric::Cosine, 30);
        let built = words(&build(&rows, d, &ids, &o).unwrap());
        let base = view(&built);
        let seg = Segment::from_bytes(base).unwrap();
        assert!(seg.checked() && !seg.basis_trusted());
        assert_eq!(seg.basis_bytes().len(), 4 * seg.basis.len());
        // (the query: the row at place p of the segment, which the filter keeps)
        let p = 123;
        let query = &rows[(seg.ids[p] - 1000) as usize * d..][..d];
        let mut keep = vec![0u64; n.div_ceil(64)];
        (0..n).filter(|&r| r % 40 == 3 || r == p).for_each(|r| keep[r / 64] |= 1 << (r % 64));
        let exact = |s: &Segment, sc: &mut Scratch| s.search(query, 5, 0, Tolerance::default(), None, sc);
        let kept = |s: &Segment, sc: &mut Scratch| s.search(query, 5, 0, Tolerance::default(), Some(&keep), sc);
        let some = |s: &Segment, sc: &mut Scratch| s.search_with(query, 5, 8, Tolerance::default(), None, Tail::from(0.5), sc);
        type Search<'s> = &'s dyn Fn(&Segment, &mut Scratch) -> Vec<crate::Hit>;
        let searches: [(&str, Search); 3] = [("exact", &exact), ("under a filter", &kept), ("of some lists", &some)];
        let before: Vec<(Vec<crate::Hit>, u64)> = searches.iter().map(|(_, f)| {
            let mut sc = Scratch::default();
            (f(&seg, &mut sc), sc.checked)
        }).collect();
        assert!(seg.trust_basis() && seg.basis_trusted());
        assert!(seg.check_model().is_none());
        for ((name, f), (hits, checked)) in searches.iter().zip(&before) {
            let mut sc = Scratch::default();
            assert_eq!(&f(&seg, &mut sc), hits, "{name}: the same answer, trusted");
            assert!(sc.damage().is_none() && !hits.is_empty() && hits[0].id == seg.ids[p], "{name}");
            // (an exact search rotates with the stored basis: now unchecked)
            if *name != "of some lists" {
                assert_eq!(sc.checked + seg.basis_bytes().len() as u64, *checked, "{name}: the basis not checked");
            }
        }
        // Damage after the trust: unseen in this process (the host keeps the bytes from changing),
        // seen where another process trusted it, and a damaged basis is not trusted.
        let mut damaged = built.clone();
        view_mut(&mut damaged)[at(base, seg.basis.as_ptr()) + 4 * d + 2] ^= 0x20;
        let after = rebase(&seg, base, view(&damaged));
        after.trusted.store(std::process::id(), std::sync::atomic::Ordering::Relaxed);
        let mut sc = Scratch::default();
        assert!(!exact(&after, &mut sc).is_empty() && sc.damage().is_none(), "trusted: not checked again");
        assert_eq!(after.check_model(), Some(Damage::Section("basis")), "a copy of the model is checked whole, trusted or not");
        after.trusted.store(std::process::id().wrapping_add(1).max(1), std::sync::atomic::Ordering::Relaxed);
        assert!(!after.basis_trusted());
        for (name, f) in &searches[..2] {
            let mut sc = Scratch::default();
            assert!(f(&after, &mut sc).is_empty() && sc.damage() == Some(Damage::Section("basis")), "{name}: another process's trust: {:?}", sc.damage());
        }
        assert_eq!(after.check_model(), Some(Damage::Section("basis")));
        let fresh = rebase(&seg, base, view(&damaged));
        assert!(!fresh.trust_basis() && !fresh.basis_trusted(), "a damaged basis is not trusted");
        let mut sc = Scratch::default();
        assert!(exact(&fresh, &mut sc).is_empty() && sc.damage() == Some(Damage::Section("basis")));
        // (a segment without read checks: nothing to check, true)
        let mut old = built.clone();
        old[0] = unchecked_magic(built[0]);
        assert!(Segment::from_bytes(view(&old)).unwrap().trust_basis());
    }

    /// Rows of any size and queries of any size f32 holds: a search that proves hands back the
    /// nearest rows, with the int16 copy and without, and one that may guess still finds most of
    /// them (red team round 39, B1: with the copy, a query of 1e34 against rows of 1e-6 overflowed
    /// the rotation's f32 sums, and every row was lost, with no error; guesses lost rows at 1e38
    /// with the f32 basis too).
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn no_size_of_rows_or_query_loses_rows() {
        let (n, d, k) = (1500usize, 48usize, 5usize);
        let ids: Vec<u64> = (0..n as u64).collect();
        let unit = data(n, d, 39);
        let directions = data(6, d, 40);
        for s in [1e-9f64, 1e-6, 1e-3, 1.0, 1e3] {
            let rows: Vec<f32> = unit.iter().map(|&v| (v as f64 * s) as f32).collect();
            let mut o = BuildOptions::default();
            (o.lists, o.short_basis, o.sketch) = (24, true, Some(32));
            let built = words(&build(&rows, d, &ids, &o).unwrap());
            let seg = Segment::from_bytes(view(&built)).unwrap();
            assert!(seg.trust_short_basis());
            for size in [1.0f64, 1e10, 1e20, 1e25, 1e29, 1e31, 1e33, 1e34, 1e36, 1e37, 1e38, 3e38] {
                let mut found = [0usize; 4];
                for q in directions.chunks_exact(d) {
                    let most = q.iter().fold(0f32, |m, &x| m.max(x.abs())) as f64;
                    let query: Vec<f32> = q.iter().map(|&v| (v as f64 / most * size) as f32).collect();
                    // (|q - r|^2 less |q|^2, which f64 would lose the rows under)
                    let mut truth: Vec<(f64, u64)> = rows.chunks_exact(d).zip(0..).map(|(r, i)| (r.iter().zip(&query).map(|(&x, &y)| x as f64 * x as f64 - 2.0 * x as f64 * y as f64).sum(), i)).collect();
                    truth.sort_by(|a, b| a.0.total_cmp(&b.0));
                    for (i, (share, short_basis)) in [(1.0, false), (1.0, true), (0.35, false), (0.35, true)].into_iter().enumerate() {
                        let tail = Tail { short_basis, half_basis: false, ..Tail::from(share) };
                        let hits = seg.search_with(&query, k, if share < 1.0 { 12 } else { 0 }, Tolerance::default(), None, tail, &mut Scratch::default());
                        found[i] += truth[..k].iter().filter(|t| hits.iter().any(|h| h.id == t.1)).count();
                    }
                }
                let all = k * directions.len() / d;
                assert!(found[0] == all && found[1] == all, "rows of {s:e}, queries of {size:e}: exact searches found {} and {} (int16 copy) of {all}", found[0], found[1]);
                assert!(found[2] * 2 > all && found[3] * 2 > all, "rows of {s:e}, queries of {size:e}: guessed searches found {} and {} (int16 copy) of {all}", found[2], found[3]);
            }
        }
    }

    /// The basis's int16 copy (`BuildOptions::short_basis`, PROVEN10): stored with its proved
    /// bound and its checksum, the very copy `ShortMade` makes of the stored basis, beside the same
    /// model and rows a build without it stores (PROVEN09, as before); read only once this process
    /// trusts it (`trust_short_basis`), and then in place of the basis, which is no longer read or
    /// checked, with the same rows found (exact searches, of every list or under a filter); a
    /// damaged copy is not trusted and harms nothing (the f32 basis is used); folds keep it (copied
    /// where sound, made again from the basis where damaged), and the model's reencoder makes the
    /// same bytes again.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn the_int16_basis_is_stored_trusted_and_kept() {
        let (n, d) = (3000, 96);
        let rows = data(n, d, 13);
        let ids: Vec<u64> = (0..n as u64).map(|i| 1000 + i).collect();
        let mut o = BuildOptions::default();
        (o.metric, o.lists, o.sketch) = (Metric::Cosine, 30, Some(32));
        let plain = words(&build(&rows, d, &ids, &o).unwrap());
        assert_eq!(&view(&plain)[..8], b"PROVEN09");
        o.short_basis = true;
        let built = words(&build(&rows, d, &ids, &o).unwrap());
        let base = view(&built);
        assert_eq!(&base[..8], b"PROVEN10");
        let (seg, old) = (Segment::from_bytes(base).unwrap(), Segment::from_bytes(view(&plain)).unwrap());
        assert!(seg.basis == old.basis && seg.ids == old.ids && seg.mean == old.mean, "the same model and rows");
        let made = crate::scan::ShortMade::of(seg.basis, d).unwrap();
        assert!(seg.short.as_ref().unwrap().raw == &made.section()[..], "the copy the basis makes");
        assert_eq!(seg.short_basis_bytes().len(), crate::scan::short_section_bytes(seg.basis.len() / d, d));
        assert!(old.short_basis_bytes().is_empty() && !old.trust_short_basis() && !seg.short_trusted());
        // (the query: the row at place p, which the filter keeps)
        let p = 123;
        let query = &rows[(seg.ids[p] - 1000) as usize * d..][..d];
        let mut keep = vec![0u64; n.div_ceil(64)];
        (0..n).filter(|&r| r % 40 == 3 || r == p).for_each(|r| keep[r / 64] |= 1 << (r % 64));
        let tail = |share: f64| Tail { short_basis: true, half_basis: false, ..Tail::from(share) };
        let ids_of = |hits: &[crate::Hit]| hits.iter().map(|h| h.id).collect::<Vec<u64>>();
        // (the 5 smallest cosine distances among the rows `ids`, in f64)
        let nearest = |ids: &[u64]| {
            let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>();
            let mut all: Vec<f64> = ids.iter().map(|&id| {
                let r = &rows[(id - 1000) as usize * d..][..d];
                1.0 - dot(query, r) / (dot(query, query).sqrt() * dot(r, r).sqrt())
            }).collect();
            all.sort_by(f64::total_cmp);
            all.truncate(5);
            all
        };
        let run = |s: &Segment, share: f64, filter: Option<&[u64]>| {
            let mut sc = Scratch::default();
            let hits = s.search_with(query, 5, if share < 1.0 { 8 } else { 0 }, Tolerance::default(), filter, tail(share), &mut sc);
            assert!(sc.damage().is_none() && !hits.is_empty() && hits[0].id == seg.ids[p], "share {share}: {:?}", sc.damage());
            (ids_of(&hits), sc.checked)
        };
        let before: Vec<(Vec<u64>, u64)> = [(1.0, None), (1.0, Some(&keep[..])), (0.5, None)].iter().map(|&(t, f)| run(&seg, t, f)).collect();
        assert!(seg.trust_short_basis() && seg.short_trusted() && !seg.basis_trusted());
        let rotates_short = crate::rotates_short();
        for (i, &(t, f)) in [(1.0, None), (1.0, Some(&keep[..])), (0.5, None)].iter().enumerate() {
            let (hits, checked) = run(&seg, t, f);
            // (a search hands back every row that may be among the 5, so the wider bounds may hand
            // back one more; the 5 nearest of them are the same)
            if t == 1.0 {
                assert_eq!(nearest(&hits), nearest(&before[i].0), "share {t}: the same answer, rotated with the int16 copy");
            }
            // (the f32 basis is neither read nor checked; a row more or less among the hits moves
            // the rest by a few hundred bytes)
            if rotates_short {
                let (saved, basis) = (before[i].1 as i64 - checked as i64, seg.basis_bytes().len() as i64);
                assert!((saved - basis).abs() < basis / 8, "share {t}: {saved} bytes fewer checked, the basis is {basis}");
            }
        }
        // A damaged copy is not trusted; searches then rotate with the f32 basis, unharmed.
        let mut damaged = built.clone();
        let short_at = at(base, seg.short_basis_bytes().as_ptr());
        view_mut(&mut damaged)[short_at + seg.short_basis_bytes().len() - 7] ^= 0x10;
        let hurt = Segment::from_bytes(view(&damaged)).unwrap();
        assert!(!hurt.trust_short_basis() && !hurt.short_trusted());
        for (i, &(t, f)) in [(1.0, None), (1.0, Some(&keep[..])), (0.5, None)].iter().enumerate() {
            assert_eq!(run(&hurt, t, f), before[i], "share {t}: a damaged copy is not read");
        }
        // Folds keep it: copied where it is sound, made again where it is not.
        for (name, from) in [("sound", &seg), ("damaged", &hurt)] {
            let fold = from.fold(None, &[]);
            let mut out = vec![0u64; fold.len().div_ceil(8)];
            fold.write(&mut view_mut(&mut out)[..fold.len()]).unwrap();
            assert_eq!(&view(&out)[..8], b"PROVEN10", "{name}");
            let folded = Segment::from_bytes(&view(&out)[..fold.len()]).unwrap();
            assert!(folded.short.as_ref().unwrap().raw == &made.section()[..] && folded.trust_short_basis(), "{name}: the sound copy");
        }
        // The model says so, and its reencoder makes the same bytes again.
        let m = model_of(&seg);
        let model = crate::Model::from_bytes(&view(&m)[..seg.model_len()]).unwrap();
        let input = Placed(&rows, d, seg.ids.iter().map(|&id| (id - 1000) as usize).collect());
        struct Words(Vec<u64>, usize);
        impl AsMut<[u8]> for Words {
            fn as_mut(&mut self) -> &mut [u8] {
                &mut view_mut(&mut self.0)[..self.1]
            }
        }
        assert_eq!(model.segment_len(), base.len());
        let again = model.reencode_to(seg.ids, &input, |len| Ok(Words(vec![0u64; len.div_ceil(8)], len))).unwrap().0;
        assert!(view(&again)[..base.len()] == *base, "made again from its model, the same bytes");
        let m_old = model_of(&old);
        assert_eq!(crate::Model::from_bytes(&view(&m_old)[..old.model_len()]).unwrap().segment_len(), view(&plain).len(), "a model without it makes none");
    }

    /// The magic of the same bytes read without read checks: PROVEN07's is PROVEN06, PROVEN09's
    /// PROVEN08.
    fn unchecked_magic(magic: u64) -> u64 {
        match magic {
            crate::MAGIC_07 => crate::MAGIC_06,
            crate::MAGIC_09 => crate::MAGIC_08,
            m => panic!("{:?} keeps no read checks", m.to_le_bytes()),
        }
    }

    /// Rows laid out as `laid` says (in records, the first level again in sections of its own or
    /// not), damage in each unit a search reads: the first level in a record (read past a sketch)
    /// and as a sweep reads it (its own sections, or the record), a record's later levels, a copy,
    /// the rest.
    fn damage_is_reported(sums: bool, laid: Layout) {
        let (n, d) = (6000, 160); // (more coordinates than the centres keep: no list leans, every list a guess reads is read by its sketches)
        let rows = data(n, d, 7);
        let ids: Vec<u64> = (0..n as u64).map(|i| 1000 + i).collect();
        let mut o = BuildOptions::default();
        o.metric = Metric::Cosine;
        o.copies = 0.1;
        o.lists = 60;
        o.sketch = Some(32);
        o.check_sums = sums;
        let built = words(&build::build_as(&rows, d, &ids, &o, laid).unwrap());
        let seg = Segment::from_bytes(view(&built)).unwrap();
        assert!(seg.checks.as_ref().unwrap().sums() == sums);
        assert!(seg.checked() && seg.sketch.is_some() && !seg.copies.ids.is_empty() && seg.levels.len() >= 3, "a segment with records, sketches, copies and checks");
        // (every level in the records; the first again in sections of its own, which sweeps read)
        assert!(seg.levels.iter().all(|l| !l.dense_rows()) && seg.first_twice() == (laid == Layout::FirstTwice) && seg.swept[0].dense_rows() == seg.first_twice(), "{laid:?}");
        let (lists, nl) = (seg.lists(), seg.levels.len());
        // The query: row q of the data, at place p of the segment; a copy of some row is also damaged.
        let p = 123;
        let q = (seg.ids[p] - 1000) as usize;
        let query = &rows[q * d..][..d];
        let list = (0..lists).find(|&l| seg.off[l] as usize <= p && p < seg.off[l + 1] as usize).unwrap();
        let exact = |s: &Segment, sc: &mut Scratch| s.search(query, 5, 0, Tolerance::default(), None, sc);
        // (a third of the lists with rows: the search guesses, and reads sketches)
        let guess = |s: &Segment, sc: &mut Scratch| s.search_with(query, 5, 15, Tolerance::default(), None, Tail::from(0.5), sc);
        // (a filter that keeps row p and one row in 50, sparse: every list's rows it keeps are read
        // one by one, from their records, where a sweep reads the first level's own sections)
        let mut few = vec![0u64; n.div_ceil(64)];
        (0..n).filter(|&r| r == p || r % 50 == 7).for_each(|r| few[r / 64] |= 1 << (r % 64));
        let by_row = |s: &Segment, sc: &mut Scratch| s.search(query, 5, 0, Tolerance::default(), Some(&few), sc);
        let base = view(&built);
        // Undamaged: answers as the same bytes read without checks (the format before), and no damage.
        let mut sc = Scratch::default();
        let mut old = built.clone();
        old[0] = unchecked_magic(built[0]);
        let unchecked = Segment::from_bytes(view(&old)).unwrap();
        assert!(!unchecked.checked());
        let mut sc2 = Scratch::default();
        for (search, name) in [(&exact as &dyn Fn(&Segment, &mut Scratch) -> Vec<crate::Hit>, "exact"), (&by_row, "by row"), (&guess, "guess")] {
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
        type Search<'s> = &'s dyn Fn(&Segment, &mut Scratch) -> Vec<crate::Hit>;
        let cases: Vec<(&str, usize, Search, Box<dyn Fn(&Damage) -> bool>)> = vec![
            ("mean", at(base, seg.mean.as_ptr()) + 5, &exact, Box::new(|d| *d == Damage::Section("mean"))),
            ("steps", at(base, seg.step.as_ptr()) + 9, &exact, Box::new(|d| *d == Damage::Section("steps"))),
            ("basis", at(base, seg.basis.as_ptr()) + 4 * d + 3, &exact, Box::new(|d| *d == Damage::Section("basis"))),
            ("basis (guess: its f16 copy is made from it)", at(base, seg.basis.as_ptr()) + 4 * d + 3, &guess, Box::new(|d| *d == Damage::Section("basis"))),
            ("centres' codes", at(base, seg.cent.codes.as_ptr()) + 77, &guess, Box::new(|d| *d == Damage::Section("centres' codes"))),
            ("centres' numbers", at(base, seg.cent.meta.as_ptr()) + 16 * 3 + 12, &guess, Box::new(move |d| *d == Damage::Section(if sums { "centres' codes" } else { "centres' numbers" }))),
            ("list offsets", at(base, &seg.off[list + 1]), &exact, Box::new(move |d| matches!(d, Damage::List { sketches: false, .. }))),
            ("copies' offsets", at(base, &seg.copies.off[list + 1]), &exact, Box::new(move |d| *d == Damage::List { list, sketches: false })),
            ("sketch offsets", at(base, &seg.sketch.as_ref().unwrap().off[list + 1]), &exact, Box::new(move |d| matches!(d, Damage::List { sketches: false, .. }))),
            ("sketch blocks", at(base, check_block(&seg, sketched)), &guess, Box::new(move |d| *d == Damage::List { list: sketched, sketches: true })),
            ("row numbers, level 0, as swept", at(base, seg.swept[0].num(p)) + 2, &exact, Box::new(move |d| *d == Damage::Row { row: p, level: 0, copy: false })),
            ("row codes, level 0, as swept", at(base, seg.swept[0].row(p).as_ptr()) + 5, &exact, Box::new(move |d| *d == Damage::Row { row: p, level: 0, copy: false })),
            ("row numbers, level 0, in its record", at(base, seg.levels[0].num(p)) + 9, &by_row, Box::new(move |d| *d == Damage::Row { row: p, level: 0, copy: false })),
            ("row codes, level 0, in its record", at(base, seg.levels[0].row(p).as_ptr()) + seg.levels[0].row(p).len() - 1, &by_row, Box::new(move |d| *d == Damage::Row { row: p, level: 0, copy: false })),
            ("row codes, level 1", at(base, seg.levels[1].row(p).as_ptr()) + 1, &exact, Box::new(move |d| *d == Damage::Row { row: p, level: 1, copy: false })),
            ("row numbers, last level", at(base, seg.levels[nl - 1].num(p)) + 7, &guess, Box::new(move |d| *d == Damage::Row { row: p, level: nl - 1, copy: false })),
            ("row codes, last level", at(base, seg.levels[nl - 1].row(p).as_ptr()), &exact, Box::new(move |d| *d == Damage::Row { row: p, level: nl - 1, copy: false })),
            ("row id", at(base, &seg.ids[p]) + 1, &exact, Box::new(move |d| *d == Damage::Row { row: p, level: nl - 1, copy: false })),
            ("copy codes, level 0", at(base, seg.copies.levels[0].row(copy).as_ptr()) + 3, &guess, Box::new(move |d| *d == Damage::Row { row: copy, level: 0, copy: true })),
            ("copy numbers, level 0", at(base, seg.copies.levels[0].num(copy)) + 1, &guess, Box::new(move |d| *d == Damage::Row { row: copy, level: 0, copy: true })),
        ];
        for (name, byte, search, expect) in &cases {
            let mut damaged = built.clone();
            view_mut(&mut damaged)[*byte] ^= 0x10;
            // (the bytes changed after the segment was read, as under a host's map: `from_bytes`
            // checks that the offsets fit together, which damage done before it may not pass)
            let seg = rebase(&seg, base, view(&damaged));
            let mut sc = Scratch::default();
            let hits = search(&seg, &mut sc);
            let damage = sc.damage().unwrap_or_else(|| panic!("{name}: no damage reported ({} hits)", hits.len()));
            assert!(expect(&damage), "{name}: reported {damage:?}");
            assert!(hits.is_empty(), "{name}: rows returned from damaged bytes");
            // read without checks, the same bytes answer (wrongly or not) with no error
            let mut unchecked = damaged.clone();
            unchecked[0] = unchecked_magic(built[0]);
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
            swept: seg.swept.iter().map(level).collect(),
            records: seg.records.map(|r| mv(r, a, b)),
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
            short: seg.short.as_ref().map(|s| crate::scan::ShortBasis::view(mv(s.raw, a, b), seg.basis.len() / seg.d, seg.d).unwrap()),
            lead: std::sync::OnceLock::new(),
            trusted: std::sync::atomic::AtomicU32::new(0),
            trusted_short: std::sync::atomic::AtomicU32::new(0),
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
        // (the paths held throughout: what is meant for the widest takes it)
        let paths = Paths::hold();
        let mut rng = Rng(99);
        let data: Vec<u8> = (0..1 << if cfg!(miri) { 15 } else { 17 }).map(|_| rng.next() as u8).collect();
        // (shapes of a unit's three pieces: codes, numbers, id; past 768 bytes too. Under Miri, fewer
        // and smaller, and fewer units of each.)
        let few = |n: usize, under_miri: usize| if cfg!(miri) { n.min(under_miri) } else { n };
        #[cfg(miri)]
        let shapes = [[128usize, 16, 0], [80, 16, 8], [700, 16, 8], [8, 0, 0], [0, 0, 0], [5, 3, 1]];
        #[cfg(not(miri))]
        let shapes = [[128usize, 16, 0], [384, 16, 8], [80, 16, 8], [640, 0, 0], [1024, 16, 8], [3072, 16, 0], [6272, 0, 0], [8, 0, 0], [0, 0, 0], [5, 3, 1]];
        for shape in shapes {
            let stride = shape.iter().sum::<usize>() + 13;
            let unit_of = |u: usize| -> [&[u8]; 3] {
                let at = u * stride;
                [&data[at..][..shape[0]], &data[at + shape[0]..][..shape[1]], &data[at + shape[0] + shape[1]..][..shape[2]]]
            };
            let count = (data.len() / stride).min(9);
            for u in 0..count {
                let spans = unit_of(u);
                assert_eq!(unit(&spans), unit_soft(&spans, mults_for(&spans)), "{shape:?}: unit {u}");
            }
            let by_unit = |units: &[usize]| units.iter().fold(Sums::default(), |mut s, &u| (s.add(u, unit_soft(&unit_of(u), mults_for(&unit_of(u)))), s).1);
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
        // runs longer than a chunk, of the widest units a group adds up as lanes and wider
        for shape in [[64 * RUN_VECS, 0, 0], [64 * RUN_VECS - 8, 16, 8], [64 * RUN_VECS + 4, 0, 0], [16, 0, 0]] {
            let stride = shape.iter().sum::<usize>();
            let count = (data.len() / stride).min(few(3 * CHUNK + 5, if stride < 64 { CHUNK + 3 } else { 2 }));
            let unit_of = |u: usize| -> [&[u8]; 3] {
                let at = u * stride;
                [&data[at..][..shape[0]], &data[at + shape[0]..][..shape[1]], &data[at + shape[0] + shape[1]..][..shape[2]]]
            };
            let mut s = Sums::default();
            group(&mut s, 0..count, unit_of);
            let want = (0..count).fold(Sums::default(), |mut s, u| (s.add(u, unit_soft(&unit_of(u), mults_for(&unit_of(u)))), s).1);
            assert_eq!(s, want, "{shape:?}: a run of {count}");
        }
        // (safe code and minutes of it: not under Miri)
        if !cfg!(miri) {
            // the multipliers: distinct primes between 2^30 and 2^31, the same in every table
            let m = mults(1 << 14);
            assert!(m.iter().all(|&m| m > 1 << 30 && prime(m as u64)) && mults(1)[..] == m[..1024]);
            let mut sorted = m.to_vec();
            sorted.sort_unstable();
            assert!(sorted.windows(2).all(|w| w[0] != w[1]), "no two places share a multiplier");
            assert!([2u64, 3, 61, 1_000_003, 2_147_483_647].iter().all(|&p| prime(p)) && ![1u64, 9, 561, 1_000_001, 2_147_483_649, 3_215_031_751].iter().any(|&n| prime(n)));
            // a lane: one to four bits flipped in a word always change it
            for bits in 1..=4usize {
                let mut idx = vec![0usize; bits];
                fn each(idx: &mut [usize], at: usize, from: usize, f: &mut dyn FnMut(&[usize])) {
                    if at == idx.len() {
                        return f(idx);
                    }
                    for b in from..32 {
                        idx[at] = b;
                        each(idx, at + 1, b + 1, f);
                    }
                }
                each(&mut idx, 0, 0, &mut |flips| {
                    // every word of these bits' values before (the other bits do not matter: the lane is linear)
                    for before in 0..1u32 << flips.len() {
                        let w = flips.iter().enumerate().fold(0u32, |w, (i, &b)| w | (before >> i & 1) << b);
                        let after = flips.iter().fold(w, |w, &b| w ^ 1 << b);
                        assert_ne!(lane(w.to_le_bytes()), lane(after.to_le_bytes()), "bits {flips:?} of {w:#x}");
                    }
                });
            }
        }
        // without AVX-512: the same sums
        let (spans, units) = ([&data[..1000], &data[1000..1016], &data[1016..1024]], |u: usize| [&data[24 * u..][..16], &data[24 * u + 16..][..8]]);
        let (h, mut g) = (unit(&spans), Sums::default());
        group(&mut g, (3..80).chain(90..95), units);
        paths.set(false, true);
        let mut g1 = Sums::default();
        group(&mut g1, (3..80).chain(90..95), units);
        paths.set(true, false);
        let (h2, mut g2) = (unit(&spans), Sums::default());
        group(&mut g2, (3..80).chain(90..95), units);
        paths.set(false, false);
        assert_eq!((h, g), (h2, g2), "without AVX-512");
        assert_eq!(g, g1, "without VNNI");
        // a stream: the k-th item unit k; stored sums shifted to their places agree
        let items = [5usize, 6, 7, 40, 41, 12];
        let mut st = Sums::default();
        stream(&mut st, items.iter().copied(), units);
        let mut want = Sums::default();
        for (k, &u) in items.iter().enumerate() {
            let mut one = Sums::default();
            one.add(u, unit(&units(u)));
            want.join(one.shifted(k as i64 - u as i64));
        }
        assert_eq!(st, want, "a stream");
        // units laid end to end in spans (`blocks`): what `group` gives for them, on every path
        let sizes = if cfg!(miri) { &[528usize, 64, 16][..] } else { &[512, 528, 64, 16, 640, 64 * RUN_VECS, 64 * RUN_VECS + 16, 2000] };
        for &size in sizes {
            let spans: Vec<&[u8]> = [3usize, 1, 0, if cfg!(miri) { CHUNK } else { 40 }, 7].iter().scan(0, |at, &n| {
                let span = &data[*at..][..n * size];
                *at += n * size + 64;
                Some(span)
            }).collect();
            let units: Vec<&[u8]> = spans.iter().flat_map(|s| s.chunks_exact(size)).collect();
            let mut want = Sums::default();
            group(&mut want, 9..9 + units.len(), |u| [units[u - 9]]);
            let got = [(false, false), (true, false), (false, true)].map(|(narrow, vnni)| {
                paths.set(narrow, vnni);
                let mut got = Sums::default();
                blocks(&mut got, 9, size, spans.iter().copied());
                got
            });
            paths.set(false, false);
            assert_eq!(got, [want; 3], "units of {size} bytes end to end");
        }
    }

    /// The damage the sums are made to catch, at random, in a group of rows laid out as a segment
    /// lays them out (records of a row's numbers then its codes, the ids after them), checked as a
    /// search checks them: `group` over the damaged bytes against the sums of the stored ones.
    /// Every 1-bit error, and 2-bit errors (anywhere; at bit 31 of two words; the same bit of the
    /// same place of two rows, up in one and down in the other, or both the same way), rows
    /// swapped and 4 KiB pages swapped: none may be missed; nor (with high probability: about one
    /// time in 2^30 for damage within a row) 3-bit and 4-bit errors and runs of 512 bytes and 4 KiB
    /// of random bytes.
    #[test]
    #[cfg_attr(miri, ignore = "hundreds of thousands of sums: sums_are_the_same_on_every_path_at_any_width reaches the same unsafe code")]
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
            let mut more = 0;
            for bits in [3, 4] {
                more += tally(&format!("{bits} bits anywhere"), 200_000 / scale, &mut |b, r| (0..bits).for_each(|_| { let x = r.below(8 * len); flip(b, x / 8, x % 8) }));
                // (all in one row, often in one word or two)
                more += tally(&format!("{bits} bits in a row"), 100_000 / scale, &mut |b, r| {
                    let (u, near) = (r.below(rows), r.below(2) == 0);
                    let base = r.below(stride);
                    for _ in 0..bits {
                        let at = if near { (base / 8 * 8 + r.below(8)).min(stride - 1) } else { r.below(stride) };
                        flip(b, u * stride + at, r.below(8));
                    }
                });
            }
            for run in [512, 4096] {
                if run < len {
                    more += tally(&format!("{run} random bytes"), 20_000 / scale, &mut |b, r| {
                        let at = r.below(len - run + 1);
                        b[at..at + run].iter_mut().for_each(|x| *x = r.next() as u8);
                    });
                }
            }
            assert_eq!(more, 0, "3-bit and 4-bit errors and random bytes caught");
        }
    }

    /// Two 4 KiB pages of a group of rows swapped (rows as `sums_catch_every_one_and_two_bit_error_and_swapped_rows`
    /// lays them out, 1,200 of them, 44 pages): every pair, none missed.
    #[test]
    #[cfg_attr(miri, ignore = "hundreds of thousands of sums: sums_are_the_same_on_every_path_at_any_width reaches the same unsafe code")]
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
    /// reencoder keep it: a segment without checks (PROVEN08) made again from its model is the
    /// same bytes, folded it is PROVEN08 again; one with checks of either kind (PROVEN09) made
    /// again is the same bytes, folded it keeps its kind. The model says the kind (a model of a segment
    /// with no checks is written as before, version 1).
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn folds_and_the_reencoder_keep_the_check_kind() {
        let (n, d) = (3000, 48);
        let rows = data(n, d, 21);
        let ids: Vec<u64> = (0..n as u64).map(|i| 50 + i).collect();
        for kind in [CheckKind::None, CheckKind::Crc, CheckKind::Sums] {
            let mut o = BuildOptions::default();
            (o.lists, o.sketch, o.checks, o.check_sums) = (30, Some(32), kind != CheckKind::None, kind == CheckKind::Sums);
            let built = words(&build(&rows, d, &ids, &o).unwrap());
            let magic: &[u8] = if kind == CheckKind::None { b"PROVEN08" } else { b"PROVEN09" };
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

    /// A segment of the format before (PROVEN06, PROVEN07: every level of a row in its record),
    /// as caches written before hold it, is read as it is: it answers as the same rows built now
    /// (PROVEN08, PROVEN09: the same records, and the first level again in sections of its own),
    /// bit for bit, exact or not, under a filter, with rows added; its stored checks are the new
    /// one's (a unit is the same bytes wherever it lies),
    /// its damage reported (`a_damaged_byte_in_the_format_before_is_reported`); resealed, it is
    /// the same bytes. Folded, or made again from its model, it is written in the new format, the
    /// same bytes as the new one's, its check kind kept.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn a_segment_of_the_format_before_is_read_and_folded_into_the_new() {
        let (n, built, d) = (5000, 4200, 160);
        let rows = data(n, d, 31);
        let ids: Vec<u64> = (0..n as u64).map(|i| 9 + 2 * i).collect();
        for (kind, copies) in [CheckKind::None, CheckKind::Crc, CheckKind::Sums].into_iter().flat_map(|k| [(k, 0.0), (k, 0.1)]) {
            let mut o = BuildOptions::default();
            (o.metric, o.copies, o.lists, o.sketch, o.checks, o.check_sums) = (Metric::Cosine, copies, 50, Some(32), kind != CheckKind::None, kind == CheckKind::Sums);
            let (old, new) = (words(&build::build_as(&rows[..built * d], d, &ids[..built], &o, Layout::Records).unwrap()), words(&build(&rows[..built * d], d, &ids[..built], &o).unwrap()));
            let magic: [&[u8]; 2] = if kind == CheckKind::None { [b"PROVEN06", b"PROVEN08"] } else { [b"PROVEN07", b"PROVEN09"] };
            assert!(view(&old)[..8] == *magic[0] && view(&new)[..8] == *magic[1], "{kind:?}");
            let (a, b) = (Segment::from_bytes(view(&old)).unwrap(), Segment::from_bytes(view(&new)).unwrap());
            assert!(a.check_kind() == kind && b.check_kind() == kind);
            // (before: every level in the records; now the same records, and the first level again
            // in sections of its own, row for row the same bytes)
            for s in [&a, &b] {
                assert!(s.levels.iter().all(|l| !l.dense_rows()) && s.first_level_past_sketches().is_empty() && s.records().unwrap().len() == built * s.levels[0].stride);
            }
            assert!(!a.first_twice() && b.first_twice() && a.levels[0].stride == b.levels[0].stride);
            let (f, r) = (&b.swept[0], &b.levels[0]);
            assert!((0..built).all(|p| f.row(p) == r.row(p) && bytes(f.num(p)) == bytes(r.num(p))), "{kind:?}: the first level's two places differ");
            assert!([&a, &b].iter().all(|s| s.read_by_row().len() == 3 + 2 * (s.levels.len() - 1) && s.read_by_row()[2].as_ptr() == s.records().unwrap().as_ptr()), "the ids, the copies' ids, the records, the copies' levels past the first");
            assert!(a.copies.ids.is_empty() == (copies == 0.0) && a.copies.levels.iter().all(|l| l.dense_rows()), "the copies keep a section a level");
            if let (Some(x), Some(y)) = (&a.checks, &b.checks) {
                let same = match (x.stored, y.stored) {
                    (Stored::Crc { lists, rows, copies }, Stored::Crc { lists: l, rows: r, copies: c }) => lists == l && rows == r && copies == c,
                    (Stored::Sums { lists, rows, copies }, Stored::Sums { lists: l, rows: r, copies: c }) => lists == l && rows == r && copies == c,
                    _ => false,
                };
                assert!(same && (0..SMALL).all(|i| i == HEAD || x.small[i] == y.small[i]), "{kind:?}: the stored checks differ");
            }
            // the same answers, bit for bit
            let encoded: Vec<crate::Encoded> = rows[built * d..].chunks_exact(d).map(|v| b.encode(v).unwrap()).collect();
            let added = |i: usize| {
                let e = &encoded[i];
                crate::Added { id: ids[built + i], list: e.list, norm: e.norm, codes: &e.codes, numbers: &e.numbers, sketch: &e.sketch, sketch_numbers: e.sketch_numbers }
            };
            let filter: Vec<u64> = (0..built.div_ceil(64)).map(|i| 0x3333_3333_3333_3333u64.rotate_left(i as u32)).collect();
            let key = |hits: Vec<crate::Hit>| hits.iter().map(|h| (h.id, h.lower.to_bits(), h.upper.to_bits())).collect::<Vec<_>>();
            let answers = |s: &Segment| {
                let extra = crate::Extra::new(s, n - built, added);
                let mut sc = Scratch::default();
                let mut out = Vec::new();
                for q in rows.chunks_exact(d).step_by(211) {
                    for (probes, tail) in [(0, 1.0), (3, 1.0), (12, 1.0), (3, 0.5), (12, 0.35)] {
                        for f in [None, Some(&filter[..])] {
                            out.push(key(s.search_also(q, 10, probes, Tolerance::default(), f, tail, &[(&extra, None)], &mut sc)));
                            assert!(sc.damage().is_none());
                        }
                    }
                }
                out
            };
            let want = answers(&b);
            assert!(want.iter().all(|h| !h.is_empty()));
            assert!(answers(&a) == want, "{kind:?}, copies {copies}: the format before answers otherwise");
            // resealed: the same bytes
            let mut again = old.clone();
            if kind != CheckKind::None {
                crate::reseal(view_mut(&mut again)).unwrap();
            }
            assert!(again == old, "{kind:?}: resealed, other bytes");
            // folded, or made again from its model: the new format, the new one's bytes
            let folded = |s: &Segment| {
                let fold = s.fold(None, &[]);
                let mut out = vec![0u64; fold.len().div_ceil(8)];
                fold.write(&mut view_mut(&mut out)[..fold.len()]).unwrap();
                view(&out)[..fold.len()].to_vec()
            };
            let fa = folded(&a);
            assert!(fa[..8] == *magic[1] && fa == folded(&b), "{kind:?}: folded, not the new format's bytes");
            struct Words(Vec<u64>, usize);
            impl AsMut<[u8]> for Words {
                fn as_mut(&mut self) -> &mut [u8] {
                    &mut view_mut(&mut self.0)[..self.1]
                }
            }
            if copies == 0.0 {
                // (a segment with copies has no model)
                let m = model_of(&a);
                let model = crate::Model::from_bytes(&view(&m)[..a.model_len()]).unwrap();
                assert!(model.check_kind() == kind);
                let input = Placed(&rows, d, a.ids.iter().map(|&id| ((id - 9) / 2) as usize).collect());
                let remade = model.reencode_to(a.ids, &input, |len| Ok(Words(vec![0u64; len.div_ceil(8)], len))).unwrap();
                assert!(view(&remade.0)[..remade.1] == view(&new)[..remade.1] && remade.1 <= view(&new).len(), "{kind:?}: made again from its model, not the new format's bytes");
            }
            // (with the rows added since: the same bytes as the new one's fold of them)
            let folded = |s: &Segment| {
                let extra = crate::Extra::new(s, n - built, added);
                let fold = s.fold(None, &[(&extra, None)]);
                let mut out = vec![0u64; fold.len().div_ceil(8)];
                fold.write(&mut view_mut(&mut out)[..fold.len()]).unwrap();
                (out, fold.len())
            };
            let (out, len) = folded(&a);
            assert!(view(&out)[..len] == view(&folded(&b).0)[..len], "{kind:?}: folded with rows added, not the new format's bytes");
            let f = Segment::from_bytes(&view(&out)[..len]).unwrap();
            assert!(view(&out)[..8] == *magic[1] && f.check_kind() == kind && f.rows() == n && f.first_twice());
            let mut sc = Scratch::default();
            for (i, q) in rows.chunks_exact(d).enumerate().step_by(397) {
                let hits = f.search(q, 3, 0, Tolerance::default(), None, &mut sc);
                assert!(sc.damage().is_none() && hits.iter().any(|h| h.id == ids[i]), "{kind:?}: the fold misses row {i}");
            }
        }
    }

    /// One level (16 coordinates) with sketches: in records, a record holding the one level, which
    /// is also the first, kept again in its own sections; the magic PROVEN09. It searches, folds
    /// as PROVEN09, and damage to a row's level, in its record or in the first level's sections, is
    /// reported by the search that reads it there (its id is part of the unit: the level is the
    /// last).
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn one_level_with_sketches_lies_in_both_places() {
        let (n, d) = (3000, 16);
        let rows = data(n, d, 5);
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = BuildOptions::default();
        (o.lists, o.sketch) = (20, Some(16));
        let built = words(&build(&rows, d, &ids, &o).unwrap());
        let seg = Segment::from_bytes(view(&built)).unwrap();
        assert!(view(&built)[..8] == *b"PROVEN09" && seg.levels.len() == 1 && seg.first_twice() && seg.sketch.is_some() && seg.records().is_some() && seg.first_level_past_sketches().is_empty());
        let q = &rows[77 * d..][..d];
        let mut sc = Scratch::default();
        for (probes, tail) in [(0, 1.0), (5, 0.5)] {
            let hits = seg.search_with(q, 3, probes, Tolerance::default(), None, Tail::from(tail), &mut sc);
            assert!(sc.damage().is_none() && hits.iter().any(|h| h.id == 77), "{probes} lists");
            assert!((probes > 0) == (sc.passed > 0), "the guess reads rows past their sketches");
        }
        let fold = seg.fold(None, &[]);
        let mut out = vec![0u64; fold.len().div_ceil(8)];
        fold.write(&mut view_mut(&mut out)[..fold.len()]).unwrap();
        let f = Segment::from_bytes(&view(&out)[..fold.len()]).unwrap();
        assert!(view(&out)[..8] == *b"PROVEN09" && f.first_twice());
        assert!(f.search(q, 3, 0, Tolerance::default(), None, &mut sc).iter().any(|h| h.id == 77) && sc.damage().is_none());
        let p = seg.ids.iter().position(|&id| id == 77).unwrap();
        for (place, probes) in [(seg.swept[0].row(p).as_ptr(), 0), (seg.levels[0].row(p).as_ptr(), 5)] {
            let mut damaged = built.clone();
            view_mut(&mut damaged)[at(view(&built), place) + 3] ^= 4;
            let bad = rebase(&seg, view(&built), view(&damaged));
            let hits = bad.search_with(q, 3, probes, Tolerance::default(), None, Tail::from(if probes == 0 { 1.0 } else { 0.5 }), &mut sc);
            assert!(hits.is_empty() && sc.damage() == Some(Damage::Row { row: p, level: 0, copy: false }), "{probes} lists: {:?}", sc.damage());
        }
    }

    /// Where the first level lies twice (PROVEN09), a search that reads lists whole (exact, at a
    /// share of 1, `within`) reads and checks its rows' first level in the first level's own
    /// sections, and bounds a row that goes past every level with that copy too: not with its
    /// record's, which it never reads, so damage there changes nothing it returns. (The bounds
    /// read the record's, which nothing had checked: a damaged byte there changed a row's bounds,
    /// or dropped it, and no damage was reported.) A search that reads the record's first level
    /// checks it there: the sparse filter, which reads rows one by one. Damaged: the query's own
    /// row's codes, its error and its half norm, and on one level its rho, which the bounds read
    /// as the last level's (one level of 16 of 32 coordinates: the rest uncoded, so rho counts);
    /// with several levels and with one, read checks of either kind. Every case is tried, and
    /// those that fail are listed together.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn a_sweep_bounds_its_rows_with_the_first_level_it_checked() {
        let mut wrong = Vec::new();
        for (d, levels, lists, sketch, sums) in [(160, vec![], 60, 32, false), (160, vec![], 60, 32, true), (32, vec![16], 20, 16, false), (32, vec![16], 20, 16, true)] {
            let n = 6000;
            let rows = data(n, d, 7);
            let ids: Vec<u64> = (0..n as u64).map(|i| 1000 + i).collect();
            let mut o = BuildOptions::default();
            (o.levels, o.lists, o.sketch, o.check_sums, o.copies) = (levels, lists, Some(sketch), sums, 0.1);
            let built = words(&build(&rows, d, &ids, &o).unwrap());
            let base = view(&built);
            let seg = Segment::from_bytes(base).unwrap();
            let nl = seg.levels.len();
            assert!(base[..8] == *b"PROVEN09" && seg.first_twice() && (d == 32) == (nl == 1) && (nl > 1 || seg.levels[0].hi < d), "{d} dimensions: {nl} levels");
            let p = 123;
            let query = &rows[(seg.ids[p] - 1000) as usize * d..][..d];
            let mut sc = Scratch::default();
            let near = seg.search(query, 5, 0, Tolerance::default(), None, &mut sc);
            assert!(near.iter().any(|h| h.id == seg.ids[p]) && sc.damage().is_none(), "{d} dimensions: {} hits, damage {:?}", near.len(), sc.damage());
            // (`within` as far as the nearest rows' upper bounds reach)
            let radius2 = near.iter().map(|h| h.upper).fold(0.0, f64::max);
            // (row p and one row in 50: sparse, read one by one from the records)
            let mut few = vec![0u64; n.div_ceil(64)];
            (0..n).filter(|&r| r == p || r % 50 == 7).for_each(|r| few[r / 64] |= 1 << (r % 64));
            type Search<'s> = &'s dyn Fn(&Segment, &mut Scratch) -> Vec<crate::Hit>;
            let searches: [(&str, Search); 4] = [
                ("exact", &|s: &Segment, sc: &mut Scratch| s.search(query, 5, 0, Tolerance::default(), None, sc)),
                ("15 lists at a share of 1", &|s: &Segment, sc: &mut Scratch| s.search_with(query, 5, 15, Tolerance::default(), None, Tail::from(1.0), sc)),
                ("within", &|s: &Segment, sc: &mut Scratch| s.within(query, radius2, Tolerance::default(), None, sc)),
                ("by row", &|s: &Segment, sc: &mut Scratch| s.search(query, 5, 0, Tolerance::default(), Some(&few), sc)),
            ];
            let clean: Vec<Vec<crate::Hit>> = searches
                .iter()
                .map(|(name, search)| {
                    let mut sc = Scratch::default();
                    let hits = search(&seg, &mut sc);
                    assert!(sc.damage().is_none() && hits.iter().any(|h| h.id == seg.ids[p]), "{d} dimensions, {name}");
                    hits
                })
                .collect();
            let (codes, numbers) = (at(base, seg.levels[0].row(p).as_ptr()), at(base, seg.levels[0].num(p)));
            let mut bytes = vec![("codes", codes + 3), ("error", numbers + 7), ("half norm", numbers + 15)];
            if nl == 1 {
                bytes.push(("rho", numbers + 11));
            }
            for (what, byte) in bytes {
                let mut damaged = built.clone();
                view_mut(&mut damaged)[byte] ^= 0x10;
                let bad = rebase(&seg, base, view(&damaged));
                for ((name, search), clean) in searches.iter().zip(&clean) {
                    let mut sc = Scratch::default();
                    let hits = search(&bad, &mut sc);
                    let right = if *name == "by row" { hits.is_empty() && sc.damage() == Some(Damage::Row { row: p, level: 0, copy: false }) } else { sc.damage().is_none() && hits == *clean };
                    if !right {
                        wrong.push(format!("{d} dimensions, sums {sums}, its record's {what}, {name}: damage {:?}, the answer {}", sc.damage(), if hits == *clean { "the same" } else { "changed" }));
                    }
                }
            }
        }
        assert!(wrong.is_empty(), "{} cases:\n{}", wrong.len(), wrong.join("\n"));
    }

    /// A buffer for a segment with read checks that is not aligned to 8: an error, never a panic.
    #[test]
    fn a_fold_into_an_unaligned_buffer_is_an_error() {
        let (n, d) = if cfg!(miri) { (24, 16) } else { (2000, 32) };
        let rows = data(n, d, 4);
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut o = BuildOptions::default();
        (o.lists, o.sketch) = if cfg!(miri) { (2, Some(16)) } else { (20, Some(32)) };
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

    /// `check_ids`: one damaged id names the ids section, of either kind; nothing else is its
    /// business (not the model, not a row), and the model's check does not read the ids. A
    /// segment without checks says nothing.
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
    fn check_ids_finds_a_damaged_id() {
        let (n, d) = (2000, 32);
        let rows = data(n, d, 9);
        let ids: Vec<u64> = (0..n as u64).map(|i| 7 * i + 3).collect();
        for kind in [CheckKind::None, CheckKind::Crc, CheckKind::Sums] {
            let mut o = BuildOptions::default();
            (o.lists, o.checks, o.check_sums) = (20, kind != CheckKind::None, kind == CheckKind::Sums);
            let built = words(&build(&rows, d, &ids, &o).unwrap());
            let base = view(&built);
            let seg = Segment::from_bytes(base).unwrap();
            assert_eq!(seg.check_ids(), None);
            let id_at = at(base, seg.ids().as_ptr()) + 8 * 1234 + 5;
            for (at, ids_hit) in [(id_at, true), (at(base, seg.levels[0].row(17).as_ptr()), false), (at(base, seg.mean.as_ptr()) + 2, false)] {
                let mut damaged = built.clone();
                view_mut(&mut damaged)[at] ^= 0x04;
                let seg = rebase(&seg, base, view(&damaged));
                let want = (ids_hit && kind != CheckKind::None).then_some(Damage::Section("ids"));
                assert_eq!(seg.check_ids(), want, "{kind:?}, byte {at}");
                if ids_hit {
                    assert_eq!(seg.check_model(), None, "{kind:?}: the model does not read the ids");
                }
            }
        }
    }

    /// `check_model`: what encoding reads, checked; damage to each part of it found, and nothing
    /// else read (a damaged row is not its business).
    #[test]
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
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
    #[cfg_attr(miri, ignore = "builds of thousands of rows: tests/miri.rs reaches the same unsafe code on small ones")]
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
        let most = if cfg!(miri) { 3 * 8192 + 80 } else { 100_000u32 };
        let data: Vec<u8> = (0..most).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
        // (with and without the folding path, from any byte: lengths about each step of each path)
        let paths = Paths::hold();
        for narrow in [false, true] {
            paths.set(narrow, false);
            let lens = [0, 1, 7, 8, 9, 63, 64, 65, 255, 256, 257, 319, 320, 321, 511, 512, 513, 575, 576, 767, 768, 769, 1023, 1024, 1025, 3 * 8192 - 1, 3 * 8192, 3 * 8192 + 777, 99_990];
            // (under Miri a length on each side of each path's steps, from two addresses, and one
            // that reaches the long runs)
            #[cfg(miri)]
            let (lens, more) = ([0, 1, 9, 64, 255, 256, 257, 321, 513, 767, 768, 1025].into_iter().chain((!narrow).then_some(3 * 8192 + 9)), 0..0);
            #[cfg(not(miri))]
            let more = 1000..1400;
            for len in lens.into_iter().chain(more) {
                for start in if cfg!(miri) { &[0, 3][..] } else { &[0, 1, 3, 8] }.iter().copied() {
                    let data = &data[start..start + len];
                    let want = !soft(!0, data);
                    assert_eq!(crc(&[data]), want, "{len} bytes from {start}, narrow {narrow}");
                    // in pieces anywhere
                    let cut = len / 3;
                    assert_eq!(crc(&[&data[..cut], &data[cut..]]), want, "{len} bytes in two, narrow {narrow}");
                }
            }
            // a register that is not all ones, and runs of ones and zeros
            for fill in [0u8, 0xff] {
                let same = vec![fill; if cfg!(miri) { 800 } else { 4096 }];
                assert_eq!(update(0x1234_5678, &same), soft(0x1234_5678, &same), "fill {fill}, narrow {narrow}");
            }
        }
    }
}
