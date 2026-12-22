//! Folding rows added after the build into a segment of their own: the same basis, steps, centres
//! and lists, with each list's rows followed by the rows added to it. Nothing is encoded again, so
//! the new segment bounds every row exactly as the old one and the added rows did; the added rows
//! gain what only a segment gives them (sketches, and one store to read).

use crate::build::{bytes_of, first_at, layout, row_at, Layout};
use crate::scan::Extra;
use crate::{Segment, FIXED};

/// Where a row of a folded segment came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Row r of the old segment (in its row order, as `ids()` and `include` bits are).
    Built(usize),
    /// The added rows of batch `b` (as passed to `fold`), in the order they were given to `Extra::new`.
    Added(usize, usize),
}

/// A folded segment, planned: its length, where each of its rows comes from, and `write`.
pub struct Fold<'s> {
    seg: &'s Segment<'s>,
    added: Vec<&'s Extra>,
    rows: Vec<(u32, u32)>, // per new row, in order: (0, old row) or (1 + batch, place in the batch)
    off: Vec<u64>,
    sk_off: Vec<u64>,
    words: Vec<u64>,
    len: usize,
    /// The int16 copy of the basis's section, where the segment keeps one (`MAGIC_10`).
    short: Option<Vec<u8>>,
}

impl<'s> Segment<'s> {
    /// Plans the segment that holds this one's rows whose `keep` bit is set (all if `None`) and the
    /// added rows of each batch whose bit is set: per list, the old rows in their order, then each
    /// batch's in theirs. Second copies are not carried over.
    pub fn fold(&'s self, keep: Option<&[u64]>, added: &[(&'s Extra, Option<&[u64]>)]) -> Fold<'s> {
        let lists = self.lists();
        let has = |bits: Option<&[u64]>, r: usize| bits.is_none_or(|b| b[r / 64] >> (r % 64) & 1 == 1);
        let mut rows = Vec::new();
        let mut off = vec![0u64; lists + 1];
        for l in 0..lists {
            rows.extend((self.off[l]..self.off[l + 1]).map(|r| r as usize).filter(|&r| has(keep, r)).map(|r| (0, r as u32)));
            for (b, &(extra, bits)) in added.iter().enumerate() {
                assert_eq!(extra.off.len(), lists + 1, "added rows of this segment");
                rows.extend((extra.off[l]..extra.off[l + 1]).map(|r| r as usize).filter(|&r| has(bits, r)).map(|r| (1 + b as u32, r as u32)));
            }
            off[l + 1] = rows.len() as u64;
        }
        let sk = self.sketch.as_ref().map_or(0, |s| s.dims);
        let mut sk_off = vec![0u64; lists + 1];
        (0..lists).for_each(|l| sk_off[l + 1] = sk_off[l] + if sk > 0 { (off[l + 1] - off[l]).div_ceil(16) } else { 0 });
        let widths: Vec<usize> = self.levels.iter().map(|l| l.hi - l.lo).collect();
        let bits: Vec<usize> = self.levels.iter().map(|l| l.bits).collect();
        let dp = widths.iter().sum::<usize>() as u64;
        let head = [0, rows.len() as u64, self.d as u64, dp, lists as u64, self.cd as u64, widths.len() as u64, self.metric as u64];
        // (rows in records where there are sketches, the first level again in sections of its own,
        // as the build lays them out: a segment of the format before, without them, is folded into
        // this one; read checks of the segment's kind, so a fold keeps its format: PROVEN08 stays
        // PROVEN08)
        let laid = if sk > 0 { Layout::FirstTwice } else { Layout::Sections };
        // (the int16 copy of the basis where the segment keeps one: copied where it matches its
        // checksum, else made again from the basis, so that damage there is not sealed over)
        let short = self.short.as_ref().and_then(|s| {
            let sound = self.checks.as_ref().is_some_and(|c| crate::check::crc(&[s.raw]) as u64 == c.small[crate::check::SHORT_BASIS]) && s.sane();
            if sound { Some(s.raw.to_vec()) } else { crate::scan::ShortMade::of(self.basis, self.d).map(|m| m.section()) }
        });
        let (words, len) = layout(head, &widths, &bits, rows.len(), 0, sk_off[lists] as usize * (2 * sk + 128), laid, self.check_kind(), short.is_some());
        Fold { seg: self, added: added.iter().map(|a| a.0).collect(), rows, off, sk_off, words, len, short }
    }
}

impl Fold<'_> {
    /// The new segment's length in bytes.
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
    /// Its rows: how many, and where row i (in its row order) came from.
    pub fn rows(&self) -> usize {
        self.rows.len()
    }
    /// As `Segment::off`, for the segment planned: its rows of list i at places off[i]..off[i + 1].
    pub fn off(&self) -> &[u64] {
        &self.off
    }
    pub fn source(&self, i: usize) -> Source {
        match self.rows[i] {
            (0, r) => Source::Built(r as usize),
            (b, p) => Source::Added(b as usize - 1, self.added[b as usize - 1].given(p as usize)),
        }
    }

    /// The read checks the new segment keeps: the old one's (`Segment::check_kind`).
    pub fn check_kind(&self) -> crate::CheckKind {
        self.seg.check_kind()
    }

    /// Writes the segment into `out`, which is `len()` bytes, zeroed. Where the segment keeps read
    /// checks (`check_kind`), `out` must be aligned to 8 bytes, as they are made from a view of it:
    /// an error (of kind `InvalidInput`) otherwise, with nothing written. Rows added since that
    /// were read from bytes (`Extra::from_bytes`) are checked against their read checks as they
    /// are copied (every row at every level, and the sketches and their numbers whole first): on
    /// a mismatch, an error of kind `InvalidData` that names it (`Damage::Added`,
    /// `Damage::AddedSection`, with the batch), and `out` holds part of a segment, to be thrown
    /// away.
    pub fn write(&self, out: &mut [u8]) -> std::io::Result<()> {
        self.write_with(out, || {})
    }

    /// `write`, calling `every` after each 8,192 rows written (and each 8,192 sketch lanes): a
    /// host that must answer a cancel or a termination in time checks for it there. If `every`
    /// does not return (it unwinds), `out` holds part of a segment, to be thrown away.
    pub fn write_with(&self, out: &mut [u8], every: impl FnMut()) -> std::io::Result<()> {
        self.write_on(out, every, |last| last())
    }

    /// `write_with`, with its last step given to `run`. That step makes the new segment's read
    /// checks, and shares the work between the threads of the rayon pool it runs in: called
    /// outside a pool, rayon's global one, which this process then keeps. A host that must choose
    /// its threads (how many, or with the signals its own thread handles blocked in them) runs the
    /// step in a pool of its own: `|last| pool.install(last)`. `run` is not called for a segment
    /// that keeps no read checks. It must call the step and return what the step returns: without
    /// it, `out` holds no segment a search can read.
    pub fn write_on(
        &self,
        out: &mut [u8],
        mut every: impl FnMut(),
        run: impl FnOnce(Box<dyn FnOnce() -> std::io::Result<()> + Send + '_>) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        const EVERY: usize = 1 << 13;
        assert_eq!(out.len(), self.len, "the planned length");
        if crate::checked_magic(self.words[0]) && out.as_ptr() as usize % 8 != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "a segment with read checks is written to a buffer aligned to 8 bytes (its checks are made from a view of it)"));
        }
        let (seg, nl, lists) = (self.seg, self.seg.levels.len(), self.seg.lists());
        let start = |section: usize| self.words[FIXED + 2 * section] as usize;
        let (copies_at, sketch_at) = (7 + 2 * nl, 10 + 4 * nl);
        let small: [&[u8]; 6] = [bytes_of(seg.mean), bytes_of(seg.basis), bytes_of(seg.step), bytes_of(seg.cent.codes), bytes_of(seg.cent.meta), bytes_of(&self.off)];
        for (i, b) in small.iter().enumerate() {
            out[start(i)..][..b.len()].copy_from_slice(b);
        }
        out[start(copies_at)..][..8 * (lists + 1)].copy_from_slice(bytes_of(&vec![0u64; lists + 1]));
        out[start(sketch_at)..][..8 * (lists + 1)].copy_from_slice(bytes_of(&self.sk_off));
        if let (Some(at), Some(b)) = (crate::build::short_at(&self.words), &self.short) {
            out[at..][..b.len()].copy_from_slice(b);
        }
        let bmax = self.added.iter().fold(seg.bmax, |m, e| m.max(e.bmax));
        let damaged = |d: crate::Damage| std::io::Error::new(std::io::ErrorKind::InvalidData, d.to_string());
        if seg.sketch.is_some() {
            for (b, e) in self.added.iter().enumerate() {
                e.check_section(crate::scan::SLOT_SKETCH, b).and_then(|()| e.check_section(crate::scan::SLOT_SKETCH_NUMBERS, b)).map_err(damaged)?;
            }
        }
        let added_levels: Vec<Vec<crate::Level>> = self.added.iter().map(|e| if e.checks.is_some() { e.levels(seg) } else { Vec::new() }).collect();
        for (p, &(b, r)) in self.rows.iter().enumerate() {
            if p % EVERY == EVERY - 1 {
                every();
            }
            let r = r as usize;
            let id = if b == 0 { seg.ids[r] } else { self.added[b as usize - 1].ids[r] };
            out[start(6) + 8 * p..][..8].copy_from_slice(&id.to_ne_bytes());
            for (li, l) in seg.levels.iter().enumerate() {
                let w = l.bytes(); // (packed as the segment packs them, the added rows' too)
                let (codes, meta) = if b == 0 {
                    (l.row(r), *l.num(r))
                } else {
                    let (e, levels) = (self.added[b as usize - 1], &added_levels[b as usize - 1]);
                    if !levels.is_empty() {
                        e.check_row(levels, li, r, b as usize - 1).map_err(damaged)?;
                    }
                    (&e.codes[li][r * w..][..w], e.meta[li][r])
                };
                for (codes_at, numbers_at) in std::iter::once(row_at(&self.words, li, p)).chain(first_at(&self.words, li, p)) {
                    out[codes_at..][..w].copy_from_slice(bytes_of(codes));
                    out[numbers_at..][..16].copy_from_slice(bytes_of(&meta));
                }
            }
        }
        let mut units = [0f64; 4];
        if let Some(s) = &seg.sketch {
            // The sketches: the old rows' as their blocks hold them, the added rows' as encoded; the
            // numbers in units for the largest of them all (as the build sets them; eps and rho,
            // which only widen an allowance, round up).
            let (dims, block_bytes) = (s.dims, s.block_bytes());
            let lane = |list: usize, at: usize| (s.off[list] as usize + at / 16) * block_bytes;
            let old_numbers = |r: usize| -> [f64; 4] {
                let list = seg.off.partition_point(|&o| o as usize <= r) - 1;
                let (block, i) = (lane(list, r - seg.off[list] as usize), (r - seg.off[list] as usize) % 16);
                std::array::from_fn(|k| {
                    let raw = u16::from_ne_bytes([s.blocks[block + 2 * dims + 32 * k + 2 * i], s.blocks[block + 2 * dims + 32 * k + 2 * i + 1]]);
                    (if k == 1 { raw as i16 as f64 } else { raw as f64 }) * s.units[k] as f64
                })
            };
            let numbers: Vec<[f64; 4]> = self.rows.iter().map(|&(b, r)| if b == 0 { old_numbers(r as usize) } else { self.added[b as usize - 1].sketch_numbers[r as usize].map(|x| x as f64) }).collect();
            let top = |k: usize| numbers.iter().fold(0f64, |m, v| m.max(v[k].abs())).max(f32::MIN_POSITIVE as f64);
            units = [top(0) / 65535.0, top(1) / 32767.0, top(2) / 65535.0, top(3) / 65535.0];
            let (blocks, mut lanes) = (start(sketch_at + 1), 0usize);
            for l in 0..lists {
                let len = (self.off[l + 1] - self.off[l]) as usize;
                for at in 0..len.div_ceil(16) * 16 {
                    lanes += 1;
                    if lanes % EVERY == 0 {
                        every();
                    }
                    let block = blocks + (self.sk_off[l] as usize + at / 16) * block_bytes;
                    let raw = if at < len {
                        let p = self.off[l] as usize + at;
                        let (b, r) = (self.rows[p].0, self.rows[p].1 as usize);
                        for v in 0..dims / 8 {
                            out[block + 16 * v + at % 16] = if b == 0 {
                                let i = r - seg.off[l] as usize;
                                s.blocks[lane(l, i) + 16 * v + i % 16]
                            } else {
                                self.added[b as usize - 1].sketch[r * (dims / 8) + v]
                            };
                        }
                        let v = numbers[p];
                        let unit = |k: usize| v[k] / units[k];
                        [unit(0).round() as u16, unit(1).round() as i16 as u16, unit(2).ceil() as u16, unit(3).ceil() as u16]
                    } else {
                        [0, i16::MIN as u16, 0, 0] // a lane past the list's last row
                    };
                    (0..4).for_each(|k| out[block + 2 * dims + 32 * k + 2 * (at % 16)..][..2].copy_from_slice(&raw[k].to_ne_bytes()));
                }
            }
        }
        let mut words = self.words.clone();
        (words[16], words[17], words[18], words[19]) = (seg.kappa.to_bits(), bmax.to_bits(), 0, seg.sketch.as_ref().map_or(0, |s| s.dims as u64));
        (0..4).for_each(|k| words[20 + k] = units[k].to_bits());
        out[..8 * words.len()].copy_from_slice(bytes_of(&words));
        if crate::checks_at(out) {
            // ponytail: the rows copied from the old segment are not checked as they are read here,
            // so bytes damaged there would be sealed with fresh checksums; check them first.
            let kind = seg.check_kind();
            run(Box::new(move || crate::check::seal(out, kind)))?;
        }
        Ok(())
    }
}
