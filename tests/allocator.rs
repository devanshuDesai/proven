//! Under an allocator that gives bytes no more alignment than they ask for (none), as Rust allows
//! and as Miri's does: `build` returns a segment whatever address its bytes get. (glibc's malloc
//! aligns everything to 16, so no other test sees this.)

use calipers::{build, BuildOptions, Metric, Scratch, Segment, Tolerance};
use std::alloc::{GlobalAlloc, Layout, System};

/// The system's allocator, but anything with an alignment of 1 starts one byte past a multiple of 16.
struct OneOff;

// SAFETY: every block is one of `System`'s of 16 bytes more, aligned to 16; one with an alignment
// of 1 is handed out one byte in, and given back from where it started.
unsafe impl GlobalAlloc for OneOff {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        self.alloc_zeroed(l)
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if l.align() > 1 {
            return System.alloc_zeroed(l);
        }
        let p = System.alloc_zeroed(Layout::from_size_align_unchecked(l.size() + 16, 16));
        if p.is_null() { p } else { p.add(1) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if l.align() > 1 {
            return System.dealloc(p, l);
        }
        System.dealloc(p.sub(1), Layout::from_size_align_unchecked(l.size() + 16, 16))
    }
}

#[global_allocator]
static ONE_OFF: OneOff = OneOff;

#[test]
fn a_build_does_not_need_its_bytes_aligned() {
    let (n, d) = (60usize, 8usize);
    let mut x = 7u64;
    let rows: Vec<f32> = (0..n * d)
        .map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (x >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect();
    let ids: Vec<u64> = (0..n as u64).collect();
    let mut o = BuildOptions::default();
    (o.metric, o.lists) = (Metric::L2, 3);
    assert!(o.checks, "a segment with read checks, which are made from a view of it");
    let bytes = build(&rows, d, &ids, &o).unwrap();
    assert_eq!(bytes.as_ptr() as usize % 8, 1, "the allocator is this file's");
    // ... and the segment is whole: every row finds itself
    let mut words = vec![0u64; bytes.len().div_ceil(8)];
    words.iter_mut().zip(bytes.chunks(8)).for_each(|(w, b)| *w = u64::from_ne_bytes(std::array::from_fn(|i| b.get(i).copied().unwrap_or(0))));
    // SAFETY: the words' bytes.
    let seg = Segment::from_bytes(unsafe { std::slice::from_raw_parts(words.as_ptr().cast::<u8>(), bytes.len()) }).unwrap();
    let mut scratch = Scratch::default();
    for (row, &id) in rows.chunks_exact(d).zip(&ids) {
        let hits = seg.search(row, 1, 0, Tolerance::default(), None, &mut scratch);
        assert!(scratch.damage().is_none() && hits.iter().any(|h| h.id == id), "row {id}");
    }
}
