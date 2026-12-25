# calipers

A nearest-neighbour search kernel whose answers come with bounds: every row it returns carries a
lower and an upper bound on its true distance, and a search of every list returns a set that
provably holds the true top k. It is built to be hosted: it holds no files, locks or vectors, and
reads a segment from bytes the host owns. [`pg_calipers`](https://github.com/devanshuDesai/pg_proven)
hosts it as a Postgres index access method for pgvector columns. Measurements against pgvector
HNSW, VectorChord, PRISM and pgvectorscale, and what it does worse, are in the benchmark repository's [`research/vec/REPORT.md`](https://github.com/devanshuDesai/open-search-bench/blob/main/research/vec/REPORT.md).

This crate was named `proven` until December 2026. Segments still begin with the format marks of that time (`PROVEN04` to
`PROVEN10`), so the two names read and write the same bytes.

## How it works

A segment keeps no vectors. For each row it keeps int8 codes of the vector's coordinates in a PCA
basis, split into levels (128 coordinates, then 128, 256, ...), and four numbers per level: the
sum of the code's absolute values, the norm of what the code got wrong, the norm of the coordinates
later levels cover, and half the squared norm of the row less the mean. Rows are grouped into short
lists by k-means (one list for about every 64 rows), and the lists' centres are kept as int8 codes
too, so ranking the lists for a query is the same sweep as reading rows.

For a query, those numbers bound a row's true distance from both sides after any number of levels:

- the part of the inner product the read levels account for is an integer dot product, exact once
  the rounding of the query's weights is allowed for;
- what each code got wrong can change it by at most (the query's norm in that level) x (the stored
  error norm), by Cauchy-Schwarz;
- the unread levels can change it by at most (the query's norm there) x (the stored tail norm);
- the basis is stored in float32 and is not exactly orthonormal: how far off it is was measured at
  build and is charged too;
- trailing coordinates that together hold under 0.6% of the data's variance are not coded at all
  (the last 256 of Cohere's 768): a row keeps their length, a query is not rotated into them, and
  their part of the inner product is bounded by the two lengths;
- a level past the first may keep 4-bit codes (`BuildOptions::bits`: two coordinates a byte, -7 to
  7 on a step of 2.6 standard deviations over 7). What such a code gets wrong is larger, and it is
  in the stored error norm like any other, so the bounds are wider and still bounds. On Cohere's
  1M rows, levels of 128, 192 and 192 coordinates with the last at 4 bits take a row from 608
  bytes to 512, with the same recall at every number of lists read and the same time to within
  the measurement's noise (about 5%). The search hands the host 6% more rows when it guesses
  (15.4 against 14.5 at 2,048 lists) and 18% more when it proves (26.7 against 22.7), of which a
  host that reads them nearest first and stops at the k-th scores 8% more (16.3 against 15.1),
  over 1,000 queries; on 10M rows the segment would be about 1 GB smaller. It is not the
  default: a build without `bits` writes the segment it wrote before, byte for byte (format
  PROVEN04), and one with a 4-bit level writes PROVEN05, which earlier versions refuse.

A search scores the first level of every row of a list in one pass (16 int8 products per NEON
instruction), drops each row whose lower bound is already above the k-th smallest upper bound seen,
reads deeper levels only for the rest, and returns the rows it could not drop, nearest lower bound
first. On Cohere's 768-dimension embeddings 96% of rows are dropped after the first 128 bytes and
about 17 rows are returned for k = 10. The nearest lists are visited first so the k-th bound
tightens early; the rest are read in the order they are stored. Searching every list makes the
returned set contain the true top k. Searching only the nearest lists is the approximate mode: it
has already given up the rows in the other lists, so within the lists it reads it drops a row once
the unread part, weighed at less than its worst case, cannot bring the row into the result. The
sketch weighs it at `tail` (`calipers.tail`, default 0.5) and the levels at halfway from `tail` to 1
(0.75 at the default); `tail = 1` proves. Where a list's centre has coordinates past a level and
points there along the query's part (a cosine of 0.35 or more), the level weighs the unread part
of that list's rows at sqrt(cos^2 + share^2) of its worst case, 1 at most. Only the lists nearest
the query are asked, nearest first, until 8 in a row do not lean. In tight clusters the unread
parts of a query and its neighbours point the same way, and a fixed share dismissed most
neighbours at any number of lists short of all of them (recall 0.35 at 16 to 64 of 312 lists on
20,000 rows in 40 clusters); weighed this way the search finds what a proof of the same lists
finds there. It falls short where k-means puts two clusters in one list: that list's centre
leans toward neither, and its rows keep the plain share (at 8 of 40 lists on those rows, 780
neighbours of 1,000 against the proof's 977; 221 without leaning). It leans only where the centres keep every coded
coordinate, rows of 128 or fewer: on Cohere's embeddings (768, or 384 coded) it found nothing
more, and nothing is weighed there. It hands back the rows whose
bounds, narrowed around their centre, still overlap the k-th row's: narrowed to `hedge` of their
width (`calipers.hedge`, default 0.4), or to two standard deviations of what the row's codes got
wrong if that is more. The
bounds charge that error at its worst; in hundreds of dimensions it comes to a small share of that
(two deviations are a twentieth of the width on Cohere's embeddings), in a few dimensions, or with
one coordinate far wider than the rest, to most of it, and a fixed share would stall recall short
of a proof however many lists were read (at 0.857 on 6,000 rows of rank 3 in 16 dimensions with a
quarter). Both `tail` and `hedge` go toward 1 with the cube of the share of the lists read, so
that each list added brings the search nearer the proof and a search of every list proves. The
rows it returns still carry true bounds; what the shortcut costs in rows found is part of what
`calipers.recall` was measured with.

The approximate mode also reads less per row. Beside its codes every row keeps a sketch: one sign
bit for each of its leading coordinates, taken about its list's centre, and four 16-bit numbers.
The build takes as many coordinates as leave at most 18% of the data's variance past them: 192 on
Cohere's 768-dimension embeddings (32 bytes a row against the first level's 144), 384 on OpenAI's
1,536. Sixteen rows' sketches form a block, laid out so that one table lookup instruction scores
four coordinates for all sixteen (the layout of Faiss's FastScan and of RaBitQ's scan). The
sketch gives an estimate of the row's distance, not a bound, with a known standard deviation; a
row is dismissed when the estimate plus two standard deviations of what it can be wrong by cannot
reach the result, and only the rest (about 2% of the rows) have their first level read. A search that has to prove its
answer never reads the sketches. On 1M rows, where the scan waits for memory, this takes a third
to a half off the time at unchanged recall.

A query whose neighbours are all far lets many more rows past their sketches: on Cohere's 10M rows
at 256 lists a tenth of the queries let through 15 times as many as the median one and took four
times as long. So a search that guesses reads the first level of at most about a share of the
rows it sweeps, per row asked for (2.5% of the nearest lists' rows and 0.45% of the rest's, never
fewer than 50 rows a round, and as many for k below 10 as for 10), and once more pass than that,
only the rows their sketches allow most. On Cohere's 10M and 1M rows it finds every neighbour it
found without the share, at 32 to 2,048 lists, and on 10M rows the slowest twentieth of queries
takes 40-50% less time. That ranking only means something where the levels set apart most of the
rows the sketches let through; where the bounds are wide for every row (heavy tails, clusters of
very different sizes), most of them go past every level, and once more than half have, a search
reads all the rows its sketches let through. Without that, 200,000 rows of Student's t in 32
dimensions found 0.950 of the neighbours at 128 lists instead of 0.995. It is judged on at least
the 50 rows per row asked for that a round may read whatever its share, not on the first few,
which the loose bar of a search's start lets past every level far more often: on Cohere's 10M rows
up to 65% of them at k = 100, against at most 29% of the 5,000 that are judged.

Stored norms are rounded up or down as their use needs. The build rotates in float64 against the
basis as stored; a query is rotated in float32, and what that rounding can do is bounded and
charged, as is the float32 arithmetic of the scan (1e-5 of the largest term, counted at 3e-6 to 4e-6). The bounds need ordinary magnitudes: a build refuses data whose spread is
outside 1e-12..1e12, and a query too far away gets every row back with no bound. There is no
written proof beyond the comments in `src/scan.rs`; `tests/exact.rs` checks against brute force
that every returned bound contains the true distance, that scoring the returned rows gives exactly
the true top k, that a host reading on with a larger k is never handed a value above a row's
distance, and that a search by radius returns every row inside it.

## The kernel's API

```rust
use calipers::{build, BuildOptions, Metric, Scratch, Segment, Tolerance};

let mut o = BuildOptions::default();
o.metric = Metric::Cosine;
let bytes = build(&vectors, dim, &ids, &o)?;          // the bytes the host stores (or build_to, into the host's own buffer)
let seg = Segment::from_bytes(&bytes_aligned_to_8)?;  // a view; reads nothing but the header
let hits = seg.search(&query, 10, 0, Tolerance::default(), None, &mut Scratch::default());
// hits: every row that may be among the 10 nearest, as (id, lower, upper) on the squared distance
```

The kernel holds no files, locks or vectors. `search` takes the number of lists to visit (0: all),
what the host's own distance arithmetic can be off by, and optionally a bit per row to restrict
the search to. `search_with` adds the weight given to a row's unread part (1.0 proves), and
`within(query, radius2, ..)` returns every row that may lie inside a radius. Rows added later go
through `encode` (codes, numbers, sketch and list, as the build gives a row), are read by
`search_also` beside the segment's in batches (`Extra`), and are folded into a new segment with
the same basis and lists by `fold`, which can leave rows out.

## The lab

`lab/` is the kernel's harness on a prepared dataset (`base.f32`, `queries.f32`, `gt.i32`,
`meta.json`, as the benchmark repository's `lab/vec/prepare.py` writes them): `caliperslab` builds a
segment, searches it at a ladder of list counts and scores recall against the ground truth;
`buildmem` measures a build's memory. Built with `--features pages`, `caliperslab --pages FILE`
writes the 8 KiB pages each query read (the kernel's `pages` feature, which costs nothing when
off).

```bash
cd lab && cargo build --release
target/release/caliperslab <dataset dir> --cosine --probes 0,64,256 --tail 0.5 --nq 500 --passes 3
```

## Checking the unsafe code

The kernels are `unsafe` code: SIMD loads through pointers, over bytes a host hands in. `./miri.sh`
runs small tests of it (`tests/miri.rs`, and the kernels' unit tests at small sizes) under
[Miri](https://github.com/rust-lang/miri), for each set of CPU features there are kernels for: `base`
(plain x86-64), `avx2`, `avx512`, `neon` and `dot` (aarch64 without and with `dotprod`). It needs a
nightly toolchain with Miri, no ARM or AVX-512 machine, and one to three hours a configuration.

```bash
rustup toolchain install nightly --component miri,rust-src
./miri.sh base neon                 # or none: all five
STACKED=1 ./miri.sh avx2            # Stacked Borrows instead of Tree Borrows
```

What it does not see: rayon and faer, which `src/miri.rs` stands in for under Miri (on one thread, so
no data race is looked for); the instructions Miri does not know, given by that file on registers
alone (four of AVX-512, and `sdot`; the ARM prefetches are left out); and the tests that build
thousands of rows, which are marked as ignored under Miri and run in `cargo test`. AddressSanitizer
covers those, on the kernels of the machine it runs on:

```bash
RUSTFLAGS="-Zsanitizer=address -C target-cpu=native" CARGO_PROFILE_RELEASE_LTO=false \
CARGO_PROFILE_RELEASE_DEBUG_ASSERTIONS=true ASAN_OPTIONS=detect_leaks=0 \
cargo +nightly test --release --target x86_64-unknown-linux-gnu --tests
```

`.github/workflows/checks.yml` runs both on each pull request that changes the code, and the tests on x86-64 and ARM.

## Not yet

- Checksums on the segment.
- On x86-64 the kernels (sketches with SSSE3, AVX2 or AVX-512; int8 and 4-bit levels with AVX2 or
  AVX-512 VNNI) are picked at run time and have been timed on one 4-core AVX-512 machine only. On
  ARM a 4-bit level is read by the plain loop.
- Inner product, half-precision and sparse vectors.
- A build keeps about 170 bytes a row of working data (the rows' leading coordinates as int8, their
  lists and places) and some 200 MB of buffers in memory; the vectors and the segment can be maps
  of files (`build_to`).
- Rows added after the build and not yet folded, and second copies, have no sketches: they are read
  at the first level.

## License

MIT OR Apache-2.0.
