# proven

A nearest-neighbour search kernel whose answers come with bounds, and `pg_proven`, a Postgres index
access method on it for pgvector columns. With the default settings an index scan is meant to
return the rows `ORDER BY embedding <-> $1 LIMIT k` returns without an index, and did on every
query tested, much faster than the sequential scan; a setting trades some of them for speed. (NULL
vectors and, under cosine, zero vectors are not indexed, so a LIMIT larger than the indexed rows
returns fewer; rows at equal distance may come back in another order.) Measurements, and what it does worse
than other indexes, are in [`research/vec/REPORT.md`](../research/vec/REPORT.md).

```sql
CREATE EXTENSION vector;
CREATE EXTENSION pg_proven;
CREATE INDEX ON items USING proven (embedding vector_cosine_ops, tenant_id, created_day);

SELECT id FROM items ORDER BY embedding <=> $1 LIMIT 10;                     -- exact
SELECT id FROM items WHERE tenant_id = 7 ORDER BY embedding <=> $1 LIMIT 10; -- exact, filtered in the index
SET proven.recall = 0.95;   -- about 95% of the true nearest, faster
SET proven.probes = 128;    -- or name the number of lists to search (there is one for every 64 rows)
SET proven.k = 100;         -- rows a scan prepares for (default 0: the query's LIMIT, or 10 if the planner saw none)

-- Rows that hold sets of vectors, and queries over named vectors in TIN's words:
CREATE INDEX ON photos USING proven (faces vector_set_cosine_ops);             -- faces vector(512)[]
SELECT id FROM photos WHERE faces ==> vquery('"Person A" AND "Person B"', 'people', 0.4);
SELECT id FROM photos WHERE faces ==> vquery('ann AND NOT bob', ARRAY['ann', 'bob'], ARRAY[$1, $2], 0.4);
SELECT id FROM photos ORDER BY faces <=> $1 LIMIT 10;                          -- by each photo's nearest face
```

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
  their part of the inner product is bounded by the two lengths.

A search scores the first level of every row of a list in one pass (16 int8 products per NEON
instruction), drops each row whose lower bound is already above the k-th smallest upper bound seen,
reads deeper levels only for the rest, and returns the rows it could not drop, nearest lower bound
first. On Cohere's 768-dimension embeddings 96% of rows are dropped after the first 128 bytes and
about 17 rows are returned for k = 10. The nearest lists are visited first so the k-th bound
tightens early; the rest are read in the order they are stored. Searching every list makes the
returned set contain the true top k. Searching only the nearest lists is the approximate mode: it
has already given up the rows in the other lists, so within the lists it reads it drops a row once
the unread part, weighed at half its worst case (`proven.tail`), cannot bring the row into the
result. The rows it returns still carry true bounds; what the shortcut costs in rows found is part
of what `proven.recall` was measured with.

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

Stored norms are rounded up or down as their use needs. The build rotates in float64 against the
basis as stored; a query is rotated in float32, and what that rounding can do is bounded and
charged, as is the float32 arithmetic of the scan (1e-5 of the largest term, counted at 3e-6 to 4e-6). The bounds need ordinary magnitudes: a build refuses data whose spread is
outside 1e-12..1e12, and a query too far away gets every row back with no bound. There is no
written proof beyond the comments in `src/scan.rs`; `tests/exact.rs` checks against brute force
that every returned bound contains the true distance, that scoring the returned rows gives exactly
the true top k, that a host reading on with a larger k is never handed a value above a row's
distance, and that a search by radius returns every row inside it.

## In Postgres

`pg_proven` uses the protocol Postgres has for lossy ordered index scans: the scan returns each
ctid with a *lower bound* of the ORDER BY value and sets `xs_recheckorderby`, and the executor
computes the real distance with the query's own operator and reorders. So the rows come out in the
order a sort would give, and the index needs no copy of the vectors. The bounds are widened by what
pgvector's float4 sums can be off by, so they hold for the value the executor computes.

- **Storage.** The build writes the segment into a cache file under `$PGDATA/pg_proven/`, and
  from there to the index's pages through Postgres's bulk writer, so it is logged, replicated and
  backed up like any index. Searches do not read those pages: they read the cache, which every
  backend maps. A cache is derived data, made again from the pages by a node that has none (a
  standby, a restored backup). So the index takes its size twice on disk, and once in memory.
- **Filter columns.** Columns after the vector (`int4`, `int8`) are stored beside the codes. Their
  comparisons in WHERE become a bitmap of rows, and the search only considers those rows, so a
  filtered query is exact too and costs less the fewer rows pass.
- **Inserts.** A row added after the build is encoded with the segment's basis, filed under its
  nearest list and appended to a delta in the index's pages (generic WAL). Each backend lays out
  the rows not yet folded in batches, each at most half the size of the one before, so a backend
  that queries between inserts lays out only the newest rows again; a scan reads them list by
  list beside the segment's, under the same proof. A *fold* writes a new cache: each list's rows
  followed by the rows added to it, with sketches. Vacuum folds (in its cleanup, and whenever it
  removes rows); an insert folds when the unfolded rows pass both 10,000 and a sixteenth of the
  folded ones (that insert waits for it); `SELECT proven_fold('idx'::regclass)` folds now. The
  lists stay the build's: on Cohere, an index built on 200k rows and grown to 400k this way was 7
  to 8% slower at equal recall than the same rows indexed afresh, and its exact search faster.
  `REINDEX` is for when that matters, or the data has drifted from what the basis was made on.
- **Deletes.** Vacuum marks dead rows (a bit per built row, a tombstone per delta record) and folds,
  so no cache holds a row whose ctid may since belong to another.
- **Recall.** At build, up to 200 indexed rows are used as queries to measure what share of the
  true 10 nearest each number of lists finds; `proven.recall` picks from that table
  (`SELECT * FROM proven_recall('idx'::regclass)` shows it). It is a measurement on the index's own
  rows, not a guarantee: queries unlike the rows, and rows added later, can do worse.
- **Store the vectors inline.** The executor checks about a dozen candidates a query against the
  heap, and Postgres TOASTs a vector of more than about 500 floats by default, which makes each
  check a TOAST index lookup and several chunk fetches. `ALTER TABLE t ALTER COLUMN embedding SET
  STORAGE PLAIN` before loading keeps a vector of up to about 2,000 floats in its row: on 100k
  Cohere embeddings an approximate query went from 0.192 to 0.160 ms.
- **LIMIT.** No LIMIT reaches an index scan, so the scan prepares for the LIMIT the planner saw
  (`proven.k` overrides it) and searches again for four times as many rows if asked for more.

- **Sets and `==>`.** A `vector[]` column is indexed member by member, each under its row's
  ctid. `column ==> vquery(text, ...)` asks which rows have which named vectors, a row having a
  name when one of its vectors is within the query's radius of the name's vector; names combine
  as in the TIN query language (juxtaposition and `AND`, `OR`, `AND NOT`, `[a, b]`, `ALL OF [...]`,
  `AT LEAST n OF [...]`; quotes make a name of several words; TIN's other constructs are refused).
  `vquery` measures the radius as `<=>` does, `vquery_l2` as `<->` does. Each name is one search
  by radius in the kernel, in which every dropped row is dropped with proof; rows whose upper
  bound is inside the radius are returned as sure, the others are checked on the heap by the
  function a sequential scan would run. So a query has one meaning, with the index or without.
  It runs as an index scan or as a bitmap that Postgres can combine with other indexes.

`engine/pg/sql/check.sql` runs index scans against sequential scans through a row's whole life
(build, inserts, folds, updates, deletes, vacuum, reindex; both operators; with and without
filters), and
`==>` queries over sets against the heap's own answer.

## The kernel's API

```rust
use proven::{build, BuildOptions, Metric, Scratch, Segment, Tolerance};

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

## Not yet

- A filter on a column the index was not given is applied by the executor after the scan, which
  then has to search again for more rows: still exact, several times slower.
- `SELECT ctid ... ORDER BY ... LIMIT` returns invalid ctids for rows that passed through the
  executor's reorder queue: a Postgres quirk that affects every index using this protocol.
- Inner product (`<#>`), `halfvec` and `sparsevec`.
- Building within `maintenance_work_mem`: the vectors (a Postgres temporary file) and the index
  being made (its cache file) are maps of files, so they cost page cache, but about 170 bytes a
  row of working data (the rows' leading coordinates as int8, their lists and places) and some
  200 MB of buffers are held in memory whatever the setting says.
- Folding in the background: the insert that crosses the line folds (about 0.1 s at 50k rows,
  more as the index grows: a fold writes the whole cache). Concurrent inserts take turns on the
  metapage (eight clients: 10,000 to 15,000 rows a second).
- A node that makes a folded cache again reads every folded record into memory at once.
- An index built on an empty table keeps the rows added to it as vectors, scored one by one,
  until a `REINDEX`: it has no basis to encode them with, and nothing to fold them into.
- Filter columns of other types, and `IN` lists.
- Checksums on the segment. On x86-64 the sketches are swept with pshufb (builds for x86-64-v2
  and up) but the int8 levels run plain loops, and nothing there has been timed: the tests pass
  under Rosetta, which says nothing about speed.
- Sketches for rows not yet folded and for second copies: those are read at the first level.
- For `==>`: a selectivity estimate (the planner assumes few rows match); narrowing an ORDER BY
  scan to the rows that match (they are checked one by one on the heap); per-name radii.
