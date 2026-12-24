# M5 — Transactional Activation Storage: Milestone Report

Status: **implemented offline, pending owner and independent review.** Scientific production remains **NO-GO**.
Baseline: branch `activations`, commit `2fc7ddf` ("capture original model activations", M4 + M4.1). Nothing has been
staged, committed or pushed; the research owner performs all Git mutations.

Throughout this report, statements are labelled as **implemented** (code exists), **tested** (exercised by the named
tests), **unvalidated interface** (code exists but its production behaviour is not established), **benchmark finding**
(measured on synthetic data on this machine) or **production prerequisite** (open; outside M5).

> **M5-P2 update (2026-12-06).** Follow-up work corrected two defects in this implementation and added a supported
> grouped commitment mode; see `docs/M5_P2_STORAGE_OPTIMIZATION_REPORT.md` and D-234..D-241. (1) C1: an ordinary
> exception raised after a block commit record had been published (or with an ambiguous publication outcome) could
> make the per-block writer truncate the committed bytes, report the block failed and omit it from the shard manifest;
> the writer now reconciles against the journal and never truncates committed bytes. (2) C2: a single block larger than
> the shard bound was written past it; it is now rejected explicitly. Statements below describe M5 as delivered; the
> process-crash guarantees in section 15 were unaffected by C1 (it required an in-process exception).

---

## 1. Executive summary

M5 adds a transactional, lossless, bounded-memory store for original-generation activations behind a
provider-independent interface, with one bounded local reference backend (`LocalActivationStore`). The M4 capture
path gains an incremental storage-backed sink (`StorageBackedCaptureSink`) that streams finalized original vectors into
indexed blocks and shards through an explicit transfer/writer lifecycle with backpressure, while the M4 in-memory sink
stays the offline reference.

Implemented and tested:

* exact native-bit encoding for the capture dtypes BF16, FP16 and FP32, with an uncompressed reference encoding and
  lossless zlib, lzma and byte-shuffle+zlib codecs (other dtypes are refused);
* per-(trace, layer) blocks of sparse-capable logical positions, packed into bounded shards (a trace may span shards;
  a shard may hold several traces);
* a synchronous reference writer and a bounded asynchronous writer, with explicit buffer ownership, verified
  transfers, bounded queues and pools, and backpressure applied only at the forward boundary;
* an ordered, exclusive, immutable publication chain (block bytes → fsync → read-back → block commit record → shard →
  shard manifest → `ActivationIndex` → trace-level `ActivationStorageRecord`);
* crash recovery from the per-shard commit journal. It is verified by real process termination (`os._exit`) in
  nine crash cases covering seven write-path fault points, plus two copy-time cases.
* SHA-256 logical and physical checksums for every block, with independently verifiable partial reads;
* minimal readers with explicit per-coordinate statuses;
* verified copies, lossless repacking and backup evidence, with no deletion path;
* a separately bound storage record in the natural collection path that never rewrites or blocks generation records;
* resolution of the two deferred M4.1 failure-attribution cases (A: session-level failures with no sequence-local
  loss; B: triggering forward versus attributed scope).

The full regression suite passes: 1276 passed, 1 skipped, 21 deselected (baseline 1124 plus 152 new tests). No
existing test was modified. Details are in §22. The bounded
benchmarks ran on synthetic tensors only (§21).

Recommendation (§26): **GO for independent offline review of M5. NO-GO for any production or scientific use.**

## 2. Baseline verification

| Item | Value |
|---|---|
| Branch / commit | `activations` / `2fc7ddf068763239f36b5f54ab0db061793e5f8f` |
| Environment | Python 3.12.10, torch 2.14.0+cpu, transformers 5.20.2, safetensors 0.8.0, numpy 2.5.5; Windows 11; 8 logical CPUs; no GPU used |
| Not available (not installed, by policy) | zarr, zstandard, lz4, psutil, numcodecs, h5py, blosc |
| Baseline command | `python -m pytest -q -p no:cacheprovider -W default` |
| Baseline result | **1124 passed, 1 skipped, 21 deselected**, exit 0, 140.69 s |

The baseline matched the accepted 1,124-test M4 result exactly; no discrepancy was found. The untracked file
`tatus --short` found at the repository root was left untouched.

## 3. Approved decision mapping

| Owner decision | Register ID | Status in register |
|---|---|---|
| M5-D1 storage format and logical layout | D-220 | owner-approved principle; final format OPEN |
| M5-D2 blocks and shards | D-221 | owner-approved principle; production sizes OPEN |
| M5-D3 native dtype and lossless compression | D-222 | owner-approved principle; codec/level OPEN |
| M5-D4 bounded transfer, buffering, backpressure | D-223 | owner-approved principle; GPU transfer configuration not approved |
| M5-D5 transactional publication | D-224 | owner-approved principle |
| M5-D6 crash recovery and idempotency | D-225 | owner-approved principle |
| M5-D7 integrity verification | D-226 | owner-approved principle (SHA-256 initial) |
| M5-D8 provider independence and verified backups | D-227 | owner-approved principle; no provider/retention duration approved |
| M5-D9 workload-specific benchmarking | D-228 | owner-approved principle; thresholds OPEN |
| M5-D10 incremental M4 integration | D-229 | owner-approved principle |

Engineering decisions made during M5 without prior owner specification. They are recorded separately as
`SELECTED_PENDING_VALIDATION` and are **not** owner approvals:

* **D-230**: the trace-level `ActivationStorageRecord` is a separate record bound to the capture evidence and is
  published after the generation records.
* **D-231**: local backend guarantees: hard-link exclusive publication; the journal is the authoritative recovery
  evidence; quarantine moves and never deletes; only process-crash scope is established.
* **D-232**: storage failure semantics in capture (classified failures never interrupt generation; disable scope;
  captured-but-unstored release) and the stated metadata-memory limitation.
* **D-233**: the reader status vocabulary.

Dated M5 notes were added to D-041, D-148 and D-212 without changing their historical text. The change log and the
traceability table were extended.

## 4. Existing contract reuse

| Existing contract | M5 use |
|---|---|
| `ActivationIndex`, `ActivationBlock`, `ShardRef`, `StoredEncoding`, `activation_index_id` | the representation-specific index of a stored trace (binds physical layout, as designed); M5 validates it at runtime |
| `CapturedCoordinate`, `BoundedCaptureSink`, `CaptureConfig`, `OriginalActivationCapture`, `SequenceCapture` | the storage sink subclasses `BoundedCaptureSink`; the observer and hook mechanism are unchanged |
| `CaptureManifest`, `ObservationFailureRecord` | unchanged schema; manifests of storage runs are byte-identical to the in-memory reference except for `details.storage_note` |
| `failure_forward_problems` | strengthened for Edge B (§19) |
| `BackupEvidence`, `RetentionRecord` | `backup_evidence()` produces `BackupEvidence(kind="verified_backup_copy")`; `check_release()` only reports problems and never deletes |
| `PositionSet`, `forward_index_of_position` | coordinate sets and source-forward derivation |
| `natural.create_exclusive`, canonical JSON | exclusive immutable publication (M3 mechanism, reused) |

New contract module (`contracts/activation_storage.py`): `BlockLocator`, `BlockCommitRecord`, `ShardBlockEntry`,
`ShardManifest`, `FailureDetection`, `StorageFailureRecord`, `UnstoredScope`, `StoredLayer`, `CaptureEvidenceRef`,
`StorageRepresentation`, `ActivationStorageRecord`. Each addition records something no existing contract expresses:
per-block commit evidence, storage-failure provenance distinct from capture failures, and the scoped representation
of partial storage. The complete-index validation of `ActivationIndex` was **not** weakened. A partially stored trace
has an index of exactly its stored blocks, and its storage record declares the stored and unstored scopes explicitly.
New id prefixes: `astor_` (storage record), `abcmt_` (block commit), `alog_` (logical content).

## 5. Actual architecture

The ten concerns of spec §3 are kept separate:

1. **Logical coordinate / identity**: (capture manifest id, layer, position). A block id is derived from logical
   content only (trace, attempt, layer, positions, logical dtype, logical row digests), never from location.
2. **Original capture provenance**: `CaptureEvidenceRef` (manifest id and digest, or interrupted-evidence digest),
   plus per-block source forwards.
3. **Native logical tensor representation**: logical dtype, row shape, little-endian native bits.
4. **Physical encoding**: `StoredEncoding` (container dtype, codec), recorded separately from the logical dtype.
5. **Indexed block**: `ActivationBlock` and `BlockCommitRecord`.
6. **Shard and location**: `ShardManifest`; store-relative reference `<store_id>:shards/<shard>.shard`.
7. **Immutable publication evidence**: journal commit records, shard manifests, index, storage record.
8. **Current verified availability**: `AvailabilityAssessment` (a point-in-time check that can go stale).
9. **Backup evidence**: `BackupEvidence` from `backup_evidence()`.
10. **Scientific eligibility**: *not* represented by M5 (M6).

Data flow during capture:

```
decoder hook -> OriginalActivationCapture (M4, unchanged) -> StorageBackedCaptureSink.commit
   -> per-(attempt, layer) open block (bounded rows) -> BufferPool.reserve (bounded) -> transfer (verified)
   -> BlockWriter (sync | bounded async queue) -> staging shard (append, fsync, read-back)
   -> BlockCommitRecord (journal, exclusive) -> [session end] shard publish + ShardManifest
   -> [after generation records] ActivationIndex -> ActivationStorageRecord (artifact visible)
```

Backpressure is evaluated only in `OriginalActivationCapture.after_forward`, after the model forward completed: a safe
execution boundary. No model state is held by the writer.

## 6. File inventory

New source (`src/selfcorr/activations/store/`):

| File | Lines | Responsibility |
|---|---|---|
| `__init__.py` | 18 | public exports |
| `encoding.py` | 178 | native encodings, lossless codecs, byte/tensor conversion |
| `backend.py` | 432 | provider interface, `LocalActivationStore`, staging shards, exclusive publication, quarantine |
| `transfer.py` | 339 | `BufferPool`, `TransferBuffer` lifecycle, sync and simulated async transfer engines |
| `writer.py` | 435 | `BlockWriter` (sync/async), retries, commit records, failure classification |
| `artifact.py` | 221 | block verification, reconciliation, index and storage-record construction |
| `sink.py` | 639 | `CaptureStorageConfig`, `CaptureStorage`, `StorageBackedCaptureSink` |
| `reader.py` | 302 | `ActivationReader`, statuses, `AvailabilityAssessment` |
| `recovery.py` | 249 | `recover_store`, `republish_trace`, `check_recovery_clean` |
| `copying.py` | 253 | verified copy/repack, `verify_copy`, `backup_evidence`, `check_release` |
| `benchmark.py` | 422 | benchmark cases, access patterns, reference formats, resource probes |

Other new files: `src/selfcorr/contracts/activation_storage.py` (397),
`src/selfcorr/testing/storage_fixtures.py` (166; includes the crash child), `scripts/m5_storage_benchmark.py` (219),
and nine test modules (§22).

Modified existing files (`git diff --stat`: 11 tracked files, 309 insertions, 26 deletions; the report itself is new):

| File | Change |
|---|---|
| `src/selfcorr/activations/capture.py` | `bind_plan` hook; forward-boundary backpressure; Edge A `_affects`; storage note; `session_failure_context` |
| `src/selfcorr/contracts/capture.py` | Edge B checks in `failure_forward_problems` |
| `src/selfcorr/contracts/__init__.py` | export `ActivationStorageRecord` |
| `src/selfcorr/contracts/operation_readiness.py` | `hf_capture_generation`, `activation_storage` → `target_offline_implemented` |
| `src/selfcorr/generation/engine.py` | optional `capture_storage` on `TransformersExecutor`; storage identity |
| `src/selfcorr/generation/natural.py` | storage identity binding, storage measurements, separate storage-record finalization, attribution-check ordering |
| `src/selfcorr/storage/ids.py` | three id prefixes |
| `docs/RESEARCH_DECISIONS.md`, `ARCHITECTURE.md`, `IMPLEMENTATION_ROADMAP.md`, `TESTING_STRATEGY.md` | §20 updates (M4 marked accepted and published at `2fc7ddf`) |

`docs/REPOSITORY_INVENTORY.md` is a generated file that was last regenerated before M4. It was not regenerated
here, because regeneration would include unrelated untracked files. The owner can regenerate it at commit time.

## 7. Logical and physical identities

* **Block id** (`ablk_`): logical content only. It is identical before and after copy or repack when the block
  boundaries are the same, and it is not reused when the boundaries change.
* **Layer content digest**: SHA-256 over the per-row SHA-256 digests in ascending position order. It is independent
  of block boundaries, container, codec, shard and store.
* **`logical_content_sha256`** (record level): combines the layer digests. It is invariant under verified copy and
  repack (tested).
* **Index id** (`aidx_`): representation-specific by design (binds shards, offsets, encoding). It changes under
  repack; the logical digest does not.
* **Store id** (`astore_` + 32 hex characters): random and per store; never a path.
* **Physical checksums**: per block (encoded bytes), per shard (file), index and record digests.

## 8. Native encoding

* `native_encoding(dtype, container="native" | "bits", codec)`. The `bits` container reinterprets the bytes as a
  same-width unsigned integer type: a bit reinterpretation, never a numeric conversion.
* Rows are serialized as little-endian native bytes. Decoding reinterprets the bytes and checks the length and shape.
* Supported logical dtypes: `bfloat16`, `float16`, `float32` (the capture dtypes); anything else is refused.
* Codecs: none (mandatory reference), `zlib:<level>`, `lzma:<level>`, `shuffle-zlib:<level>`. Encoding is followed by an
  immediate decode-and-compare before any commit (`verify_readback`).
* Tested: bitwise round trips for every supported dtype × 5 codec settings × 5 distributions, including NaN, ±Inf,
  −0.0 and subnormals (`specials`); a BF16 check that bits are not converted through FP32; rejection of unsupported
  dtypes and codecs; rejection of lossy or converting encodings; byte-order and shape validation.

## 9. Block/shard layout

* A block is one (attempt, layer) run of up to `block_rows` logical positions (sparse allowed), together with its
  `source_forwards`.
* A shard is an append-only file of whole blocks, up to `shard_max_bytes`, owned by one writer session. A shard is
  published at session close; blocks of several traces may share one.
* Provisional defaults (test and benchmark settings, **not** production): `block_rows=64`, `shard_max_bytes=8 MiB`,
  `max_pending_blocks=8`, `buffer_pool_bytes=64 MiB`, `max_buffers=16`.
* Tested: multiple blocks per trace, a trace spanning several shards, several traces sharing one shard, sparse
  positions, exact row-to-position mapping, wrong offsets and overlapping ranges rejected.

## 10. Capture sink integration

`StorageBackedCaptureSink` extends `BoundedCaptureSink`. M4 `commit` semantics are unchanged: the vector is
finalized and checksummed by the parent class first, and the storage sink then appends its key to the open block for
(attempt, layer). When a block is full it is emitted: rows are copied into an owned transfer buffer and the
sink-resident vectors are released only after the transfer is verified. Resident memory is therefore bounded by open
blocks plus the pool, not by trace length.

* `vector()` reads released vectors back from the store and verifies them. `verify()` checks resident vectors
  against their staging checksums. It also accounts for every released vector: a released vector must belong to a
  transferred or durable block with the same row digest, or be recorded as captured-but-unstored. Tested by tampering.
* Tested (`test_m5_capture_storage.py`, `test_m5_storage_edges.py`): bitwise equality with the in-memory reference
  (sync and async), identical generated tokens and RNG parity, identical M4 manifests, dynamic batch compaction,
  variable prompt lengths, immediate EOS (`not_applicable` storage record), standard/extended views, long traces over
  many blocks and shards, and bounded resident memory where the in-memory sink overflows (`max_vectors=40`).

## 11. Transfer and buffer ownership

Buffer states: `reserved → source_owned → transfer_pending → transferred → ready → write_pending → durable →
released`, or `quarantined`. Enforced rules:

* A writer never reads a buffer that is not `ready`. Reading a `transfer_pending` buffer raises an error (tested).
* A buffer is never reused before `released` (premature reuse is refused, tested).
* Transfer completion is verified against the source digest. If the source is mutated during a (simulated)
  asynchronous transfer, the mismatch is detected, the sink keeps its own copies, and no corrupt block is written
  (tested).
* `SimulatedAsyncTransfer(gate, before_copy, fail)` exercises the lifecycle on CPU. `make_transfer_engine` refuses
  CUDA: actual CUDA event and pinned-memory semantics are an **unvalidated interface / production prerequisite**.

## 12. Backpressure and failure handling

* The bounded `BufferPool` (bytes and count) and the writer's bounded pending-job queue bound in-flight data.
* `backpressure()` runs at the forward boundary. It reaps completed jobs, waits for headroom (flushing open blocks
  when the writer is idle), and times out only when configured (`backpressure_timeout_s`). A timeout is recorded as a
  classified storage failure that disables storage. Expected activations are never dropped silently.
* Failure classes:
  * **Temporary storage error** and **integrity failure on read-back**: the staging file is truncated and the write is
    retried from the owned buffer (`retry_attempts`).
  * **Permanent I/O or storage error**: storage is disabled. The coordinates of the failed and later blocks become
    *captured-but-unstored*; their memory is released and recorded with exact per-attempt, per-layer scope.
    Generation continues (D-232).
  * **Unclassified error**: the writer is marked `failed_unclassified`. The capture records an unclassified failure
    at stage `after_forward`, and the error is re-raised at the next safe boundary. M4 integrity policy then applies
    (the generation is not accepted as an isolated failure).
* A producer blocked on a dead worker is released (tested). Cleanup with pending work cancels and releases buffers
  (tested).
* Tested: slow consumer with a bounded queue; temporary capacity exhaustion followed by recovery; permanent failure;
  delayed asynchronous detection; producer unblocking; cleanup.

## 13. Transactional publication

Order (each step exclusive and immutable; identical republication is idempotent and different content is refused):

1. block bytes are appended to `staging/<shard>.shard`, then fsynced and read back (physical and logical checksums);
2. a `BlockCommitRecord` is written to `journal/<shard>/<seq>.json`: the block is durable;
3. at session close, the shard is published by hard-linking the fsynced staging file to `shards/<shard>.shard`;
4. the `ShardManifest` (`shards/<shard>.json`) is published;
5. the staging name is dropped;
6. once the generation records exist, the `ActivationIndex` is published;
7. the `ActivationStorageRecord` is published. **Only now is the trace visible to readers.**

Block-level durability, shard publication and trace-level completeness are distinct states. Readers resolve only
through a published storage record, and they check the index digest against it.

## 14. Crash recovery

`recover_store(store)` operates without model execution:

* drops the staging name of an already-published shard (same file);
* rebuilds a missing shard manifest from the journal;
* publishes a staging shard as-is if its bytes are exactly the verified prefix described by its journal; otherwise
  re-packs the verified blocks into a new shard and **quarantines** the original;
* quarantines staging data that has no journal: bytes without a commit record are never trusted;
* reports orphan indexes (index published, record missing).

`republish_trace(store, manifest, sha, provenance)` rebuilds the trace-level record from the journal. It is
idempotent and refuses foreign capture evidence. Data that existed only in volatile memory is attributed to an
unclassified `process_interrupted_before_commit` failure detected at stage `recovery`; it is never claimed as
recovered. Recovery never regenerates, replays or resumes a model session, and M5 has no KV-cache checkpoints.

**Real process termination tests** (`test_m5_publication_recovery.py`): a child process runs a storage-backed capture
and is killed with `os._exit(77)` (no cleanup). Nine cases cover `mid_block_write` (sync and async),
`after_block_fsync`, `after_commit_record` (sync and async), `after_shard_link`, `after_shard_manifest`,
`after_index_publish` and `after_record_publish`. `before_block_write` is exercised only as an in-process fault seam. The parent then runs recovery and republication. It checks
bitwise equality with the in-memory reference for every recovered coordinate, that no coordinate is duplicated, that
recovery is idempotent, and that nothing is claimed beyond the journal. Copy interruption is also tested with real
termination (`copy_after_block_commit`). These tests are distinct from the exception-only fault simulations, which are
also present.

Guarantee scope: process crash on one local filesystem. **Not established**: OS crash or power loss (directory entries
are not fsynced; Windows cannot fsync directories), and network, object or multi-host storage.

## 15. Integrity validation

Detected and tested: duplicate blocks and coordinates; missing expected blocks; wrong layer or position; cross-trace
and cross-attempt substitution (including re-derived, internally self-consistent record digests); wrong hidden
dimension, dtype, shape or encoding; wrong offsets; overlapping ranges; truncation; logical and physical checksum
mismatches; stale or inconsistent index and record digests; unsafe paths and references (`..`, absolute, foreign
store, malformed ids); corrupted backups; stale availability evidence.

* Each block is verified independently: range, physical SHA-256, decode, logical SHA-256 and shape. A single-block
  read verifies only that block plus the index digest bound by the record, with no corpus scan.
* A successful partial read reports only the blocks it verified (`ReadResult.bytes_read` and per-coordinate statuses);
  it is never presented as verification of the trace or corpus.
* Expected checksums always come from commit records written before publication. They are never recomputed from
  recovered bytes.

## 16. Minimal readers

`ActivationReader(store, strict)` provides `record`, `metadata` (no tensor load), `coverage`, `read_block`, `read`
(one layer; sparse or selected positions), `read_layer(verify_digest)`, `read_window` (consecutive positions, never
crossing a trace) and `read_layers`. Every requested coordinate receives an explicit status: `available`,
`not_selected`, `not_processed`, `capture_missing`, `not_captured`, `not_stored`, `outside_view` or `corrupt`. Missing
data is never zero-filled, and `ReadResult.stack()` refuses partial results. Sparse positions are returned keyed by
position and are never presented as consecutive. Standard and extended views are enforced.

`assess_availability(store, cap_id)` produces a point-in-time `AvailabilityAssessment` with shard fingerprints;
`is_stale()` reports when a shard or the record changed or when the assessment is older than a maximum age. Historical
capture completeness (manifest) and current availability are separate facts (tested).

This is a correctness reference and benchmark interface. Production classifier and SAE readers belong to M7.

## 17. Backup and repacking support

* `verified_copy(src, dst, cap_id, block_rows=?, codec=?, container=?)` writes through the same commit and publication
  chain into the destination. The result's representation is `verified_copy` (same layout and encoding) or `repack`
  (different block size, container or lossless codec). Logical identity, source forwards and provenance are kept, and
  the logical content digest must match. The operation is idempotent; a conflicting destination artifact is refused.
* `verify_copy` re-verifies both sides and reports `same_physical_file`.
* `backup_evidence` requires a **different** store declared with role `backup` whose files are not the same physical
  files (`os.path.samefile`). It then returns `BackupEvidence(kind="verified_backup_copy")`. A second name for the same
  data, a cache or a working copy is not backup evidence (tested).
* `failure_domain_statement` records the declared failure domains truthfully. Independence is "unknown" unless both
  stores declare different domains, and even then it is a declaration, not a verification.
* No deletion path exists. `check_release()` only returns problems: it requires an explicit owner release
  authorization (a minimal offline check; trusted authorization is M8) and another verified backup copy (never the
  last recoverable copy, D-164), and otherwise fails closed. The source is unchanged by copy, repack and interrupted
  copy (byte-level comparison, tested).

## 18. Generation acceptance integration

* `TransformersExecutor(capture_storage=CaptureStorage(...))` builds the storage-backed sink. Storage without capture
  is refused. The storage configuration digest and format are bound into the execution identity only when storage is
  used, so capture-disabled M3 and in-memory M4 identities are unchanged (tested).
* Acceptance does not depend on storage. The `ActivationStorageRecord` is published **after** the completion,
  acceptance or deferral, and `completed` records, bound to the published capture manifest digest. For an interrupted
  attempt it is bound to the digest of the durable capture evidence. Storage finalization errors are reported in
  `CollectionReport.storage_problems` and never change a generation outcome or rewrite any generation record.
* A completed generation with an isolated storage failure is accepted and not regenerated (tested end to end). An
  interrupted generation's committed blocks are recoverable as interrupted evidence (tested).
* `CollectionReport` gains `storage` and `storage_problems`. Storage measurements (`storage_consumption`,
  `storage_write_throughput`, `activation_transfer_overhead`) are recorded as session-level, measured or unknown,
  never as per-trace sums.
* Independent dimensions are kept distinct: valid generation; unresolved integrity; complete or partial observation
  (manifest); complete, partial, failed or not-applicable storage (record); current availability (assessment);
  verified recoverability (backup evidence); scientific eligibility (not M5).

## 19. M4 deferred-edge-case corrections

**Edge A: a session-level failure without sequence-local loss.** `OriginalActivationCapture._affects(failure,
attempt)` decides whether a recorded failure affects a sequence. Failures with no forward are session-wide. A failure
that does not include the attempt does not affect it. Unclassified failures affect every sequence they include.
Isolated failures affect a sequence only if they removed (missing or quarantined) coordinates of that sequence. A
sequence that kept complete coverage therefore reports `complete` with no fabricated missing coordinates, and the
failure is preserved as `session_failure_context` (in the manifest details only when non-empty, so existing manifests
are byte-identical). Isolated-failure validation was not weakened: the shared isolation rules still apply to every
failure that affects the sequence. Tested with controlled multi-row batches in both the in-memory and storage sinks.

**Edge B: triggering forward versus attributed scope.** `failure_forward_problems` now also rejects:

* a failure whose forward index exceeds the forwards actually processed;
* execution phases that contradict the triggering forward;
* a failure that disabled no component but claims coordinates of *later* forwards.

The existing earlier-forward and disabled-component checks remain. Asynchronous storage failures use the separate
`StorageFailureRecord`, never the forward-local capture semantics. It keeps the source forwards of the affected
blocks (`source_forwards`), the transfer or write operation (`operation`, `operation_id`), the storage transaction
(`storage_transaction_id`), the detection context (`FailureDetection`: stage, session, detecting forward) and any
disable scope (`disabled_scope`, only coordinates captured after detection). A
failure detected during forward 102 that affects data of forward 100 is accepted with correct provenance, and
inconsistent attributions are rejected (fault-injection tests).

In `natural.py` the attribution check now runs after the outcome-classification rules. A relabelled failure is
therefore reported against the shared isolation rules first (the M4.1 C4 test asserts that message). The validation
is the same set of conditions: no check was removed.

## 20. Resource instrumentation

Session statistics (measured, or `None` = unknown): logical bytes, physical bytes written, transfer bytes, bytes
read, encode seconds, write seconds, verification (read-back) seconds, transfer seconds, backpressure wait seconds,
producer waits, peak writer queue, pool peak bytes and buffers, pool backpressure waits, open blocks and rows, resident
vectors, metadata coordinates, blocks and shards published, retries, failures, recovery blocks, and verified copy
bytes (logical and physical). Cumulative bytes are reported separately from peak concurrent usage (pool and queue
peaks). Batch-level measurements are recorded once per session, never multiplied per trace.

**Limitation (D-232):** tensor payload memory is bounded, but per-coordinate metadata in the sink
(`storage_metadata_coordinates`) grows linearly with captured coordinates. It is small per entry but not bounded by
the payload limits. A production-length run must bound or spill this metadata (M7 prerequisite).

## 21. Benchmark methodology and results

**Harness.** `scripts/m5_storage_benchmark.py` drives `selfcorr.activations.store.benchmark`. Each case runs in
its own child process (so each peak working set belongs to one case) under a fresh temporary directory, which is removed
afterwards. Command: `python scripts/m5_storage_benchmark.py --out <directory outside the repository>`.

**Declared resource plan (printed and checked before running).** 24 cases, run sequentially. Largest case: 16 MiB of
logical tensors. Planned maximum temporary disk: 64 MiB per case. Planned maximum RAM per child: 696 MiB. Limits are
`--max-disk-mib 200` and `--max-ram-mib 1024`, and the run refuses to start if free disk is below 4× the plan.
**Observed:** maximum temporary disk 55.1 MB (52.6 MiB) in one case directory. Peak working set per case child was
240–249 MiB, including the `codec-none-normal` child that also ran the reference formats; the tiny-model child peaked at 371 MiB. Every case directory was
removed. An earlier run was stopped after one case to fix the peak-memory probe (it had returned unknown because a Windows pseudo-handle was truncated); its single leftover 16 MiB
synthetic directory was removed by hand. No original research data was created or touched.

**Environment.** Python 3.12.10, torch 2.14.0+cpu, Windows 11 (local NTFS volume; device type not recorded), 8 logical CPUs, no GPU. Cache
state: warm; the OS page cache is not controlled, so cold-cache reads are **not** distinguishable.

**Data (synthetic, NOT model activations).** 4 traces × 8 layers × 512 positions × hidden 512, BF16, 16 MiB logical
per case. Seeded (`seed=0`) distributions: `normal` (Gaussian, the default), `random_bits` (uniform native bit
patterns), `repeated` (one row repeated), `correlated` (one base row plus 1% noise). Repetitions: write and full read
run once per case; access patterns use the median of 3.

**What "write" includes.** Per-row SHA-256, the verified transfer into a pool buffer, encoding, append, **fsync per
block**, read-back verification, an fsynced exclusive journal record per block, shard publication, and index and record
publication. It is the end-to-end transactional cost, not raw disk bandwidth.

**Measured results (this machine; synthetic data):**

| case | logical MiB | physical MiB | ratio | write MiB/s | full read MiB/s | 1-position read ms (bytes) | 32-position window ms | blocks | shards | peak WS MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| layout-r16-s1M | 16.00 | 16.21 | 0.99 | 2.5 | 25.6 | 0.46 (16384) | 10.76 | 1024 | 16 | 249 |
| layout-r16-s8M | 16.00 | 16.20 | 0.99 | 2.0 | 33.6 | 0.54 (16384) | 9.25 | 1024 | 2 | 249 |
| layout-r64-s1M | 16.00 | 16.05 | 1.00 | 4.2 | 49.6 | 0.46 (65536) | 5.69 | 256 | 16 | 241 |
| layout-r64-s8M | 16.00 | 16.05 | 1.00 | 4.3 | 39.2 | 0.85 (65536) | 8.68 | 256 | 2 | 240 |
| layout-r256-s1M | 16.00 | 16.02 | 1.00 | 6.2 | 45.7 | 1.34 (262144) | 12.36 | 64 | 16 | 243 |
| layout-r256-s8M | 16.00 | 16.01 | 1.00 | 6.3 | 44.7 | 1.49 (262144) | 13.90 | 64 | 2 | 244 |
| codec-none-random_bits | 16.00 | 16.05 | 1.00 | 3.0 | 48.6 | 0.54 (65536) | 8.95 | 256 | 2 | 241 |
| codec-none-normal | 16.00 | 16.05 | 1.00 | 4.1 | 46.2 | 0.57 (65536) | 7.09 | 256 | 2 | 241 |
| codec-none-repeated | 16.00 | 16.05 | 1.00 | 4.6 | 54.5 | 0.47 (65536) | 6.64 | 256 | 2 | 241 |
| codec-none-correlated | 16.00 | 16.05 | 1.00 | 4.5 | 52.7 | 0.51 (65536) | 6.17 | 256 | 2 | 241 |
| codec-zlib:1-random_bits | 16.00 | 16.06 | 1.00 | 2.9 | 31.5 | 0.70 (65562) | 8.05 | 256 | 3 | 241 |
| codec-zlib:1-normal | 16.00 | 12.85 | 1.25 | 3.4 | 39.8 | 0.90 (52407) | 7.99 | 256 | 2 | 241 |
| codec-zlib:1-repeated | 16.00 | 0.41 | 38.77 | 4.5 | 55.6 | 0.46 (1485) | 5.63 | 256 | 1 | 240 |
| codec-zlib:1-correlated | 16.00 | 11.81 | 1.35 | 3.5 | 16.0 | 5.54 (47892) | 35.14 | 256 | 2 | 242 |
| codec-zlib:6-random_bits | 16.00 | 16.06 | 1.00 | 3.5 | 50.6 | 0.52 (65562) | 6.36 | 256 | 3 | 241 |
| codec-zlib:6-normal | 16.00 | 12.75 | 1.26 | 2.7 | 30.2 | 1.14 (52004) | 8.34 | 256 | 2 | 241 |
| codec-zlib:6-repeated | 16.00 | 0.36 | 44.18 | 4.4 | 46.4 | 0.60 (1281) | 4.26 | 256 | 1 | 240 |
| codec-zlib:6-correlated | 16.00 | 11.26 | 1.42 | 2.7 | 34.9 | 0.99 (45648) | 9.54 | 256 | 2 | 242 |
| codec-shuffle-zlib:1-random_bits | 16.00 | 16.06 | 1.00 | 3.4 | 37.0 | 1.20 (65562) | 11.15 | 256 | 3 | 241 |
| codec-shuffle-zlib:1-normal | 16.00 | 11.58 | 1.38 | 3.8 | 43.5 | 1.33 (47172) | 8.60 | 256 | 2 | 241 |
| codec-shuffle-zlib:1-repeated | 16.00 | 0.48 | 33.10 | 3.2 | 42.8 | 0.72 (1798) | 7.76 | 256 | 1 | 241 |
| codec-shuffle-zlib:1-correlated | 16.00 | 9.00 | 1.78 | 3.9 | 34.8 | 0.89 (36126) | 9.35 | 256 | 2 | 241 |
| writer-async | 16.00 | 16.05 | 1.00 | 5.1 | 44.7 | 1.14 (65536) | 7.24 | 256 | 2 | 241 |
| container-bits | 16.00 | 16.05 | 1.00 | 4.0 | 50.2 | 0.51 (65536) | 5.21 | 256 | 2 | 241 |

Access patterns (median of 3 repetitions, warm cache; every read fully verified; pattern columns in ms):

| case | single_layer_sequential | random_trace_reads_16x8 | sparse_every_7th | window_32_all_layers | multi_layer_32_positions | shuffled_layer_batches_16x64 | decode_only_all_blocks | encode s | raw read s | verify+decode overhead s | recovery scan s | verified copy s | peak queue | producer waits |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| layout-r16-s1M | 10.66 | 28.27 | 7.22 | 6.07 | 12.56 | 149.58 | 90.76 | 0.068 | 0.089 | 0.536 | 0.007 | 1.274 | 0 | 0 |
| layout-r16-s8M | 10.59 | 32.42 | 7.21 | 5.53 | 7.06 | 112.27 | 94.24 | 0.097 | 0.107 | 0.369 | 0.006 | 1.310 | 0 | 0 |
| layout-r64-s1M | 7.20 | 32.81 | 3.43 | 5.09 | 10.76 | 67.04 | 26.21 | 0.049 | 0.024 | 0.299 | 0.005 | 0.419 | 0 | 0 |
| layout-r64-s8M | 11.44 | 42.29 | 3.46 | 4.78 | 10.44 | 83.99 | 33.63 | 0.049 | 0.045 | 0.363 | 0.005 | 0.420 | 0 | 0 |
| layout-r256-s1M | 9.25 | 35.39 | 2.97 | 12.66 | 12.11 | 42.63 | 11.83 | 0.032 | 0.012 | 0.339 | 0.008 | 0.350 | 0 | 0 |
| layout-r256-s8M | 11.01 | 35.97 | 3.40 | 12.04 | 11.48 | 57.34 | 13.32 | 0.032 | 0.014 | 0.344 | 0.005 | 0.341 | 0 | 0 |
| codec-none-random_bits | 7.74 | 35.06 | 3.40 | 4.98 | 7.31 | 63.89 | 32.06 | 0.065 | 0.036 | 0.293 | 0.005 | 0.424 | 0 | 0 |
| codec-none-normal | 8.68 | 44.79 | 7.10 | 5.54 | 8.32 | 68.90 | 33.25 | 0.054 | 0.032 | 0.315 | 0.003 | 0.413 | 0 | 0 |
| codec-none-repeated | 7.14 | 30.77 | 3.55 | 5.15 | 7.55 | 49.00 | 30.55 | 0.046 | 0.026 | 0.268 | 0.004 | 0.432 | 0 | 0 |
| codec-none-correlated | 9.16 | 35.99 | 4.28 | 4.22 | 9.47 | 58.53 | 26.61 | 0.047 | 0.029 | 0.275 | 0.004 | 0.379 | 0 | 0 |
| codec-zlib:1-random_bits | 14.54 | 48.57 | 4.35 | 6.10 | 9.88 | 73.44 | 49.50 | 0.780 | 0.037 | 0.470 | 0.004 | 0.575 | 0 | 0 |
| codec-zlib:1-normal | 12.28 | 75.37 | 6.51 | 8.70 | 13.25 | 101.01 | 131.16 | 0.962 | 0.024 | 0.377 | 0.004 | 0.639 | 0 | 0 |
| codec-zlib:1-repeated | 7.75 | 33.98 | 3.22 | 5.08 | 7.18 | 50.55 | 40.66 | 0.093 | 0.022 | 0.266 | 0.007 | 0.388 | 0 | 0 |
| codec-zlib:1-correlated | 30.15 | 123.91 | 9.78 | 13.77 | 24.85 | 190.34 | 214.85 | 0.835 | 0.038 | 0.964 | 0.004 | 0.654 | 0 | 0 |
| codec-zlib:6-random_bits | 7.02 | 43.98 | 4.81 | 6.93 | 14.47 | 73.04 | 44.53 | 0.691 | 0.033 | 0.284 | 0.004 | 0.669 | 0 | 0 |
| codec-zlib:6-normal | 14.73 | 77.22 | 5.84 | 7.08 | 14.86 | 121.29 | 130.82 | 2.007 | 0.030 | 0.500 | 0.003 | 0.941 | 0 | 0 |
| codec-zlib:6-repeated | 8.08 | 35.43 | 5.28 | 5.88 | 7.46 | 65.34 | 44.87 | 0.168 | 0.028 | 0.317 | 0.005 | 0.453 | 0 | 0 |
| codec-zlib:6-correlated | 11.33 | 72.91 | 6.18 | 7.64 | 14.65 | 95.29 | 142.35 | 1.743 | 0.025 | 0.434 | 0.004 | 0.881 | 0 | 0 |
| codec-shuffle-zlib:1-random_bits | 9.43 | 51.04 | 4.34 | 8.65 | 11.76 | 78.94 | 67.17 | 0.714 | 0.031 | 0.401 | 0.004 | 0.596 | 0 | 0 |
| codec-shuffle-zlib:1-normal | 10.18 | 61.19 | 6.12 | 8.29 | 13.52 | 90.43 | 103.60 | 0.541 | 0.033 | 0.335 | 0.004 | 0.641 | 0 | 0 |
| codec-shuffle-zlib:1-repeated | 9.49 | 47.98 | 4.72 | 6.54 | 10.37 | 69.64 | 68.93 | 0.177 | 0.024 | 0.350 | 0.003 | 0.448 | 0 | 0 |
| codec-shuffle-zlib:1-correlated | 11.47 | 76.24 | 7.71 | 9.54 | 15.51 | 110.71 | 127.90 | 0.408 | 0.028 | 0.431 | 0.004 | 0.584 | 0 | 0 |
| writer-async | 13.50 | 43.90 | 4.00 | 6.38 | 8.75 | 68.26 | 33.46 | 0.096 | 0.034 | 0.324 | 0.005 | 0.481 | 4 | 39 |
| container-bits | 7.78 | 36.33 | 3.16 | 6.11 | 5.97 | 60.96 | 37.04 | 0.051 | 0.036 | 0.283 | 0.008 | 0.500 | 0 | 0 |

Pattern definitions: `single_layer_sequential` reads 512 positions of one layer. `random_trace_reads_16x8` makes 16
reads of 8 random positions from a random trace and layer. `sparse_every_7th` reads every 7th position. `window_32_all_layers`
reads a 32-position window over all 8 layers. `multi_layer_32_positions` reads 32 positions of all layers.
`shuffled_layer_batches_16x64` makes 16 batches of 64 random positions from random traces and layers, approximating
SAE-style access. `decode_only_all_blocks` decodes every block without checksum verification. "verify+decode overhead"
is the full verified read time minus the raw byte-read time. "recovery scan" runs `recover_store` on a clean store.
"verified copy" copies one trace into a backup store and verifies it.

Tiny-model capture overhead (random-weight `tiny_llama_32l`, CPU, 4 prompts × 48 tokens, 6528 vectors, median of 3
runs): in-memory reference 1.35 s per session; storage-backed sync 3.98 s; async 3.96 s. Storage kept peak resident
vectors at 2048, against 6528 for the in-memory sink, and spent 0.011 s waiting on backpressure. Storage wrote 835,584
physical bytes. The overhead is dominated by per-block fsync and checksums; on this tiny model it says nothing about
pretrained or GPU sessions.

Reference formats (same 16 MiB as `codec-none-normal`; format comparison only, without checksums or a commit
protocol): safetensors wrote in 0.066 s and read in 0.0026 s; numpy memmap (BF16 bits as uint16) wrote in 0.111 s and
read in 0.016 s. **zarr: unavailable** (not installed; not installed by this benchmark).

**Benchmark findings (synthetic only):**

* Lossless round trips held for every case; the harness fails a case otherwise.
* Uniform random bits do not compress (ratio 1.00). Gaussian BF16 compresses 1.25× with zlib and 1.38× with
  byte-shuffle+zlib. Correlated rows reach 1.35–1.78×; repeated rows 33–44×. **This says nothing about real
  activations.**
* Larger blocks raise write throughput (2.0–2.5 → 6.2–6.3 MiB/s from 16 to 256 rows) because there are fewer fsyncs
  and journal records. They also raise single-position read cost (0.46 ms for 16 KiB at 16 rows against ~1.4 ms for
  256 KiB at 256 rows), and SAE-like random batches are faster with larger blocks. The trade-off is real, and
  production sizes remain OPEN.
* Shard size (1 vs 8 MiB) had no consistent effect at this scale.
* Compressed codecs cost 0.4–2.0 s of encode time per 16 MiB, against ~0.05 s uncompressed.
* The asynchronous writer reached the configured queue bound (peak 4) with 39 producer waits, so backpressure was
  exercised. Throughput was similar to the synchronous writer (5.1 vs 4.1 MiB/s) on one local disk.
* The transactional store is much slower to write than the unprotected reference formats (about 4 MiB/s against
  about 250 MiB/s for safetensors). The gap is the cost of per-block durability and verification on this machine.
  Batching fsyncs is an obvious optimization, deliberately left out until owner review because it changes the
  durability granularity.
* Run-to-run variation is visible: the same-configuration rows `codec-none-normal` and `layout-r64-s8M` differ by up
  to about 20%. Treat differences smaller than that as noise.

**Derived, not measured** (arithmetic on declared dimensions): for 1000 traces × 4096 positions, all layers, BF16,
logical data is 1.07 TB for an 8B-class model (32 × 4096) and 2.68 TB for a 32B-class model (64 × 5120).
Compression, production throughput and metadata overhead at that scale are **unknown**. These figures are not
procurement estimates, and no production format is selected from these benchmarks.

**Unknown:** GPU device-to-host transfer and overlap; production storage throughput; real activation compressibility;
network, object and multi-host behaviour; durability after OS failure or power loss.

## 22. Test methodology and exact results

**Commands** (repository root, the existing `.venv`, Python 3.12.10, torch 2.14.0+cpu, no network or GPU):

| Run | Command | Result | Exit | Runtime |
|---|---|---|---|---|
| Baseline (before changes) | `python -m pytest -q -p no:cacheprovider -W default` | 1124 passed, 1 skipped, 21 deselected | 0 | 140.69 s |
| Focused M5 + M4.1 | `python -m pytest -q -p no:cacheprovider -W default -rA <the 10 modules below>` | **163 passed** | 0 | 98.33 s |
| Final full suite | `python -m pytest -q -p no:cacheprovider -W default` | **1276 passed, 1 skipped, 21 deselected** | 0 | 284.15 s |

There were no warnings in either final run. The 1 skip and 21 deselections are the same as the baseline (pre-existing
markers and configuration). 1276 = 1124 baseline + 152 new M5 tests.

Per module (focused run):

| Module | Tests | Specification groups |
|---|---|---|
| `tests/unit/test_m5_storage_format.py` | 83 | A (encoding, round trips), B (blocks, shards, ids, overlaps) |
| `tests/unit/test_m5_transfer_writer.py` | 10 | C (ownership, bounded queues, backpressure, failures, cleanup) |
| `tests/unit/test_m5_capture_storage.py` | 15 | C (bounded live tensors), G (bitwise reference, failure isolation), H (Edges A and B) |
| `tests/unit/test_m5_publication_recovery.py` | 13 | D (simulated and **9 real-crash** cases, idempotency, conflicts) |
| `tests/unit/test_m5_integrity_readers.py` | 6 | B (reader access, missing vs unselected), E (corruption, truncation, misplacement) |
| `tests/unit/test_m5_copy_backup.py` | 7 | F (copy, repack, backup evidence, release refusal) |
| `tests/unit/test_m5_storage_edges.py` | 12 | E (unsafe paths, dtype and shape, consistent-but-wrong metadata, corrupted backup, stale availability), F (**real-crash** copy interruption, conflicting destination), G (compaction, EOS, views, long traces, partial capture) |
| `tests/unit/test_m5_benchmark.py` | 2 | benchmark harness through the real storage path; derived values labelled |
| `tests/end_to_end/test_m5_storage_collection.py` | 4 | G and I (natural collection, acceptance independent of storage, no regeneration, fail-closed unclassified failure, identity binding) |
| `tests/end_to_end/test_m4_1_collection_corrections.py` (existing, unmodified) | 11 | I (M4.1 safeguards still enforced) |

Group I (safety) is also covered by the unchanged existing suites: M3 execution safeguards, the pretrained-execution
gate, the network policy, capture-disabled M3 identities, and the M4 in-memory reference. Nothing downloads, installs
or uses a GPU. `make_transfer_engine` refuses CUDA. No test establishes scientific eligibility.

**Exception simulation versus real termination.** Fault seams (`FaultPoints`) raise inside the process; the
process-crash tests run a child that calls `os._exit(77)` at the seam, with no cleanup. Both kinds are present and
are reported separately.

**Existing tests modified or removed: none.**

During the work, one intermediate full run (1261 passed, 1 failed) exposed an ordering issue. The M4.1 test
`test_c4_internally_inconsistent_evidence_is_rejected_everywhere[unclassified_as_isolated]` expects the isolation-rule
message. The strengthened Edge B check rejected the same forged manifest first, with a different message. The test was
**not** changed. Instead, the attribution checks now run after the outcome rules in the acceptance validator (same
conditions, different order, §19).

A later intermediate run (1274 passed, 2 failed) found that the strengthened `verify()` did not account for vectors
whose block failed after a verified transfer, recorded through the writer-disable path. `verify()` now counts the keys
of failed jobs with a recorded failure as attributed-unstored. The tamper test confirms that unaccounted released
vectors are still reported. The final runs above include both fixes. The benchmark ran before the second fix, which
touches only `verify()` and is not on any timed benchmark path.

Hygiene checks on every changed and new file: no personal absolute paths in added lines, no AI attribution text, no
`model_construct(` in `src`, no `.safetensors` or `.npy` files, no file over 2 MB.

## 23. Historical compatibility

* Capture-disabled M3 execution is unchanged; the execution identity gains storage keys only when storage is used.
* The in-memory M4 sink is unchanged and remains the reference. M4 manifests produced without storage are
  byte-identical (no new keys unless non-empty).
* All 1,124 baseline tests pass unmodified. No existing test was changed or removed.
* Historical decisions D-001…D-219 are unchanged; dated notes were added only to D-041, D-148 and D-212.
* Existing stores written by M3/M4 contain no activation artifacts, so there is nothing to migrate.

## 24. Known limitations and remaining risks

* Durability is established only for **process crashes** on one local filesystem. OS crash and power loss are not
  covered (no directory fsync), and network, object and multi-host semantics are not covered.
* Only Windows (NTFS, hard links) was exercised. Other platforms are expected to work but are untested here.
* Sink metadata grows linearly per coordinate (§20).
* CUDA transfer, pinned memory and GPU overlap are untested (simulated only).
* The asynchronous writer uses one worker thread; production concurrency is unexplored.
* Benchmarks use synthetic tensors and small sizes. They say nothing about real activation compressibility,
  pretrained-model throughput or GPU and HPC performance. Zarr was unavailable and not benchmarked.
* Quarantine is never cleaned up automatically. Operators need a reviewed procedure (M6/M8).
* `failure_domain_statement` relies on declared domains; physical independence is not verified.
* Final production format, codec, block and shard sizes are OPEN.

## 25. M6–M8 integration requirements

* **M6**: consume `ActivationStorageRecord`, `AvailabilityAssessment` and `BackupEvidence` as separate inputs to
  eligibility and retention. Implement authorized release on top of `check_release` (which must stay fail-closed).
  Define quarantine review.
* **M7**: production readers and samplers for classifiers and SAEs on top of `ActivationReader` semantics (statuses,
  no zero-fill, no trace bridging). Bound or spill sink metadata. Instrumentation integration. GPU transfer
  validation (CUDA events, pinned memory) under separate authorization.
* **M8**: trusted authorization for release; provider selection with declared capabilities; durability guarantees
  for the chosen provider (directory fsync or object-store semantics); production sizing.
* The D-206 indexed collection authority redesign remains out of scope.

## 26. Final offline GO/NO-GO recommendation

* **M5 offline implementation: GO for independent owner review.** All required M5 deliverables exist and are tested
  offline. Real crash tests pass, and the full regression suite passes unchanged.
* **Production storage, GPU transfer, pretrained-model collection and scientific use: NO-GO.** The production
  prerequisites are listed in §24–§25.
* M6 has not been started.
