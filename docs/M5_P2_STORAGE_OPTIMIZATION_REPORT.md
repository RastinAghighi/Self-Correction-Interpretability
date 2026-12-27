# M5-P2: Storage Optimization and Commitment Integrity

Status: **implemented offline, pending owner and independent review.** Scientific production remains **NO-GO**. M6
has not been started. Baseline: branch `activations`, commit `2fc7ddf` (M4 + M4.1) plus the uncommitted M5 and M5-P1
working tree. Nothing has been staged, committed or pushed; the research owner performs all Git mutations.

Labels used throughout: **implemented** (code exists), **tested** (exercised by named tests), **reproduced**
(demonstrated with a script on the original code), **benchmark finding** (measured on synthetic data on this machine,
no production claim, P1-D5), **production prerequisite** (open; outside M5-P2).

---

## 1. Executive summary

* **C1 (commitment authority) reproduced and corrected.** On the original M5/M5-P1 code an ordinary exception after a
  commit record was published (or with an ambiguous publication outcome) made the writer truncate committed bytes,
  report the block failed and omit it from the manifest, while recovery reported the store clean: 1 committed block lost
  in mode A, 1 in mode B, up to the whole group (4 of 4) in mode C. The writer now tracks per-block commitment states,
  protects attempted bytes before publication, reconciles against the journal after any exception, seals a shard whose
  outcome is uncertain and defers the trace record to recovery. After correction: zero destroyed, omitted or
  falsely failed committed blocks in all 24 scenario/exception combinations; recovery cross-checks manifests against
  the journal.
* **C2 (exact bounds) reproduced and corrected.** Groups exceeded their byte bound by up to one block (4096 > 4095,
  4608 > 4096, 5120 > 4096) and a single block exceeded the shard bound in every mode. Admission before append now makes
  every bound exact; an oversized block is rejected explicitly.
* **Supported grouped commitment (P1-D1, P1-D2).** One writer serves mode A (default, unchanged, M5-identical digest),
  B (diagnostic) and C (one payload fsync and one versioned `activation_group_commit/1` record per group). Mode C is
  never enabled implicitly; `provisional_offline()` gives the approved provisional settings (16 blocks, 4 MiB logical,
  4.25 MiB physical, 100 ms age trigger, 256 KiB blocks). The settings are bound to the storage identity.
* **O1-O4 (P1-D4)** implemented with no integrity check removed: hashing 1.5-5.8x faster per 2 MiB, inventory checks up
  to 50x and job reaping up to 12.8x faster at 4096 entries/jobs, one serialization per publication. End to end at 16 MiB
  their effect is within noise.
* **Benchmark findings (synthetic, local, not production; P1-D5):** mode C vs mode A, paired rounds: 2.09-2.45x (sync,
  64 KiB blocks), 1.23-1.53x (sync, 256 KiB), 1.48-2.37x at hidden 4096 for BF16/FP16/FP32 at 64-256 KiB, 1.11-1.53x
  with lossless codecs; original M5-P1 per-block 64 KiB to grouped 256 KiB: 2.47-4.68x. Variance on this machine is
  large; ratios are medians of paired rounds. Every run was bitwise exact; every configuration stored the identical
  logical corpus.
* **Reads:** 256 KiB blocks give 32x amplification for single-vector reads (8x at 64 KiB) but faster layer-sequential
  reads; production block size remains OPEN.
* **Tests:** 113 new M5-P2 tests (29 + 41 + 38 + 5) (commitment integrity, bounds and ownership, optimizations and group validation,
  grouped end-to-end collection); one M5-P1 test file ported (section 17); no M5 or earlier test changed.
* **Scope:** process-crash and ordinary-exception recovery only; no OS-crash or power-loss claim (P1-D6). Scientific
  production remains NO-GO; M6 not started.

---

## 2. Baseline verification

* Branch `activations`, HEAD `2fc7ddf` ("capture original model activations"). Working tree: M5 and M5-P1 uncommitted
  changes, plus the unrelated untracked file `tatus --short` (not touched, not packaged).
* Baseline full suite before any M5-P2 change (`.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default`):
  **1323 passed, 1 skipped, 21 deselected in 768.02 s, exit 0, 0 warnings** (matches the M5-P1 report). Earlier
  milestones: M4.1 1124 passed; M5 1276 passed; M5-P1 1323 passed.
* Environment: Windows 11, Python 3.12.10, torch 2.14.0+cpu, local NTFS volume, no GPU. Nothing was installed, downloaded
  or upgraded; no pretrained model, dataset or tokenizer was used.
* The original M5-P1 source was copied (file copy, no Git operation) to an isolated snapshot directory before any
  change; it is used for ablation A and for reproducing C1/C2 on the original code. It is included in the package
  (`review/m5p1_original_snapshot/`).

## 3. Approved decision mapping

| Owner decision | Register | Implementation | Evidence |
|---|---|---|---|
| P1-D1 configurable mode C, provisional 16 blocks / 4 MiB logical / independent physical bound / 100 ms age trigger, early flush on pressure, shard boundary, finalization; measure; account exposure separately; production policy OPEN | D-234 | `BlockWriter(sync_mode=...)`, `CaptureStorageConfig.provisional_offline()`, `exposure()` on writer and sink, `sync_stats` | sections 6, 8, 9; `test_m5p2_bounds_and_ownership.py` |
| P1-D2 versioned group record; readers and recovery support it; historical per-block compatible; unknown formats fail closed; readers sync-agnostic | D-235 | `GroupCommitRecord` (`activation_group_commit/1`), `SUPPORTED_JOURNAL_FORMATS`, `LocalActivationStore.journal` | section 7; group-inventory tests; mixed-artifact end-to-end test |
| P1-D3 256 KiB configurable target; rows from dtype x hidden; oversized handled explicitly | D-236 | `block_target_bytes`, `rows_per_block`, `BlockExceedsBound` | section 8 |
| P1-D4 O1-O4 without removing integrity checks | D-237 | `rows_sha256`, `manifest_lookup`, sink reap cursor, `serialized` | sections 10, 11 |
| P1-D5 realistic-width synthetic benchmarks; no production claims | D-238 | `scripts/m5p2_storage_benchmark.py` | sections 11-14 |
| P1-D6 OS-crash and power-loss testing deferred | D-239 | none (scope) | section 18 |
| C1 commitment authority (engineering correction) | D-240 | `_reconcile`, `protected_end`, sealed shards, `StorageRecordDeferred`, recovery cross-check | sections 4, 15 |
| C2 exact bounds (engineering correction) | D-241 | `_admit`, `_check_block_bounds` | sections 5, 8 |

No other approval is claimed. Settings described as provisional are offline settings only.

## 4. C1: original reproduction and correction

### 4.1 Defect

In M5 (per-block writer) and both M5-P1 grouped modes, the writer treated any exception raised after it had started
publishing a commit record as a failure of the block(s) being written. Its error path truncated the staging shard back
to the end of the last block it had *accounted* in memory and marked the job failed. When the exception occurred after
the commit record had been durably published (in the commit seam itself, in post-commit bookkeeping, in the completion
callback, or between the bookkeeping of two group members), the committed payload bytes were truncated, the job was
reported failed and the shard manifest omitted the block, while the journal still listed its commit record. Recovery
reported the store clean, because it did not cross-check published manifests against the journal. A process crash at
the same points was safe (recovery uses the journal), so the M5 crash tests did not reveal it.

### 4.2 Reproduction on the original code

`scripts/m5p2_fault_reproduction.py --src <M5-P1 snapshot>/src` injects both an unexpected exception (`Boom`,
unclassified) and an `OSError` (classified) at each point, 8 blocks per run, and inspects the store before and after
`recover_store`. Raw output: `review/fault_reproduction/repro_original.json`.

| mode | scenario | exception | journal committed | destroyed (orig/corr) | manifest omits (orig/corr) | committed reported failed (orig/corr) | recovery reports clean (orig/corr) | all committed recoverable after recovery (orig/corr) |
|---|---|---|---|---|---|---|---|---|
| A | ambiguous_publication_outcome | Boom | 3 | 1/0 | 1/0 | 1/0 | True/True | False/True |
| A | ambiguous_publication_outcome | OSError | 3 | 1/0 | 1/0 | 1/0 | True/True | False/True |
| A | exception_after_individual_commit | Boom | 3 | 1/0 | 1/0 | 1/0 | True/True | False/True |
| A | exception_after_individual_commit | OSError | 3 | 1/0 | 1/0 | 1/0 | True/True | False/True |
| A | exception_during_shard_finalization | Boom | 8 | 0/0 | 0/0 | 0/0 | True/True | True/True |
| A | exception_during_shard_finalization | OSError | 8 | 0/0 | 0/0 | 0/0 | True/True | True/True |
| A | exception_in_post_commit_accounting | Boom | 3 | 0/0 | 0/0 | 0/0 | True/True | True/True |
| A | exception_in_post_commit_accounting | OSError | 3 | 0/0 | 0/0 | 1/0 | True/True | True/True |
| B | exception_after_individual_commit_in_group | Boom | 3 | 1/0 | 1/0 | 1/0 | True/True | False/True |
| B | exception_after_individual_commit_in_group | OSError | 3 | 1/0 | 1/0 | 1/0 | True/True | False/True |
| B | exception_between_member_bookkeeping | Boom | 2 | 1/0 | 1/0 | 1/0 | True/True | False/True |
| B | exception_between_member_bookkeeping | OSError | 2 | 1/0 | 1/0 | 1/0 | True/True | False/True |
| B | exception_in_post_commit_accounting | Boom | 3 | 0/0 | 0/0 | 0/0 | True/True | True/True |
| B | exception_in_post_commit_accounting | OSError | 3 | 0/0 | 0/0 | 0/0 | True/True | True/True |
| C | ambiguous_publication_outcome | Boom | 4 | 4/0 | 0/0 | 4/0 | True/True | False/True |
| C | ambiguous_publication_outcome | OSError | 4 | 4/0 | 0/0 | 4/0 | True/True | False/True |
| C | exception_after_group_commit | Boom | 4 | 4/0 | 0/0 | 4/0 | True/True | False/True |
| C | exception_after_group_commit | OSError | 4 | 4/0 | 0/0 | 4/0 | True/True | False/True |
| C | exception_between_member_bookkeeping | Boom | 4 | 3/0 | 3/0 | 3/0 | True/True | False/True |
| C | exception_between_member_bookkeeping | OSError | 4 | 3/0 | 3/0 | 3/0 | True/True | False/True |
| C | exception_during_shard_finalization | Boom | 8 | 0/0 | 0/0 | 0/0 | True/True | True/True |
| C | exception_during_shard_finalization | OSError | 8 | 0/0 | 0/0 | 0/0 | True/True | True/True |
| C | exception_in_post_commit_accounting | Boom | 4 | 1/0 | 1/0 | 1/0 | True/True | False/True |
| C | exception_in_post_commit_accounting | OSError | 4 | 1/0 | 1/0 | 1/0 | True/True | False/True |

"destroyed" counts committed blocks (journal record published) whose payload bytes were removed from the staging shard
by the writer; "manifest omits" counts committed blocks missing from the published shard manifest; "reported failed"
counts committed blocks whose job was reported failed. Shard finalization was already safe (exceptions there occur
after accounting).

Every row where "destroyed (orig)" is non-zero is a committed block whose bytes were removed by the writer. In every such
row the original recovery reported clean while not every committed block remained recoverable: silent loss.

### 4.3 Correction (implemented)

Commitment states per block (`BlockJob.commit_state`, `_Pending.state`): `not_attempted` -> `attempted` (uncertain
until reconciled) -> `published` -> `accounted` -> finalized (shard manifest). The writer now:

1. Before any publication attempt, raises `StagingShard.protected_end` to cover the bytes whose record is about to be
   published. `truncate` refuses to cut below `protected_end` or `committed_end` (it raises; it never silently clamps).
2. On any exception after a publication attempt, reconciles each attempted block against the journal
   (`store.journal_lookup`): **present** -> accounted (idempotent; never failed, never truncated); **positively absent**
   -> failed, and the shard may be truncated to its committed end; **conflicting, unreadable or non-prefix** -> the
   shard is **sealed** (no further append, truncate or publication), the jobs become `uncertain`, buffers are
   quarantined then released (the payload remains in the fsynced staging file) and the shard id is recorded in
   `writer.unpublished`.
3. Keeps the original failure semantics for the triggering exception: a classified failure disables storage; an
   unclassified one fails closed (sync mode raises `StorageUnclassifiedFailure`; generation is interrupted as in M5).
4. Publication of a shard is retried once idempotently (`create_exclusive` of identical bytes is a no-op); a sealed
   shard is never published by the writer.
5. The capture sink never builds a storage record from uncertain state: `_finalize` raises `StorageRecordDeferred` when a
   job is uncertain or durable in an unpublished shard; `natural._store_activations` records the deferral, and
   `recover_store` + `republish_trace` later rebuild the record from the journal.
6. Recovery additionally reports a published shard manifest that omits or contradicts a committed journal record
   (`_journal_manifest_conflicts`), so a destroyed or omitted committed block can no longer pass as clean.

Corrected results on the same script (`repro_corrected.json`): zero destroyed committed bytes, zero manifest omissions,
zero committed blocks reported failed, recovery clean and every committed block recoverable, in every scenario and both
exception classes (table above, "corr" columns).

## 5. C2: original reproduction and correction

### 5.1 Defect

M5-P1 grouped modes checked the group bounds *after* appending a block, so a group could exceed its byte bound by up to
one block (one-byte overshoot, non-uniform blocks crossing the bound, a single block larger than the bound). In every
mode (including the M5 per-block writer) a single block larger than the shard bound was written into a shard past the
bound.

### 5.2 Reproduction and correction

| mode | case | block bytes | group bound | shard bound | groups orig (bytes) | max orig | exceeded orig | groups corr (bytes) | corrected outcome |
|---|---|---|---|---|---|---|---|---|---|
| A | exact_boundary | [1024, 1024, 1024, 1024] | 4096 | 1048576 | [] | None | False | [] | within bounds |
| A | one_byte_overshoot | [1024, 1024, 1024, 1024] | 4095 | 1048576 | [] | None | False | [] | within bounds |
| A | nonuniform_crossing | [1536, 1536, 1536, 256] | 4096 | 1048576 | [] | None | False | [] | within bounds |
| A | example_3_8_plus_0_5 | [3840, 512, 512] | 3840 | 1048576 | [] | None | False | [] | within bounds |
| A | near_shard_boundary | [1024, 1024, 1024, 1024, 1024] | 1048576 | 4608 | [] | None | False | [] | within bounds |
| A | single_block_over_shard_bound | [5120] | 1048576 | 4096 | [] | None | True | [] | BlockExceedsBound |
| B | exact_boundary | [1024, 1024, 1024, 1024] | 4096 | 1048576 | [4096] | 4096 | False | [4096] | within bounds |
| B | one_byte_overshoot | [1024, 1024, 1024, 1024] | 4095 | 1048576 | [4096] | 4096 | True | [3072, 1024] | within bounds |
| B | nonuniform_crossing | [1536, 1536, 1536, 256] | 4096 | 1048576 | [4608, 256] | 4608 | True | [3072, 1792] | within bounds |
| B | example_3_8_plus_0_5 | [3840, 512, 512] | 3840 | 1048576 | [3840, 1024] | 3840 | False | [3840, 1024] | within bounds |
| B | single_block_over_group_bound | [5120] | 4096 | 1048576 | [5120] | 5120 | True | [] | BlockExceedsBound |
| B | near_shard_boundary | [1024, 1024, 1024, 1024, 1024] | 1048576 | 4608 | [4096, 1024] | 4096 | False | [4096, 1024] | within bounds |
| B | single_block_over_shard_bound | [5120] | 1048576 | 4096 | [5120] | 5120 | True | [] | BlockExceedsBound |
| C | exact_boundary | [1024, 1024, 1024, 1024] | 4096 | 1048576 | [4096] | 4096 | False | [4096] | within bounds |
| C | one_byte_overshoot | [1024, 1024, 1024, 1024] | 4095 | 1048576 | [4096] | 4096 | True | [3072, 1024] | within bounds |
| C | nonuniform_crossing | [1536, 1536, 1536, 256] | 4096 | 1048576 | [4608, 256] | 4608 | True | [3072, 1792] | within bounds |
| C | example_3_8_plus_0_5 | [3840, 512, 512] | 3840 | 1048576 | [3840, 1024] | 3840 | False | [3840, 1024] | within bounds |
| C | single_block_over_group_bound | [5120] | 4096 | 1048576 | [5120] | 5120 | True | [] | BlockExceedsBound |
| C | near_shard_boundary | [1024, 1024, 1024, 1024, 1024] | 1048576 | 4608 | [4096, 1024] | 4096 | False | [4096, 1024] | within bounds |
| C | single_block_over_shard_bound | [5120] | 1048576 | 4096 | [5120] | 5120 | True | [] | BlockExceedsBound |

Group bytes are physical bytes (uncompressed here, equal to logical). In mode A the group columns do not apply; its
defect is the oversized block written past the shard bound.

Correction (implemented, tested): `_check_block_bounds` rejects a block whose physical size exceeds the shard bound or,
in grouped modes, the group's logical or physical bound (`BlockExceedsBound`, a classified `storage_io` failure: the
block is never written and storage is disabled for the session as for any permanent storage failure). `_admit` flushes
the open group *before* appending when the next block would cross the shard boundary or the group's block count,
logical bytes or physical bytes bound (flush reasons `shard_boundary`, `admission_blocks`,
`admission_logical_bytes`, `admission_physical_bytes`). After an append, a group that is exactly full is flushed
(`group_blocks`, `group_logical_bytes`, `group_physical_bytes`), then buffer-pool pressure (`buffer_pool_pressure`),
then age (`age`). Rows per block are capped by the group and shard bounds (`rows_per_block`), so the configured block
target can never force a rejection by itself.

## 6. Supported grouped commitment architecture

* **One writer.** `activations.store.writer.BlockWriter` serves mode A (`per_block`, default and reference), mode B
  (`group_payload`, diagnostic only: one payload fsync per group, one per-block record each) and mode C
  (`group_commit`: one payload fsync and one validated group record per group). The M5-P1 module
  `experimental_sync.py` and its `GroupedBlockWriter` / `GroupJournalStore` were removed; the M5-P1 diagnostic driver,
  profiler and tests use the supported classes.
* **Mode A is unchanged.** Order: append -> fsync -> read back -> `commit_block` -> accounting. Its configuration digest
  equals M5's (tested).
* **Mode C order.** append -> read back (verified against the transfer buffer) -> pending in the open group -> at
  flush: fsync payload -> `protected_end` = group end -> `commit_group` (temporary file, fsync, exclusive hard link) ->
  account every member -> completion callbacks. A block is `durable` only after its group record is published.
* **Never silent.** Mode C requires an explicit `sync_mode="group_commit"` (or `provisional_offline()`); the default
  remains mode A. Mode, group bounds, age, block target and group record format are part of the storage configuration
  digest (D-232 identity), so resuming a collection with another commitment configuration is refused (tested end to end).
* **Flush triggers:** full group (count, logical bytes, physical bytes), admission (section 5), buffer-pool pressure
  (the next reservation would wait while the open group holds buffers), age (measured from admission of the oldest
  member; checked on submit, on `poll()` at safe producer boundaries, after each append and by the async worker every
  <= 50 ms; no timer thread), shard publication, `drain`, session close and writer close. Age is a trigger for an early
  flush, never a durability deadline.
* **Async writer.** The worker owns the open group; `drain` and `close` request a flush and wait. Close with an open
  group commits the already appended and read-back-verified blocks (also after an unrelated failure disabled the
  writer); queued jobs that were never written are cancelled as before.
* **Sink integration.** The capture sink is unchanged in its semantics; it calls `writer.poll()` at its backpressure
  boundary, derives block rows from `rows_per_block(hidden x element size)` and reports `sync_stats` and `exposure()`.

## 7. Format compatibility

| Journal entry | File | Status |
|---|---|---|
| `activation_block_commit` v1 (M5) | `<sequence>.json` | supported, unchanged |
| `activation_group_commit` v1 (M5-P2) | `group-<first>-<last>.json` | supported |
| `activation_group_commit_experimental` (M5-P1) | `group-*.json` | refused: "unsupported journal entry format" |
| any other kind or version | any | refused (fail closed) |

* Group record validation (`GroupCommitRecord`): content-derived `group_id` (`agrpc_` prefix); transaction id
  `<shard>/group-<a>-<b>.json`; consecutive sequences; one shard and one store; unique blocks; contiguous, ordered byte
  ranges from `payload_start` to `payload_end`; no duplicate coordinates across members; `logical_nbytes` equals the
  sum; block count, logical and physical totals within the recorded commitment bounds; each member is a complete,
  self-identifying block commit record (lossless encoding only).
* The journal reader refuses a sequence covered twice (per-block file plus group, or overlapping groups) and a group
  file name that disagrees with its sequence range.
* Readers (`ActivationReader`) consume shard manifests and indexes only; they never depend on the synchronization mode.
  Per-block and group-committed artifacts coexist in one store and read identically (tested end to end).
* Shard manifest, index and storage record formats are unchanged; `ActivationStorageRecord.details` gains `sync_mode`
  and `block_target_bytes` only when they differ from the M5 default.

## 8. Effective resource bounds

| Bound | Setting (provisional offline) | Enforcement |
|---|---|---|
| Blocks per group | 16 (`sync_group_blocks`) | admission before append |
| Logical bytes per group | 4 MiB (`sync_group_logical_bytes`) | admission before append; oversized block rejected |
| Physical bytes per group | 4 MiB x 17/16 = 4.25 MiB (`sync_group_physical_bytes`; never below logical) | admission; oversized rejected |
| Shard bytes | `shard_max_bytes` (unchanged default 8 MiB) | admission (flush at boundary); oversized rejected |
| Block payload target | 256 KiB (`block_target_bytes`), rows = max(1, target // (hidden x element size)) capped by group/shard | `rows_per_block` |
| Age trigger | 100 ms from admission | early flush only |
| Buffer pool | `buffer_pool_bytes` 64 MiB (unchanged); `max_buffers` 17 in `provisional_offline()` (default 16): a pending group holds its buffers, so at most `max_buffers - 1` blocks per group; group logical bound must be below the pool bytes; `max_buffers` >= 2 | configuration validation; `effective_sync_group_blocks` |

Configuration validation refuses: unknown modes; group fields set while `per_block`; physical bound below logical;
logical bound not below the buffer pool; `max_buffers` < 2 in grouped modes; non-positive age; block target above the
shard bound.

Rows per block at 256 KiB: hidden 512 BF16 -> 256 rows; hidden 4096 BF16/FP16 -> 32 rows; hidden 4096 FP32 -> 16 rows.
A row larger than the target forms a one-row block (rows are never split); a row larger than a group or shard bound is
rejected explicitly.

Maximum uncommitted window (mode C, by construction): at most 16 blocks and at most 4 MiB logical / 4.25 MiB physical
of appended but uncommitted payload per writer, plus queued writes bounded by `max_pending_blocks` and the buffer pool.
Measured peaks are in section 12.

## 9. Buffer and ownership guarantees

* A transfer buffer stays owned (state `write_pending`) until its block is committed (`durable`) or definitively failed;
  in mode C this includes the whole time its block waits in the open group. The read-back comparison uses the buffer,
  so the buffer is the verified source of truth until commitment.
* Buffer-pool pressure closes the open group instead of waiting on itself (no deadlock with a pool smaller than a
  group; tested for sync and async writers with 2-4 buffers).
* Uncertain jobs: the buffer is quarantined then released (the bytes remain in the fsynced, sealed staging file and are
  handled by recovery); no buffer is reused while its bytes are unaccounted.
* Exposure categories (`StorageBackedCaptureSink.exposure()`, each counted once): rows being assembled into blocks,
  outstanding (unverified) transfers, queued writes, the in-flight write, the open group (blocks, logical, physical
  bytes), groups being committed, the peak read-back verification workspace, resident finalized vectors and buffer-pool
  occupancy. The writer records peaks of open-group blocks and bytes, group sizes, ages at flush, commit latencies and
  flush reasons (`sync_stats`).

## 10. Four optimization implementations

* **O1 row hashing.** `capture.rows_sha256(rows)` makes one contiguous uint8 view of all rows (a copy only if the input
  is non-contiguous) and hashes each row's `memoryview` slice; `tensor_sha256` hashes a `memoryview` instead of
  `.tobytes()`. Used by `transfer.complete_transfer` (which also checks the row count) and `artifact.row_sha256s`. Every
  digest is still computed independently from the destination bytes; nothing is reused from the source.
* **O2 lookup maps.** `artifact.manifest_lookup(manifest)` builds a `block_id -> entry` map and refuses a duplicated
  block id; `check_blocks_published` uses it instead of a linear search per block. The offset, length, digest and shard
  of every block are still compared.
* **O3 incremental reaping.** The capture sink keeps a per-attempt cursor (`_cursor`), the set of attempts with
  unfinished jobs (`_active`) and a job index (`_job_index`). `_reap` resumes at the cursor and stops at the first job
  that is still queued (digests are fed strictly in submission order, as before); transfer and exposure scans only look
  past the cursor.
* **O4 single serialization.** `backend.serialized(data)` returns `(payload, sha256)`; `create_exclusive_bytes`
  publishes exactly those bytes; `publish_index` / `publish_record` return the digest of the published bytes.
  Idempotent re-publication of identical bytes is accepted; different bytes raise `PublicationConflict` and leave the
  file unchanged.

No integrity check was removed (P1-D4): staging digests, independent destination hashing, read-back comparison, journal
validation, manifest/inventory checks and reader verification are all retained.

## 11. Individual optimization measurements

Benchmark findings (synthetic, this machine; median of repeated timings in one process).

#### O1 row hashing (median of 7)

| hidden | dtype | rows | MiB hashed | hash calls | reference ms | per-row memoryview ms | batched ms | speedup | reference prep ms | batched prep ms | SHA over bytes ms | SHA over view ms | SHA MiB/s | peak temp KiB ref/batched |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | bfloat16 | 2048 | 2 | 2048 | 27.21 | 28.11 | 4.71 | 5.78x | 19.60 | 0.008 | 3.02 | 4.07 | 663 | 388/228 |
| 4096 | bfloat16 | 256 | 2 | 256 | 5.57 | 4.76 | 2.28 | 2.45x | 3.36 | 0.012 | 1.95 | 2.25 | 1025 | 56/29 |
| 4096 | float32 | 128 | 2 | 128 | 3.01 | 2.94 | 2.02 | 1.49x | 1.61 | 0.008 | 1.64 | 1.70 | 1220 | 40/14 |

#### O2 inventory validation (median of 5)

| entries | linear ms | lookup-map ms | speedup | peak temp KiB linear/map |
|---|---|---|---|---|
| 64 | 0.32 | 0.17 | 1.8x | 2/3 |
| 256 | 2.60 | 0.71 | 3.7x | 2/9 |
| 1024 | 36.65 | 2.92 | 12.6x | 2/38 |
| 4096 | 630.36 | 12.59 | 50.1x | 2/152 |

#### O3 job reaping (one job then one reap, synchronous pattern)

| jobs | full scan s | job visits | cursor s | job visits | speedup | active attempts after (scan/cursor) |
|---|---|---|---|---|---|---|
| 256 | 0.009 | 32896 | 0.004 | 256 | 2.2x | 1/0 |
| 1024 | 0.106 | 524800 | 0.010 | 1024 | 11.1x | 1/0 |
| 4096 | 1.687 | 8390656 | 0.132 | 4096 | 12.8x | 1/0 |

#### O4 publication serialization

| implementation | median ms | serializations per publication |
|---|---|---|
| double | 3.770 | 2.0 |
| single | 3.295 | 1.0 |

Record size 2791 bytes.

Reading: O1 removes the per-row `.tobytes()` copy (preparation falls from 1.6-19.6 ms to about 0.01 ms per 2 MiB) and
halves peak temporary memory; SHA-256 itself is unchanged and now dominates. O2 and O3 turn quadratic scans into
linear ones; the gain matters only at large inventories / long attempts (at the 16 MiB benchmark scale, 64-256
entries and 256 jobs per run, it is within noise end to end, section 12). O4 halves serializations per publication;
the time difference is small because each publication also performs fsync and a hard link.

## 12. Combined benchmark results

Method: every measurement runs in a fresh child process with a discarded warm-up run of the same case; configurations
are interleaved and the order is rotated each round (five rounds); 16 MiB of logical data per run; temporary data is
deleted after each run; runs are sequential. Throughput is logical MiB/s over the whole write path (submission, transfer
and verification, writing, synchronization, commitment, shard publication, index and record publication). Ablation A
runs the original M5-P1 source; B-E toggle the optimizations in the current tree (B = corrections only); E256 is E at
256 KiB blocks; F and G are mode C with the provisional bounds at 64 KiB and 256 KiB blocks. Paired ratios compare
configurations measured in the same round.

#### Ablations A-G (16 MiB per run, five rotated rounds)

| workload | config | writer | runs | median MiB/s | min | max | spread % | individual MiB/s | payload syncs | journal records | journal files | max group blocks | max uncommitted MiB | bitwise | peak WS MiB | peak disk MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| w4096 | A | sync | 5 | 5.00 | 4.81 | 9.04 | 84.7 | 5.00, 4.81, 4.87, 9.04, 6.98 | 256 | 256 | 256 | 1 | 0.062 | True | 242 | 16.5 |
| w4096 | B | sync | 5 | 5.02 | 4.63 | 9.15 | 90.2 | 5.02, 4.63, 4.90, 9.15, 8.30 | 256 | 256 | 256 | 1 | 0.062 | True | 242 | 24.3 |
| w4096 | C | sync | 5 | 5.09 | 4.90 | 9.54 | 91.2 | 5.09, 4.90, 4.95, 9.54, 6.44 | 256 | 256 | 256 | 1 | 0.062 | True | 242 | 16.5 |
| w4096 | D | sync | 5 | 4.82 | 4.40 | 9.01 | 95.5 | 5.02, 4.82, 4.80, 9.01, 4.40 | 256 | 256 | 256 | 1 | 0.062 | True | 242 | 24.3 |
| w4096 | E | async | 5 | 10.44 | 5.49 | 13.22 | 74.1 | 6.13, 5.49, 13.22, 10.44, 12.94 | 256 | 256 | 256 | 1 | 0.062 | True | 242 | 24.3 |
| w4096 | E | sync | 5 | 5.15 | 4.58 | 10.35 | 112.2 | 5.15, 4.58, 10.35, 9.49, 4.88 | 256 | 256 | 256 | 1 | 0.062 | True | 242 | 16.5 |
| w4096 | E256 | async | 5 | 34.22 | 14.46 | 40.18 | 75.2 | 17.55, 14.46, 40.18, 34.22, 40.08 | 64 | 64 | 64 | 1 | 0.250 | True | 246 | 16.1 |
| w4096 | E256 | sync | 5 | 11.95 | 10.30 | 28.61 | 153.2 | 11.95, 11.18, 28.61, 24.64, 10.30 | 64 | 64 | 64 | 1 | 0.250 | True | 245 | 16.1 |
| w4096 | F | async | 5 | 24.69 | 9.25 | 30.00 | 84.0 | 10.28, 9.25, 30.00, 24.69, 29.61 | 16 | 16 | 16 | 16 | 1.000 | True | 243 | 24.3 |
| w4096 | F | sync | 5 | 23.66 | 7.84 | 25.33 | 73.9 | 8.61, 7.84, 25.33, 23.66, 25.23 | 16 | 16 | 16 | 16 | 1.000 | True | 242 | 24.3 |
| w4096 | G | async | 5 | 52.99 | 18.12 | 54.35 | 68.4 | 19.85, 18.12, 54.35, 52.99, 53.83 | 6 | 6 | 6 | 16 | 4.000 | True | 245 | 16.1 |
| w4096 | G | sync | 5 | 42.31 | 14.45 | 43.88 | 69.6 | 15.17, 14.45, 43.88, 42.31, 42.70 | 8 | 8 | 8 | 10 | 4.000 | True | 245 | 16.1 |
| w512 | A | sync | 5 | 4.81 | 2.56 | 8.34 | 120.2 | 2.56, 3.01, 8.34, 4.81, 8.29 | 256 | 256 | 256 | 1 | 0.062 | True | 243 | 24.3 |
| w512 | B | sync | 5 | 5.19 | 3.08 | 8.36 | 101.8 | 3.19, 3.08, 8.10, 5.19, 8.36 | 256 | 256 | 256 | 1 | 0.062 | True | 243 | 16.5 |
| w512 | C | sync | 5 | 5.30 | 3.46 | 6.27 | 53.0 | 3.67, 3.46, 6.27, 5.30, 5.49 | 256 | 256 | 256 | 1 | 0.062 | True | 243 | 16.5 |
| w512 | D | sync | 5 | 5.78 | 2.92 | 6.24 | 57.4 | 3.24, 2.92, 6.01, 6.24, 5.78 | 256 | 256 | 256 | 1 | 0.062 | True | 243 | 24.3 |
| w512 | E | async | 5 | 5.06 | 4.57 | 7.76 | 63.2 | 5.06, 4.57, 4.74, 7.76, 5.97 | 256 | 256 | 256 | 1 | 0.062 | True | 243 | 24.3 |
| w512 | E | sync | 5 | 5.06 | 3.71 | 6.89 | 62.9 | 3.72, 3.71, 6.38, 6.89, 5.06 | 256 | 256 | 256 | 1 | 0.062 | True | 243 | 24.4 |
| w512 | E256 | async | 5 | 7.43 | 7.34 | 16.67 | 125.6 | 7.43, 7.34, 7.40, 16.67, 11.57 | 64 | 64 | 64 | 1 | 0.250 | True | 245 | 16.1 |
| w512 | E256 | sync | 5 | 12.29 | 6.39 | 14.64 | 67.2 | 6.56, 6.39, 13.85, 14.64, 12.29 | 64 | 64 | 64 | 1 | 0.250 | True | 245 | 24.1 |
| w512 | F | async | 5 | 5.90 | 5.18 | 12.47 | 123.6 | 5.90, 5.18, 5.24, 12.47, 12.47 | 19 | 19 | 19 | 16 | 1.000 | True | 244 | 16.5 |
| w512 | F | sync | 5 | 12.89 | 5.26 | 14.87 | 74.6 | 5.26, 5.88, 13.35, 14.87, 12.89 | 22 | 22 | 22 | 13 | 1.000 | True | 243 | 16.5 |
| w512 | G | async | 5 | 8.21 | 7.36 | 19.97 | 153.6 | 8.21, 7.69, 7.36, 13.80, 19.97 | 13 | 13 | 13 | 7 | 3.500 | True | 246 | 16.1 |
| w512 | G | sync | 5 | 17.97 | 6.36 | 20.47 | 78.5 | 7.27, 6.36, 19.09, 17.97, 20.47 | 16 | 16 | 16 | 4 | 3.000 | True | 246 | 24.1 |

Logical corpus signatures per workload (one value = every configuration stored the identical logical corpus): w4096: 1 distinct; w512: 1 distinct

#### Paired per-round ratios (same round, interleaved)

| workload | comparison | median ratio | per-round ratios |
|---|---|---|---|
| w4096 | B/A (C1+C2 cost) | 1.01x | 1.00, 0.96, 1.01, 1.01, 1.19 |
| w4096 | C/B (O1) | 1.01x | 1.01, 1.06, 1.01, 1.04, 0.78 |
| w4096 | D/B (O2+O3) | 0.98x | 1.00, 1.04, 0.98, 0.98, 0.53 |
| w4096 | E/A (all optimizations) | 1.03x | 1.03, 0.95, 2.13, 1.05, 0.70 |
| w4096 | F/E sync C vs sync A, 64 KiB | 2.45x | 1.67, 1.71, 2.45, 2.49, 5.17 |
| w4096 | G/E256 sync C vs sync A, 256 KiB | 1.53x | 1.27, 1.29, 1.53, 1.72, 4.15 |
| w4096 | F/E async C vs async A, 64 KiB | 2.27x | 1.68, 1.69, 2.27, 2.36, 2.29 |
| w4096 | G/E256 async C vs async A, 256 KiB | 1.34x | 1.13, 1.25, 1.35, 1.55, 1.34 |
| w4096 | G/A (original to grouped 256 KiB) | 4.68x | 3.04, 3.00, 9.01, 4.68, 6.12 |
| w512 | B/A (C1+C2 cost) | 1.02x | 1.25, 1.02, 0.97, 1.08, 1.01 |
| w512 | C/B (O1) | 1.02x | 1.15, 1.13, 0.77, 1.02, 0.66 |
| w512 | D/B (O2+O3) | 0.95x | 1.01, 0.95, 0.74, 1.20, 0.69 |
| w512 | E/A (all optimizations) | 1.23x | 1.45, 1.23, 0.77, 1.43, 0.61 |
| w512 | F/E sync C vs sync A, 64 KiB | 2.09x | 1.41, 1.59, 2.09, 2.16, 2.55 |
| w512 | G/E256 sync C vs sync A, 256 KiB | 1.23x | 1.11, 1.00, 1.38, 1.23, 1.67 |
| w512 | F/E async C vs async A, 64 KiB | 1.17x | 1.17, 1.13, 1.11, 1.61, 2.09 |
| w512 | G/E256 async C vs async A, 256 KiB | 1.05x | 1.10, 1.05, 0.99, 0.83, 1.73 |
| w512 | G/A (original to grouped 256 KiB) | 2.47x | 2.84, 2.12, 2.29, 3.73, 2.47 |

#### Group behaviour (grouped configurations, round 0..n pooled)

| workload | config | writer | groups | group size min/mean/max | age at flush median/max ms | group latency median/max ms | flush reasons |
|---|---|---|---|---|---|---|---|
| w4096 | F | async | 16 | 16/16.00/16 | 20.7/63.9 | 31.5/99.8 | group_blocks=16 (per run) |
| w4096 | F | sync | 16 | 16/16.00/16 | 20.0/73.8 | 30.4/117.0 | group_blocks=16 (per run) |
| w4096 | G | async | 6 | 3/10.67/16 | 45.2/111.4 | 57.8/137.7 | age=1, drain=0, group_blocks=2, shard_boundary=0 (per run) |
| w4096 | G | sync | 8 | 2/8.00/10 | 58.3/111.8 | 73.2/131.3 | age=2, drain=0, group_blocks=2, shard_boundary=0 (per run) |
| w512 | F | async | 19 | 10/13.47/16 | 101.4/109.3 | 125.6/137.3 | age=11, drain=0, group_blocks=6, shard_boundary=0 (per run) |
| w512 | F | sync | 22 | 8/11.64/13 | 55.1/110.9 | 65.6/144.6 | age=7, drain=0, group_blocks=9, shard_boundary=0 (per run) |
| w512 | G | async | 13 | 3/4.92/7 | 104.6/118.5 | 121.0/136.4 | age=9, drain=0, shard_boundary=1 (per run) |
| w512 | G | sync | 16 | 4/4.00/4 | 103.8/133.1 | 115.3/146.1 | age=9, drain=1, shard_boundary=0 (per run) |

#### Instrumentation overhead and attribution (BF16 4096-wide, 256 KiB blocks)

| mode | uninstrumented median MiB/s | instrumented median MiB/s | overhead % |
|---|---|---|---|
| A | 28.37 | 26.61 | 6.2 |
| C | 42.82 | 39.77 | 7.1 |

Mode A: main-thread self time (non-overlapping), write wall 0.60 s

| category | self s | share of wall % |
|---|---|---|
| os.fsync | 0.106 | 17.6 |
| synthetic_rows | 0.070 | 11.6 |
| row_sha256 | 0.051 | 8.5 |
| tmp_write | 0.037 | 6.2 |
| os.link | 0.030 | 5.0 |
| shard_file_sha256 | 0.026 | 4.3 |
| mkstemp | 0.022 | 3.7 |
| transfer_verify_row_sha256_batch | 0.020 | 3.3 |
| unlink | 0.020 | 3.3 |
| row_copy | 0.018 | 3.0 |
| block_write | 0.017 | 2.8 |
| sha256_readback | 0.016 | 2.7 |

Mode C: main-thread self time (non-overlapping), write wall 0.40 s

| category | self s | share of wall % |
|---|---|---|
| synthetic_rows | 0.064 | 15.9 |
| row_sha256 | 0.047 | 11.7 |
| os.fsync | 0.026 | 6.4 |
| shard_file_sha256 | 0.022 | 5.6 |
| transfer_verify_row_sha256_batch | 0.020 | 5.0 |
| row_copy | 0.016 | 4.0 |
| sha256_readback | 0.015 | 3.6 |
| sha256_logical | 0.014 | 3.5 |
| sha256_physical | 0.014 | 3.5 |
| readback_io | 0.014 | 3.4 |
| block_write | 0.012 | 3.0 |
| payload_append | 0.011 | 2.8 |

Interpretation (benchmark findings):

* **Variance is large and bimodal** on this machine (Windows Defender real-time scanning, uncontrolled background
  load; individual values vary by up to 2-3x between rounds of the same configuration). Conclusions therefore use
  per-round paired ratios (configurations measured back to back in the same round) and medians; single values are
  not meaningful.
* **C1/C2 corrections cost nothing measurable** (B/A median 1.01x and 1.02x).
* **O1-O4 have no measurable end-to-end effect at this scale** (C/B, D/B, E/A within 0.95-1.23x with per-round ratios
  on both sides of 1). Their micro gains (section 11) apply to hashing CPU time and to large inventories/attempts.
* **Grouped commitment is the dominant effect:** sync C vs sync A at 64 KiB blocks 2.45x (4096-wide) and 2.09x
  (512-wide); at 256 KiB 1.53x and 1.23x. Async C vs async A: 2.27x / 1.17x at 64 KiB, 1.34x / 1.05x at 256 KiB.
  Original M5-P1 per-block 64 KiB (A) to grouped 256 KiB (G): 4.68x (4096-wide) and 2.47x (512-wide), median of
  paired rounds.
* Fsync share of the main thread falls from 17.6 % (mode A) to 6.4 % (mode C) of write wall time; the remaining cost
  is dominated by hashing and by synthetic data generation (`synthetic_rows`, benchmark input, not storage).
* Instrumentation overhead: 6.2 % (A) and 7.1 % (C); attribution rows are self time (no double counting).
* Group behaviour: with the 512-wide workload the producer is slow enough that the 100 ms age trigger closes most
  groups (median age at flush about 100-105 ms); in the 4096-wide 64 KiB case groups fill to 16 blocks in about 20 ms.
  Commit latency (admission of the first member to published record) stayed below 147 ms in every run. Measured
  maximum uncommitted payload never exceeded the configured 4 MiB logical bound.
* Peak working set 238-249 MiB (write runs; 252 MiB for the micro-benchmark child) and peak temporary disk 10-24.4 MiB per case, within the 696 MiB / 64 MiB envelope.
* Every run verified bitwise equality of the full corpus; within each workload all eight configurations (including
  the original M5-P1 code) stored one identical logical corpus signature.

## 13. Realistic-width synthetic measurements

Hidden size 4096 (P1-D5): 16 MiB per run (BF16/FP16: 2 traces x 8 layers x 128 positions; FP32: 64 positions), three
rotated rounds per case.

#### Realistic width (hidden 4096) per dtype and block size

| workload | config | writer | runs | median MiB/s | min | max | spread % | individual MiB/s | payload syncs | journal records | journal files | max group blocks | max uncommitted MiB | bitwise | peak WS MiB | peak disk MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bfloat16-1024K | A | sync | 3 | 41.32 | 15.75 | 42.77 | 65.4 | 42.77, 15.75, 41.32 | 16 | 16 | 16 | 1 | 1.000 | True | 249 | 16.0 |
| bfloat16-1024K | C | sync | 3 | 20.64 | 16.83 | 43.60 | 129.7 | 20.64, 16.83, 43.60 | 5 | 5 | 5 | 4 | 4.000 | True | 249 | 16.0 |
| bfloat16-256K | A | sync | 3 | 26.14 | 10.86 | 26.30 | 59.1 | 26.14, 10.86, 26.30 | 64 | 64 | 64 | 1 | 0.250 | True | 245 | 24.1 |
| bfloat16-256K | C | sync | 3 | 40.96 | 14.09 | 43.83 | 72.6 | 43.83, 14.09, 40.96 | 4 | 4 | 4 | 16 | 4.000 | True | 245 | 16.1 |
| bfloat16-64K | A | sync | 3 | 9.32 | 5.01 | 11.79 | 72.8 | 9.32, 5.01, 11.79 | 256 | 256 | 256 | 1 | 0.062 | True | 242 | 16.5 |
| bfloat16-64K | C | sync | 3 | 8.42 | 8.30 | 25.40 | 203.0 | 8.42, 8.30, 25.40 | 16 | 16 | 16 | 16 | 1.000 | True | 242 | 16.5 |
| float16-1024K | A | sync | 3 | 44.14 | 16.19 | 44.70 | 64.6 | 44.70, 16.19, 44.14 | 16 | 16 | 16 | 1 | 1.000 | True | 249 | 16.0 |
| float16-1024K | C | sync | 3 | 47.98 | 40.55 | 49.07 | 17.8 | 47.98, 40.55, 49.07 | 4 | 4 | 4 | 4 | 4.000 | True | 249 | 16.0 |
| float16-256K | A | sync | 3 | 27.28 | 11.29 | 29.12 | 65.4 | 29.12, 11.29, 27.28 | 64 | 64 | 64 | 1 | 0.250 | True | 245 | 16.1 |
| float16-256K | C | sync | 3 | 43.18 | 14.47 | 44.60 | 69.8 | 43.18, 14.47, 44.60 | 4 | 4 | 4 | 16 | 4.000 | True | 245 | 24.1 |
| float16-64K | A | sync | 3 | 5.02 | 4.60 | 9.36 | 95.0 | 4.60, 5.02, 9.36 | 256 | 256 | 256 | 1 | 0.062 | True | 242 | 16.5 |
| float16-64K | C | sync | 3 | 22.16 | 7.97 | 23.48 | 70.0 | 23.48, 7.97, 22.16 | 16 | 16 | 16 | 16 | 1.000 | True | 242 | 16.5 |
| float32-1024K | A | sync | 3 | 54.87 | 39.90 | 55.79 | 29.0 | 39.90, 55.79, 54.87 | 16 | 16 | 16 | 1 | 1.000 | True | 238 | 16.0 |
| float32-1024K | C | sync | 3 | 64.01 | 61.89 | 65.16 | 5.1 | 65.16, 64.01, 61.89 | 4 | 4 | 4 | 4 | 4.000 | True | 238 | 24.0 |
| float32-256K | A | sync | 3 | 33.88 | 33.54 | 35.51 | 5.8 | 35.51, 33.54, 33.88 | 64 | 64 | 64 | 1 | 0.250 | True | 241 | 16.1 |
| float32-256K | C | sync | 3 | 52.83 | 51.66 | 60.61 | 16.9 | 52.83, 51.66, 60.61 | 4 | 4 | 4 | 16 | 4.000 | True | 241 | 16.1 |
| float32-64K | A | sync | 3 | 12.40 | 11.28 | 12.68 | 11.3 | 12.68, 11.28, 12.40 | 256 | 256 | 256 | 1 | 0.062 | True | 239 | 24.3 |
| float32-64K | C | sync | 3 | 28.81 | 28.79 | 29.18 | 1.4 | 28.79, 28.81, 29.18 | 16 | 16 | 16 | 16 | 1.000 | True | 240 | 16.5 |

Logical corpus signatures per workload (one value = every configuration stored the identical logical corpus): bfloat16-1024K: 1 distinct; bfloat16-256K: 1 distinct; bfloat16-64K: 1 distinct; float16-1024K: 1 distinct; float16-256K: 1 distinct; float16-64K: 1 distinct; float32-1024K: 1 distinct; float32-256K: 1 distinct; float32-64K: 1 distinct

#### Mode C vs A per width case

| workload | comparison | median ratio | per-round ratios |
|---|---|---|---|
| bfloat16-1024K | C/A | 1.06x | 0.48, 1.07, 1.06 |
| bfloat16-256K | C/A | 1.56x | 1.68, 1.30, 1.56 |
| bfloat16-64K | C/A | 1.66x | 0.90, 1.66, 2.15 |
| float16-1024K | C/A | 1.11x | 1.07, 2.51, 1.11 |
| float16-256K | C/A | 1.48x | 1.48, 1.28, 1.64 |
| float16-64K | C/A | 2.37x | 5.11, 1.59, 2.37 |
| float32-1024K | C/A | 1.15x | 1.63, 1.15, 1.13 |
| float32-256K | C/A | 1.54x | 1.49, 1.54, 1.79 |
| float32-64K | C/A | 2.35x | 2.27, 2.55, 2.35 |

#### Distributions and lossless codecs (BF16, 256 KiB blocks)

| workload | config | writer | runs | median MiB/s | min | max | spread % | individual MiB/s | payload syncs | journal records | journal files | max group blocks | max uncommitted MiB | bitwise | peak WS MiB | peak disk MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| correlated-none | A | sync | 3 | 28.63 | 28.43 | 28.81 | 1.3 | 28.63, 28.43, 28.81 | 64 | 64 | 64 | 1 | 0.250 | True | 247 | 16.1 |
| correlated-none | C | sync | 3 | 42.87 | 42.47 | 43.50 | 2.4 | 42.47, 42.87, 43.50 | 4 | 4 | 4 | 16 | 4.000 | True | 248 | 16.1 |
| correlated-shuffle-zlib:1 | A | sync | 3 | 14.20 | 5.78 | 15.85 | 70.9 | 14.20, 5.78, 15.85 | 64 | 64 | 64 | 1 | 0.163 | True | 248 | 10.4 |
| correlated-shuffle-zlib:1 | C | sync | 3 | 18.33 | 6.12 | 20.01 | 75.8 | 18.33, 6.12, 20.01 | 7 | 7 | 7 | 10 | 1.776 | True | 248 | 10.4 |
| correlated-zlib:1 | A | sync | 3 | 10.17 | 9.22 | 11.95 | 26.8 | 9.22, 10.17, 11.95 | 64 | 64 | 64 | 1 | 0.198 | True | 248 | 12.8 |
| correlated-zlib:1 | C | sync | 3 | 13.08 | 4.25 | 14.02 | 74.7 | 13.08, 4.25, 14.02 | 9 | 9 | 9 | 8 | 1.585 | True | 249 | 12.8 |
| normal-none | A | sync | 3 | 23.50 | 16.22 | 28.58 | 52.6 | 23.50, 16.22, 28.58 | 64 | 64 | 64 | 1 | 0.250 | True | 245 | 16.1 |
| normal-none | C | sync | 3 | 43.00 | 24.51 | 43.82 | 44.9 | 43.00, 24.51, 43.82 | 4 | 4 | 4 | 16 | 4.000 | True | 246 | 16.1 |
| normal-shuffle-zlib:1 | A | sync | 3 | 13.00 | 12.38 | 15.29 | 22.3 | 12.38, 13.00, 15.29 | 64 | 64 | 64 | 1 | 0.180 | True | 246 | 11.7 |
| normal-shuffle-zlib:1 | C | sync | 3 | 18.03 | 16.18 | 18.61 | 13.5 | 18.03, 16.18, 18.61 | 8 | 8 | 8 | 10 | 1.803 | True | 246 | 11.7 |
| normal-zlib:1 | A | sync | 3 | 9.51 | 9.37 | 11.38 | 21.1 | 9.37, 9.51, 11.38 | 64 | 64 | 64 | 1 | 0.200 | True | 246 | 12.9 |
| normal-zlib:1 | C | sync | 3 | 12.47 | 11.55 | 13.88 | 18.7 | 11.55, 12.47, 13.88 | 10 | 10 | 10 | 7 | 1.600 | True | 245 | 17.7 |
| random_bits-none | A | sync | 3 | 27.13 | 26.28 | 27.14 | 3.2 | 26.28, 27.14, 27.13 | 64 | 64 | 64 | 1 | 0.250 | True | 243 | 16.1 |
| random_bits-none | C | sync | 3 | 40.82 | 39.18 | 40.98 | 4.4 | 40.98, 39.18, 40.82 | 4 | 4 | 4 | 16 | 4.000 | True | 244 | 16.1 |
| random_bits-shuffle-zlib:1 | A | sync | 3 | 13.23 | 10.14 | 13.28 | 23.7 | 13.28, 13.23, 10.14 | 64 | 64 | 64 | 1 | 0.250 | True | 244 | 23.3 |
| random_bits-shuffle-zlib:1 | C | sync | 3 | 13.38 | 13.04 | 14.79 | 13.1 | 14.79, 13.38, 13.04 | 9 | 9 | 9 | 9 | 2.251 | True | 245 | 23.3 |
| random_bits-zlib:1 | A | sync | 3 | 13.36 | 13.13 | 13.38 | 1.9 | 13.36, 13.38, 13.13 | 64 | 64 | 64 | 1 | 0.250 | True | 244 | 16.1 |
| random_bits-zlib:1 | C | sync | 3 | 15.84 | 15.81 | 15.86 | 0.3 | 15.84, 15.86, 15.81 | 9 | 9 | 9 | 9 | 2.251 | True | 245 | 16.1 |

Logical corpus signatures per workload (one value = every configuration stored the identical logical corpus): correlated-none: 1 distinct; correlated-shuffle-zlib:1: 1 distinct; correlated-zlib:1: 1 distinct; normal-none: 1 distinct; normal-shuffle-zlib:1: 1 distinct; normal-zlib:1: 1 distinct; random_bits-none: 1 distinct; random_bits-shuffle-zlib:1: 1 distinct; random_bits-zlib:1: 1 distinct

#### Mode C vs A per codec case

| workload | comparison | median ratio | per-round ratios |
|---|---|---|---|
| correlated-none | C/A | 1.51x | 1.48, 1.51, 1.51 |
| correlated-shuffle-zlib:1 | C/A | 1.26x | 1.29, 1.06, 1.26 |
| correlated-zlib:1 | C/A | 1.17x | 1.42, 0.42, 1.17 |
| normal-none | C/A | 1.53x | 1.83, 1.51, 1.53 |
| normal-shuffle-zlib:1 | C/A | 1.25x | 1.46, 1.25, 1.22 |
| normal-zlib:1 | C/A | 1.23x | 1.23, 1.31, 1.22 |
| random_bits-none | C/A | 1.50x | 1.56, 1.44, 1.50 |
| random_bits-shuffle-zlib:1 | C/A | 1.11x | 1.11, 1.01, 1.29 |
| random_bits-zlib:1 | C/A | 1.19x | 1.19, 1.19, 1.20 |

Interpretation: at hidden 4096 mode C is faster than mode A in every dtype at 64 KiB (1.66-2.37x) and 256 KiB
(1.48-1.56x) blocks; at 1 MiB blocks the gain shrinks (1.06-1.15x) because per-block synchronization is already
amortized (one BF16 1 MiB round had C at 0.48x, a noise outlier; FP16 and FP32 1 MiB were stable). With lossless codecs
CPU compression dominates and the gain is 1.11-1.26x; logical bounds then admit fewer physical bytes per group (max
uncommitted logical 1.6-2.3 MiB, physical below the 4.25 MiB bound).

## 14. Read-amplification trade-offs

Each pattern reads through the strict verified reader (every block read is digest-checked) after a full write; read
amplification = physical bytes read / requested logical bytes. Warm page cache (not controlled).

| block | mode | pattern | ops | median ms | min ms | max ms | requested MiB/s | read amplification | blocks read | bitwise |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 KiB | A | single_vector | 64 | 0.53 | 0.47 | 0.98 | 14.15 | 8.00 | 64 | True |
| 64 KiB | A | sparse_16 | 24 | 4.86 | 3.31 | 5.89 | 25.99 | 5.19 | 249 | True |
| 64 KiB | A | window_32 | 24 | 2.49 | 1.95 | 3.36 | 97.79 | 1.23 | 118 | True |
| 64 KiB | A | layer_sequential | 8 | 11.38 | 7.31 | 13.01 | 98.46 | 1.00 | 128 | True |
| 64 KiB | A | shuffled_batches_4x32 | 12 | 22.53 | 19.90 | 33.31 | 42.10 | 3.67 | 704 | True |
| 64 KiB | A | multi_layer_window_16x8 | 12 | 9.78 | 9.44 | 10.63 | 101.07 | 1.50 | 288 | True |
| 64 KiB | C | single_vector | 64 | 0.44 | 0.36 | 0.84 | 17.70 | 8.00 | 64 | True |
| 64 KiB | C | sparse_16 | 24 | 3.99 | 2.71 | 4.89 | 31.80 | 5.19 | 249 | True |
| 64 KiB | C | window_32 | 24 | 2.09 | 1.54 | 2.32 | 125.11 | 1.23 | 118 | True |
| 64 KiB | C | layer_sequential | 8 | 5.92 | 5.72 | 6.29 | 168.49 | 1.00 | 128 | True |
| 64 KiB | C | shuffled_batches_4x32 | 12 | 19.48 | 17.07 | 24.04 | 51.00 | 3.67 | 704 | True |
| 64 KiB | C | multi_layer_window_16x8 | 12 | 9.13 | 8.42 | 13.10 | 101.99 | 1.50 | 288 | True |
| 256 KiB | C | single_vector | 64 | 0.84 | 0.74 | 2.54 | 8.29 | 32.00 | 64 | True |
| 256 KiB | C | sparse_16 | 24 | 3.28 | 3.03 | 4.38 | 36.77 | 8.00 | 96 | True |
| 256 KiB | C | window_32 | 24 | 2.11 | 1.73 | 2.68 | 119.51 | 2.00 | 48 | True |
| 256 KiB | C | layer_sequential | 8 | 4.79 | 4.18 | 6.24 | 201.45 | 1.00 | 32 | True |
| 256 KiB | C | shuffled_batches_4x32 | 12 | 13.89 | 11.86 | 15.70 | 71.77 | 4.00 | 192 | True |
| 256 KiB | C | multi_layer_window_16x8 | 12 | 7.62 | 6.64 | 12.16 | 121.92 | 2.33 | 112 | True |
| 1024 KiB | C | single_vector | 64 | 3.04 | 2.49 | 3.71 | 2.60 | 128.00 | 64 | True |
| 1024 KiB | C | sparse_16 | 24 | 3.28 | 2.57 | 3.54 | 38.36 | 8.00 | 24 | True |
| 1024 KiB | C | window_32 | 24 | 3.41 | 3.11 | 3.62 | 73.51 | 4.00 | 24 | True |
| 1024 KiB | C | layer_sequential | 8 | 4.69 | 4.01 | 5.89 | 211.43 | 1.00 | 8 | True |
| 1024 KiB | C | shuffled_batches_4x32 | 12 | 14.10 | 12.58 | 15.50 | 71.13 | 4.00 | 48 | True |
| 1024 KiB | C | multi_layer_window_16x8 | 12 | 26.46 | 23.50 | 27.03 | 38.47 | 8.00 | 96 | True |

Trade-off: larger blocks raise amplification for point reads (single vector 8x at 64 KiB, 32x at 256 KiB, 128x at
1 MiB with 4096-wide BF16 rows of 8 KiB) and for sparse and window reads, but reduce per-block overhead for whole-layer
reads (requested throughput 98-168 MiB/s at 64 KiB vs 201-211 MiB/s at 256 KiB-1 MiB). Multi-layer windows are best at
256 KiB (2.33x amplification, 122 MiB/s) and worst at 1 MiB (8x, 38 MiB/s). 256 KiB is therefore a middle choice; the
production block size should follow the measured probe-training access pattern (OPEN, D-236). Mode A and mode C
produce identical block layouts at equal block size, so reads do not depend on the synchronization mode (64 KiB A vs C
amplification and blocks read are identical; latency differences are noise and page-cache state).

## 15. Crash and ordinary-exception recovery

* **Ordinary exceptions (C1, tested):** `tests/unit/test_m5p2_commitment_integrity.py` covers every C1.4 item:
  (1) exception after individual commitment, (2) after grouped commitment, (3) during partial in-memory group
  accounting, (4) followed by cleanup, (5) followed by retry, (6) followed by recovery, (7) uncertain publication
  outcome, (8) exact preservation of previously committed bytes, (9) preservation of valid later group members not yet
  registered in memory, (10) no duplicate activation coordinates, (11) no false committed completeness, (12) the
  existing process-kill recovery guarantees (all M5 and M5-P1 crash tests unchanged and passing, plus new kills at
  group commitment).
* **Process termination (tested and benchmarked):** real `os._exit` at commitment seams for modes A, B and C (M5,
  M5-P1 and M5-P2 crash tables): exactly the committed prefix is recovered bit for bit, uncommitted bytes are
  quarantined, recovery is idempotent and no record is visible before recovery.

| mode | crash point | committed blocks before | recovered | shards published | repacked | quarantined | recovery ms | second pass ms | clean | idempotent |
|---|---|---|---|---|---|---|---|---|---|---|
| A | mid_block_write#40 | 39 | 7 | 0 | 1 | 1 | 76 | 16 | True | True |
| C | after_block_append#40 | 32 | 0 | 0 | 0 | 1 | 28 | 7 | True | True |
| C | after_group_commit#3 | 48 | 16 | 1 | 0 | 0 | 48 | 10 | True | True |

Recovery takes 28-76 ms for 16 MiB stores and a second pass changes nothing (idempotent). In mode C a crash after the
third group record of a staging shard leaves 48 committed blocks: 32 in shards already published and 16 in the staging
shard, which recovery verifies and publishes; a crash after an append but before its group record quarantines the
uncommitted tail and recovers nothing that was not committed.

* **Not established (P1-D6, D-239):** OS crash, power loss, directory-entry durability, network or object storage.

## 16. Exact native-bit and coordinate-integrity results

* Every benchmark run verifies the full stored corpus bit for bit against the regenerated source tensors through the
  strict reader; every ablation, width and codec run reported `bitwise_equal = True`, and within each workload all
  configurations produced the same logical corpus signature (coverage plus logical content digests) as the original
  M5-P1 implementation (sections 12-13).
* O1 digests equal the reference digest for BF16, FP16 and FP32 rows including signed zeros, subnormals, infinities and
  distinct NaN payloads (bit-flip sensitive), and for offset, sliced, transposed, strided, expanded and 3-D inputs.
* The end-to-end tiny-model test shows mode C (provisional settings scaled to the tiny model) and mode A store identical
  per-layer content digests, identical logical content digests and exact coverage, with the same tokens, acceptance and
  vectors as storage-free capture.
* No duplicate activation coordinates: enforced by the group record, the journal reader, the index builder, and
  asserted after every C1 scenario.

## 17. Full regression results

Environment as in section 2. Commands run from the repository root.

| Run | Command | Result | Warnings | Exit | Runtime |
|---|---|---|---|---|---|
| Baseline before M5-P2 | `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default` | 1323 passed, 1 skipped, 21 deselected | 0 | 0 | 768.0 s |
| Focused M5 + M5-P1 + M5-P2 modules (14 files) | `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default tests/unit/test_m5*.py tests/end_to_end/test_m5*.py` | 312 passed | 0 | 0 | 175.7 s |
| Final full suite | `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default` | **1436 passed, 1 skipped, 21 deselected** | 0 | 0 | 286.4 s |

History: M4.1 1124 passed; M5 1276; M5-P1 1323; M5-P2 1436 (+113 new tests: 29 commitment integrity, 41 bounds and
ownership, 38 integrity and optimizations, 5 grouped end-to-end). The skipped test and the 21 deselected tests are the
same as at baseline (`network`- and `browser`-marked tests are deselected by the default configuration). The
runtime difference between the baseline and final runs is not attributed to M5-P2 (machine load was not controlled);
no runtime claim is made from it.

Additional checks: fault reproduction on the original and corrected trees (section 4, 5); hygiene (no personal absolute
paths, no AI-attribution text, no `.safetensors`/`.npy` under src, configs, tests, docs or scripts, no
`model_construct(` in src, no repository file over 2 MB; two pre-existing false-positive matches in
`RESEARCH_DECISIONS.md` reviewed); benchmark resources within the envelope (peak working set at most 252 MiB, peak
temporary disk at most 24.4 MiB per case, sequential).

### Existing tests changed in M5-P2

Only `tests/unit/test_m5p1_sync_experiments.py` (an M5-P1 file, itself uncommitted) was changed; no M5 or earlier test
was changed, and no assertion was weakened:

| Change | Reason |
|---|---|
| Imports `BlockWriter`, `GroupCommitRecord`, `group_file_name`, `group_id_of` from the supported modules; `GroupJournalStore` is an alias of `LocalActivationStore` | the experimental module was removed (its classes were folded into the supported writer, backend and contracts) |
| Mode names `group_payload` / `group_commit` instead of `experimental_group_payload` / `experimental_group_commit` | supported mode names (P1-D1) |
| `group_bytes` -> `group_logical_bytes` | the single byte bound became separate logical and physical bounds (P1-D1) |
| The legacy-digest test also excludes `block_target_bytes` from the M5 field set | new configuration field; the test still asserts the per-block digest is byte-identical to M5 |
| `test_reference_backend_fails_closed_on_group_journals` replaced by `test_supported_backend_reads_group_v1_and_refuses_other_formats` | group v1 is now a supported format of the reference backend (P1-D2); the replacement asserts that the M5-P1 experimental kind, version 2 and an unknown kind still fail closed (stronger negative coverage) |
| In the malformed-inventory test, the final assertion "the reference backend refuses group files" became "the intact journal reads again (8 records)" | same reason; every malformed-inventory refusal above it is unchanged |
| Docstring and one failure message no longer say "experimental" | naming |

## 18. Remaining limitations

* OS-crash, power-loss and directory-entry durability are not established (no directory fsync); P1-D6 deferral.
* Benchmarks are local, single-machine, warm-cache, synthetic measurements on NTFS with real-time antivirus scanning;
  they are not production throughput (P1-D5).
* The provisional mode C bounds and the 256 KiB target are offline settings; the production synchronization policy,
  block size, format, provider, codec and retention remain OPEN.
* An uncertain publication outcome (unreadable journal) defers the trace's storage record until recovery; the record
  then reflects exactly what recovery can verify.
* Per-coordinate metadata still grows in memory with the number of captured coordinates (D-232 limitation, unchanged).
* No GPU transfer path exists; transfers are synchronous CPU copies (simulated asynchronous in tests).
* The writer is single-process; multi-host and concurrent writers are not supported.

## 19. Consequential engineering choices

1. Mode B was kept as a diagnostic mode inside the supported writer (not removed) so the M5-P1 comparisons remain
   reproducible; it is not offered by `provisional_offline()`.
2. Default independent physical bound = logical x 17/16, giving lossless codecs bounded room to expand without letting
   physical bytes run unbounded.
3. `BlockExceedsBound` is a classified, storage-disabling failure (not a silent split): a block is a fixed unit of rows
   chosen before the writer; splitting inside the writer would change block identity. Rows per block are capped by the
   bounds so that the configured target alone never produces such a block.
4. An unreadable journal after a failed publication seals the shard rather than guessing; data are preserved for
   recovery, the record is deferred, and nothing is reported failed or complete.
5. Age is checked without a timer thread (submit, poll, append, worker wake-ups <= 50 ms) to avoid a second writer
   thread touching the open group.
6. The `after_block_fsync` fault seam fires only in per-block mode (in grouped modes no per-block fsync exists).
7. Journal records are serialized once; the digest returned to callers is always that of the published bytes.
8. `provisional_offline()` sets `max_buffers = 17` (default 16): a pending group holds one buffer per block, and the
   writer keeps one buffer free, so 17 buffers are needed for the approved 16-block bound to be effective. The pool
   byte limit (64 MiB) is unchanged.

## 20. Required future production validation

* OS-crash and power-loss testing on the production filesystem and storage provider (directory fsync semantics).
* Throughput and latency on production hardware with real GPU transfers, real model widths and concurrency.
* Choice of production synchronization policy (mode, bounds, age), block size, format, codec, provider and retention.
* Read-pattern validation against the actual probe-training and analysis access patterns (section 14 trade-offs).
* Compact per-coordinate evidence for long collections (D-232 memory limitation).
* Independent review of the C1 state machine and the group record format.

## 21. Offline GO/NO-GO recommendation

**Offline: GO** (recommendation only; acceptance is the owner's and the independent reviewer's decision) for using
the corrected writer and the supported mode C with the provisional offline settings in further offline development
and testing: C1 and C2 are corrected and covered by tests, readers and recovery support both formats, every benchmark
run was bitwise exact and logically identical across modes, and mode C reduced write time on every synthetic workload
measured (median of paired rounds) within the planned resource envelope.

**Production: NO-GO.** Prerequisites (section 20): OS-crash and power-loss validation (P1-D6), production hardware and
GPU-transfer measurements, owner selection of the production synchronization policy, block size, format, codec,
provider and retention, and validation of read patterns. Scientific production remains NO-GO; M6 has not been
started.

---

## 22. M5-P3 final storage correctness closure (2026-12-06)

The independent review of M5-P2 raised four source-level findings. Each was reproduced on the M5-P2 code (an
isolated file copy of the source tree taken before any M5-P3 change) with `scripts/m5p3_fault_reproduction.py
--src <tree>`, then corrected and re-run on the corrected tree. Raw output: `repro_original.json`,
`repro_corrected.json` in the review package. Corrections only; the owner-approved architecture and provisional
settings (mode A default, supported mode C, 256 KiB target, 16-block groups, 4 MiB logical / 4.25 MiB physical bounds,
100 ms age trigger, 17-buffer provisional pool) and every M4/M5 decision are unchanged. Register: D-242..D-245.
Tampering in these reproductions is injected to simulate faulty publication or storage corruption.

### 22.1 R1 - recovery clean-state validation (D-242)

Confirmed: `recover_store` cross-checked journal -> manifest only, and `check_recovery_clean` only loaded manifests, so
a structurally valid manifest omitting a committed block was reported by recovery but assessed clean; a manifest entry
without an authoritative journal commitment (the reverse direction) was detected by neither.

| case | recovery reports (orig / corr) | clean check reports (orig / corr) | manifest unchanged |
|---|---|---|---|
| manifest_omits_committed_block | True / True | False / True | True |
| manifest_entry_without_journal_commitment | False / True | False / True | True |
| manifest_entry_with_foreign_commit_id | True / True | False / True | True |

Correction: `journal_manifest_inventory` (exact, bidirectional: commit id, block id, byte range, physical checksum,
inside the published size) is the single check used by both paths; their reports are identical (tested). Nothing is
rewritten or moved (tree digests before/after are equal). The inventory is **metadata consistency only**:
`check_recovery_clean(store, verify_payload=True)` additionally compares each shard's size and whole-file checksum with
its manifest and verifies each committed block's physical and logical checksums. A test shows a payload corruption that
the metadata check (correctly) does not see and the payload check reports.

### 22.2 R2 - bounded recovery memory (D-243)

Confirmed: recovery kept `(record, physical bytes)` for every verified block of a staging shard before repacking.
Reproduction: real process termination in the middle of a block (committed blocks plus a partial tail), then
`recover_store` under `tracemalloc`:

| committed blocks | block bytes | committed payload | traced peak orig | traced peak corr | journal metadata (traced) | payload held at once (corr) | clean after |
|---|---|---|---|---|---|---|---|
| 8 | 16 KiB | 0.12 MiB | 1.32 MiB | 1.21 MiB | 0.04 MiB | 16 KiB | True / True |
| 32 | 16 KiB | 0.50 MiB | 2.22 MiB | 1.74 MiB | 0.16 MiB | 16 KiB | True / True |
| 64 | 16 KiB | 1.00 MiB | 3.42 MiB | 2.44 MiB | 0.33 MiB | 16 KiB | True / True |
| 32 | 64 KiB | 2.00 MiB | 4.22 MiB | 2.28 MiB | 0.16 MiB | 64 KiB | True / True |
| 64 | 64 KiB | 4.00 MiB | 6.42 MiB | 2.48 MiB | 0.33 MiB | 64 KiB | True / True |

With the block count fixed (32 blocks) and the block size raised from 16 KiB to 64 KiB (+1.5 MiB payload) the original
peak grows by about 2.0 MiB and the corrected one by about 0.55 MiB; from 32 to 64 blocks of 64 KiB (+2 MiB payload) the
original grows by 2.2 MiB and the corrected by 0.2 MiB (the added commit-record metadata). The corrected code holds one
block of payload at a time (`peak_payload_bytes` = the block size in every case); the remaining payload-sized buffer is
the fixed 1 MiB hashing chunk (`file_sha256`), which explains the growth below 1 MiB of shard size. Commit records are
metadata and are reported separately (`peak_retained_records`, the journal column above).

Correction: verification keeps commit records only; the repack re-reads each block from the original staging file and
re-verifies its physical and logical checksums immediately before appending it. If a block no longer verifies, the
repack aborts with `CorruptActivationData`; the original staging shard and its journal are untouched, and a later
recovery completes (tested). Quarantine semantics are unchanged (the original file is quarantined only after a
successful repack, byte-identical, tested).

### 22.3 R3 - copy/repacking shard bounds (D-244)

Confirmed: `_ShardWriter.write` only rotated non-empty shards, so a single encoded block larger than `shard_max_bytes`
was written into an empty shard.

| case | bound | orig outcome | orig shard sizes | corr outcome | corr shard sizes | source unchanged |
|---|---|---|---|---|---|---|
| uncompressed_block_over_bound | 767 | copied (bound exceeded) | [768] | refused (CopyRefused) | [] | True |
| exact_boundary | 768 | copied | [768] | copied | [768] | True |
| compressed_expansion_over_bound | 768 | copied (bound exceeded) | [768, 769, 770, 772] | refused (CopyRefused) | [768] | True |

Correction: the shared pre-admission helper `writer.check_shard_admission` (also used by the capture writer) runs
before anything is written; an oversized block raises `CopyRefused` and no destination record is published. Blocks
are refused, not subdivided (subdividing inside the copy writer would change block identity; a caller can request
smaller `block_rows`). Blocks of exactly the bound are admitted, and rotation at twice the block size is unchanged.
Destination shards already completed before the refusal remain (verified, unreferenced, never deleted); the source is
untouched.

### 22.4 R4 - idempotent verified-copy integrity (D-245)

Confirmed: an existing destination record with the same logical content digest was returned without reading the
destination.

| case | orig second copy | corr second copy | destination files unchanged |
|---|---|---|---|
| valid_idempotent | returned record | returned record | True |
| corrupted_destination_payload | returned record | refused (CopyRefused) | True |
| missing_destination_shard | returned record | refused (CopyRefused) | True |
| conflicting_destination_metadata | returned record | refused (CopyRefused) | True |

Correction: `verify_existing_copy` checks authoritative metadata against the source record, that every index block is
listed by its published shard manifest at its range and checksum, and reads every stored row through the strict
reader with layer digests recomputed from the destination. Any failure raises `CopyRefused` and leaves the destination
byte-for-byte unchanged (tested for corrupted payload, removed shard, truncated shard, conflicting re-derived record,
manifest omitting an indexed block). A valid copy remains idempotent.

### 22.5 Tests and regression

New: `tests/unit/test_m5p3_storage_closure.py` (21 tests including parametrizations: R1 8, R2 3, R3 4, R4 6). Existing
tests changed in M5-P3: **none**.

| Run | Command | Result | Warnings | Exit | Runtime |
|---|---|---|---|---|---|
| M5-P2 candidate baseline | `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default` | 1436 passed, 1 skipped, 21 deselected | 0 | 0 | 286.4 s |
| Focused M5 + M5-P1 + M5-P2 + M5-P3 modules (15 files) | `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default tests/unit/test_m5*.py tests/end_to_end/test_m5*.py` | 333 passed | 0 | 0 | 170.8 s |
| Final full suite | `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider -W default` | **1457 passed, 1 skipped, 21 deselected** | 0 | 0 | 304.5 s |

1457 = 1436 + 21 new tests; the skipped and deselected tests are unchanged from the baseline.

### 22.6 Remaining limitations and recommendation

* Payload verification of a whole store (`verify_payload=True`) reads every shard; it is an explicit, optional check.
* A refused copy can leave verified but unreferenced destination shards (no record, invisible to readers); they are
  never deleted automatically (release is an owner action, D-164).
* Process-crash scope only; OS-crash and power-loss durability remain unestablished (P1-D6, D-239).

Recommendation: the four findings are closed for offline use; offline **GO** stands for owner and independent review.
Scientific production remains **NO-GO**; M6 has not been started.
