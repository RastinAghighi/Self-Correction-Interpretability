# M5-P1: Storage Performance Diagnosis and Synchronization Experiments

Status: **diagnosis only**. No synchronization policy is selected, approved or enabled. The normal writer default is
unchanged: per-block synchronization ("mode A"), and the configuration digest of that default is byte-identical to M5.
The grouped modes described here exist only as an explicitly experimental configuration. The existing M5 scientific
decisions (D-220..D-233) are unchanged. Scientific production remains **NO-GO**. M6 has not been started.

All measurements use synthetic tensors and the existing controlled CPU fixtures. Runs were sequential, at most 16 MiB
of logical data per run, with temporary data deleted after each run. Raw measurements, the scripts and a generated
summary are listed in section 15.3.

> **M5-P2 update (2026-12-06).** The owner approved a configurable grouped commitment (P1-D1..P1-D6 = D-234..D-239).
> The experimental module `activations.store.experimental_sync` described here was removed; modes B and C now live in
> the single supported `BlockWriter` (`sync_mode = "group_payload"` / `"group_commit"`), the group record is the
> versioned `activation_group_commit/1`, and `sync_group_bytes` became `sync_group_logical_bytes` (with a separate
> physical bound). Two defects found during M5-P2 also affect the M5-P1 experiments below: committed blocks could be
> destroyed after an ordinary exception (C1, D-240) and group bounds could be exceeded by up to one block (C2, D-241);
> both are corrected. The raw M5-P1 measurements were not re-labelled; see `docs/M5_P2_STORAGE_OPTIMIZATION_REPORT.md`.

---

## 1. Executive summary

The 2-6 MiB/s M5 figure is not caused by one thing. On this machine it is the sum of five measurable cost groups.
Their weights depend strongly on block size. Shares below are for the default case: 64 KiB BF16 blocks, synchronous
writer, warm process, instrumented run of 2.54 s.

| rank | cost (default case, mode A) | share of the write interval | nature |
|---|---|---|---|
| 1 | **Per-block journal publication** through the M3 exclusive-publication primitive. Each block does `mkstemp`, a write, a metadata `fsync`, `os.link` and `unlink`, about 2.7 ms per block. | **27.7 %** | per block |
| 2 | **Row-level hashing.** The source row SHA-256 plus the transfer-verification row SHA-256, two calls per 1 KiB row. | **21.3 %** (all hashing 23.9 %) | per row, dominated by per-call overhead |
| 3 | **Tensor preparation and transfer**: synthetic rows, row copy, transfer verification and source release. | 12.8 % | per row / per byte |
| 4 | **Payload I/O.** Per-block payload `fsync` is 8.6 %. Read-back is 2.3 %. | 12.1 % | per block |
| 5 | **Metadata construction and validation.** Pydantic contracts, content-derived ids and record dicts. | 7.2 % | per block |
| - | Unattributed: harness loop, job construction and profiler residue. | 11.3 % | - |
| - | Trace-level publication, shard finalization and writer bookkeeping | 4.6 % | per trace / per shard |

Main findings:

* **`fsync` itself is not the dominant cost.** All synchronization calls together are 17 % of the interval: payload
  0.218 s plus metadata 0.211 s plus shard close. Per-block cost is dominated by the file-system *metadata* operations
  of exclusive publication. Temporary-file creation, write, hard link and unlink cost as much as the two fsyncs
  combined. On this NTFS volume, with Windows Defender real-time scanning enabled, per-file operations are expensive.
* **About 30 % of the published M5 figure at 64 KiB was one-time process warm-up.** Each M5 benchmark case ran in a
  fresh process. The first run in a process takes about 0.9 s longer than later runs: 3.00 s against 2.04-2.13 s.
  The original M5 child reproduces at 4.8-5.1 MiB/s for 64 KiB blocks, against 7.5-8.1 MiB/s warm.
* **Cost per block is about 4.9 ms in mode A; the volume-proportional part is about 1.2 s per 16 MiB.** These come
  from a fit at constant logical volume. That explains the M5 spread from 2.4 MiB/s at 16 KiB blocks to 6.9 MiB/s at
  256 KiB blocks. Even with no per-block cost, the current path would top out at about 13-14 MiB/s, limited by
  per-row hashing, transfer verification and copying.
* **Grouping the payload sync alone (mode B) gives little.** The interleaved median speed-up is 1.18-1.30×, because
  per-block journal publication remains. **Grouping the journal commitment as well (mode C) gives 1.6×** at 64 KiB
  blocks (5.9 → 9.7 MiB/s) and about 1.8× at 16 KiB blocks. With the asynchronous writer, C16 reaches 10.5 MiB/s.
  After grouping, the producer thread becomes the critical path; its time goes mainly to row hashing.
* **Every experimental configuration stored the identical logical corpus.** Coverage, per-layer content digests,
  trace logical-content digests and exact BF16/FP16/FP32 bits all matched. Crash recovery after real process
  termination at ten commitment boundaries, per mode, recovered exactly the committed prefix, bit for bit, with
  nothing invented or duplicated.
* **The trade-off is a larger pending-commitment window.** With groups of G blocks, up to G staged blocks, and their
  buffers, can be uncommitted at once. A process crash loses them. They are quarantined, never trusted. In the 16 MiB
  crash experiment, mode A recovered 136 blocks and C16 recovered 128 of 256. This is **not** equivalent to mode A.
  No OS-crash or power-loss durability claim is made for any mode.
* **Two scaling hazards are real but small at current sizes.** Both grow quadratically. Shard-inventory lookup cost
  0.49 s for 4,096 blocks in one shard. Sink job reaping visited 134k jobs for 520 jobs. Neither matters at the
  default shard and block sizes. Both can become material for long traces with small blocks.

Recommendations (section 14) are ranked by measured benefit. None has been adopted.

---

## 2. Baseline reproduction

### 2.1 Environment

| item | value |
|---|---|
| CPU | Intel Core i7-1195G7 @ 2.90 GHz, 4 cores / 8 logical CPUs |
| RAM | 15.7 GB |
| Storage | NVMe SSD (KINGSTON SNV3S500G), NTFS system volume C:, 498.9 GB, about 298 GB free |
| OS | Windows 11 Home 10.0.26300, AMD64 |
| Antivirus | Windows Defender real-time protection **enabled**, normal mode. It was not changed; changing system security settings is outside the task. |
| Software | Python 3.12.10, torch 2.14.0+cpu, safetensors 0.8.0, numpy 2.5.5. No zarr, zstandard, lz4, numcodecs, h5py or psutil. |
| Storage location | Temporary directories under the session scratch area on the system volume. This is the same volume as the M5 runs. |
| Cache | Warm OS page cache, not controlled. Cold-cache I/O is not separable on this machine without privileges. Reads in the write path are read-backs of just-written data and hit the cache. |

### 2.2 Reproduction of the M5 numbers with the unchanged M5 benchmark child

Command: `scripts/m5p1_storage_diagnosis.py`, group `reproduction`. This invokes
`scripts/m5_storage_benchmark.py --case` unchanged, in a fresh process per run, as M5 did. It uses the same seeds,
distribution, 16 MiB volume, BF16 native encoding, block and shard sizes and synchronous writer. There were 3
repetitions per case.

| case | M5 report MiB/s | runs | median MiB/s | min | max |
|---|---|---|---|---|---|
| layout-r16-s1M (16 KiB blocks, 1 MiB shards) | 2.5 | 3 | 2.4 | 2.3 | 2.4 |
| layout-r16-s8M | 2.0 | 3 | 2.4 | 2.1 | 2.5 |
| layout-r64-s1M (64 KiB blocks) | 4.2 | 3 | 4.8 | 4.6 | 4.9 |
| layout-r64-s8M | 4.3 | 3 | 5.0 | 4.9 | 5.1 |
| layout-r256-s1M (256 KiB blocks) | 6.2 | 3 | 6.7 | 6.6 | 6.7 |
| layout-r256-s8M | 6.3 | 3 | 6.9 | 6.7 | 6.9 |
| codec-none-normal (default 64 KiB blocks, 8 MiB shards) | 4.1 | 3 | 5.1 | 5.0 | 5.1 |

The M5 figures reproduce within about 20 %. The reproduction is slightly faster, consistent with run-to-run machine
state. The ordering by block size is identical. Shard size (1 vs 8 MiB) has no material effect.

### 2.3 Process warm-up

Four consecutive runs of the default case ran in one process (group `warmup`).

| run | write s | MiB/s | submit loop s | drain/close s | trace publication s |
|---|---|---|---|---|---|
| 1 | 2.999 | 5.3 | 2.904 | 0.013 | 0.082 |
| 2 | 2.083 | 7.7 | 1.954 | 0.025 | 0.104 |
| 3 | 2.041 | 7.8 | 1.918 | 0.017 | 0.106 |
| 4 | 2.130 | 7.5 | 2.022 | 0.017 | 0.090 |

The first run in a process pays about 0.9 s of one-time cost. This includes first use of torch kernels and pydantic
schema building, and likely first-touch file-system and antivirus effects. The published M5 benchmark measured exactly
this first run. All subsequent comparisons in this report use **warm** runs, with one warm-up per process.

### 2.4 Run-to-run variability

Variability between separate processes is larger than the effect of some configurations. In the per-configuration
series (section 9.2), mode A measured a 5.2 MiB/s median in one child process. In another child it measured 8.1
MiB/s (2.025 s, the overhead series). A configuration that is semantically identical to mode A (B1) measured 7.0
MiB/s in a third. Therefore:

* the **primary comparison is the interleaved experiment** (section 9.1). All configurations run in one process, with
  one warm-up each and five rounds in rotated order;
* per-configuration series are reported for their operation counts, memory, latency and window metrics, not for
  fine throughput differences;
* this report gives medians with observed min-max ranges and never a best single run.

---

## 3. Profiling methodology

### 3.1 Instrumentation

`src/selfcorr/activations/store/profiling.py` provides `Profiler` and the context manager `instrument(prof)`.

* The profiler keeps a **per-thread span stack**. Each span is keyed by its full call path, for example
  `block_write/journal_commit/create_exclusive/tmp_write/os.fsync`.
* It records calls, inclusive wall time, **self** wall time (inclusive minus children), inclusive thread CPU time
  (`time.thread_time`) and bytes where meaningful.
* Self times never overlap within a thread. Summing self times gives the attributed time of that thread. Unattributed
  time is the write interval minus the attributed main-thread time, reported explicitly.
* For async runs, the main (producer) thread and the `m5-block-writer` thread are reported **separately**. Writer-thread
  time runs concurrently and is never added to elapsed time.
* `instrument` patches functions and methods in place and restores all of them on exit, including on exceptions.
  Nothing is instrumented outside the context. The production code path contains no profiling hooks.

Instrumented operations, by category (`scripts/m5p1_summarize.py`, function `categorize`):

| category | spans |
|---|---|
| tensor preparation and transfer | synthetic row construction; buffer reservation; source ownership setup; transfer copy; row copy; transfer verification excluding its hashing; source release |
| hashing | source row SHA-256; transfer-verify row SHA-256; logical block SHA-256; physical block SHA-256; read-back SHA-256; layer digest construction |
| serialization and encoding | native tensor serialization; encode (identity for the native encoding) |
| payload I/O | staging open; payload append; payload flush; payload `fsync`; read-back I/O; shard close |
| journal publication | per-block `commit_block` or the experimental group record: canonical JSON, temporary-file creation, write, metadata `fsync`, `os.link`, `unlink` |
| metadata construction and validation | pydantic construction and validation of locator, block, commit record, shard entry and group record; content-derived ids (block, commit, group); the rest of `_write` (record dicts, `model_dump`) |
| shard finalization | shard close fsync; **full shard SHA-256 re-read**; shard manifest construction; exclusive link and manifest publication |
| trace-level publication | reconciliation; inventory lookup; index construction, validation, id hash and publication; record construction, validation, id hash and publication; digest re-serialization |
| writer bookkeeping | `submit` self time; `_flush_group` self time |
| sink bookkeeping (capture runs) | `_reap`; `_inflight_transfers`; `_emit`; `backpressure` |

SHA-256 calls are classified by the operation that preceded them in the same frame. A hash after `serialize` is
logical; after `encode` it is physical; after `readback_io` it is read-back.

### 3.2 Measurement harness

`src/selfcorr/activations/store/sync_experiments.py`, function `write_case`, mirrors the M5 benchmark write phase. It
uses the same synthetic rows, row hashing, `LayerDigest`, `BufferPool`, `SynchronousTransfer`, `BlockJob`,
`drain`/`finish_session`/`close` and `build_and_publish`, and the same timed interval. Mode A uses the unchanged
`BlockWriter`. The experimental modes use `make_writer(...)`. Extra outputs:

* phase times;
* operation counts from counters on `os.fsync`, `StagingShard.fsync` and `create_exclusive`;
* writer and pool statistics;
* grouping statistics;
* peak resident tensor bytes;
* disk usage.

`verify_corpus` reads every row of every trace back through the strict reader and compares bits with the regenerated
source. `logical_signature` reduces the stored corpus to its logical identity:

* per-trace logical content SHA-256 and storage status;
* per-layer stored position ranges and content SHA-256.

This identity deliberately excludes physical layout and representation-specific ids.

### 3.3 Correction applied during the investigation

In the first attribution pass, the grouped writer's `_write` override and its module-level encode, hash and id helpers
were not instrumented. Their cost appeared as "writer bookkeeping" for modes B and C. The instrumentation was
corrected, as was the categorization of `group_id_hash`. The attribution and scaling groups were rerun. All figures in
this report are from the corrected run. The first-pass raw data was overwritten in the results file.

---

## 4. Instrumentation overhead

Instrumented (P) and uninstrumented (U) runs alternated in one process after one warm-up: 3 + 3 runs, default case.

| writer | U median s | U range | P median s | P range | overhead |
|---|---|---|---|---|---|
| sync | 2.025 | 1.952-2.082 | 2.475 | 2.365-2.495 | **22.2 %** |
| async | 1.568 | 1.555-1.702 | 2.275 | 2.221-2.276 | **45.1 %** |

There are about 70,000 spans per 16 MiB run. A microbenchmark measured about 3 µs of profiler cost per wrapped call.
That inflates fine-grained, high-count categories most, above all the 32,768 row-hash calls per run. Async overhead
is larger because the profiler adds GIL contention between the producer and writer threads.

Consequences:

* attribution percentages are shares of the *instrumented* interval;
* row-level categories are overstated by roughly 0.1 s per run;
* throughput comparisons in sections 2, 6 and 9 use uninstrumented runs only.

---

## 5. Measured runtime attribution

Default case: 4 traces × 8 layers × 512 positions × 512 hidden, BF16, 64-row (64 KiB) blocks, 8 MiB shards, 16 MiB,
256 blocks. Instrumented run with the median write time of three, after a warm-up. Self times are in seconds.

### 5.1 Mode A (reference), synchronous writer: interval 2.536 s

| category | s | % | largest components |
|---|---|---|---|
| journal publication | 0.702 | 27.7 | metadata fsync 0.211; temp write 0.157; `os.link` 0.112; `mkstemp` 0.091; `unlink` and canonical JSON make up the rest |
| hashing | 0.607 | 23.9 | source row SHA 0.301; transfer-verify row SHA 0.238; layer digest 0.023; read-back SHA 0.018; logical and physical block SHA about 0.01 each |
| tensor preparation and transfer | 0.325 | 12.8 | transfer verification excl. hashing 0.118; row copy 0.112; synthetic rows 0.075 |
| payload I/O | 0.306 | 12.1 | payload fsync 0.218; read-back I/O 0.059; append 0.021; flush 0.007 |
| metadata construction and validation | 0.181 | 7.2 | pydantic 0.071; `_write` self 0.068; content ids 0.042 |
| trace-level publication | 0.076 | 3.0 | canonical JSON, index validation and id, record publication |
| shard finalization | 0.036 | 1.4 | full shard SHA-256 re-read 0.025 |
| serialization and encoding | 0.012 | 0.5 | |
| writer bookkeeping | 0.004 | 0.2 | |
| **unattributed** | **0.287** | **11.3** | harness loop: job, PositionSet and trace-id construction; profiler residue |

Operation counts per run:

* 524 `os.fsync`: 256 payload, 266 metadata temporary files, 2 shard closes;
* 266 exclusive publications: 256 block records, 2 shard manifests, 4 indexes, 4 storage records;
* 268 `os.link` (including 2 shard links) and 266 `mkstemp`;
* 16,384 source-row hashes plus 16,384 transfer-verify row hashes;
* 16 MiB each through the logical, physical and read-back block hashes, plus 16 MiB through the shard re-read hash.

### 5.2 Mode A, asynchronous writer: interval 2.626 s

| thread | category | s |
|---|---|---|
| producer (main) | hashing (source row 0.882; transfer-verify 0.492) | 1.406 |
| producer | tensor preparation and transfer | 0.595 |
| producer | trace-level publication | 0.146 |
| producer | unattributed | 0.447 |
| writer (concurrent) | journal publication | 1.091 |
| writer | payload I/O (fsync 0.235; read-back 0.121) | 0.423 |
| writer | metadata construction and validation | 0.226 |
| writer | hashing (block level) | 0.106 |

The writer thread is busy for 1.9 s of the 2.6 s interval, and the producer for about 2.2 s. Async mode overlaps them
and gains about 1.5× uninstrumented (section 9.1). Per-block journal publication on the writer thread is still the
largest single cost.

### 5.3 Mode C, group of 16 (experimental), sync writer: interval 2.009 s

* Journal publication drops from 0.702 s to **0.073 s**. Payload fsync drops from 0.218 s to **0.036 s**.
* Hashing (0.696 s) and tensor preparation (0.388 s) are unchanged and now make up 54 % of the interval.
* Metadata construction and validation rises slightly, from 0.181 s to 0.235 s. Group records re-validate every
  constituent record's derived commit id.
* Operation counts: 44 fsyncs (16 payload, 16 group records, 10 other publications, 2 shard closes) and 26
  `mkstemp`.

With the asynchronous writer (interval 2.105 s), the producer thread spends 1.109 s hashing and 0.461 s on
preparation. The writer thread is busy only 0.753 s. **The producer, not storage, is now the critical path.**

---

## 6. Per-block versus per-byte cost analysis

Constant logical volume: 2 traces × 8 layers × 1024 positions × 512 hidden, BF16, 16 MiB. Block size varied: 16, 64,
256 and 1024 rows, that is 16 KiB to 1 MiB. Shard limit 8 MiB; group byte limit raised to 16 MiB so that only the
block limit applies. Three uninstrumented warm repetitions each, plus one profiled repetition for A and C16.

| mode | block KiB | blocks | median write s | median MiB/s (min-max) | ms per block | journal bytes per block | payload syncs | journal publications |
|---|---|---|---|---|---|---|---|---|
| A | 16 | 1024 | 6.159 | 2.6 (2.4-2.6) | 6.0 | 1136 | 1024 | 1024 |
| B16 | 16 | 1024 | 5.184 | 3.1 (2.3-3.1) | 5.1 | 1136 | 64 | 1024 |
| C16 | 16 | 1024 | 3.406 | 4.7 (4.4-5.4) | 3.3 | 1155 | 64 | 64 |
| A | 64 | 256 | 2.625 | 6.1 (5.2-6.1) | 10.3 | 1135 | 256 | 256 |
| B16 | 64 | 256 | 2.141 | 7.5 (7.4-7.6) | 8.4 | 1135 | 16 | 256 |
| C16 | 64 | 256 | 1.633 | 9.9 (8.5-11.3) | 6.4 | 1154 | 16 | 16 |
| A | 256 | 64 | 1.519 | 10.6 (8.7-11.0) | 23.7 | 1138 | 64 | 64 |
| B16 | 256 | 64 | 1.297 | 12.3 (11.4-13.1) | 20.3 | 1138 | 4 | 64 |
| C16 | 256 | 64 | 1.264 | 12.7 (10.8-13.6) | 19.7 | 1157 | 4 | 4 |
| A | 1024 | 16 | 1.150 | 13.9 (10.3-14.6) | 71.9 | 1139 | 16 | 16 |
| B16 | 1024 | 16 | 2.005 | 8.0 (7.5-10.3) | 125.3 | 1139 | 2 | 16 |
| C16 | 1024 | 16 | 1.122 | 14.3 (11.5-14.8) | 70.1 | 1176 | 2 | 2 |

The B16 result at 1 MiB blocks is an outlier. Its three repetitions were all slower than both neighbours, and a
2-sync configuration cannot need more synchronization work than A's 16. It is treated as environmental noise, not as
an effect.

Least-squares fit of median write seconds = fixed + per-block × blocks, with logical bytes constant:

| mode | per-block cost | volume-proportional part (16 MiB) | implied ceiling as block count → 0 |
|---|---|---|---|
| A | **4.88 ms** | 1.21 s | about 13 MiB/s |
| B16 | 3.60 ms | 1.44 s (1.0 s without the outlier) | - |
| C16 | **2.26 ms** | 1.09 s | about 15 MiB/s |

Profiled per-category self time (main thread, s) by block size:

| mode | block rows | prep/transfer | hashing | payload I/O | journal publication | metadata | trace publication |
|---|---|---|---|---|---|---|---|
| A | 16 | 0.483 | 0.768 | 1.164 | **2.834** | 0.690 | 0.252 |
| A | 64 | 0.444 | 0.795 | 0.347 | 0.779 | 0.206 | 0.086 |
| A | 256 | 0.376 | 0.722 | 0.127 | 0.197 | 0.051 | 0.032 |
| A | 1024 | 0.375 | 0.697 | 0.076 | 0.050 | 0.021 | 0.019 |
| C16 | 16 | 0.435 | 0.707 | 0.336 | 0.276 | 0.866 | 0.246 |
| C16 | 64 | 0.376 | 0.666 | 0.120 | 0.063 | 0.228 | 0.072 |
| C16 | 256 | 0.361 | 0.654 | 0.061 | 0.016 | 0.061 | 0.027 |
| C16 | 1024 | 0.354 | 0.650 | 0.038 | 0.007 | 0.020 | 0.019 |

Interpretation:

* **Per-block costs** are journal publication (about 2.8 ms per block in A), payload fsync and read-back (about 1.1
  ms), and metadata construction and validation (about 0.7 ms). They scale with block count and explain the 16 KiB
  versus 256 KiB gap in M5.
* **Volume-proportional costs**, about 1.1-1.2 s per 16 MiB, come from row-level hashing (about 0.7 s), tensor
  preparation and transfer (about 0.37 s) and shard finalization. They are constant across block sizes because the
  **row count** is constant (16,384 rows). Row hashing is a per-*row* cost, dominated by per-call overhead:
  `tensor_sha256` measured 13.1 µs per 1 KiB row (75 MiB/s) against 1.5 GB/s for one bulk SHA-256 pass. At realistic
  hidden sizes (4096: 8 KiB rows) the same function reaches 443 MiB/s. **The synthetic hidden size of 512 exaggerates
  this cost relative to real models.**
* **Hashing volume per logical MiB.** Each logical byte is hashed **six times**:
  1. source row;
  2. transfer-verify row;
  3. logical block;
  4. physical block (identical bytes under the native encoding);
  5. read-back;
  6. full shard re-read at finalization.

  On top of that come per-row layer-digest updates and content-derived ids over canonical JSON.
* **Synchronization operations per MiB.**
  * Mode A: 2 fsyncs per block, so 128 per MiB at 16 KiB blocks and 2 per MiB at 1 MiB blocks, plus about 0.6 per
    MiB of finalization and publication metadata.
  * Mode C with group G: 2/G per block.
* **Metadata bytes per block** are about 1.14 KB of per-block journal record, independent of block size: 7 % of a 16
  KiB block, 0.1 % of a 1 MiB block. Group records cost about 20 bytes more per block (1,155 vs 1,136 at G=16). At
  G=1 they cost about 300 bytes more (C1 journal 368,756 vs 290,680 bytes in total).
* At 16 KiB blocks, C16's metadata validation (0.866 s) exceeds A's (0.690 s). Group records re-validate every
  constituent record on construction and on journal read.

---

## 7. Synchronization operation counts

Default case, 256 blocks of 64 KiB, 2 shards, 4 traces. Counts are exact from instrumented counters; the same counts
appear in every repetition.

| config | payload syncs | journal publications | total `os.fsync` | exclusive publications (M3 primitive) | temp files (`mkstemp`) |
|---|---|---|---|---|---|
| A (reference) | 256 | 256 per-block | 524 | 266 | 266 |
| B1 | 256 | 256 per-block | 524 | 266 | 266 |
| B4 | 64 | 256 per-block | 332 | 266 | 266 |
| B16 | 16 | 256 per-block | 284 | 266 | 266 |
| B64 | 4 | 256 per-block | 272 | 266 | 266 |
| C1 | 256 | 256 group records | 524 | 10 (+256 group) | 266 |
| C4 | 64 | 64 group records | 140 | 10 (+64 group) | 74 |
| C16 | 16 | 16 group records | 44 | 10 (+16 group) | 26 |
| C64 | 4 | 4 group records | 20 | 10 (+4 group) | 14 |

The 10 non-block publications are 2 shard manifests, 4 indexes and 4 storage records. Group records use their own
exclusive-publication implementation (`publish_group_record`), with the same create-temp, fsync, link, unlink
semantics and an extra fault seam. They are therefore counted separately from `create_exclusive`. No configuration
performs a directory fsync. Neither does M3/M5: NTFS metadata journaling is relied on, as before.

---

## 8. Experimental synchronization architecture

Source: `src/selfcorr/activations/store/experimental_sync.py`. Every public name is marked EXPERIMENTAL, and the
module docstring states that it is not an approved policy.

### 8.1 Modes

| mode | `sync_mode` value | payload | commitment |
|---|---|---|---|
| A | `per_block` (default, unchanged `BlockWriter`) | append, fsync, read-back verification per block | one per-block record published exclusively per block |
| B | `experimental_group_payload` | append, flush, read-back verification per block; **one fsync per group** | after the group fsync, the unchanged per-block records, in sequence order |
| C | `experimental_group_commit` | as B | after the group fsync, **one immutable `GroupCommitRecord`** (`group-{first:08d}-{last:08d}.json`) listing the exact constituent `BlockCommitRecord`s with their expected digests |

### 8.2 Invariants kept by B and C

* Every block is serialized, hashed (logical, then physical), appended and **read back and verified against its
  physical SHA-256 before it joins a group**. Verification scope is unchanged. All hash and verification operations
  of mode A also run in B and C.
* A block's job is marked durable, its buffer released and its record appended to the shard inventory **only after**
  its group's payload fsync and its commitment record (B) or group record (C) are published. No block is reported
  committed before its commitment exists.
* A pending group keeps its buffers in state `write_pending`. The test `test_pending_group_holds_its_buffers_until_commit`
  checks this.
* The `GroupCommitRecord` contract validates:
  * a content-derived `group_id`;
  * consecutive sequences;
  * one store and one shard;
  * unique blocks;
  * contiguous byte ranges matching each locator;
  * `payload_end` equal to the last block's end;
  * each constituent's own commit-id validation.
* Recovery (`GroupJournalStore.journal`) accepts a group file only if:
  * it validates;
  * its name matches its sequence range;
  * no sequence appears twice, whether in a group or per-block file.

  The unchanged M5 recovery then verifies every constituent block's bytes against the **recorded** digest. Expected
  checksums are never derived from surviving bytes.
* **The reference backend is not reinterpreted or weakened.** `LocalActivationStore.journal` fails closed on group
  files: a "malformed block commit record" error, tested. Group journals are readable only through the explicitly
  experimental `GroupJournalStore`.

### 8.3 Group limits and flushing

| limit | rule |
|---|---|
| block limit | `sync_group_blocks`, clamped to `max_buffers - 1` (`effective_sync_group_blocks`), so a pending group can never hold every reusable buffer |
| byte limit | `sync_group_bytes` (default 4 MiB). A group is closed before a block would exceed it. |
| shard boundary | a group never spans shards. It is closed before the shard rolls over and before shard finalization. |
| session boundary | `drain`, `finish_session` and `close` flush. `finish_session` in async mode reports pending while a group or a group commitment of the session is in progress. |
| buffer-pool pressure | a group is closed when the pool cannot reserve another block (`buffer_pool_pressure`) |
| elapsed time | optional `sync_group_max_age_s`. The sync writer checks on submission and in `poll()`, which sink backpressure calls. The async worker checks when its queue wait times out. |

Incompatible configurations are reported and clamped, not deadlocked. Examples:

* G=64 with the sink's default `max_buffers=16` runs as effective G=15;
* the benchmark run `C64-originalpool` with an 8-buffer pool ran with 8-block groups.

Settings below 2 buffers for grouped modes are refused.

### 8.4 Binding to execution identity

`CaptureStorageConfig` gains `sync_mode`, `sync_group_blocks`, `sync_group_bytes` and `sync_group_max_age_s`.

* For `per_block`, `digest()` excludes these keys, so the M5 configuration digest is byte-identical. This is tested
  against the explicit pre-M5-P1 formula.
* For any grouped mode, the digest includes the mode, the requested and effective group blocks, the byte limit and the
  age limit. The M4/M5 resume checks therefore refuse to mix storage produced under different synchronization
  settings.
* `sink.stats()` reports `storage_sync_*`, the mode and the effective group size.

### 8.5 Process-crash versus OS-crash durability

The crash tests here and in M5 terminate a **process** (`os._exit`). Data handed to the OS survives a process crash
whether or not it was fsynced. These tests therefore establish:

* the correctness of the commitment protocol and recovery;
* that nothing uncommitted is trusted;

They **do not** establish OS-crash or power-loss durability for any mode, A included.

For an OS crash, mode B and C rely on ordering:

* the payload fsync precedes publication of any commitment covering it;
* the commitment record is fsynced before its link;
* NTFS metadata journaling keeps the link.

Mode A relies on the same ordering per block. No stronger claim is made.

---

## 9. Benchmark results with repeated measurements

### 9.1 Primary comparison: interleaved in one process

All 11 configurations ran in one child process. Each had one warm-up, then 5 rounds in a rotated and alternately
reversed order. Default case (16 MiB, 64 KiB blocks, 8 MiB shards), byte limit 4 MiB, pool sized for the group.

| config | writer | median write s | min-max s | median MiB/s | speed-up vs A | payload syncs | journal pubs | fsyncs | max uncommitted blocks | bitwise | logical = A |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | sync | 2.699 | 2.522-3.318 | 5.9 | 1.00 | 256 | 256 | 524 | 1 | yes | yes |
| B1 | sync | 2.743 | 2.650-3.255 | 5.8 | 0.98 | 256 | 256 | 524 | 1 | yes | yes |
| B4 | sync | 2.282 | 2.253-3.132 | 7.0 | 1.18 | 64 | 256 | 332 | 4 | yes | yes |
| B16 | sync | 2.131 | 2.080-3.874 | 7.5 | 1.27 | 16 | 256 | 284 | 16 | yes | yes |
| B64 | sync | 2.080 | 1.958-3.489 | 7.7 | 1.30 | 4 | 256 | 272 | 64 | yes | yes |
| C1 | sync | 2.990 | 2.759-5.160 | 5.4 | 0.90 | 256 | 256 | 524 | 1 | yes | yes |
| C4 | sync | 2.605 | 1.777-2.794 | 6.1 | 1.04 | 64 | 64 | 140 | 4 | yes | yes |
| C16 | sync | 1.642 | 1.473-2.666 | 9.7 | **1.64** | 16 | 16 | 44 | 16 | yes | yes |
| C64 | sync | 1.680 | 1.391-2.341 | 9.5 | 1.61 | 4 | 4 | 20 | 64 | yes | yes |
| A | async | 1.834 | 1.736-2.411 | 8.7 | 1.47 | 256 | 256 | 524 | 1 | yes | yes |
| C16 | async | 1.522 | 1.476-1.910 | 10.5 | **1.77** | 16 | 16 | 44 | 16 | yes | yes |

Reading:

* **B1 ≈ A and C1 ≈ A** (C1 slightly slower: larger records, extra validation). The grouping machinery adds no
  measurable cost at G=1.
* **Mode B** saturates at about 1.3×. Payload fsyncs are about 0.85 ms each; removing 252 of 256 saves at most about
  0.2 s.
* **Mode C** is the only variant that removes the dominant per-block cost. Most of the gain arrives by G=16; G=64
  adds nothing measurable because the remaining time is row hashing and preparation.
* C4's median (1.04×) is below what its operation counts imply. Its range (1.78-2.79 s) overlaps C16's. This is
  within this machine's noise; the trend over G is consistent across sections 6, 9.1 and 9.2.
* **Async** helps A considerably (1.47×) but C16 only modestly over sync C16 (1.77 vs 1.64). Once journal publication
  is grouped, the producer thread is the bottleneck (section 5.3).

### 9.2 Per-configuration series

One process per configuration; 3 repetitions after a warm-up; default case.

| config | eff. group blocks / bytes | median MiB/s (min-max) | groups (mean) | max uncommitted blocks / KiB | group latency median / max ms | payload sync s / journal s | peak pool KiB | producer waits (s) | peak WS MiB | store disk MiB | clean-store recovery s | bitwise | logical = A |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sync-A | 1 / - | 5.2 (5.0-6.7) | 256 (1) | 1 / 64 | - | - | 64 | 0 | 242 | 16.5 | 0.004 | yes | yes |
| sync-B1 | 1 / 4096 | 7.0 (6.9-7.0) | 256 (1) | 1 / 64 | 3.4 / 6.4 | 0.222 / 0.664 | 64 | 0 | 242 | 16.5 | 0.006 | yes | yes |
| sync-B4 | 4 / 4096 | 7.6 (7.5-8.1) | 64 (4) | 4 / 256 | 24.0 / 54.2 | 0.078 / 0.707 | 256 | 0 | 242 | 16.5 | 0.004 | yes | yes |
| sync-B16 | 16 / 4096 | 8.3 (8.3-8.3) | 16 (16) | 16 / 1024 | 105.7 / 122.2 | 0.030 / 0.603 | 1024 | 0 | 242 | 16.5 | 0.005 | yes | yes |
| sync-B64 | 64 / 4096 | 8.6 (8.4-8.6) | 4 (64) | 64 / 4096 | 424.0 / 449.0 | 0.015 / 0.582 | 4096 | 0 | 243 | 16.5 | 0.005 | yes | yes |
| sync-C1 | 1 / 4096 | 6.4 (6.3-6.5) | 256 (1) | 1 / 64 | 4.1 / 7.4 | 0.220 / 0.870 | 64 | 0 | 242 | 16.5 | 0.006 | yes | yes |
| sync-C4 | 4 / 4096 | 8.5 (6.9-9.8) | 64 (4) | 4 / 256 | 24.9 / 52.8 | 0.584 / 0.349 | 256 | 0 | 242 | 16.5 | 0.006 | yes | yes |
| sync-C16 | 16 / 4096 | 9.2 (9.1-9.3) | 16 (16) | 16 / 1024 | 85.8 / 114.1 | 0.271 / 0.159 | 1024 | 0 | 242 | 16.5 | 0.011 | yes | yes |
| sync-C64 | 64 / 4096 | 11.7 (11.2-13.1) | 4 (64) | 64 / 4096 | 323.8 / 355.8 | 0.038 / 0.099 | 4096 | 0 | 243 | 16.5 | 0.006 | yes | yes |
| async-A | 1 / - | 8.9 (7.0-9.7) | 256 (1) | 1 (+4 queued) / 64 | - | - | 320 | 3 (0.027) | 243 | 16.5 | 0.005 | yes | yes |
| async-B16 | 16 / 4096 | 8.5 (8.2-8.9) | 16 (16) | 16 / 1024 | 99.1 / 152.0 | 0.030 / 0.716 | 1088 | 16 (0.398) | 243 | 16.5 | 0.005 | yes | yes |
| async-C16 | 16 / 4096 | 11.9 (11.1-11.9) | 16 (16) | 16 / 1024 | 73.7 / 83.6 | 0.030 / 0.148 | 1152 | 1 (0.004) | 244 | 16.5 | 0.005 | yes | yes |
| async-C64 | 64 / 4096 | 11.8 (11.3-13.3) | 4 (64) | 64 / 4096 | 310.5 / 321.1 | 0.018 / 0.122 | 4352 | 2 (0.018) | 245 | 16.5 | 0.005 | yes | yes |
| sync-C64, byte limit 1 MiB | 64 / 1024 | 12.1 (11.6-12.3) | 16 (16) | 16 / 1024 | 71.7 / 88.6 | 0.029 / 0.131 | 1024 | 0 | 242 | 16.5 | 0.004 | yes | yes |
| sync-C64, 8-buffer pool | 64 → 8 by pool | 11.1 (10.4-11.5) | 32 (8) | 8 / 512 | 33.1 / 40.2 | 0.045 / 0.180 | 512 | 0 | 243 | 16.5 | 0.005 | yes | yes |

Notes:

* Between-process drift is visible here. sync-A at 5.2 MiB/s against B1 at 7.0 MiB/s is not a real difference
  (section 2.4). Use section 9.1 for throughput comparisons.
* All runs have the same physical and logical bytes: 16,830,770 B of shards for 16,777,216 B logical. Metadata is
  0.436 MB (A, B), 0.441 MB (C16) and 0.514 MB (C1).
* No pool backpressure waits occurred in any configuration. The pool was sized for the group, and the byte and age
  bounds held. In async B16 the producer waited 0.4 s on the full writer queue, because per-block journal publication
  is slow. Async C16 waited 0.004 s.
* The `payload sync s` column for sync-C4 (0.584 s) includes one unusually slow fsync burst, which the max latency
  shows. It is not a structural difference.
* Peak process working set was 242-245 MiB in every configuration. Peak resident tensor bytes, from the pool's peak,
  scale with G × block size, up to 4.25 MiB for async C64.

### 9.3 Format baselines (not equivalent-integrity comparisons)

The M5 report's Safetensors and NumPy-memmap figures stand unchanged. They are format baselines only:

* `save_file` writes one file per trace;
* `open_memmap(...).flush()` writes to the OS without `fsync`;
* there are no row, block or read-back checksums;
* there is no exclusive or atomic publication, no journal, no coordinate inventory and no crash recovery
  (`benchmark.py`, `run_reference_formats`).

A readable tensor file is not evidence of equivalent correctness. No experimental mode here is compared against them as
a candidate.

---

## 10. Uncommitted-data and memory trade-offs

The pending-commitment window is the set of blocks that are staged, and possibly synced, but not yet committed. In
mode A it is at most the one block being written, plus up to `max_pending_jobs` (4) queued jobs in async mode. Queued
jobs have no staged bytes. In B and C it is up to the effective group size, bounded by block count, bytes and pool,
plus the same queue in async mode.

| config | max uncommitted blocks (measured) | max uncommitted KiB | group latency median / max | memory held by pending buffers |
|---|---|---|---|---|
| A | 1 | 64 | - (per block, about 3-10 ms) | 1 block |
| B4 / C4 | 4 | 256 | 24-25 / 53-54 ms | 4 blocks |
| B16 / C16 | 16 | 1024 | 74-106 / 84-152 ms | 16 blocks |
| B64 / C64 | 64 | 4096 | 310-424 / 321-449 ms | 64 blocks |
| C64 with 1 MiB byte limit | 16 | 1024 | 72 / 89 ms | 16 blocks |

Low volume with elapsed-time bounds: 1 trace, 2 layers, 32 blocks of 8 KiB, 20 ms between submissions, C64.

| config | groups | max uncommitted blocks | group latency median / max | flush reasons |
|---|---|---|---|---|
| sync, no age limit | 1 | 32 | 742 / 742 ms | drain 1 |
| sync, 0.1 s age limit | 7 | 5 | 113 / 125 ms | age 6, drain 1 |
| async, no age limit | 1 | 32 | 713 / 713 ms | drain 1 |
| async, 0.1 s age limit | 7 | 6 | 106 / 111 ms | age 6, drain 1 |

Without an age bound, a low-volume session holds its whole output uncommitted until a boundary. In a long real
decode, that could be minutes. With a 0.1 s bound, the window is about 0.1 s plus one submission interval.

**Consequence of a crash:** blocks in the window are lost, and recovery quarantines their bytes. In the capture
pipeline the sink records them as unstored storage failures. The model is never regenerated (M5 D-rules). The larger
window is therefore an **availability** cost: more original activations can be lost. It is not a correctness cost,
because nothing uncommitted is ever trusted. It is not equivalent to mode A.

---

## 11. Crash-recovery results

### 11.1 Real process termination at every commitment boundary (tests)

`tests/unit/test_m5p1_sync_experiments.py::test_process_crash_recovers_exactly_the_committed_blocks` covers 20 cases:
modes B and C, G=4, 16 blocks of 1 KiB, 8 blocks per shard. A child process runs the write phase and calls
`os._exit(77)` at the fault seam. The parent then:

1. checks that no storage record is visible and that readers refuse every trace;
2. runs `recover_store` on a `GroupJournalStore`;
3. requires a clean, conflict-free result with no unverifiable blocks, and idempotence on a second pass;
4. reads every recovered block and compares it bit for bit with the source;
5. requires the recovered coordinates to be duplicate-free and **exactly the expected committed prefix**;
6. requires quarantine exactly when uncommitted staged bytes existed;
7. publishes trace-level artifacts from the recovered evidence only for traces fully committed. Other traces stay
   unreadable.

| boundary | point / hit | B committed | C committed |
|---|---|---|---|
| before the first block is staged | `before_block_write` 1 | 0 | 0 |
| during block writing | `mid_block_write` 3 | 0 | 0 |
| between blocks of a pending group | `after_block_append` 2 | 0 | 0 |
| after staging, before group sync | `before_group_sync` 2 | 4 | 4 |
| after sync, before commitment | `after_group_sync` 2 | 4 | 4 |
| during temporary group-journal writing (C) / part of a group's per-block records published (B) | `group_journal_tmp_written` 2 (C); `after_commit_record` 6 (B) | 6 | 4 (the `.tmp` remains and is never evidence) |
| after commitment, before bookkeeping | `after_group_commit` 2 (C); `after_commit_record` 8 (B) | 8 | 8 |
| during shard finalization | `after_shard_link` 1 | 8 | 8 |
| after shard publication, before the index | `after_shard_manifest` 1 | 8 | 8 |
| after the index, before the record | `after_index_publish` 1 | 16 | 16 |

Mode B can commit part of a group: its records are individual, so 6 of 8 is valid. Mode C commits all of a group or
none of it.

### 11.2 Validation checklist (request section 7)

| # | requirement | evidence |
|---|---|---|
| 1 | committed blocks remain independently recoverable | crash test: every committed block is recovered and compared bit for bit |
| 2 | no uncommitted block classified committed | crash test: recovered set equals the expected committed prefix exactly |
| 3 | uncommitted or unverifiable data preserved or quarantined | crash test: quarantine present exactly when uncommitted staged bytes existed; corruption tests |
| 4 | expected checksums never reconstructed from surviving bytes | `test_internally_consistent_wrong_digest_is_never_trusted`: a self-consistent group record with a wrong digest leaves the block unverifiable; M5 recovery path unchanged |
| 5 | duplicate recovery publishes no duplicate coordinates | idempotence, no duplicate coordinates; duplicate sequence refused (`committed twice`) |
| 6 | conflicting artifacts preserved, not overwritten | group publication refuses different content at an existing name (`PublicationConflict`); M5 conflict tests unchanged |
| 7 | no interrupted or missing state authorizes regeneration | unchanged M5 sink and end-to-end tests: the grouped path uses the same sink failure accounting; no regeneration path exists |
| 8 | committed and uncommitted scopes reported accurately | `RecoveryReport` counts and quarantine; group-failure test: 4 durable, 4 failed, 8 not submitted |
| 9 | readers cannot consume incomplete artifacts | crash test: `ArtifactUnavailable` before recovery and for incomplete traces |
| 10 | buffer ownership, backpressure and cleanup safe | buffers held until commit; small pools close groups (no deadlock); group failure releases correctly |

### 11.3 Corruption and malformed-metadata tests

* Wrong digest inside a re-derived, self-consistent group record: exactly one block unverifiable, 7 recovered,
  quarantine, clean.
* Truncated last constituent; flipped payload byte: one block unverifiable, 7 recovered, quarantined, idempotent.
* Missing constituent or sequence gap; inconsistent byte range: contract refusal.
* File name not matching its range: journal refusal (`sequence range`).
* Duplicate sequence across group and per-block files: journal refusal (`committed twice`).
* Reference backend reading group files: fails closed.

### 11.4 Recovery timing at 16 MiB (diagnosis harness)

Real termination at the 137th of 256 blocks (`mid_block_write`).

| mode | blocks recovered / 256 | staged bytes before recovery | recovery s | bitwise | duplicates | unverifiable | quarantined | clean | idempotent |
|---|---|---|---|---|---|---|---|---|---|
| A | **136** | 557,056 | 0.093 | yes | no | 0 | 1 | yes | yes |
| B16 | **128** | 557,056 | 0.025 | yes | no | 0 | 1 | yes | yes |
| C16 | **128** | 557,056 | 0.030 | yes | no | 0 | 1 | yes | yes |

At the time of the crash, the open shard held 8 blocks and part of a ninth. Mode A had committed the 8 complete
blocks. In B16 and C16 those 8 blocks were still a pending group: verified on disk but uncommitted. They were
quarantined, not recovered. **This is the larger loss window, measured.** Recovery on a clean store took 4-11 ms in
every configuration.

---

## 12. Native-bit and coordinate-integrity results

* **Exact bits.** Every configuration in sections 9.1 and 9.2 and every scaling run read back every row through the
  strict reader, compared bit for bit with the regenerated source: all equal. A dedicated test covers BF16, FP16 and
  FP32 with uniformly random bit patterns, which include NaN, Inf and subnormal encodings, in modes A and C.
* **Logical identity.** For every configuration the logical signature matched mode A:
  * per-trace logical content SHA-256 and storage status `complete`;
  * per-layer stored position ranges and content SHA-256.

  Physical ids (block ids, commit ids, index and record ids) legitimately differ only where the representation
  differs. Native-encoding block ids are content-derived and identical across modes.
* **Storage-backed capture.** On the tiny model, four grouped configurations produced records that are bitwise the
  in-memory reference: B4; C4; C16 async; C8 with a 10 ms age limit. Each test parametrization is a fresh capture.
* **Equivalence tests at scale.** `test_grouped_modes_store_the_identical_logical_corpus` covers 7 parametrizations
  over sync and async writers and over group, byte and shard boundaries. Each asserts identical logical signatures
  and the exact expected payload and journal synchronization counts.

---

## 13. Identified scaling bottlenecks

| # | bottleneck | measured | growth | relevance |
|---|---|---|---|---|
| 1 | per-block exclusive journal publication | about 2.7 ms per block (2.8 ms at 16 KiB); 28 % of the default interval; about 45 % at 16 KiB blocks | linear in blocks | **dominant at current block sizes** |
| 2 | row-level hashing (source and transfer verify) | 13 µs per call at hidden 512; about 0.55-0.7 s per 16 MiB | linear in rows; per-call overhead | dominant after grouping; smaller at realistic hidden sizes |
| 3 | payload fsync per block | 0.85 ms each (microbenchmark 0.54 ms at 64 KiB, 1.17 ms at 1 MiB) | linear in blocks | 9 % default |
| 4 | per-block metadata construction and validation | about 0.7 ms per block | linear in blocks | 7 % default, 11 % at 16 KiB |
| 5 | transfer copy and verification | about 0.33 s per 16 MiB | linear in bytes and rows | 13 % |
| 6 | process warm-up | about 0.9 s once per process | constant | inflates short benchmarks, about 30 % of M5's 64 KiB result |
| 7 | shard-inventory lookup (`check_blocks_published`) | 0.3 ms (64 blocks per shard); 2.1 ms (256); 25 ms (1,024); **0.49 s (4,096)** | **quadratic in blocks per shard** | negligible at default 128 per shard; material for small blocks in large shards; called twice per trace when layer digests are not supplied |
| 8 | sink job reaping (`_reap`, `_inflight_transfers`) | 1.7 ms (72 jobs); 4.8 ms (136); 14.8 ms (264); **46.8 ms (520)** | **quadratic in jobs per session** (about 0.35 µs per job visit) | measured small. Projection, not a measurement: 1,024 jobs × 2,048 calls is about 0.7 s per trace; one-row blocks over 65k jobs would be tens of seconds |
| 9 | shard finalization re-hash | about 25 ms per 16 MiB | linear in bytes | 1.4 % |
| 10 | double serialization in `publish_index`/`publish_record` | 1.7 ms per 256-block index | per trace | < 0.5 % |

---

## 14. Prioritized optimization recommendations (none adopted)

| rank | candidate | bottleneck addressed | expected benefit (measured basis) | invariant at risk | how equivalence would be validated | changes the pending-data window? | owner approval |
|---|---|---|---|---|---|---|---|
| 1 | **Grouped journal commitment (mode C)**, bounded by blocks, bytes, pool and an age limit | #1, #3 | 1.6× at 64 KiB (sync), 1.8× at 16 KiB; async C16 1.77× | commitment atomicity; a new on-disk record format; recovery must understand group records; larger loss window | the M5-P1 test suite (bits, logical signature, 20 crash boundaries, corruption); a format-version decision; extend M5's 9-boundary crash tests to the sink path | **yes**: up to G blocks plus queue | **yes**: format, policy and acceptable window |
| 2 | **Larger default blocks** (for example 256 KiB) with the per-block protocol unchanged | #1, #3, #4 | 1.7-1.8× for mode A (6.1 → 10.6 MiB/s at constant volume) with **no** synchronization change | partial-read granularity; buffer memory per block; bytes lost per in-flight block | existing M5 tests plus the logical-signature comparison; reader window tests | in bytes per block only | **yes**: storage layout default (an M5 decision) |
| 3 | **Cheaper row hashing with identical digests**: hash the bytes of a contiguous row without the per-call tensor reshape, view and `numpy` chain, or hash all rows of a chunk in one vectorized pass that yields the same per-row digests | #2 | up to about 0.4 s per 16 MiB at hidden 512 (about 20 %); less at realistic hidden sizes | none if digests are bit-identical; verification is kept, not removed | property tests: per-row digests identical to `tensor_sha256` for all dtypes and shapes, including non-contiguous inputs | no | no for an internal implementation change; report it |
| 4 | Grouped payload sync only (mode B) | #3 | 1.2-1.3× | per-block records keep metadata semantics; larger window | as rank 1 | **yes** | **yes** |
| 5 | Validated block-id map for shard-inventory lookup | #7 | removes quadratic growth (0.49 s → about 1 ms at 4,096 blocks per shard) | none: same comparison of offset, length and digest | existing integrity tests; a duplicate-id manifest must still fail | no | no |
| 6 | Incremental reap cursor and in-flight counter in the sink | #8 | removes quadratic growth | job-order semantics of layer digests; release of failed jobs | existing sink, ownership and storage-edge tests; a long-trace regression test | no | no |
| 7 | Avoid re-validating group constituents twice; cache content ids already derived | #4 | about 0.1-0.2 s per 16 MiB in C | contract validation on read must stay | contract tests unchanged; validation at the trust boundary (journal read) kept | no | yes, if any contract validation is skipped |
| 8 | Single serialization for index and record digests | #10 | < 0.5 % | none | digest equality tests | no | no |
| - | Removing read-back, logical, physical or shard re-hash verification | - | 3-5 % | **verification scope** | - | - | **not recommended**: verification is not removed because it is expensive |

These candidates combine. With C16 plus identical-digest row hashing in async mode, the producer path would bound
throughput: roughly 13-16 MiB/s on this machine, by extrapolation from the attribution, not measured. Larger gains
would need a different transfer and verification pipeline, which is beyond this investigation.

---

## 15. Remaining limitations

### 15.1 Measurement limitations

* **Single machine and file system**: NTFS on a consumer NVMe drive under Windows with Defender real-time scanning.
  Per-file costs (`mkstemp`, `link`, `unlink`) are likely much lower on Linux ext4 or XFS, and fsync latency differs
  by device. Relative rankings may change on the production host. Defender's contribution was not isolated, because
  changing security settings is outside the scope.
* **Noise.** Single-run differences under about 15-20 % are not meaningful here (sections 2.4 and 9.1).
* **Profiler overhead** of 22 % (sync) and 45 % (async) inflates high-count categories. Percentages are approximate.
* **Synthetic shape.** Hidden size 512 makes per-row costs about 6× more significant than at hidden 4096. The
  benchmark row source is synthetic, not a model forward.
* **Cache.** The page cache was warm. Read-backs hit memory. Cold-device reads were not measured.
* **No OS-crash or power-loss testing** for any mode (section 8.5).
* **Projections are marked as such.** Section 13 row 8 and the combined estimate in section 14 are extrapolations.

### 15.2 Resource envelope

Runs were sequential, one child at a time: 80 child processes over three invocations. The first invocation's
warm-up child hung on an undrained output pipe. It was stopped, the driver was fixed to write child output to files,
and the remaining groups were rerun. No partial results from the hung child are used.

| item | planned | observed |
|---|---|---|
| maximum temporary disk per child | 48 MiB, raised to 64 MiB in the final plan | **52.6 MiB** (store plus staging) |
| maximum child working set | 712 MiB | **354 MiB** |

No leftover work directories. All synthetic stores were deleted.

### 15.3 Artifacts

* scripts:
  * `scripts/m5p1_storage_diagnosis.py`, the driver; `--only` selects experiment groups;
  * `scripts/m5p1_summarize.py`, which generates the tables;
* library:
  * `profiling.py`, `experimental_sync.py` and `sync_experiments.py` under `src/selfcorr/activations/store/`;
  * `sink.py`: experimental configuration keys and stats;
* raw machine-readable measurements: `m5p1_diagnosis_results.json`. The generated summary is
  `m5p1_diagnosis_summary.md`. Both are in the review archive (`measurements/`).

### 15.4 Not done (out of scope or not permitted)

* no change to the normal writer default;
* no production synchronization policy;
* no removal of verification;
* no broad performance rewrite;
* no GPU, model download, pretrained model or multi-gigabyte workload;
* no M6 work.

---

## 16. Decisions requiring owner approval

1. **Adopt any grouped mode at all.** This decides whether a larger pending-commitment window, and therefore more
   original activations lost on a process or OS crash, is acceptable in exchange for about 1.6-1.8× throughput. If
   so, the owner must also set the maximum window: blocks, bytes and age. The measurements support C with G=16 and an
   age bound of about 0.1-1 s as the efficient point, but this report does not select it.
2. **The group-commit record format.** It is a new, versioned on-disk journal record
   (`activation_group_commit_experimental`, version 1). Adopting it requires a format-version decision, a
   reader/recovery compatibility rule, and a decision on whether the reference backend should ever accept it. Today it
   fails closed.
3. **Default block layout.** Larger blocks give 1.7-1.8× without any synchronization change, at the cost of
   partial-read granularity and per-block memory.
4. **Whether to implement the no-approval candidates** (ranks 3, 5, 6 and 8): identical-digest row hashing,
   inventory map, reap cursor and single serialization. They do not change any invariant, but they are code changes
   to M5 paths and should be scheduled explicitly.
5. **Benchmark environment for acceptance numbers.** Throughput targets should be set on the production host and file
   system. The Windows and Defender numbers here are diagnostic only.
6. **Durability claim.** No OS-crash or power-loss validation exists for any mode. Making such a claim would require
   a separate test campaign, for example a VM with forced power-off.

Scientific production remains **NO-GO**. M6 has not been started.

---

## Appendix A. Verification of the twelve review observations

| # | observation | verdict | source evidence and correction |
|---|---|---|---|
| 1 | `BlockWriter._write()` appends and synchronizes each block | **confirmed** | `writer.py:270-272`: `shard.append`, then `shard.fsync()` (flush plus `os.fsync`) per block and per attempt |
| 2 | `commit_block()` publishes each block's journal entry separately | **confirmed** | `backend.py:265-268`: one `create_exclusive` per `BlockCommitRecord` |
| 3 | the M3 primitive syncs the temporary file before the hard link | **confirmed, extended** | `natural.py:171-188`: `_bytes` (canonical JSON); `_write_tmp` (`mkstemp`, write, flush, `os.fsync`); `os.link`; `unlink`. Measured: the four non-fsync file-system operations cost as much as the fsync itself (section 5.1). There is no directory fsync. |
| 4 | at least one payload sync and one journal sync per block | **confirmed, exact** | exactly 2 fsyncs per block in steady state; plus one per shard close, one per shard manifest and two per trace (index, record): 524 for 256 blocks |
| 5 | multiple hashing passes may contribute | **confirmed, extended** | six full SHA-256 passes over every logical byte (section 6), plus layer digests and content ids. Measured: the two row-level passes cost about 10× the four block-level passes, from per-call overhead. The shard re-hash (`backend.py:291`) was not in the original list. |
| 6 | the writer timer combines append and fsync | **confirmed** | `writer.py:270-273` (`write_seconds`) |
| 7 | the read-back timer excludes the subsequent SHA-256 | **confirmed, extended** | `writer.py:276-280`: `verify_seconds` stops before `sha256(back)`. Also, `encode_seconds` (253-261) includes the logical and physical hashes. |
| 8 | `check_blocks_published()` searches linearly per block, potentially quadratically | **confirmed, scope corrected** | `artifact.py:103-115`: linear `next(...)` over the block's **own shard** entries (manifests cached per call). The quadratic term is in blocks per shard, bounded by `shard_max_bytes / block bytes`, not in blocks per trace. Measured: 0.3 ms (64) to 0.49 s (4,096). Additionally it runs twice per trace when layer digests are not supplied (`artifact.py:151` and `:122`). |
| 9 | `publish_index()` and `publish_record()` serialize twice | **confirmed, impact negligible** | `backend.py:359-361, 377-379`: `create_exclusive` serializes, then `_json_bytes` serializes again for the digest. Measured 1.7 ms per 256-block index, under 0.5 % of the interval. |
| 10 | the sink retains job metadata and `_reap()` rescans | **confirmed, refined** | `sink.py:479-498`: every call iterates all attempts' job lists. It stops per attempt only at the first queued job, so completed jobs are revisited on every call. `_inflight_transfers` (`:376`) and `_jobs_by_id` (`:523`) are full scans too. Measured quadratic growth, small at test scale (section 13). |
| 11 | the benchmark interval includes row construction, row hashing, transfer, writer, finalization and trace publication | **confirmed, extended** | `benchmark.py:156-200`. Layer digests are supplied, so trace publication does not re-read blocks; the read benchmark is outside the interval. **Not mentioned in the review:** each M5 case ran in a fresh process, so the interval also contains about 0.9 s of one-time warm-up (section 2.3). |
| 12 | plain Safetensors gives no equivalent guarantees | **confirmed** | `benchmark.py:330-366`: `save_file` and `open_memmap(...).flush()`, with no fsync, checksums, read-back, exclusive publication, journal or recovery (section 9.3) |

## Appendix B. Test results

| run | command | result | warnings | runtime |
|---|---|---|---|---|
| M5 candidate baseline (from the M5 report) | `python -m pytest -q -p no:cacheprovider -W default` | 1276 passed, 1 skipped, 21 deselected | 0 | 284.15 s |
| Focused: M5-P1, plus M5 integrity, ownership, recovery, publication, format, copy, benchmark and end-to-end storage | `python -m pytest -q -p no:cacheprovider -W default -rA tests/unit/test_m5p1_sync_experiments.py tests/unit/test_m5_capture_storage.py tests/unit/test_m5_transfer_writer.py tests/unit/test_m5_publication_recovery.py tests/unit/test_m5_integrity_readers.py tests/unit/test_m5_storage_edges.py tests/unit/test_m5_storage_format.py tests/unit/test_m5_copy_backup.py tests/unit/test_m5_benchmark.py tests/end_to_end/test_m5_storage_collection.py` | **199 passed**, 0 failed, exit 0 | 0 | 139.76 s |
| Final full suite | `python -m pytest -q -p no:cacheprovider -W default` | **1323 passed, 1 skipped, 21 deselected**, 0 failed, exit 0 | 0 | 323.15 s |

* The full-suite runtime rose about 39 s over M5. The new module's 20 real-process crash cases take about 45 s;
  machine load explains the rest of the variation.
* Test changes: **one new module**, `tests/unit/test_m5p1_sync_experiments.py`, with 47 tests: 27 in-process and 20
  real-process-crash. **No existing test was modified.** The nine M5 test modules are byte-identical to the M5 review
  package, and `git diff -- tests/` is empty.
* `test_m5p1_sync_experiments.py` was run three consecutive times without its crash cases (24/24 each time) and once
  with them (20/20), then again in the final focused and full runs. This followed the fix of a flush-visibility race in the experimental writer, which is
  described next.

Defect found and fixed in the experimental writer during testing: a group being committed was removed from the
pending list before its commitment finished. For that moment, `drain()` and `finish_session()` in async mode could
see "nothing pending". The writer now counts in-flight group commitments (`_flushing`) and waits for them. The fix
touches only `experimental_sync.py`. The reference writer is unaffected.

Second defect, found in review before the final runs: the experimental writer's `pending()` counted the blocks of the
pending group. Sink backpressure waits while `pending() > 0`, but a pending group frees no sink capacity, because its
rows are already transferred. With the synchronous writer nothing commits the group while the sink waits, so with no
backpressure timeout that wait could be unbounded. `pending()` now counts queued and in-flight jobs only, as the
reference writer does. A new `pending_group_blocks()` reports the group.
`test_pending_excludes_the_pending_group` fails on the old behaviour and passes on the fix. The capture-level guard
`test_sink_backpressure_never_waits_on_a_pending_group` passes on both: no tiny-model configuration that was tried
reached the waiting state. The benchmarks in this report did not use the sink with grouped modes, so no measurement
is affected.
