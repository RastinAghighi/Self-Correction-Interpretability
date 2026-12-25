"""How many bytes of metadata an operation of the technical campaign may write, and the check before it writes them
(TV-1-P2; MB1-MB18). Method :data:`~.resources.METADATA_METHOD`.

Metadata is everything durable that is not tensor payload: every file except ``*.shard`` and ``*.safetensors`` (whose
headers count as payload). :data:`FAMILIES` lists all of it. Three words are kept apart everywhere:

* a BOUND multiplies the largest canonical record of a contract by the largest count that plan, lengths and layers permit.
  A storage block may be closed after any row, so the count of blocks is the count of rows (early closure);
* a LIMIT is a declared size for parts whose content no plan fixes (messages, provider notices). It is applied, not proven;
* a MEASUREMENT is the size of files that exist. Sizes are logical; what a file system allocates is reported apart.

Both of the first are reserved before the operation starts. :class:`MetadataMeter` is asked before each record of the
activation store is written, and what an operation needs to record its own end is never available to its work."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple, Optional, Sequence

from ...contracts.activation_storage import (BlockCommitRecord, BlockLocator, CommitmentBounds, GroupCommitRecord, ShardBlockEntry,
                                             ShardManifest, StoredLayer, block_id, commit_id_of, group_file_name, group_id_of,
                                             shard_provider_ref)
from ...contracts.capture import ActivationBlock, ShardRef, StoredEncoding
from ...contracts.positions import PositionSet
from ...errors import SchemaError
from ...storage.ids import canonical_json
from .budget import Amounts, UnitAttempt, attempt_id
from .monitor import ExecutionStopped, InfrastructureEvent
from .reference import REFERENCE_ORIGIN, ReferenceIdentity
from .work import LogicalUnit

WIDE = 10**18 - 1                                      # no byte count of a disk has more digits
SHA, ID24, ID32 = "f" * 64, "f" * 24, "f" * 32
CLUSTER = 4096                                         # allocation unit used for the file system estimate only
PAYLOAD = (".shard", ".safetensors")
TOKEN = 7                                              # one id or index of at most six digits, with its comma


def size(record: Any) -> int:
    """Canonical UTF-8 bytes of a part of a record, without the line end of a file."""
    return len(canonical_json(record).encode("utf-8"))


# -- the inventory (MB4) ------------------------------------------------------------------------------------------------------


class Family(NamedTuple):
    producer: str
    kind: str                                          # bound | limit | both
    multiplicity: str
    sized_by: str
    charged_to: str
    published: str
    recovery: str


FAMILIES: dict[str, Family] = {
    "M1 storage identity and configuration": Family(
        "LocalActivationStore, CampaignLedger", "limit", "one store; one campaign, member and registration record each",
        "measured on disk", "administrative share of the phase", "opening of the store and of an execution", "never rewritten"),
    "M2 block and group journals": Family(
        "BlockWriter", "bound", "one block for each captured row of each layer", "largest BlockCommitRecord or one-block GroupCommitRecord",
        "operation", "after the bytes of the block are durable", "authoritative; repacking writes new entries, priced in M10"),
    "M3 shard manifests": Family(
        "LocalActivationStore, recovery", "bound", "one entry for each block; shards from the shard limit", "ShardManifest, ShardBlockEntry",
        "operation", "after the shard is linked", "rebuilt from the journal"),
    "M4 activation indexes": Family(
        "artifact.build_and_publish", "bound", "one for each captured sequence, one entry for each block", "ActivationBlock, ShardRef",
        "operation", "after every shard", "orphans stay invisible"),
    "M5 activation storage and capture records": Family(
        "artifact.build_and_publish", "both", "one for each captured sequence, one row for each layer", "StoredLayer; one storage failure as a limit",
        "operation", "last; makes the capture visible", "rebuilt by republish_trace"),
    "M6 generation evidence": Family(
        "TechnicalRunner", "both", "one result for each operation; digests for each kept index and layer", "ids, digests and text by count; fixed records as a limit",
        "operation", "result.json, staged and linked as one file", "completed only from its commitment"),
    "M7 reference identity and completion": Family(
        "CampaignLedger.commit_reference", "bound", "one for each reference unit", "largest completion record", "operation, by unit",
        "after the tensors are durable", "stays valid if the rest of its operation fails"),
    "M8 comparisons, coverage and diagnostics": Family(
        "TechnicalRunner", "limit", "up to every processed position under early closure", "declared bytes for each position",
        "operation", "in result.json", "as M6"),
    "M9 accounting": Family(
        "CampaignLedger", "bound", "reservation, commitment, settlement and two events for each operation or session", "real UnitAttempt records at their widest",
        "operation or session", "before the work, before publication, after it", "events are repaired from their records"),
    "M10 observations, quarantine and recovery": Family(
        "CampaignLedger, recover_store", "both", "one observation; three copies of the entries of the open shard, one of every manifest", "M2 and M3; notices as a limit",
        "operation", "at recovery", "a repair after a second interruption of repairs needs room that was not used, or the owner"),
    "M11 incidents, decisions and corrective evidence": Family(
        "outputs.publish, reconciliation.keep_decision", "limit", "an incident and a failed evidence for each unit and finding; decisions as they are signed",
        "declared bytes; decisions are measured before they are kept", "operation for incidents, administrative share for decisions", "at the end of a session; by the owner",
        "by identity, never twice"),
    "M12 qualification, inspection and reports": Family(
        "qualification, reconciliation, runner", "limit", "a session report for each session; comparisons and reports on demand", "session record as a bound; the others are measured before writing",
        "session; administrative share", "at the end of a session; on demand", "derived again at any time")}


# -- the largest records ------------------------------------------------------------------------------------------------------

_POSITION = 999_998                                    # beyond the technical context of any plan


def largest_block(encoding: StoredEncoding, *, layers: int, hidden: int) -> BlockCommitRecord:
    """A block of one row with every number at its full width. More rows in one block need less than more blocks."""
    ps, layer = PositionSet.of([_POSITION]), max(layers, 1) - 1
    shard, store = f"shard_{ID32}", f"astore_{ID32}"
    bid = block_id(f"cap_{ID24}", f"att_{ID24}", layer, ps, encoding.logical_dtype, hidden, SHA)
    block = ActivationBlock(block_id=bid, layer=layer, positions=ps, shape=[1, hidden], shard_id=shard, sha256=SHA, integrity="verified",
                            locator=BlockLocator(offset=WIDE, length=10**9, logical_nbytes=10**9, physical_sha256=SHA).model_dump(mode="json"))
    data = dict(kind="activation_block_commit", version=1, store_id=store, shard_id=shard, sequence=99_999_999,
                capture_manifest_id=f"cap_{ID24}", trace_id=f"rtrace_{ID24}", attempt_id=f"att_{ID24}", session_id=f"xsess_{ID24}",
                source_forwards=[_POSITION], encoding=encoding.model_dump(mode="json"), hidden_size=hidden,
                block=block.model_dump(mode="json"), storage_transaction_id=f"recovery:{shard}/{bid}")
    return BlockCommitRecord.model_validate({**data, "commit_id": commit_id_of(data)})


def _journal_entry(rec: BlockCommitRecord, config) -> int:
    """Bytes of the journal for one block that is committed alone."""
    if config.sync_mode != "group_commit":
        return size(rec.model_dump(mode="json")) + 1
    n, loc = rec.sequence, rec.locator
    data = dict(kind="activation_group_commit", version=1, store_id=rec.store_id, shard_id=rec.shard_id, storage_transaction_id=
                f"{rec.shard_id}/{group_file_name(n, n)}", first_sequence=n, last_sequence=n, payload_start=loc.offset,
                payload_end=loc.offset + loc.length, logical_nbytes=loc.logical_nbytes, commitment=CommitmentBounds(
                    max_blocks=10**9, max_logical_bytes=WIDE, max_physical_bytes=WIDE, age_trigger_s=0.123456789).model_dump(mode="json"),
                records=[rec.model_dump(mode="json")])
    g = GroupCommitRecord.model_validate({**data, "group_id": group_id_of(data)})
    return max(size(g.model_dump(mode="json")), size(rec.model_dump(mode="json"))) + 1


class StoreSizes(NamedTuple):
    """Largest canonical bytes of the records of the activation store for one configuration."""

    journal: int                                       # for each block
    repacked: int                                      # for each block, by recovery
    manifest_entry: int
    manifest: int                                      # without entries
    index_entry: int
    index_shard: int
    layer: int                                         # for each layer of the storage record


def store_sizes(config, *, dtype: str, layers: int, hidden: int) -> StoreSizes:
    rec = largest_block(config.encoding(dtype), layers=layers, hidden=hidden)
    shard, sha = rec.shard_id, SHA
    entry = ShardBlockEntry(block_id=rec.block.block_id, commit_id=rec.commit_id, offset=WIDE, length=10**9, physical_sha256=sha)
    empty = ShardManifest(store_id=rec.store_id, shard_id=shard, size_bytes=WIDE, sha256=sha, blocks=[])
    ps = PositionSet(ranges=[(0, _POSITION)])
    row = StoredLayer(layer=layers - 1, captured=ps, stored=ps, unstored=[], content_sha256=sha)
    ref = ShardRef(shard_id=shard, provider_ref=shard_provider_ref(rec.store_id, shard), format_tag=rec.locator.format, sha256=sha)
    return StoreSizes(_journal_entry(rec, config), size(rec.model_dump(mode="json")) + 1, size(entry.model_dump(mode="json")) + 1,
                      size(empty.model_dump(mode="json")) + 1, size(rec.block.model_dump(mode="json")) + 1,
                      size(ref.model_dump(mode="json")) + 1, size(row.model_dump(mode="json")) + 1)


def unit_bytes(unit: LogicalUnit) -> int:
    """Everything the accounting writes about ONE unit: reserved, settled, in the commitment and in the result."""
    big = Amounts(questions=0, generation_attempts=unit.generation_attempts, generated_tokens=WIDE, storage_bytes=WIDE, gpu_seconds=WIDE,
                  external_calls=0, money_minor_units=WIDE)
    common = dict(unit=unit, execution_plan_sha256=SHA, number=2, attempt_id=attempt_id(unit, 2), retries_attempt_id=attempt_id(unit, 1), reserved=big)
    held = UnitAttempt(**common, state="reserved")
    done = UnitAttempt(**common, state="failed", failure="context_limit_misconfiguration", failure_evidence_sha256=SHA, consumed=big)
    said = {"attempt_id": done.attempt_id, "state": "completed", "failure": done.failure, "consumed": big.model_dump(mode="json"),
            "references": [WIDE, WIDE], "metadata": WIDE}
    amounts = size([WIDE, WIDE]) + size(WIDE) + 2      # its references and its metadata beside the units
    return size(held.model_dump(mode="json")) + size(done.model_dump(mode="json")) + 2 * size(said) + 2 * amounts + 4


def completion_bytes(unit: LogicalUnit) -> int:
    """One ``reference-*.json`` of the campaign."""
    ident = ReferenceIdentity(input_binding=f"{unit.slot.case_id}#{WIDE}", input_ids_sha256=SHA, prefix_tokens=_POSITION + 1, coordinate=_POSITION,
                              method="isolated_prefix", model_files_sha256=SHA, tokenizer_files_sha256=SHA, configuration_sha256=SHA,
                              dtype="bfloat16", attention="flash_attention_2")
    return size({"format": "tv-reference/1", "key": SHA, "origin": REFERENCE_ORIGIN, "identity": ident.model_dump(mode="json"),
                 "positions": [_POSITION], "sha256": SHA, "bytes": WIDE, "method": "isolated_prefix", "attempt_id": f"tatt_{ID24}",
                 "operation": f"op-{ID24}", "execution_id": "x" * 128, "session": 999_999, "campaign_id": "tvc-" + "x" * 41,
                 "at": "9999-12-31T23:59:59.999999+00:00"}) + 1


def _over(of: Callable[[LogicalUnit], int], units: Sequence[LogicalUnit]) -> int:
    """Sum over the units; one that is named repeatedly is serialized once."""
    seen = {id(u): u for u in units}
    counts = Counter(map(id, units))
    return sum(n * of(seen[k]) for k, n in counts.items())


# An interrupted repair leaves its own partial shard, and the next one copies the original AND that part: one copy and then two.
RECOVERY_COPIES = 3

# declared limits (MB7): content that no plan fixes. Each is applied before the record is published.
FIXED_RECORD = 4096                                    # identity, provenance and configuration of one index or storage record
FIXED_SEQUENCE = 16_384                                # assignment, attempt, binding, trace and capture of one sequence, without what is counted
FIXED_OPERATION = 12_288                               # accounting, timing, verification and envelope of result, reservation, commitment, settlement, events
MESSAGE = 2000 * 6                                     # characters of a message in their longest JSON form
NOTICES = 16                                           # interruption notices in one observation
INCIDENT = 6144                                        # one incident with its failed evidence, without coordinates
FINDINGS = 4                                           # judged findings of one operation beside the failure of its units
COORDINATE = 96                                        # one named position of an incident
JUDGED_POSITION = 1024                                 # outcomes, coverage, realized facts and blockers of one compared position
TEXT = 6                                               # JSON bytes for one byte of decoded text


def _notice() -> int:
    return size(InfrastructureEvent(kind="infrastructure_timeout", event_id="x" * 64, source="x" * 128, at="9999-12-31T23:59:59.999999+00:00",
                                    detail="x" * 512, allocation_id="x" * 128, affected=("x" * 140,)).model_dump(mode="json")) + 1


class Need(NamedTuple):
    """Metadata of one operation. ``ending`` is what it needs to record its own failure, its observation and its incidents;
    ``recovery`` what an interrupted repair and the complete one after it may add. The work may use neither."""

    families: dict[str, int]
    ending: int
    recovery: int

    @property
    def total(self) -> int:
        return sum(self.families.values())

    @property
    def work(self) -> int:
        return self.total - self.ending - self.recovery


LONGEST_TOKEN = 256                                    # bytes of one decoded token; a longer vocabulary is refused
_SAFETENSORS_ENTRY = 192


def header_bytes(tensors: int) -> int:
    """Largest header of a safetensors file: payload, not metadata, and beside the values that a plan counts."""
    return 512 + _SAFETENSORS_ENTRY * tensors


def _ending(units: int, unit_records: int, positions: int) -> tuple[int, int]:
    """(failure result and observation, incidents)."""
    failure = FIXED_OPERATION + MESSAGE + unit_records
    observation = 2048 + NOTICES * _notice() + units * size(Amounts(**{k: WIDE for k in Amounts.model_fields}).model_dump(mode="json"))
    # the failure of a unit names no position; each judged finding of the operation may name every one
    return failure + observation, units * INCIDENT + FINDINGS * (INCIDENT + positions * COORDINATE)


def ending_of(units: Sequence[LogicalUnit], positions: int) -> int:
    """What an operation of these units keeps for its own end."""
    return sum(_ending(len(units), _over(unit_bytes, units), positions))


class SequenceShape(NamedTuple):
    prompt: int
    cap: int
    captured: int                                      # stored positions; 0 without durable capture
    kept: int                                          # indices whose original digests are kept
    text_bytes: int                                    # of prompt and output, undecoded


def generation_need(units: Sequence[LogicalUnit], shapes: Sequence[SequenceShape], *, layers: int, hidden: int, dtype: str, element: int,
                    config) -> Need:
    """One physical batch under early closure of every block. No event, boundary or layer is assumed away."""
    s, accounted = store_sizes(config, dtype=dtype, layers=layers, hidden=hidden), _over(unit_bytes, units)
    rows = layers * sum(x.captured for x in shapes)
    captured = sum(bool(x.captured) for x in shapes)
    row, out = hidden * element, dict.fromkeys(FAMILIES, 0)
    shards = open_rows = 0
    if rows:
        largest = config.encoded_rows_bound(config.rows_per_block(row), row)
        payload = sum(layers * config.encoded_rows_bound(x.captured, row) for x in shapes if x.captured)
        shards = min(rows, 1 + payload // max(1, config.shard_max_bytes - largest))      # a shard ends only if the next block does not fit
        # a repair copies the blocks of the open shard only. How small a compressed row may get is unknown: then all of them
        open_rows = rows if config.codec is not None else min(rows, captured * max(1, config.shard_max_bytes // row))
    names = list(FAMILIES)
    manifests = shards * s.manifest + rows * s.manifest_entry
    out[names[1]] = rows * s.journal
    out[names[2]] = manifests
    out[names[3]] = captured * (FIXED_RECORD + shards * s.index_shard) + rows * s.index_entry
    out[names[4]] = sum(FIXED_RECORD + layers * s.layer + MESSAGE + 2 * TOKEN * x.captured for x in shapes if x.captured)
    out[names[5]] = FIXED_OPERATION + sum(
        FIXED_SEQUENCE + 3 * TOKEN * (x.prompt + x.cap) + TEXT * x.text_bytes + layers * s.layer +
        x.kept * (layers * 67 + 2 * TOKEN + 4) + (x.captured + x.cap) * 32 for x in shapes)
    out[names[8]] = FIXED_OPERATION + accounted + sum(1024 + 8 * TOKEN * x.cap for x in shapes) + 256 * len(units)
    failed, incidents = _ending(len(units), accounted, max(x.cap for x in shapes))
    recovery = RECOVERY_COPIES * (open_rows * (s.repacked + s.manifest_entry) + captured * (s.manifest + 1024)) + (
        manifests if rows else 0)                      # and a published shard whose manifest is written then
    out[names[9]] = failed + recovery
    out[names[10]] = incidents
    return Need(out, failed + incidents, recovery)


def reference_need(units: Sequence[LogicalUnit], *, positions: int, cases: int = 1) -> Need:
    """The references of one sequence in one operation. ``positions``: every index that is judged."""
    accounted, names = _over(unit_bytes, units), list(FAMILIES)
    out = dict.fromkeys(FAMILIES, 0)
    out[names[6]] = _over(completion_bytes, [u for u in units if u.slot.method == "isolated_prefix"])
    out[names[7]] = FIXED_OPERATION + positions * JUDGED_POSITION
    out[names[8]] = FIXED_OPERATION + accounted + 2 * cases * (1024 + 8 * TOKEN * positions)
    failed, incidents = _ending(len(units), accounted, positions)
    out[names[9]], out[names[10]] = failed, incidents
    return Need(out, failed + incidents, 0)


def control_need(unit: LogicalUnit, *, tokens: int = 0) -> Need:
    """One forward or one ``model.generate`` that keeps no tensor: a result with ids or problems."""
    accounted, names = unit_bytes(unit), list(FAMILIES)
    out = dict.fromkeys(FAMILIES, 0)
    out[names[5]] = FIXED_OPERATION + FIXED_SEQUENCE + TOKEN * tokens
    out[names[8]] = FIXED_OPERATION + accounted
    failed, incidents = _ending(1, accounted, 1)
    out[names[9]], out[names[10]] = failed, incidents
    return Need(out, failed + incidents, 0)


def session_bytes() -> int:
    """What one session writes about itself: reservation, settlement, two events and its report."""
    key, when = "overhead-999999-" + "x" * 16, "9999-12-31T23:59:59.999999+00:00"
    big = Amounts(**{k: WIDE for k in Amounts.model_fields}).model_dump(mode="json")
    common = {"plan_id": f"xplan_{ID24}", "number": 999_999, "key": key, "session": 999_999, "amounts": big}
    reserve = {**common, "detail": {"overhead": "x" * 16, "at": when, "phase": "x" * 32, "metadata": WIDE, "allocation_id": "x" * 128,
                                    "outside": {"gpu_seconds": WIDE, "money_minor_units": WIDE}}}
    settle = {**common, "evidence": "x" * 512, "detail": {"overhead": key}}
    event = {"number": 999_999, "execution_id": "x" * 128, "kind": "reserve", "record": 999_999, "sha256": SHA}
    report = {"execution_sha256": SHA, "clock": "x" * 64, **{k: 1.2345678901234567e+300 for k in (
        "initialization_seconds", "operation_seconds", "outside_operations_seconds", "end_to_end_seconds", "idle_seconds")}}
    return sum(size(x) + 1 for x in (reserve, settle, event, event, report))


# -- what is there --------------------------------------------------------------------------------------------------------------


class Held(NamedTuple):
    """Files below some directories. Two names of one file are one file; two equal files are two."""

    metadata: int
    payload: int
    files: int
    allocated: int                                     # estimate for clusters of :data:`CLUSTER` bytes


def held(roots: Iterable[Path]) -> Held:
    seen, meta, payload, files, allocated = set(), 0, 0, 0, 0
    for root in roots:
        root = Path(root)
        for p in [root] if root.is_file() else sorted(root.rglob("*")) if root.is_dir() else []:
            try:
                s = p.stat()
            except FileNotFoundError:                  # a temporary name that another thread removed
                continue
            if not p.is_file() or (s.st_ino and (s.st_dev, s.st_ino) in seen):
                continue
            seen.add((s.st_dev, s.st_ino))
            files += 1
            allocated += -(-s.st_size // CLUSTER) * CLUSTER
            if p.suffix in PAYLOAD:
                payload += s.st_size
            else:
                meta += s.st_size
    return Held(meta, payload, files, allocated)


class MetadataMeter:
    """Asked with the exact size before a record is written. Whoever does not fit is refused, and nothing is written: the
    reservation of the operation still holds the bytes with which it records that. Identical records that are published again
    count again."""

    def __init__(self, limit: int, what: str):
        if limit < 0:
            raise SchemaError("no room for metadata is zero, never negative")
        self.limit, self.what, self.used, self.by, self.refused = limit, what, 0, {}, None   # type: int, str, int, dict[str, int], Optional[str]

    def __call__(self, kind: str, n: int) -> None:
        if self.used + n > self.limit:
            self.refused = f"metadata of {self.what}: {n} bytes for {kind}, {self.limit - self.used} of {self.limit} are left"
            raise ExecutionStopped("resource_ceiling", self.refused)
        self.used += n
        self.by[kind] = self.by.get(kind, 0) + n
