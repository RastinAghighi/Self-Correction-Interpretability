"""Read-only orphan and storage inventory of one activation store (M6-D10 §14.3; D-255, D-262).

Classifies every file area without modifying anything:

* ``published_referenced`` - published shards whose blocks are referenced by an index bound to a record;
* ``published_unreferenced`` - published shards no record's index references (e.g. a copy interrupted after shard
  publication, before its record): ORPHAN CANDIDATES. They are never removed here; a later, separately authorized
  step must first prove no other store, plan or obligation refers to them;
* ``staging`` - staging shards (an interrupted session); recovery (M5) decides about them, never this inventory;
* ``unreferenced_indexes`` - published indexes no record binds;
* ``quarantined`` - files moved aside by recovery (with their reasons).

Work is one pass over records and indexes plus one directory listing per area; memory is O(number of shards).

M6.1 (D-269): orphan classification is CONSERVATIVE. If any record or index could not be read, references cannot
be established completely, so no shard is called an orphan candidate: shards that no readable index references are
``unattributable`` (never reclaimable, owner review), and ``complete_reference_scan`` is False.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from .backend import LocalActivationStore


@dataclass
class StoreInventory:
    store_id: str
    role: str
    failure_domain: str | None
    records: int = 0
    published_referenced: dict = field(default_factory=dict)      # shard_id -> bytes
    published_unreferenced: dict = field(default_factory=dict)
    staging: dict = field(default_factory=dict)
    unreferenced_indexes: list = field(default_factory=list)
    quarantined: list = field(default_factory=list)
    shard_traces: dict = field(default_factory=dict)              # shard_id -> sorted capture ids
    problems: list = field(default_factory=list)
    unattributable: dict = field(default_factory=dict)            # shard_id -> bytes (references unknown)
    complete_reference_scan: bool = True

    def summary(self) -> dict:
        return {"store_id": self.store_id, "role": self.role, "failure_domain": self.failure_domain,
                "records": self.records,
                "published_referenced": {"shards": len(self.published_referenced),
                                         "bytes": sum(self.published_referenced.values())},
                "orphan_candidate_shards": {"shards": len(self.published_unreferenced),
                                            "bytes": sum(self.published_unreferenced.values())},
                "staging_shards": {"shards": len(self.staging), "bytes": sum(self.staging.values())},
                "unattributable_shards": {"shards": len(self.unattributable),
                                          "bytes": sum(self.unattributable.values())},
                "complete_reference_scan": self.complete_reference_scan,
                "unreferenced_indexes": len(self.unreferenced_indexes), "quarantined": len(self.quarantined),
                "problems": list(self.problems), "modified": False}


def inventory_store(store: LocalActivationStore) -> StoreInventory:
    inv = StoreInventory(store.store_id, store.role, store.failure_domain)
    bound_indexes: set = set()
    for cap in store.records():
        try:
            got = store.read_record(cap)
        except Exception as exc:                                  # reported, never repaired here
            inv.problems.append(f"{cap}: record unreadable ({type(exc).__name__})")
            continue
        if got is None:
            inv.problems.append(f"{cap}: record unreadable")
            continue
        rec = got[0]
        inv.records += 1
        if rec.index_id is None:
            continue
        bound_indexes.add(rec.index_id)
        try:
            idx, _ = store.read_index(rec.index_id)
        except Exception as exc:                                  # reported, never repaired here
            inv.problems.append(f"{cap}: index {rec.index_id} unreadable ({type(exc).__name__})")
            continue
        for b in idx.blocks:
            inv.shard_traces.setdefault(b.shard_id, set()).add(cap)
    inv.complete_reference_scan = not inv.problems
    for sid in store.published_shards():
        size = store.shard_path(sid).stat().st_size
        if sid in inv.shard_traces:
            inv.published_referenced[sid] = size
        elif inv.complete_reference_scan:
            inv.published_unreferenced[sid] = size
        else:
            inv.unattributable[sid] = size
    for sid in store.staging_shards():
        inv.staging[sid] = store.staging_path(sid).stat().st_size
    d = store.root / "indexes"
    if d.is_dir():
        for p in sorted(d.rglob("aidx_*.json")):
            if p.stem not in bound_indexes:
                inv.unreferenced_indexes.append(p.stem)
    inv.quarantined = store.quarantined()
    inv.shard_traces = {k: sorted(v) for k, v in sorted(inv.shard_traces.items())}
    return inv


def inventory_json(store: LocalActivationStore) -> str:
    return json.dumps(inventory_store(store).summary(), sort_keys=True, indent=2)
