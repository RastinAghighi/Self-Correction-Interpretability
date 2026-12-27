"""Real child-process crash points for the M6 indexed collection store (test-only).

``python -m selfcorr.testing.m6_crash <authority_root> <protocol_id> <assignment_json> <what> <stage>`` opens the
indexed store, publishes the assignment and terminates the process with ``os._exit(17)`` (no cleanup, no finally
blocks, no SQLite close) when the publication protocol reaches ``(what, stage)``; ``stage`` is ``after_intent``,
``after_evidence`` or ``after_apply``. The parent then reopens the history and checks reconciliation.

``python -m selfcorr.testing.m6_crash obligation|annotation <root> <record_json> <stage>`` does the same for one
retention-obligation event or one annotation version (evidence-indexed stores of M6-B and M6-E).

M6.2 modes (abrupt termination at a seam; the parent reopens and recovers; NOT an OS-crash or power-loss test):

* ``controller <world_root> <stage> <bound_bytes> <batch>`` - one RoundController call over
  :func:`~selfcorr.testing.m6_fixtures.controller_world` (stages ``after_intent``, ``after_collection``,
  ``after_commit``);
* ``review <log_root> <ledger_root> <resolution_json> <stage> [<history_root>]`` - :meth:`ReviewLog.resolve` (``after_resolution``,
  ``before_close``);
* ``core <ledger_root> <out_dir> <selection_json> <verifications_json> <stage> [<records_json>]`` - :func:`publish_sae_selection`
  (``after_protection``);
* ``selection <history_root> <ledger_root> <records_json> <stage>`` - :func:`select_authoritative` with request
  protection (``after_selection``).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _record_mode(argv: list[str]) -> int:
    """``obligation|annotation <root> <record_json> <stage>``: publish one obligation event / annotation version."""
    mode, root, path, stage = argv

    def fault(s):
        if s == stage:
            os._exit(17)

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if mode == "obligation":
        from ..activations.store.retention_plan import ObligationLedger
        from ..contracts.retention_obligations import RetentionObligationEvent

        led = ObligationLedger(Path(root), fault=fault)
        led._publish(RetentionObligationEvent.from_dict(data))
    else:
        from ..annotation.revised import AnnotationHistoryStore
        from ..contracts.annotation_history import AnnotationVersionRecord

        h = AnnotationHistoryStore(Path(root), fault=fault)
        h.put_version(AnnotationVersionRecord.from_dict(data))
    return 0


def _m62_mode(argv: list[str]) -> int:
    mode, rest = argv[0], argv[1:]

    def kill_at(stage):
        def fault(s):
            if s == stage:
                os._exit(17)
        return fault

    if mode == "controller":
        root, stage, bound, batch = rest
        from datetime import datetime, timezone

        from ..generation.models import tiny_tokenizer
        from ..research.rounds import RoundController
        from . import m6_fixtures as mf

        w = mf.controller_world(Path(root), tiny_tokenizer())
        ctl = RoundController(Path(root) / "rounds", protocol_id="m62c", bound_bytes=int(bound),
                              per_trace_estimate_bytes=100, provenance=mf.PROV, tasks=[("P3", 64)])
        ctl.run_round(w.store, w.env, w.train, batch=int(batch), bytes_for=w.bytes_for,
                      eligibility_for=w.eligibility_for, fault=kill_at(stage),
                      decided_at=datetime(2026, 12, 1, tzinfo=timezone.utc))
        return 0
    if mode == "review":
        log_root, led_root, path, stage, *hist = rest          # M6.3: optional annotation history root
        from ..activations.store.retention_plan import ObligationLedger
        from ..annotation.revised import AnnotationHistoryStore
        from ..contracts.research import UnresolvedReviewRecord
        from ..research.unresolved import ReviewLog

        r = UnresolvedReviewRecord.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        history = AnnotationHistoryStore(Path(hist[0])) if hist else None
        ReviewLog(Path(log_root)).resolve(r, ledger=ObligationLedger(Path(led_root)), history=history,
                                          fault=kill_at(stage))
        return 0
    if mode == "core":
        led_root, out_dir, core_path, ver_path, stage, *recs_path = rest   # M6.3: a token reservoir + records too
        from ..activations.store.retention_plan import ObligationLedger
        from ..contracts.activation_storage import ActivationStorageRecord
        from ..contracts.research import CompleteTraceCoreRecord, SaeReservoirRecord
        from ..contracts.retention_obligations import CopyVerificationRecord
        from ..research.reservoir import publish_sae_selection

        data = json.loads(Path(core_path).read_text(encoding="utf-8"))
        sel = (SaeReservoirRecord if data.get("schema_name") == "sae_reservoir" else CompleteTraceCoreRecord
               ).from_dict(data)
        vers = {k: CopyVerificationRecord.from_dict(v)
                for k, v in json.loads(Path(ver_path).read_text(encoding="utf-8")).items()}
        recs = {k: ActivationStorageRecord.from_dict(v)
                for k, v in json.loads(Path(recs_path[0]).read_text(encoding="utf-8")).items()} if recs_path else None
        publish_sae_selection(sel, directory=Path(out_dir), ledger=ObligationLedger(Path(led_root)),
                              verifications_by_trace=vers, records_by_trace=recs, fault=kill_at(stage))
        return 0
    if mode == "selection":
        hist_root, led_root, rec_path, stage = rest
        from ..activations.store.retention_plan import ObligationLedger
        from ..annotation.revised import AnnotationHistoryStore, select_authoritative
        from ..contracts.activation_storage import ActivationStorageRecord
        from . import m6_fixtures as mf

        recs = {k: ActivationStorageRecord.from_dict(v)
                for k, v in json.loads(Path(rec_path).read_text(encoding="utf-8")).items()}
        select_authoritative(AnnotationHistoryStore(Path(hist_root)), sorted(recs), release_label="crash",
                             provenance=mf.PROV, acceptance=mf.FIXTURE_ACCEPTANCE,
                             ledger=ObligationLedger(Path(led_root)), storage_records=recs, fault=kill_at(stage))
        return 0
    raise SystemExit(f"unknown mode {mode}")


def main(argv: list[str]) -> int:
    if argv and argv[0] in ("obligation", "annotation"):
        return _record_mode(argv)
    if argv and argv[0] in ("controller", "review", "core", "selection"):
        return _m62_mode(argv)
    root, protocol_id, asg_path, what, stage = argv
    from ..contracts.collection import CollectionAssignment
    from ..generation.indexed_store import IndexedCollectionStore
    from ..generation.natural import CollectionAuthority

    a = CollectionAssignment.from_dict(json.loads(Path(asg_path).read_text(encoding="utf-8")))

    def fault(w, s):
        if (w, s) == (what, stage):
            os._exit(17)

    store = IndexedCollectionStore(CollectionAuthority(Path(root)), protocol_id, fault=fault)
    store.acquire()
    store.put_assignment(a)
    store.release()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
