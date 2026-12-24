"""M8 failure and recovery: REAL termination of child processes, then a restarted process (D-330).

An interrupted and resumed run is compared with an uninterrupted one. Process termination only: nothing here speaks
about an operating-system crash or power loss."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

import selfcorr
from selfcorr.activations.store.reader import ActivationReader
from selfcorr.authorization.ledger import LedgerRefused
from selfcorr.downstream import streaming as S
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import m8_crash as C

EXIT = 17


#: children import the same source tree as this process
CHILD_ENV = {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(Path(selfcorr.__file__).resolve().parents[1])}


def child(*args) -> None:
    r = subprocess.run([sys.executable, "-m", "selfcorr.testing.m8_crash", *map(str, args)], capture_output=True,
                       text=True, timeout=300, env={**os.environ, **CHILD_ENV})
    assert r.returncode == EXIT, r.stderr[-3000:]


# ------------------------------------------------------------------------------------------------ collection
@pytest.fixture(scope="module")
def clean(tmp_path_factory):
    return C.collect(tmp_path_factory.mktemp("clean"))


def _content(w) -> dict:
    """Everything a question's accepted generation holds, keyed by question (attempt ids may differ)."""
    out = {}
    for a, s in zip(w.asg, w.subs):
        r = w.recs[s.trace_id]
        rd = ActivationReader(w.act, strict=True)
        out[a.canonical_question_id] = dict(
            role=a.research_role, position=a.ordering.position, prompt=tuple(s.prompt_token_ids),
            tokens=tuple(s.generated_token_ids), processed=s.processed_generated_tokens, status=r.storage_status,
            values={x.layer: rd.read_layer(r.capture_manifest_id, x.layer).rows for x in r.layers})
    return out


@pytest.mark.parametrize("stage,regenerated", [("after_assignment", False), ("before_trace", True),
                                               ("before_acceptance", False), ("after_first", False)])
def test_a_killed_collection_resumes_to_the_uninterrupted_result(clean, tmp_path, stage, regenerated):
    child("collect", tmp_path / "c", stage)
    w = C.collect(tmp_path / "c")
    a, b = _content(clean), _content(w)
    assert a.keys() == b.keys()
    for q in a:
        for k in ("role", "position", "prompt", "tokens", "processed", "status"):
            assert a[q][k] == b[q][k], (q, k)
        for layer, rows in a[q]["values"].items():
            assert rows.keys() == b[q]["values"][layer].keys()
            assert all(torch.equal(v, b[q]["values"][layer][p]) for p, v in rows.items())
    history = {x.assignment_id: w.store.history(x) for x in w.asg}
    assert all(sum(t.acceptance.status == "accepted" for t in h) == 1 for h in history.values())
    more = [h for h in history.values() if len(h) > 1]
    # only an execution without a completed generation is repeated, as a recorded technical retry
    assert len(more) == int(regenerated)
    if regenerated:
        assert more[0][0].status == "failed_technical" and more[0][0].failure.reason_code == "process_interrupted"
        assert more[0][1].retry.previous_attempt_id == more[0][0].attempt_id
    else:
        assert not [h for h in history.values() if h[0].status == "failed_technical"]
    # idempotent: a further restart executes nothing
    again = C.collect(tmp_path / "c")
    assert again.report.attempts_executed == 0 and not again.recovery.changed()


# ------------------------------------------------------------------------------------------------ authorized rounds
@pytest.fixture(scope="module")
def signer(tmp_path_factory):
    return A.DisposableSigner(tmp_path_factory.mktemp("key"))


def _limits(questions=4):
    return {"questions": questions, "generation_attempts": 100, "generated_tokens": 100_000, "storage_bytes": 100_000}


def _finish(r, n=8):
    out = []
    for _ in range(n):
        x = C.one_round(r)
        out.append(x)
        if x.status == "budget_exhausted" or (x.record is not None and x.record.decision == "stop"):
            break
    return out


def _summary(r) -> dict:
    return {"admitted": sorted(r.ctl.admitted_ids()), "usage": {k: v["settled"] for k, v in r.led.usage().items()},
            "outstanding": r.led.outstanding(),
            "accepted": sorted(a.assignment_id for a in r.w.train if r.w.store.read_marker(
                a.protocol_id, a.canonical_question_id))}


@pytest.fixture(scope="module")
def clean_rounds(tmp_path_factory, signer):
    r = C.rounds_world(tmp_path_factory.mktemp("rounds"), limits=_limits(3), signer=signer)
    _finish(r)
    return _summary(r)


@pytest.mark.parametrize("stage", ["after_reserve", "before_round", "after_intent", "after_collection",
                                   "after_commit", "before_settlement", "before_settle"])
def test_a_killed_authorized_round_never_doubles_or_loses_budget(tmp_path, signer, clean_rounds, stage):
    root = tmp_path / "r"
    r = C.rounds_world(root, limits=_limits(3), signer=signer)
    r.led.close()
    child("rounds", root, stage)
    with pytest.raises(LedgerRefused, match="already has an open session"):
        C.rounds_world(root, limits={})
    r = C.rounds_world(root, limits={}, take_over="the child process exited with code 17")
    assert r.led.usage()["questions"]["outstanding"] == C.BATCH          # unknown outcome: fully charged
    assert r.led.remaining("questions") == 1
    _finish(r)
    got = _summary(r)
    assert got["admitted"] == clean_rounds["admitted"] and len(got["admitted"]) == 3
    assert got["accepted"] == clean_rounds["accepted"] and got["outstanding"] == {}
    assert got["usage"] == clean_rounds["usage"]


# ------------------------------------------------------------------------------------------------ streaming
def test_a_killed_consumer_resumes_without_duplicates_or_gaps(tmp_path):
    full = [k for b in C.virtual_stream().batches() for k in b.keys]
    child("stream", tmp_path / "cp.json", 2)
    saved = json.loads((tmp_path / "cp.json").read_text(encoding="utf-8"))
    st = C.virtual_stream()
    rest = [k for b in st.batches(resume=S.StreamCheckpoint(**saved["checkpoint"])) for k in b.keys]
    assert len(saved["keys"]) == 8 and saved["keys"] + rest == full


# ------------------------------------------------------------------------------------------------ pending annotation
def test_pending_annotation_and_its_evidence_survive_a_restart(tmp_path):
    from selfcorr.annotation.revised import AnnotationHistoryStore, annotation_request_state, select_authoritative
    from selfcorr.generation.models import tiny_tokenizer
    from selfcorr.testing import m6_fixtures as mf
    from selfcorr.testing import m8_fixtures as F

    w = F.integrated_world(tmp_path, tiny_tokenizer(), stories=(F.BY_NAME["awaiting_judge"], F.BY_NAME["dev_direct"],
                                                                F.BY_NAME["final_direct"]))
    t = w.trace_of["awaiting_judge"]
    before = annotation_request_state(w.hist, t, w.sel)
    w.hist.close()
    h = AnnotationHistoryStore(tmp_path / "history")
    assert annotation_request_state(h, t, w.sel) == before and before[0] == "pending"
    sel = select_authoritative(h, sorted(w.recs), acceptance=mf.FIXTURE_ACCEPTANCE, release_label="m8",
                               provenance=F.PROV)
    assert sel.selection_id == w.sel.selection_id and [g.trace_id for g in sel.gaps] == [t]
    h.close()
