"""M8.1 C6: an approval covers one exact collection, compared before anything is reserved (D-351)."""

from __future__ import annotations

import pytest

pytest.importorskip("torch", reason="needs the 'models' extra (torch)")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.authorization.ledger import LedgerRefused
from selfcorr.research.authorized_rounds import PerQuestionBound
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import m8_crash as C


@pytest.fixture(scope="module")
def signer(tmp_path_factory):
    return A.DisposableSigner(tmp_path_factory.mktemp("key"))


def untouched(r):
    return not r.ctl.admitted_ids() and not r.led._load()[0] and not r.w.ex.calls


def refused(r, word):
    with pytest.raises(LedgerRefused, match=f"does not cover this collection[\\s\\S]*{word}"):
        C.one_round(r)
    assert untouched(r)


@pytest.mark.parametrize("name,word,controller", [
    ("horizon", "tasks", {"tasks": [("P3", 128)]}), ("task", "tasks", {"tasks": [("P1", 64)]}),
    ("adequacy", "adequacy", {"thresholds": {"P3@64": {"traces_with_positive": 1}}}),
    ("backlog", "annotation backlog limit", {"annotation_backlog_limit": 1}),
    ("estimate", "controller", {"per_trace_estimate_bytes": 90})])
def test_a_changed_controller_is_not_covered(tmp_path, signer, name, word, controller):
    refused(C.rounds_world(tmp_path, limits={}, signer=signer, controller=controller), word)


def test_a_changed_frame_or_order_is_not_covered_but_listing_order_is_harmless(tmp_path, signer):
    r = C.rounds_world(tmp_path, limits={}, signer=signer)
    frame = list(r.w.train)
    r.w.train = frame[1:]
    refused(r, "candidates")
    orders = [a.ordering for a in frame]
    r.w.train = [a.model_copy(update={"ordering": o}) for a, o in zip(frame, reversed(orders))]
    refused(r, "candidates")
    r.w.train = list(reversed(frame))                 # the same frame, listed differently
    assert C.one_round(r).status == "ran"


def test_changed_resource_assumptions_are_not_covered(tmp_path, signer):
    r = C.rounds_world(tmp_path, limits={}, signer=signer)
    r.bound = PerQuestionBound.from_protocol(r.w.env.protocol, storage_bytes=101)
    refused(r, "per question bound")


@pytest.mark.parametrize("operation", ["original_activation_capture", "bounded_pretrained_validation"])
def test_an_approval_of_another_operation_enables_no_collection(tmp_path, signer, operation):
    from selfcorr.authorization.ledger import ExecutionLedger
    from selfcorr.testing import target_builders as tb

    r = C.rounds_world(tmp_path, limits={}, signer=signer)
    p = r.led.plan
    ctx = tb.readiness_context(operation, bound=p.bound.model_dump(exclude_none=True))
    r.led = ExecutionLedger(tmp_path / "other", signer.approve(A.plan_for(ctx, execution_id="exec-other-op", policies=p.policies)),
                            r.led.trust, ctx, clock=r.led._clock).open()
    refused(r, "operation")


def test_a_plan_without_the_collection_identity_covers_none(tmp_path, signer):
    refused(C.rounds_world(tmp_path, limits={}, signer=signer, propose={"policies": {}}), "candidates")


def test_smaller_rounds_pauses_and_resumes_need_no_new_approval(tmp_path, signer):
    r = C.rounds_world(tmp_path, limits={}, signer=signer)
    assert C.one_round(r, batch=1).status == "ran"
    r.led.close()
    r = C.rounds_world(tmp_path, limits={})
    assert C.one_round(r, batch=2).status == "ran" and len(r.ctl.admitted_ids()) == 3
    text = "\n".join(r.led.plan.policies.values())
    assert "4 questions in predetermined order" in text and "P3 within 64 tokens" in text      # readable, not only digests
