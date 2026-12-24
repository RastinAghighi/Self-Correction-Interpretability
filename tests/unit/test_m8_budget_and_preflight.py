"""M8 bounded collection inside one authorization, and resource preflight (D-331, D-342, D-343)."""

from __future__ import annotations

import pytest

from selfcorr.authorization.ledger import LedgerRefused
from selfcorr.errors import ConfigError
from selfcorr.research.authorized_rounds import PerQuestionBound
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import m8_crash as C
from selfcorr.validation import preflight as P

BIG = {"questions": 100, "generation_attempts": 1000, "generated_tokens": 10 ** 7, "storage_bytes": 10 ** 7}


@pytest.fixture(scope="module")
def signer(tmp_path_factory):
    return A.DisposableSigner(tmp_path_factory.mktemp("key"))


def _world(tmp_path, signer, **limits):
    return C.rounds_world(tmp_path / "r", limits={**BIG, **limits}, signer=signer)


@pytest.mark.usefixtures("needs_models")
def test_rounds_that_each_fit_cannot_exceed_the_cumulative_limit(tmp_path, signer):
    r = _world(tmp_path, signer, questions=3)
    a, b, c = (C.one_round(r, batch=2) for _ in range(3))
    assert (a.reserved_questions, b.reserved_questions) == (2, 1) and c.status == "budget_exhausted"
    assert c.record is None and "questions" in c.detail and len(r.ctl.admitted_ids()) == 3
    assert r.led.usage()["questions"] == {"limit": 3, "settled": 3, "outstanding": 0, "remaining": 0,
                                          "over_limit": 0}
    # exhaustion before adequacy is a fact about the budget; nothing about the science was changed
    assert r.ctl.last_round().decision == "continue"


@pytest.mark.usefixtures("needs_models")
@pytest.mark.parametrize("dimension,limit", [("storage_bytes", 250), ("generation_attempts", 6),
                                             ("generated_tokens", 256 * 3 * 2)])
def test_every_dimension_limits_admission(tmp_path, signer, dimension, limit):
    r = _world(tmp_path, signer, **{dimension: limit})
    per = getattr(r.bound, dimension)
    first = C.one_round(r, batch=4)
    assert first.reserved_questions == limit // per                      # admits only what is certain to fit
    assert r.led.usage()[dimension]["settled"] <= limit


@pytest.mark.usefixtures("needs_models")
def test_actual_use_is_charged_and_written_data_stays_charged(tmp_path, signer):
    r = _world(tmp_path, signer)
    C.one_round(r, batch=2)
    u = r.led.usage()
    emitted = sum(t.emitted_generated_tokens for a in r.w.train if a.assignment_id in r.ctl.admitted_ids()
                  for t in r.w.store.history(a))
    assert u["generated_tokens"]["settled"] == emitted < r.bound.generated_tokens * 2
    assert u["storage_bytes"]["settled"] == 200 and u["generation_attempts"]["settled"] == 2
    r.led.close()
    again = C.rounds_world(tmp_path / "r", limits={})
    assert again.led.usage() == u                                        # neither reset nor counted twice


@pytest.mark.usefixtures("needs_models")
def test_work_outside_the_accounting_is_refused(tmp_path, signer):
    r = _world(tmp_path, signer)
    r.ctl.run_round(r.w.store, r.w.env, r.w.train, batch=1, bytes_for=r.w.bytes_for,
                    eligibility_for=r.w.eligibility_for)
    with pytest.raises(LedgerRefused, match="outside the authorized accounting"):
        C.one_round(r)


@pytest.mark.usefixtures("needs_models")
def test_an_approval_for_another_release_model_or_configuration_admits_nothing(tmp_path, signer):
    """The plan is compared with the environment itself, not only with the context the caller describes."""
    import dataclasses
    from datetime import timedelta

    from selfcorr.authorization.ledger import ExecutionLedger
    from selfcorr.authorization.trust import load_synthetic_trust
    from selfcorr.testing import target_builders as tb

    r = _world(tmp_path, signer)
    trust = load_synthetic_trust(r.root / "trust")
    for i, change in enumerate(({"release_id": "drel_" + "0" * 24}, {"model_id": "another_model"},
                                {"config_sha256": "0" * 64})):
        ctx = tb.readiness_context("pilot_2k", bound={**r.led.plan.bound.model_dump(exclude_none=True), **change})
        led = ExecutionLedger(tmp_path / f"led{i}", signer.approve(A.plan_for(ctx, execution_id=f"exec-other-{i}")),
                              trust, ctx, clock=lambda: A.T0 + timedelta(days=1)).open()
        r2 = type(r)(**{**vars(r), "led": led})
        with pytest.raises(LedgerRefused, match=f"does not cover this collection[\\s\\S]*{next(iter(change))}"):
            C.one_round(r2)
        assert not led.outstanding()
    # a longer token limit is another configuration, whatever the plan's budget still allows
    p = r.w.env.protocol
    pol = p.generation_policy
    longer = p.model_copy(update={"generation_policy": pol.model_copy(update={
        "sampling": pol.sampling.model_copy(update={"max_new_tokens": 512})})})
    r.w.env = dataclasses.replace(r.w.env, protocol=longer)
    # M8.1 (D-350): the per-question bound is compared with the protocol first, so the old bound is refused earlier;
    # with the bound of the longer protocol the approval itself still refuses, as before
    with pytest.raises(ConfigError, match="not the one of the protocol"):
        C.one_round(r)
    r.bound = PerQuestionBound.from_protocol(longer, storage_bytes=r.bound.storage_bytes)
    with pytest.raises(LedgerRefused, match="config_sha256"):
        C.one_round(r)
    assert not r.ctl.admitted_ids()


@pytest.mark.usefixtures("needs_models")
def test_a_pause_admits_nothing_and_consumes_nothing(tmp_path, signer):
    from selfcorr.research.authorized_rounds import run_authorized_round

    r = _world(tmp_path, signer)
    x = run_authorized_round(r.led, r.ctl, r.w.store, r.w.env, r.w.train, batch=2, bound=r.bound,
                             bytes_for=r.w.bytes_for, eligibility_for=r.w.eligibility_for, owner_pause="review")
    assert x.record.decision == "pause" and r.led.usage()["questions"]["settled"] == 0 and not r.led.outstanding()
    y = C.one_round(r, batch=2)
    assert y.status == "ran" and len(r.ctl.admitted_ids()) == 2


@pytest.mark.usefixtures("needs_models")
def test_an_unbounded_retry_policy_cannot_be_budgeted(tmp_path, signer):
    r = _world(tmp_path, signer)
    with pytest.raises(ConfigError, match="retry limit is unset"):
        PerQuestionBound.from_protocol(r.w.env.protocol.model_copy(update={"technical_retry_limit": None}),
                                       storage_bytes=1)
    with pytest.raises(ConfigError, match="below the controller"):
        r.bound = PerQuestionBound(3, 768, 50)
        C.one_round(r)
    with pytest.raises(ConfigError, match="not the one of the protocol"):
        r.bound = PerQuestionBound(1, 256, 100)                         # understated: would admit too many questions
        C.one_round(r)


# ------------------------------------------------------------------------------------------------ preflight
MAIN = dict(layers=32, hidden_size=4096, dtype="float16")
WORK = dict(questions=2000, max_prompt_tokens=300, max_new_tokens=1000, max_attempts=1, batch_size=8,
            capture_prompt=False)


def test_activation_bytes_per_processed_token():
    assert P.ModelDims(**MAIN).activation_bytes_per_token == 32 * 4096 * 2 == 262_144
    assert P.ModelDims(**{**MAIN, "dtype": "float32"}).activation_bytes_per_token == 524_288


def test_storage_never_claims_to_fit_while_something_is_unknown():
    dims, work = P.ModelDims(**MAIN), P.Workload(**WORK)
    raw = 2000 * 1000 * 262_144
    assert raw == 524_288_000_000
    few = P.storage_preflight(work, dims, copies=1, free_bytes=raw * 10)
    assert few.known_total == raw and few.fits is None and "metadata and indexes" in few.unknown
    assert "not established" in few.text() and "unknown" in few.text()
    full = dict(outstanding_reservations=10, pending_bytes=20, writer_buffer_bytes=30, metadata_bytes_per_question=5,
                publication_temp_bytes=40, verification_temp_bytes=50)
    two = P.storage_preflight(work, dims, copies=2, free_bytes=raw * 10, existing_bytes=7, protected_bytes=7, **full)
    # M8.1 (D-350): "fits" also needs the encoded size, hence a stated storage configuration (here: no codec)
    assert two.fits is None and two.unknown == ["encoding overhead"]
    from selfcorr.activations.store.sink import CaptureStorageConfig

    full["storage"] = CaptureStorageConfig()
    two = P.storage_preflight(work, dims, copies=2, free_bytes=raw * 10, existing_bytes=7, protected_bytes=7, **full)
    assert two.fits is True and two.known_total == 2 * raw + 2 * 5 * 2000 + 150      # existing data is not "needed"
    assert P.storage_preflight(work, dims, copies=2, free_bytes=2 * raw, **full).fits is False
    assert P.storage_preflight(work, dims, copies=1, free_bytes=raw - 1).fits is False          # known part suffices
    # an observed ratio informs; it never shrinks the requirement
    ratio = P.storage_preflight(work, dims, copies=1, free_bytes=raw, observed_encoded_ratio=0.5)
    assert ratio.known_total == raw and "not used" in ratio.text()
    with pytest.raises(ConfigError):
        P.storage_preflight(work, dims, copies=1, free_bytes=1, existing_bytes=1, protected_bytes=2)


def test_memory_is_more_than_tensor_payload():
    dims = P.ModelDims(**MAIN, parameters=8_000_000_000, kv_heads=8, head_dim=128, vocab_size=128256)
    m = P.memory_preflight(P.Workload(**WORK), dims, limit_bytes=10 ** 12, capture_buffer_bytes=64 << 20,
                           writer_queue_bytes=0, metadata_bytes=0)
    by = {c.name: c for c in m.components}
    assert by["model weights"].value == 16_000_000_000
    assert by["key-value cache"].value == 2 * 32 * 8 * 128 * 1300 * 8 * 2
    assert m.fits is None and m.unknown == ["framework overhead"]
    assert P.memory_preflight(P.Workload(**WORK), dims, limit_bytes=10 ** 9, capture_buffer_bytes=0,
                              writer_queue_bytes=0).fits is False


def test_compute_counts_are_bounds_and_time_and_money_are_never_invented():
    c = {x.name: x for x in P.compute_preflight(P.Workload(**{**WORK, "max_attempts": 2, "expected_new_tokens": 400}))}
    assert c["generation attempts"].value == 4000 and c["generated tokens"].value == 4_000_000
    assert c["processed tokens"].value == 4000 * 1300 and c["batches"].value == 500
    expected = c["expected generated tokens"]
    assert expected.value == 800_000 and "never a reservation" in expected.note
    assert c["GPU time"].value is None and c["money"].value is None and c["elapsed time"].value is None
    c = {x.name: x for x in P.compute_preflight(P.Workload(**WORK), observed_tokens_per_gpu_second=1000.0,
                                                price_minor_units_per_gpu_hour=200)}
    assert c["GPU time"].value == 2600 and c["money"].value == 145                       # rounded up: 144.4
    # M8.1 (D-350): a proposed storage limit includes encoding and metadata, so both have to be stated
    from selfcorr.activations.store.sink import CaptureStorageConfig

    with pytest.raises(ConfigError, match="not established"):
        P.plan_limits(P.Workload(**WORK), P.ModelDims(**MAIN), copies=2, gpu_seconds=3000)
    lim = P.plan_limits(P.Workload(**WORK), P.ModelDims(**MAIN), copies=2, gpu_seconds=3000,
                        storage=CaptureStorageConfig(), metadata_bytes_per_question=0)
    assert lim.storage_bytes == 2 * 524_288_000_000 and lim.questions == 2000
