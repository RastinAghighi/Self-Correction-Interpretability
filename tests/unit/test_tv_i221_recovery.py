"""TV-I2.2.1, R2, R3, R6 and the combined scenarios with real operations on the tiny random-weight CPU fixture: what an
untrusted results directory can and cannot do, which work a restart reuses, and how many bytes were really written."""

import hashlib
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers", reason="needs the 'models' extra (transformers)")

from selfcorr.errors import SafetyGateError, SchemaError, SelfCorrError  # noqa: E402
from selfcorr.testing import tv_execution_world as W  # noqa: E402
from selfcorr.validation.technical import runner as X  # noqa: E402
from selfcorr.validation.technical.budget import Amounts  # noqa: E402
from selfcorr.validation.technical.campaign_ledger import CampaignRefused, UnitRequest  # noqa: E402

NAT, REF, ALG = "natural-tv1-ari-1", "cache-free-tv1-ari-1", "natural-tv1-alg-1"
SCOPE = [NAT, REF, "complete-causal-tv1-ari-1", ALG]
UNUSED = " (a result without a commitment was not used)"


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    return W.SyntheticCampaign(tmp_path_factory.mktemp("base"), dtype="float32")


@pytest.fixture
def w(base, tmp_path):
    return base.fresh(tmp_path)


def forwards(r):
    count = [0]
    r.model.register_forward_hook(lambda *_: count.__setitem__(0, count[0] + 1))
    return count


def again(w, **kw):
    r = w.execution("main", SCOPE, take_over="test", **kw)
    return r, forwards(r)


def result_file(r, key):
    return r.results.directory(key) / "result.json"


def charged(r):
    c = r.ledger.report()
    return c["primary"]["charged"]["gpu_seconds"], c["retry_reserve"]["charged"]["gpu_seconds"]


# -- R2: a result is evidence only through its commitment ----------------------------------------------------------------------------


@pytest.mark.parametrize("staged", [False, True])
@pytest.mark.parametrize("event", [False, True])
def test_a_fabricated_result_with_the_right_identifiers_completes_nothing(w, staged, event):
    def act():
        w.provider.seconds += 1
        if event:
            w.provider.report("process_interrupted")

    r = w.killed(NAT, "admitted", SCOPE, before=act)
    (op,) = r.ledger.open_operations()
    zero = Amounts(generated_tokens=0, storage_bytes=0, gpu_seconds=0, external_calls=0, money_minor_units=0)
    raw = r.results.serialize(op.key, {
        "execution_sha256": r.document.binding_sha256, "kind": "generation", "facts": [], "sequences": [
            {"case_id": NAT, "run_index": 0, "sequence_index": 0, "successful": True}], "settlement": [
            {"attempt_id": op.attempts[0].attempt_id, "state": "completed", "failure": None, "references": [0, 0],
             "consumed": zero.model_dump(mode="json")}]})
    sha = r.results.stage(op.key, raw)
    if not staged:
        r.results.publish(op.key, sha, len(raw))
    q, ran = again(w)
    assert q.recover() == {op.key: "failed: runtime_exception" + UNUSED} and ran == [0]
    assert not q.successful(NAT) and q.dependency_problems(REF)
    assert charged(q)[0] == sum(a.reserved.gpu_seconds for a in op.attempts)
    with pytest.raises(CampaignRefused):                           # it did not authorize a repetition either
        q.run_case(NAT)
    with pytest.raises(SafetyGateError):
        q.establish(NAT, 0)


def alter(d, how):
    s = d["settlement"][0]
    if how == "success":
        d["sequences"][0]["successful"] = not d["sequences"][0]["successful"]
    elif how == "consumption":
        s["consumed"]["gpu_seconds"] = 0
    elif how == "failure":
        s.update(state="failed", failure="numerical")
    elif how == "sequence":
        d["facts"][0]["emitted"][-1] += 1
    elif how == "attempt":
        s["attempt_id"] = "tatt_" + "0" * 24
    elif how == "execution":
        d["execution_sha256"] = "0" * 64
    elif how == "operation":
        d["operation"] = "op-" + "0" * 24
    return d


@pytest.mark.parametrize("point", ["committed", "published"])
@pytest.mark.parametrize("how", ["success", "consumption", "failure", "sequence", "attempt", "execution", "operation", "missing",
                                 "payload changed", "payload missing"])
def test_only_the_committed_bytes_complete_an_operation(w, point, how):
    r = w.killed(NAT, point, SCOPE)
    (op,) = r.ledger.open_operations()
    d = r.results.directory(op.key)
    p = d / "original.safetensors" if how.startswith("payload") else result_file(r, op.key) if point == "published" else \
        next(d.glob("staged-*.json"))
    kept = p.read_bytes()
    if how.endswith("missing"):
        p.unlink()
    elif how == "payload changed":
        p.write_bytes(kept[:-1] + bytes([kept[-1] ^ 1]))           # the same length
    else:
        p.write_text(json.dumps(alter(json.loads(kept), how)), encoding="utf-8")
    q, ran = again(w)
    for _ in range(2):
        with pytest.raises(SelfCorrError):
            q.recover()
    assert q.ledger.open_operations() == [op] and not q.successful(NAT) and ran == [0]
    assert q.ledger.report()["primary"]["outstanding"]["gpu_seconds"] == sum(a.reserved.gpu_seconds for a in op.attempts)
    with pytest.raises(SelfCorrError):
        q.run_case(NAT)
    p.unlink(missing_ok=True)
    p.write_bytes(kept)                                            # the committed bytes again: nothing has to run
    assert q.recover() == {op.key: "continued from its durable result"} and q.successful(NAT) and ran == [0]


@pytest.mark.parametrize("point, outcome", [
    ("admitted", "failed"), ("generated", "failed"), ("stored", "failed"), ("staged", "failed"), ("before_commit", "failed"),
    ("after_commit", "done"), ("committed", "done"), ("published", "done"), ("before_settle", "done"), ("after_settle", "settled"),
    ("settled", "settled")])
def test_a_process_may_end_between_any_two_steps(w, point, outcome):
    r = w.killed(NAT, point, SCOPE)
    ops = r.ledger.open_operations() if outcome != "settled" else []
    q, ran = again(w)
    got = q.recover()
    late = UNUSED if point in ("staged", "before_commit") else ""
    want = {"failed": f"failed: runtime_exception{late}", "done": "continued from its durable result"}
    assert got == {op.key: want[outcome] for op in ops} and q.recover() == {} and ran == [0]
    assert bool(q.successful(NAT)) == (outcome != "failed")
    total = charged(q)
    assert total[0] < 60 if outcome != "failed" else total[0] >= 60
    q.ledger._session = None
    last, ran = again(w)
    assert last.recover() == {} and charged(last) == total and ran == [0]
    with pytest.raises(CampaignRefused):
        last.run_case(NAT)


@pytest.mark.parametrize("what", ["result", "other operation", "payload", "payload missing"])
def test_a_settled_result_that_was_changed_afterwards_supports_nothing(w, what):
    r = w.execution("main", SCOPE)
    (x,) = r.run_case(NAT)
    (y,) = r.run_case(ALG)
    p, key = result_file(r, x.content["operation"]), x.content["operation"]
    if what == "result":
        p.write_text(json.dumps(alter(json.loads(p.read_text(encoding="utf-8")), "sequence")), encoding="utf-8")
    elif what == "other operation":
        p.write_bytes(result_file(r, y.content["operation"]).read_bytes())
    else:
        q = r.results.directory(key) / "original.safetensors"
        q.unlink() if "missing" in what else q.write_bytes(bytes(q.stat().st_size))
    for use in (lambda: r.successful(NAT), lambda: r.run_case(REF), lambda: r.establish(NAT, 0)):
        with pytest.raises(SchemaError):
            use()
    assert r.successful(ALG)


def test_a_repeated_publication_changes_nothing_and_exists_once(w):
    r = w.execution("main", SCOPE)
    (x,) = r.run_case(NAT)
    p = result_file(r, x.content["operation"])
    raw = p.read_bytes()
    assert r.results.publish(p.parent.name, x.sha256, len(raw)) == x and p.read_bytes() == raw
    assert sorted(f.name for f in p.parent.iterdir()) == ["original.safetensors", "result.json"] and p.stat().st_nlink == 1


# -- R3: references and realized sequences ----------------------------------------------------------------------------------------------


def test_a_finished_prefix_is_reused_after_a_restart_and_nothing_runs_uncharged(w):
    def act():
        w.provider.seconds += 1
        w.provider.report("hardware_fault")

    r = w.killed(REF, "reference", SCOPE, first=[NAT], before=act)
    q, ran = again(w)
    assert list(q.recover().values()) == ["failed: hardware_fault"] and ran == [0]
    before = q.ledger.references_charged
    (x,) = q.run_case(REF)
    n = len(x.content["settlement"])
    assert x.content["sequences"][0]["successful"] and x.content["reused_forwards"] == 1 and ran == [n - 1]
    after = q.ledger.references_charged
    assert after[0] == before[0] and after[1].forwards == ran[0]   # every forward of the retry was charged to the reserve
    assert x.content["settlement"][0]["references"] == [0, 0] and r.ledger.campaign_id == q.ledger.campaign_id


def test_a_replaced_reference_is_refused_and_not_computed_again(w):
    """Combined scenario 4: other tensors, and every file beside them changed to agree."""
    from safetensors.torch import load, save

    r = w.execution("main", SCOPE)
    r.run_case(NAT)
    r.run_case(REF)
    ran, e = forwards(r), r.establish(NAT, 0)
    n = len(e.facts.prompt_ids) + 1
    name = r.identity(e.facts.logical_ids[:n], "isolated_prefix", "x")
    good, record = r.references.state(name, n - 1), dict(r.references.record(name))
    p = r.references.root / f"{record['sha256']}.safetensors"
    t = load(p.read_bytes())
    t["logits"] = torch.zeros_like(t["logits"])
    raw = save(t)
    sha = hashlib.sha256(raw).hexdigest()
    (r.references.root / f"{sha}.safetensors").write_bytes(raw)
    (r.references.root / f"{r.references.key(name)}.json").write_text(json.dumps({**record, "sha256": sha}))
    assert torch.equal(r.references.state(name, n - 1).logits, good.logits)        # what lies beside it is not read
    p.write_bytes(raw)
    with pytest.raises(SchemaError, match="not the recorded one"):
        r.references.state(name, n - 1)
    with pytest.raises(SchemaError):
        r._isolated(e, 0, "tatt_" + "0" * 24)
    p.unlink()
    with pytest.raises(SchemaError, match="missing"):
        r._isolated(e, 0, "tatt_" + "0" * 24)
    assert ran == [0]


def test_tensors_without_a_completion_are_no_reference(w):
    r = w.execution("main", SCOPE)
    r.run_case(NAT)
    e = r.establish(NAT, 0)
    n = len(e.facts.prompt_ids) + 1
    ids = e.facts.logical_ids[:n]
    name, s = r.identity(ids, "isolated_prefix", "x"), r._forward(ids, (n - 1,), "isolated_prefix")
    (generation,) = [a.attempt_id for a in r.ledger.attempts]
    for attempt in ("nobody", generation):                         # no unit, and a unit that was admitted for something else
        with pytest.raises(CampaignRefused):
            r.references.save(name, s, attempt)
    with pytest.raises(SchemaError):                               # states of other ids under this name
        r.references.save(r.identity(ids[:-1], "isolated_prefix", "x"), s, generation)
    assert r.references.record(name) is None and list(r.references.root.glob("*.safetensors"))
    with pytest.raises(SafetyGateError, match="admitted unit"):
        r._isolated(e, 0, None)


def test_a_complete_identity_separates_every_reference(w):
    r = w.execution("main", SCOPE)
    r.run_case(NAT)
    r.run_case(REF)
    e = r.establish(NAT, 0)
    ids = e.facts.logical_ids[:len(e.facts.prompt_ids) + 1]
    name = r.identity(ids, "isolated_prefix", "x")
    assert r.references.record(name)
    changes = dict(method="complete_causal", coordinate=None), dict(independent_run=1), dict(dtype="bfloat16"), dict(
        configuration_sha256="1" * 64), dict(model_files_sha256="1" * 64), dict(attention="eager"), dict(input_ids_sha256="1" * 64)
    for change in changes:
        assert r.references.record(name.model_copy(update=change)) is None, change


def test_a_realized_sequence_comes_only_from_its_own_generation(w, monkeypatch):
    """Combined scenario 5: a valid result of another operation, and records that no longer give the committed facts."""
    r = w.execution("main", SCOPE)
    r.run_case(NAT)
    (other,) = r.run_case(ALG)
    honest, ran = r.establish, forwards(r)
    with monkeypatch.context() as m:
        m.setattr(r, "establish", lambda *a: honest(*a)._replace(result_sha256=other.sha256))
        with pytest.raises(CampaignRefused, match="did not generate its source"):
            r.run_case(REF)
    boundaries = r._boundaries
    with monkeypatch.context() as m:
        m.setattr(r, "_boundaries", lambda *a: {k: v[1:] for k, v in boundaries(*a).items()})
        with pytest.raises(SchemaError, match="committed to"):
            r.run_case(REF)
    with monkeypatch.context() as m:
        m.setattr(r, "realized", lambda e, c, cap=None: X.TechnicalRunner.realized(r, e, c, cap=20))
        with pytest.raises(CampaignRefused):
            r.run_case(REF)
    assert ran == [0] and not r.ledger.open_operations() and r.run_case(REF)[0].content["sequences"][0]["successful"]


def test_a_failed_generation_is_no_source(w):
    r = w.execution("main", SCOPE)

    def oom(*_):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    h = r.model.register_forward_pre_hook(oom)
    with pytest.raises(X.OperationFailed):
        r.run_case(NAT)
    h.remove()
    with pytest.raises(SafetyGateError):
        r.establish(NAT, 0)
    with pytest.raises(SafetyGateError):
        r.run_case(REF)


# -- R6: bytes ----------------------------------------------------------------------------------------------------------------------------


def disk(w):
    """Every regular file of the campaign, counted directly; the two names of one file count once."""
    seen = {}
    for root in (w.root / "store", w.root / "results", w.root / "trust"):
        for p in root.rglob("*"):
            if p.is_file():
                s = p.stat()
                seen[(s.st_dev, s.st_ino)] = s.st_size
    return sum(seen.values())


def test_the_charge_covers_every_byte_that_was_written(w):
    r = w.execution("main", SCOPE)
    for case in (NAT, REF):
        before = disk(w)
        (x,) = r.run_case(case)
        grown, s = disk(w) - before, x.content["accounting"]["storage"]
        size = result_file(r, x.content["operation"]).stat().st_size
        consumed = sum(u["consumed"]["storage_bytes"] for u in x.content["settlement"])
        assert consumed == s["total_bytes"] == s["measured_bytes"] + s["result_bytes_bound"] + s["commitment_bytes_bound"] + \
            s["settlement_bytes_bound"] <= s["reserved_bytes"]
        assert size <= s["result_bytes_bound"] and grown <= consumed
        assert consumed - grown < 200 * (len(x.content["settlement"]) + 4)          # the bound is close, not a multiple
        assert x.content["accounting"]["metadata_bound"] is None   # nothing here bounds what other work will write


@pytest.mark.parametrize("note", ["", "x" * 5000, "\u00e9" * 5000, "\U0001d518" * 999, '"\\\n\x01' * 500, {"n": 10**300}, [None, True, 0.1]],
                         ids=["none", "ascii", "two bytes", "four bytes", "escapes", "long number", "mixed"])
def test_the_computed_size_bounds_the_canonical_bytes(w, note):
    r = w.execution("main", [NAT, ALG, "natural-tv1-num-1"])
    bound = Amounts(generated_tokens=32, storage_bytes=1 << 20, gpu_seconds=9, external_calls=0, money_minor_units=1)
    for cases in ([NAT], [ALG, "natural-tv1-num-1"]):
        op = r.ledger.admit([UnitRequest(r.assignments.natural(c)[0].unit, bound) for c in cases],
                            execution_plan_sha256=r.document.binding_sha256)

        def build(basis, stored):
            return {"note": note, "accounting": {"storage": dict(basis)}, "settlement": [
                {"attempt_id": a.attempt_id, "state": "completed", "failure": None, "references": [0, 0],
                 "consumed": bound.model_copy(update={"storage_bytes": b}).model_dump(mode="json")}
                for a, b in zip(op.attempts, stored, strict=True)]}

        for measured in (0, 9, 10, 99_999, 100_000, 10**12, 10**17):
            basis, content = r._sized(op, build, measured, (), ())
            raw = r.results.serialize(op.key, content)
            assert json.loads(raw)["note"] == note and len(raw) <= basis["result_bytes_bound"]
            assert sum(s["consumed"]["storage_bytes"] for s in content["settlement"]) == basis["total_bytes"]
        with pytest.raises(SafetyGateError, match="impossible"):
            r._sized(op, build, 10**18, (), ())
        r.ledger.interrupted(op)


@pytest.mark.parametrize("more, fits", [(0, True), (1, False)])
def test_a_result_fits_to_the_byte_or_is_not_published_as_success(w, monkeypatch, more, fits):
    r = w.execution("main", SCOPE)
    real, last = r._sized, {}

    def sized(op, build, measured, payloads, made):
        if not last:                                               # so much was measured that exactly ``more`` is too much
            s = real(op, build, 0, payloads, made)[0]
            measured = s["reserved_bytes"] - s["total_bytes"] + more
        last.update(real(op, build, measured, payloads, made)[0])
        return real(op, build, measured, payloads, made)

    monkeypatch.setattr(r, "_sized", sized)
    if fits:
        assert r.run_case(NAT)[0].content["sequences"][0]["successful"] and last["total_bytes"] == last["reserved_bytes"]
        return
    with pytest.raises(X.OperationFailed) as e:
        r.run_case(NAT)
    assert e.value.failure == "resource_ceiling" and not r.successful(NAT)


def test_growth_in_the_finalization_keeps_the_evidence_and_refunds_nothing(w, monkeypatch):
    """Combined scenario 9."""
    r = w.execution("main", SCOPE)
    real, before = r._accounting, disk(w)
    monkeypatch.setattr(r, "_accounting", lambda *a: {**real(*a), "unexpected": "\u00e9" * (4 << 20)})
    with pytest.raises(X.OperationFailed) as e:
        r.run_case(NAT)
    (d,) = [x["detail"] for x in r.ledger.history() if x["kind"] == "settle" and "units" in x["detail"]]
    c = r.results.require(e.value.key, d["result_sha256"]).content
    assert e.value.failure == c["failure"]["class"] == "resource_ceiling" and "bytes" in c["failure"]["message"]
    assert (r.results.directory(e.value.key) / "original.safetensors").exists()
    held = d["units"][0]["reserved"]["storage_bytes"]
    assert r.ledger.report()["primary"]["charged"]["storage_bytes"] == held >= disk(w) - before
    assert not r.successful(NAT) and r.ledger.next_step(r.assignments.natural(NAT)[0].unit).startswith("refused")


def test_storage_beyond_the_reservation_of_a_failure_is_stated(w, monkeypatch):
    r = w.execution("main", SCOPE)
    monkeypatch.setattr(r, "_written", lambda before: 1 << 40)

    def broken(*_):
        raise SchemaError("broken")

    h = r.model.register_forward_pre_hook(broken)
    with pytest.raises(X.OperationFailed):
        r.run_case(NAT)
    h.remove()
    assert r.ledger.report()["primary"]["charged"]["storage_bytes"] > 1 << 40 and r.ledger.overruns()


def test_a_retained_staged_result_is_one_copy(w):
    r = w.killed(NAT, "committed", SCOPE)
    d = r.results.directory(r.ledger.open_operations()[0].key)
    (staged,) = d.glob("staged-*.json")
    before = disk(w)
    q, _ = again(w)
    grown = disk(w)
    q.recover()
    assert not staged.exists() and (d / "result.json").exists()
    settle = sum(p.stat().st_size for p in [*sorted(Path(q.ledger.root).glob("settle-*.json"))[-1:],
                                            *sorted(q.ledger.campaign_root.glob("event-*.json"))[-1:]])
    assert disk(w) - grown == settle and grown >= before           # recovery wrote the settlement and nothing twice


# -- combined ------------------------------------------------------------------------------------------------------------------------------


def test_a_prefix_that_finished_before_the_safeguard_was_lost_stays_and_its_operation_fails(w):
    """Combined scenario 1."""
    r = w.execution("main", SCOPE)
    r.run_case(NAT)
    ran = forwards(r)

    def lose(name):
        if name == "reference" and w.provider.armed:
            w.provider.armed = False
            w.provider.seconds += 6

    r._fault = lose
    with pytest.raises(X.OperationFailed) as e:
        r.run_case(REF)
    assert e.value.failure == "resource_ceiling" and ran == [1]
    x = r.establish(NAT, 0)
    n = len(x.facts.prompt_ids) + 1
    assert r.references.state(r.identity(x.facts.logical_ids[:n], "isolated_prefix", "x"), n - 1) is not None
    d = r.ledger.history()[-1]["detail"]
    assert {u["state"] for u in d["units"]} == {"failed"} and not r.successful(REF)
    assert [r_[0] for r_ in d["references"]] == [1] * len(d["units"])               # all forwards stay charged
    w.provider.armed = True
    with pytest.raises(CampaignRefused):
        r.run_case(REF)


def test_recovery_after_an_observation_in_another_session_with_an_unrelated_notice(w):
    """Combined scenarios 6 and 7."""
    r = w.killed(NAT, "generated", SCOPE)

    def fault(name):
        if name == "before_settle":
            raise W.Killed

    q, _ = again(w, ledger_fault=fault)
    with pytest.raises(W.Killed):
        q.recover()
    q.ledger._session = None
    (p,) = r.ledger.campaign_root.glob("observation-*.json")
    kept = p.read_bytes()
    w.provider.seconds += 10**4
    w.provider.report("hardware_fault")
    last, ran = again(w)
    assert list(last.recover().values()) == ["failed: runtime_exception"] and p.read_bytes() == kept and ran == [0]
    with pytest.raises(CampaignRefused):
        last.run_case(NAT)


def test_a_numerical_finding_with_an_event_stays_a_numerical_finding(w, monkeypatch):
    """Combined scenario 8: the comparison fails and the machine reports a fault; then the process ends."""
    real = X.bounded_forward

    def wrong(*a, **k):
        s = real(*a, **k)
        return s._replace(logits=s.logits + torch.arange(s.logits.shape[-1]) * 1.0)

    def act():
        w.provider.seconds += 1
        w.provider.report("hardware_fault")

    monkeypatch.setattr(X, "bounded_forward", wrong)
    w.killed(REF, "committed", SCOPE, first=[NAT], before=act)
    monkeypatch.undo()
    q, ran = again(w)
    assert list(q.recover().values()) == ["continued from its durable result"] and ran == [0]
    assert not q.successful(REF) and {f.incident.blocking_rule for f in q.findings()} & {"unresolved numerical fail"}
    with pytest.raises(CampaignRefused):
        q.run_case(REF)


def test_results_that_are_not_committed_never_reach_the_calibration_or_an_incident(w):
    r = w.killed(NAT, "staged", SCOPE)
    (op,) = r.ledger.open_operations()
    (staged,) = r.results.directory(op.key).glob("staged-*.json")
    staged.rename(result_file(r, op.key))                          # somebody publishes it by hand
    q, _ = again(w)
    assert list(q.recover().values()) == ["failed: runtime_exception" + UNUSED]
    assert [f.incident.blocking_rule for f in q.findings()] == ["unresolved runtime_exception"] and not q.successful(NAT)
