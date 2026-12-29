"""GD-I2: permission of external processing, Batch requests, submission, import, caching and the chain of verifiers. The provider is a directory."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import date

import pytest

pytest.importorskip("numpy", reason="the V0 deduplication needs numpy")
pytest.importorskip("torch", reason="the V0 deduplication needs torch")

from selfcorr.dedup.v0 import processing as P  # noqa: E402
from selfcorr.dedup.v0.config import BatchLimits, load_pipeline_config  # noqa: E402
from selfcorr.dedup.v0.pipeline import Run  # noqa: E402
from selfcorr.dedup.v0.state import StateError  # noqa: E402
from selfcorr.errors import ConfigError, SafetyGateError, SchemaError  # noqa: E402
from selfcorr.testing import v0_world as W  # noqa: E402

TODAY = date(2026, 12, 28)


class World:
    def __init__(self, root, items, cfg=None, name="run", inv=None):
        self.root, self.items, self.cfg = root, items, cfg or W.config()
        self.inv = inv or W.write_inventory(root / f"inv-{name}", items)
        self.run = Run(root / name, self.inv, self.cfg, create=True)
        W.retrieve(self.run, items)
        self.ev = P.Evidence(root / f"ev-{name}" / "e.sqlite")
        self.provider = W.FakeProvider(root / f"provider-{name}")

    def v(self, allowed=None, campaign="test-1", cfg=None, evidence=None):
        run = self.run
        return P.Verification(run.state, evidence or self.ev, cfg or self.cfg, allowed or W.permission(), campaign=campaign, today=TODAY)

    def submit(self, v, m, **kw):
        return v.submit(m, self.provider, authorization=P.SubmissionAuthorization(manifest=m, synthetic_test=True), **kw)

    def round(self, v, name, **behaviour):
        """One round of one verifier: prepare, submit, finish, import."""
        self.provider.set(**behaviour)
        out = Counter()
        for m in v.prepare(name)["manifests"]:
            b = self.submit(v, m)["id"]
            self.provider.finish()
            v.inspect(self.provider)
            out.update(v.import_results(b, self.provider.results(b))["counts"])
        return out

    def close(self):
        self.run.close()
        self.ev.close()


@pytest.fixture
def make(tmp_path):
    made = []

    def build(items=None, **kw):
        made.append(World(tmp_path, items or family(), **kw))
        return made[-1]

    yield build
    for w in made:
        w.close()


def family(n=4, protected=1):
    """One family of ``n`` tasks (all pairs are candidates) and a protected question of the same family."""
    return [W.item(W.question(1, m)) for m in range(n)] + [W.item(W.question(1, 50 + p), source="gsm8k") for p in range(protected)] + [W.item(W.question(2, 0)), W.item(W.question(3, 0), source="math500")]


def outcomes(w):
    ids = dict(w.run.state.db.execute("SELECT num, text FROM node JOIN content ON sha = rendering").fetchall())
    tag = lambda n: W.TAG.search(ids[n].lower()).group(0)[5:]  # noqa: E731
    return {"|".join(sorted((tag(a), tag(b)))): (o, None if v is None else json.loads(v), by, reason) for a, b, o, v, by, reason in w.run.state.db.execute("SELECT a, b, outcome, verdict, decided_by, reason FROM verdict")}


# -- requests ------------------------------------------------------------------------------------------------------------------------------------------------------


def test_a_request_holds_the_two_tasks_and_nothing_about_them(make):
    w = make([W.item(W.question(1, 0), answer="SECRET-4711", collection="aops_forum"), W.item(W.question(1, 1), source="gsm8k", answer="SECRET-4711")])
    v = w.v()
    m, = v.prepare("small")["manifests"]
    text = (v.folder / f"{m}.jsonl").read_text(encoding="utf-8")
    d = json.loads(text)
    assert set(d) == {"custom_id", "method", "url", "body"} and set(d["body"]) == {"model", "messages", "max_completion_tokens", "response_format"}
    user = json.loads(d["body"]["messages"][1]["content"])
    assert set(user) == {"task_1", "task_2"} and {*user.values()} == {W.question(1, 0), W.question(1, 1)}
    ids = [i for i, in w.run.state.db.execute("SELECT id FROM record")]
    for secret in ("SECRET", "aops", "gsm8k", "numina", "protected", "olympiad", "score", "campaign", "test-1", str(w.root), *ids):
        assert secret.lower() not in text.replace("under_protected", "").lower(), secret
    assert d["custom_id"].startswith("r-") and len(d["custom_id"]) == 34 and "untrusted" in P.SYSTEM.lower() or "data" in P.SYSTEM.lower()


def test_order_of_the_pair_and_repetition_do_not_change_the_request(make):
    a, b = make(name="a"), make(list(reversed(family())), name="b")
    lines = []
    for w in (a, b):                                                                 # other record ids, another order of the file, the same requests
        v = w.v()
        lines.append(sorted((v.folder / f"{m}.jsonl").read_bytes().splitlines() for m in v.prepare("small")["manifests"]))
    assert sorted(lines[0][0]) == sorted(lines[1][0]) and len(lines[0][0]) == 10
    assert P.pair_shas("b", "a") == ("a", "b") and P.judgment_key("v", "x", "y") == P.judgment_key("v", "y", "x")
    assert a.v().prepare("small") == {"verifier": "small", "manifests": [], "counts": {"already_requested": 10}}


def test_limits_are_applied_to_the_real_bytes(make, tmp_path):
    w = make(cfg=W.config(verification={"batch": {"version": "x", "basis": "synthetic", "max_requests": 4, "max_file_bytes": 400000, "characters_per_token": 3.0}}))
    v = w.v()
    made = v.prepare("small")["manifests"]
    assert [v._manifest(m)["requests"] for m in made] == [4, 4, 2]
    size = v._manifest(made[0])["bytes"]
    small = W.config(verification={"batch": {"version": "y", "basis": "synthetic", "max_requests": 100, "max_file_bytes": size, "characters_per_token": 3.0}})
    parts = [v2._manifest(m) for v2 in (w.v(cfg=small, campaign="other"),) for m in v2.prepare("small")["manifests"]]
    assert sum(p["requests"] for p in parts) == 10 and all(p["bytes"] <= size for p in parts)
    tokens = W.config(verification={"batch": {"version": "z", "basis": "synthetic", "max_requests": 100, "max_file_bytes": 400000, "characters_per_token": 3.0, "max_enqueued_input_tokens": 1500}})
    v3 = w.v(cfg=tokens, campaign="third")
    parts = [v3._manifest(m) for m in v3.prepare("small")["manifests"]]
    assert len(parts) > 1 and all(p["input_tokens_estimate"] <= 1500 for p in parts)


@pytest.mark.parametrize("lines, text", [
    ([b"\xff\xfe{}\n"], "cannot be read"), ([b"{}\n"], "is no request"), ([None, None], "occurs twice"), (["other"], "mixes models"), ([], "between 1 and"), ([b"not json\n"], "cannot be read")])
def test_invalid_request_files(tmp_path, lines, text):
    limits = lambda **kw: BatchLimits(**{"version": "1", "basis": "synthetic", "max_requests": 9, "max_file_bytes": 9999, "characters_per_token": 3.0, **kw})  # noqa: E731
    good = {"custom_id": "r-1", "method": "POST", "url": limits().endpoint, "body": {"model": "m"}}
    data = b"".join(json.dumps({**good, **({} if x is None else {"custom_id": "r-2", "body": {"model": "x"}})}).encode() + b"\n" if not isinstance(x, bytes) else x for x in lines)
    f = tmp_path / "f.jsonl"
    f.write_bytes(data)
    with pytest.raises(ConfigError, match=text):
        P.check_request_file(f, limits(), model="m")
    f.write_bytes(json.dumps(good).encode() + b"\n")
    assert P.check_request_file(f, limits(), model="m")["requests"] == 1
    with pytest.raises(ConfigError, match="at most"):
        P.check_request_file(f, limits(max_file_bytes=20), model="m")


# -- permission -----------------------------------------------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("change, text", [
    ({"status": "unresolved"}, "unresolved"), ({"status": "refused"}, "refused"), ({"basis": None}, "without a basis"), ({"revision": "1" * 40}, "another revision"), ({"providers": ["else"]}, "not approved for this provider"),
    ({"expires": "2026-12-27"}, "expired"), ({"expires": None}, "without a date")])
def test_both_sides_need_an_approval_that_applies(make, change, text):
    w = make()
    d = W.permission().model_dump(mode="json")
    d["sources"]["gsm8k"].update(change)
    v = w.v(P.ExternalProcessing.model_validate(d))
    plan = v.plan()
    assert plan["pairs"]["external_processing_not_permitted"] == 4 and any(text in k and "gsm8k" in k for k in plan["not_permitted"])
    out = v.prepare("small")
    assert out["counts"] == {"external_processing_not_permitted": 4, "prepared": 6}
    sent = (v.folder / f"{out['manifests'][0]}.jsonl").read_text(encoding="utf-8")
    assert W.question(1, 50) not in sent
    v.resolve()
    held = [r for o, _, _, r in outcomes(w).values() if o == "unverified" and "not permitted" in r]
    assert len(held) == 4                                                            # recorded as open, not left out


def test_a_permission_that_ends_after_preparing_stops_the_submission(make):
    w = make()
    m, = w.v().prepare("small")["manifests"]
    d = W.permission(expires="2026-12-27")
    with pytest.raises(SafetyGateError, match="not permitted"):
        w.submit(w.v(d), m)
    assert w.v()._manifest(m)["state"] == "prepared" and not list(w.provider.dir.glob("batch_*"))


def test_the_shipped_permissions_allow_nothing(repo_root):
    x = P.load_external_processing(repo_root / "configs" / "dedup" / "external_processing.yaml")
    cfg = load_pipeline_config(repo_root / "configs" / "dedup" / "v0_pipeline.yaml")
    providers = {v.provider for v in cfg.verification.verifiers.values()}
    assert len(x.sources) == 7 and all(x.problem(s, "0" * 40, p, TODAY) == "unresolved" for s in x.sources for p in providers) and x.problem("aime", "0" * 40, "openai", TODAY) == "no entry"
    assert [cfg.verification.verifiers[n].model for n in cfg.verification.chain] == ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"]
    assert [(p.input, p.output) for n in cfg.verification.chain for p in [cfg.verification.verifiers[n].prices]] == [(0.05, 0.25), (0.5, 2.5), (1.0, 5.0)]
    assert (cfg.verification.batch.max_requests, cfg.verification.batch.max_file_bytes, cfg.verification.batch.completion_window, cfg.verification.batch.basis) == (50000, 200_000_000, "24h", "assumption")


# -- submission ------------------------------------------------------------------------------------------------------------------------------------------------------


def test_a_real_submission_is_impossible(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    calls = []
    real = P.OpenAIBatchTransport(lambda *a: calls.append(a) or (200, b"{}"))
    for transport, auth in ((real, P.SubmissionAuthorization(manifest=m, synthetic_test=True)), (w.provider, P.SubmissionAuthorization(manifest=m, synthetic_test=False)),
                            (w.provider, P.SubmissionAuthorization(manifest="m-other", synthetic_test=True))):
        with pytest.raises(SafetyGateError):
            v.submit(m, transport, authorization=auth)
    assert not calls and not list(w.provider.dir.glob("batch_*"))


def test_an_ambiguous_submission_is_reconciled_before_anything_is_sent_again(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    w.provider.set(lose_acknowledgement=1)
    with pytest.raises(P.AmbiguousSubmission, match="unknown whether"):
        w.submit(v, m)
    with pytest.raises(P.AmbiguousSubmission, match="reconcile it"):
        w.submit(v, m)
    got = v.reconcile(m, w.provider, confirmed_absent=True)                          # the batch is found: the confirmation has no effect
    assert got["found"] == ["batch_0000"] and got["state"] == "submitted" and got["duplicate_submissions"] == 0
    with pytest.raises(SafetyGateError, match="spent twice"):
        w.submit(v, m)
    assert len(list(w.provider.dir.glob("batch_*.json"))) == 1


def test_absence_has_to_be_confirmed_by_a_person(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    w.provider.set(refuse_connection=1)
    with pytest.raises(P.AmbiguousSubmission):
        w.submit(v, m)
    assert v.reconcile(m, w.provider)["needs_confirmation_of_absence"]
    with pytest.raises(P.AmbiguousSubmission):
        w.submit(v, m)
    assert v.reconcile(m, w.provider, confirmed_absent=True)["state"] == "prepared"
    w.submit(v, m)


def test_a_duplicate_batch_is_imported_with_its_costs_and_changes_nothing(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    a = w.submit(v, m)["id"]
    b = w.provider.create((v.folder / f"{m}.jsonl").read_bytes(), endpoint="x", window="24h", metadata={"manifest": m})["id"]       # sent twice by an accident outside
    w.provider.finish()
    assert v.reconcile(m, w.provider)["duplicate_submissions"] == 1
    v.inspect(w.provider)
    v.import_results(a, w.provider.results(a))
    assert v._manifest(m)["state"] != "closed"
    assert v.import_results(b, w.provider.results(b))["counts"] == {"lines": 10, "verified_repeated_answer": 10, "without_result": 0}
    s = v.spending()["small"]
    assert (s["answers"], s["judgments"]) == (20, 10) and v._manifest(m)["state"] == "closed" and v.resolve()["detail"]["outcomes"] == {"verified": 10}


def test_changed_files_inputs_and_verifiers_after_preparing(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    f = v.folder / f"{m}.jsonl"
    data = f.read_bytes()
    f.write_bytes(data.replace(b"workshop", b"workshqp").replace(b"Case", b"case", 1))
    with pytest.raises(StateError, match="changed after it was prepared"):
        w.submit(v, m)
    f.write_bytes(data)
    with pytest.raises(SafetyGateError, match="changed after the requests were prepared"):
        w.submit(w.v(campaign="another"), m)
    other = make([W.item(W.question(1, m)) for m in range(3)] + [W.item(W.question(3, 0), source="math500")], name="other")
    with pytest.raises(SafetyGateError, match="does not need"):
        w2 = other.v(evidence=w.ev)
        w2.folder = v.folder
        w.submit(w2, m)
    w.submit(v, m)


def test_receipts_and_batches_cannot_be_swapped(make):
    w = make(cfg=W.config(verification={"batch": {"version": "x", "basis": "synthetic", "max_requests": 5, "max_file_bytes": 400000, "characters_per_token": 3.0}}))
    v = w.v()
    m1, m2 = v.prepare("small")["manifests"]
    a, b = w.submit(v, m1)["id"], w.submit(v, m2)["id"]
    w.provider.finish()
    with pytest.raises(StateError, match="claimed by two manifests"):
        v._receipt(m2, [{"id": a, "status": "completed"}], "listing")
    with pytest.raises(SafetyGateError, match="no receipt"):
        v.import_results("batch_9999", [])
    v.inspect(w.provider)
    assert v.import_results(a, w.provider.results(b))["counts"] == {"lines": 5, "stray_request_of_another_batch": 5, "without_result": 5}
    assert v.resolve()["detail"]["outcomes"] == {"unverified": 10}


# -- import -----------------------------------------------------------------------------------------------------------------------------------------------------------


def test_partial_expired_out_of_order_and_interrupted(make):
    w = make()
    v = w.v()
    w.provider.set(answer_share=0.5, order=7)
    m, = v.prepare("small")["manifests"]
    b = w.submit(v, m)["id"]
    with pytest.raises(P.ImportInterrupted):
        v.import_results(b, w.provider.results(b), per_transaction=1, stop_after=2)
    assert w.ev.db.execute("SELECT COUNT(*) FROM response").fetchone()[0] == 2
    c = v.import_results(b, w.provider.results(b))["counts"]                         # the batch has not ended: nothing is given up yet
    assert c["repeated_line"] == 2 and "without_result" not in c or c["without_result"] == 0
    n = w.ev.db.execute("SELECT COUNT(*) FROM response").fetchone()[0]
    assert 2 < n < 10 and not v.prepare("small")["manifests"]                       # open requests are not asked again
    w.provider.finish()
    assert v.inspect(w.provider)[0]["status"] == "expired"
    assert v.import_results(b, w.provider.results(b))["counts"]["without_result"] == 10 - n
    again = v.prepare("small")
    assert again["counts"]["prepared"] == 10 - n
    w.provider.set(answer_share=1.0)
    b2 = w.submit(v, again["manifests"][0])["id"]
    w.provider.finish()
    v.inspect(w.provider)
    v.import_results(b2, w.provider.results(b2))
    assert v.resolve()["detail"]["outcomes"] == {"verified": 10}


def test_an_expired_request_uses_no_attempt_and_never_escalates(make):
    w = make(cfg=W.config(verification={"max_attempts": 1}))
    v = w.v()
    for _ in range(3):
        assert w.round(v, "small", answer_share=0.0) == {"without_result": 10}
        assert not v.prepare("middle")["manifests"]
    v.resolve()
    assert all("not_processed: open for small" in r for *_, r in outcomes(w).values())   # unfinished work, no uncertainty of the pair
    assert w.round(v, "small", answer_share=1.0)["verified"] == 10 and v.resolve()["detail"]["outcomes"] == {"verified": 10}


BAD = {"malformed": "no json", "nested": "[" * 200000, "text_around": "Here: {}", "missing_key": json.dumps({"equivalence": "equivalent"}), "extra_key": json.dumps({**W.SAME, "confidence": 1}), "other_value": json.dumps({**W.SAME, "equivalence": "yes"}),
       "duplicate_key": json.dumps(W.SAME)[:-1] + ', "equivalence": "not_equivalent"}', "refused": {"refusal": "I cannot"}, "error": {"status": 429}, "server": {"status": 500}}


@pytest.mark.parametrize("name", BAD)
def test_unusable_answers_decide_nothing_and_are_escalated_after_the_attempts(make, name):
    w = make(cfg=W.config(verification={"max_attempts": 2}))
    v = w.v()
    script = {"fake-small": {"1.0|1.1": BAD[name]}}
    c = w.round(v, "small", script=script)
    assert sum(c[k] for k in ("malformed", "refused", "error")) == 1 and c["verified"] == 9
    assert v.prepare("middle")["manifests"] == []                                    # the primary may try once more
    w.round(v, "small", script=script)
    assert not v.prepare("small")["manifests"]
    assert w.round(v, "middle", script=script)["verified"] == 1
    v.resolve()
    assert outcomes(w)["1.0|1.1"][2] == "middle"
    raw = w.ev.db.execute("SELECT COUNT(*) FROM response WHERE status NOT IN ('verified')").fetchone()[0]
    assert raw == 2                                                                  # the useless answers are kept


def test_other_models_cut_answers_and_strange_lines(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    b = w.submit(v, m)["id"]
    w.provider.finish()
    v.inspect(w.provider)
    lines = [json.loads(x) for x in w.provider.results(b)]
    lines[0]["response"]["body"]["model"] = "fake-small-2027"
    lines[1]["response"]["body"]["choices"][0]["finish_reason"] = "length"
    lines[2]["custom_id"] = "r-" + "0" * 32
    lines[3]["response"]["body"]["choices"].append(lines[3]["response"]["body"]["choices"][0])
    lines[4]["response"] = None
    lines[4]["error"] = {"code": "batch_expired"}
    lines[5]["response"]["body"].pop("usage")
    raw = [json.dumps(x).encode() for x in lines] + [b"\xff garbage", b"[]", b""]
    c = v.import_results(b, raw)["counts"]
    assert c == {"lines": 13, "wrong_model": 1, "truncated": 1, "stray_unknown_request": 2, "malformed": 1, "error": 1, "stray_unreadable": 1, "empty": 1, "verified": 5, "without_result": 1}
    assert v.spending()["small"]["answers_without_usage"] == 2 and w.ev.db.execute("SELECT COUNT(*) FROM stray").fetchone()[0] == 3


def test_a_mutable_alias_is_frozen_at_its_first_answer(make):
    w = make(cfg=W.config(verification={"verifiers": {**W.config().model_dump(mode="json")["verification"]["verifiers"], "small": {
        **W.config().model_dump(mode="json")["verification"]["verifiers"]["small"], "returned_models": ["fake-small-a"]}},
        "batch": {"version": "x", "basis": "synthetic", "max_requests": 5, "max_file_bytes": 400000, "characters_per_token": 3.0}}))
    v = w.v()
    for m, model in zip(v.prepare("small")["manifests"], ("fake-small-a", "fake-small-b")):
        b = w.submit(v, m)["id"]
        w.provider.finish()
        v.inspect(w.provider)
        w.provider.set(returned_model=model)
        c = v.import_results(b, w.provider.results(b))["counts"]
        assert c["verified" if model.endswith("a") else "wrong_model"] == 5          # the alias moved in the middle of the campaign


def test_edited_evidence_is_noticed(make):
    w = make()
    v = w.v()
    w.round(v, "small")
    path = w.ev.path
    w.ev.close()
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE response SET verdict = replace(verdict, '\"not_equivalent\"', '\"equivalent\"')")
        db.commit()
    w.ev = P.Evidence(path)
    with pytest.raises(StateError, match="answer was changed"):
        w.v().resolve()
    with closing(sqlite3.connect(path)) as db:
        db.execute("UPDATE verifier SET identity = replace(identity, 'fake-small', 'fake-smart')")
        db.commit()
    with pytest.raises(StateError, match="identity was changed"):
        w.v()


# -- chain ------------------------------------------------------------------------------------------------------------------------------------------------------------


U = W.UNSURE
HALF = W.answer("not_equivalent", "uncertain", [], "insufficient_information")


@pytest.mark.parametrize("small, middle, large, outcome, by, reason", [
    (W.LEAK, None, None, "verified", "small", None), (U, W.LEAK, None, "verified", "middle", None), (U, U, W.DIFFERENT, "verified", "large", None), (U, U, U, "uncertain", None, "unresolved after 3"),
    (HALF, W.SAME, None, "uncertain", None, "verifier_disagreement"), (HALF, U, W.SAME, "uncertain", None, "verifier_disagreement"), (HALF, W.LEAK, None, "verified", "middle", None),
    (W.answer("equivalent", "not_leakage_relevant"), None, None, "uncertain", None, "contradictory_answer")])
def test_escalation_decides_only_what_is_open(make, small, middle, large, outcome, by, reason):
    w = make()
    script = {f"fake-{n}": {"1.0|1.1": a} for n, a in (("small", small), ("middle", middle), ("large", large)) if a}
    w.provider.set(script=script)
    v = W.verify(w.run, w.ev, w.provider)
    got = outcomes(w)["1.0|1.1"]
    asked = {n for n in ("middle", "large") if w.ev.db.execute("SELECT COUNT(*) FROM task WHERE verifier = ?", (v.ids[n]["sha256"],)).fetchone()[0]}
    assert (got[0], got[2]) == (outcome, by) and (reason is None and got[3] is None or reason in got[3])
    assert asked == {n for n, a in (("middle", middle), ("large", large)) if a}      # a decided pair costs nothing more
    if outcome == "uncertain":
        attempts = json.loads(w.run.state.db.execute("SELECT attempts FROM verdict WHERE outcome = 'uncertain'").fetchone()[0])
        assert len(attempts) == sum(x is not None for x in (small, middle, large))   # every verdict is kept with its verifier


def test_not_equivalent_never_means_irrelevant():
    for content, state in ((W.LEAK, "verified"), (HALF, "uncertain"), (W.DIFFERENT, "verified")):
        v, _, fine = P.parse_verdict(json.dumps(content))
        assert fine and v.state == state and (v.equivalence, v.leakage_relevance) == (content["equivalence"], content["leakage_relevance"])
    for bad in (W.answer("equivalent", "not_leakage_relevant"), W.answer("not_equivalent", "leakage_relevant"), W.answer("equivalent", "uncertain")):
        v, _, fine = P.parse_verdict(json.dumps(bad))
        assert v.state != "verified", bad


def test_two_different_answers_to_one_request_are_a_conflict(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    b = w.submit(v, m)["id"]
    w.provider.finish()
    v.inspect(w.provider)
    lines = list(w.provider.results(b))
    v.import_results(b, lines)
    w.provider.set(script={"fake-small": {"1.0|1.1": W.SAME}})
    v.import_results(b, w.provider.results(b))
    v.resolve()
    o, verdict, by, reason = outcomes(w)["1.0|1.1"]
    assert (o, verdict, by) == ("unverified", None, None) and "conflicting_answers" in reason and not v.prepare("middle")["manifests"]


def test_a_pair_that_does_not_fit_is_named_and_never_cut(make):
    long = W.question(1, 1) + " and also" * 1500
    verifiers = W.config().model_dump(mode="json")["verification"]["verifiers"]
    verifiers["large"]["max_input_tokens"] = 9000
    w = make([W.item(W.question(1, 0)), W.item(long), W.item(W.question(1, 2)), W.item(W.question(3, 0), source="gsm8k")], cfg=W.config(embedding={"max_input_tokens": 9000}, verification={"verifiers": verifiers}))
    v = W.verify(w.run, w.ev, w.provider)
    got = outcomes(w)
    assert got["1.0|1.2"][2] == "small" and got["1.0|1.1"][2] == "large" and got["1.1|1.2"][2] == "large"
    assert not w.ev.db.execute("SELECT COUNT(*) FROM task WHERE verifier = ?", (v.ids["middle"]["sha256"],)).fetchone()[0]
    verifiers["large"]["max_input_tokens"] = 4000
    v2 = w.v(cfg=W.config(embedding={"max_input_tokens": 9000}, verification={"verifiers": verifiers}))
    v2.resolve()
    assert "input_too_long" in outcomes(w)["1.0|1.1"][3]


def test_deferred_protected_pairs_are_not_asked_and_not_called_independent(make):
    w = make([W.item(W.question(1, 0), source="gsm8k"), W.item(W.question(1, 1), source="math500"), W.item(W.question(2, 0))])
    v = w.v()
    assert v.prepare("small")["manifests"] == []
    v.resolve()
    (o, verdict, by, reason), = outcomes(w).values()
    assert (o, verdict, by) == ("deferred", None, None) and "never called independent" in reason


# -- cache --------------------------------------------------------------------------------------------------------------------------------------------------------------


def test_answers_are_reused_only_under_an_identical_key(make, monkeypatch):
    w = make()
    W.verify(w.run, w.ev, w.provider)
    sent = len(list(w.provider.dir.glob("batch_*.json")))
    larger = make(family(5), name="larger")
    v = larger.v(evidence=w.ev)
    assert v.plan()["pairs"] == {"required": 15, "decided": 10, "open_for_small": 5}
    assert len(list(w.provider.dir.glob("batch_*.json"))) == sent
    base = W.config().model_dump(mode="json")["verification"]["verifiers"]
    for change in ({"model": "fake-small-2"}, {"snapshot": "s1"}, {"provider": "fake2"}, {"max_output_tokens": 300}, {"capabilities": {**base["small"]["capabilities"], "reasoning_effort": "low"}}):
        cfg = W.config(verification={"verifiers": {**base, "small": {**base["small"], **change}}})
        assert "decided" not in w.v(cfg=cfg).plan()["pairs"], change
    price = W.config(verification={"verifiers": {**base, "small": {**base["small"], "prices": {"input": 9, "output": 9, "basis": "synthetic"}}}})
    assert w.v(cfg=price).plan()["pairs"]["decided"] == 10                           # a price decides nothing
    assert "decided" not in w.v(campaign="test-2").plan()["pairs"]
    for name, value in (("SYSTEM", P.SYSTEM + " "), ("PARSER", "v2"), ("RUBRIC_ID", "r2"), ("REQUEST_FORMAT", "f2"), ("LEAKAGE_RELEVANCE_DEFINITION_VERSION", "d2"), ("RENDERING", "x")):
        with monkeypatch.context() as mp:
            mp.setattr(P, name, value)
            assert "decided" not in w.v().plan()["pairs"], name


def test_a_changed_task_text_is_another_judgment(make):
    w = make()
    W.verify(w.run, w.ev, w.provider)
    items = family()
    items[0]["text"] += " Explain."
    other = make(items, name="changed")
    assert other.v(evidence=w.ev).plan()["pairs"] == {"required": 10, "decided": 6, "open_for_small": 4}


def test_new_evidence_takes_the_decisions_back(make):
    w = make()
    w.provider.set(script={"fake-small": {"1.0|1.1": U}})
    v = w.v()
    w.round(v, "small")
    first = v.resolve()
    assert first["detail"]["outcomes"] == {"uncertain": 1, "verified": 9} and v.resolve() == first and "not_processed" in outcomes(w)["1.0|1.1"][3]
    w.round(v, "middle")
    assert v.resolve()["detail"]["outcomes"] == {"verified": 10}


def test_the_real_transport_speaks_the_assumed_interface():
    seen, listed = [], [{"data": [{"id": "b1", "metadata": {"manifest": "x"}}, {"id": "b2", "metadata": None}], "has_more": True}, {"data": [{"id": "b3", "metadata": {"manifest": "m"}}], "has_more": False}]

    def send(method, path, headers, body):
        seen.append((method, path))
        assert not any("auth" in h.lower() for h in headers)
        if path == "/v1/files":
            assert b'name="purpose"\r\n\r\nbatch' in body and "multipart/form-data" in headers["Content-Type"]
            return 200, b'{"id": "file-1"}'
        if path == "/v1/batches":
            assert json.loads(body) == {"input_file_id": "file-1", "endpoint": "/v1/x", "completion_window": "24h", "metadata": {"manifest": "m"}}
            return 200, b'{"id": "b9", "status": "validating"}'
        if path.startswith("/v1/batches?"):
            return 200, json.dumps(listed.pop(0)).encode()
        if path == "/v1/batches/b9":
            return 200, b'{"id": "b9", "status": "expired", "output_file_id": "o", "error_file_id": "e"}'
        return (200, b"1\n2\n") if path.endswith("o/content") else (404, b"")

    t = P.OpenAIBatchTransport(send)
    assert t.test_only is False and t.compatibility == "not established" and t.create(b"{}\n", endpoint="/v1/x", window="24h", metadata={"manifest": "m"})["id"] == "b9"
    assert [b["id"] for b in t.find("m")] == ["b3"] and seen[-1][1].endswith("after=b2")
    got = t.results("b9")
    assert [next(got), next(got)] == [b"1\n", b"2\n"]
    with pytest.raises(SafetyGateError, match="404"):
        next(got)
    with pytest.raises(SchemaError):
        P.OpenAIBatchTransport(lambda *a: (200, b"[]")).retrieve("x")


# -- findings of the internal review ------------------------------------------------------------------------------------------------------------------------


def test_a_changed_permission_is_a_changed_decision(make):
    w = make()
    none = P.ExternalProcessing.model_validate({**W.permission().model_dump(mode="json"), "sources": {}})
    blocked = w.v(none).resolve()
    assert all("not permitted" in r[-1] for r in outcomes(w).values())
    assert w.v().resolve()["sha256"] != blocked["sha256"] and all("not_processed" in r[-1] for r in outcomes(w).values())        # unfinished work again, which blocks a release
    w.v(none).resolve()
    assert all("not permitted" in r[-1] for r in outcomes(w).values())


def test_the_end_of_a_permission_changes_nothing_that_was_decided(make):
    w = make()
    v = w.v()
    w.round(v, "small")
    decided = v.resolve()
    assert decided["detail"]["outcomes"] == {"verified": 10}
    later = P.Verification(w.run.state, w.ev, w.cfg, P.ExternalProcessing.model_validate({**W.permission().model_dump(mode="json"), "sources": {}}), campaign="test-1", today=TODAY)
    assert later.resolve()["sha256"] == decided["sha256"]


def test_a_self_contradiction_survives_a_second_answer(make):
    """The acknowledgement was lost, a person confirmed the absence wrongly, and two batches answer the same requests differently."""
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    b = w.submit(v, m)["id"]
    w.provider.finish()
    v.inspect(w.provider)
    lines = [json.loads(x) for x in w.provider.results(b)]
    both = {"equivalence": "equivalent", "leakage_relevance": "not_leakage_relevant", "leakage_basis": [], "reason": W.DIFFERENT["reason"]}
    for content in (both, W.UNSURE):
        for x in lines:
            x["response"]["body"]["choices"][0]["message"]["content"] = json.dumps(content)
        v.import_results(b, [json.dumps(x).encode() for x in lines])
    assert v.prepare("middle")["manifests"] == []
    v.resolve()
    assert all(r[0] == "uncertain" and "contradictory_answer" in r[-1] for r in outcomes(w).values())


def test_a_receipt_that_arrives_during_a_reconciliation_stays(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    w.ev.db.execute("UPDATE manifest SET state = 'submitting' WHERE id = ?", (m,))       # another process is sending it

    class Slow:
        def find(self, mid):
            v._receipt(mid, [{"id": "batch_late", "status": "validating"}], "acknowledgement")   # the other process gets its answer after the listing was made
            return []

    assert v.reconcile(m, Slow(), confirmed_absent=True)["state"] == "submitted"
    with pytest.raises(SafetyGateError):
        w.submit(v, m)


def test_only_one_of_two_processes_submits_a_manifest(make, monkeypatch):
    w = make()
    first, second = w.v(), w.v()
    m, = first.prepare("small")["manifests"]
    check = first._check_again

    def slow(*a):
        check(*a)
        w.submit(second, m)                                                          # the other process is faster while this one still checks

    monkeypatch.setattr(first, "_check_again", slow)
    with pytest.raises(P.AmbiguousSubmission, match="another process"):
        w.submit(first, m)
    assert len(w.provider.find(m)) == 1


@pytest.mark.parametrize("later", (W.DIFFERENT, W.SAME, W.LEAK))
def test_a_self_contradiction_is_never_resolved_by_choosing_a_side(make, later):
    w = make()
    v = w.v()
    both = {"equivalence": "equivalent", "leakage_relevance": "not_leakage_relevant", "leakage_basis": [], "reason": W.DIFFERENT["reason"]}
    script = {"fake-small": {"1.0|1.1": both}, "fake-middle": {"1.0|1.1": later}}
    assert w.round(v, "small", script=script)["contradictory"] == 1
    assert v.prepare("middle")["manifests"] == []                                    # nothing is spent on a verdict that could only erase a statement
    v.resolve()
    outcome, *_, reason = outcomes(w)["1.0|1.1"]
    assert outcome == "uncertain" and "contradictory_answer" in reason


def test_an_unsendable_manifest_is_retired_and_its_permitted_pairs_go_on(make):
    w = make()
    v = w.v()
    m, = v.prepare("small")["manifests"]
    d = W.permission().model_dump(mode="json")
    d["sources"]["gsm8k"] = {"status": "refused"}
    less = w.v(P.ExternalProcessing.model_validate(d))
    with pytest.raises(SafetyGateError, match="Retire the manifest"):
        w.submit(less, m)
    assert less.prepare("small")["manifests"] == []
    n = less.retire(m)["requests"]
    with pytest.raises(SafetyGateError, match="never submitted"):
        less.retire(m)
    with pytest.raises(SafetyGateError, match="retired"):
        w.submit(v, m)
    c = less.prepare("small")
    assert 0 < c["counts"]["prepared"] < n and c["counts"]["external_processing_not_permitted"] > 0
    w.submit(less, c["manifests"][0])
    with pytest.raises(SafetyGateError, match="never submitted"):
        less.retire(c["manifests"][0])


def test_strange_lines_never_cost_the_other_answers(make):
    w = make()
    v = w.v()
    b = w.submit(v, v.prepare("small")["manifests"][0])["id"]
    w.provider.finish()
    v.inspect(w.provider)
    good = list(w.provider.results(b))
    huge, name = json.loads(good[0]), json.loads(good[1])
    huge["response"]["body"]["created"] = huge["response"]["body"]["usage"]["prompt_tokens"] = 2 ** 70
    name["response"]["body"]["model"] = "\ud800"
    lines = [b"[" * 200000, json.dumps({"custom_id": "\ud800"}).encode(), json.dumps(huge).encode(), json.dumps(name).encode(), *good[2:]]
    c = v.import_results(b, lines)["counts"]
    assert (c["stray_unreadable"], c["stray_unknown_request"], c["wrong_model"], c["verified"]) == (1, 1, 1, len(good) - 1)


def test_a_refusal_counts_even_beside_a_verdict(make):
    w = make()
    v = w.v()
    b = w.submit(v, v.prepare("small")["manifests"][0])["id"]
    w.provider.finish()
    v.inspect(w.provider)
    lines = [json.loads(x) for x in w.provider.results(b)]
    lines[0]["response"]["body"]["choices"][0]["message"]["refusal"] = "I cannot"        # the verdict beside it stays complete and valid
    c = v.import_results(b, [json.dumps(x).encode() for x in lines])["counts"]
    assert (c["refused"], c["verified"]) == (1, len(lines) - 1)


def test_other_campaigns_do_not_change_the_decisions(make):
    w = make(cfg=W.config(verification={"max_attempts": 1}))
    v = w.v()
    w.round(v, "small")
    before = v.resolve()["sha256"]
    other = P.Verification(w.run.state, w.ev, w.run.cfg, W.permission(), campaign="another", today=v.today)
    w.round(other, "small", script={"fake-small": {"1.0|1.1": "no json"}})
    assert v.resolve()["sha256"] == before
