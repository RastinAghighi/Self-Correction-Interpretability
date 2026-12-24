"""TV-I2.3, attacks from outside: expected values are computed here with plain NumPy and literal limits, not with the
validator's metrics; identities are changed one at a time. SYNTHETIC."""

from __future__ import annotations

from importlib.util import find_spec

import pytest

from selfcorr.testing import tv_qualification_world as M
from selfcorr.validation.technical import qualification as Q
from selfcorr.validation.technical import reconciliation as RC
from selfcorr.validation.technical.compare import Distribution, Tally, compare_states
from selfcorr.validation.technical.evidence import Check, judge, qualification_scope
from selfcorr.validation.technical.reference import CacheFreeState

if find_spec("numpy"):  # reached through the dedup engine: tests that use these ask for needs_numpy
    import numpy as np

# The approved values, written down again: (inclusive green, inclusive end of investigate)
L2, COS, PEAK, RAW, TOP = (0.005, 0.02), (0.99998, 0.9998), (0.10, 0.50), (0.005, 0.02), (0.01, 0.03)


def zone(x, limits, higher=False):
    a, b = limits
    return "green" if (x >= a if higher else x <= a) else "investigate" if (x >= b if higher else x <= b) else "fail"


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def nucleus(logits, t, p):
    """The smallest set of most probable tokens that reaches ``p``, renormalized. Ties do not occur in these data."""
    q = softmax(np.asarray(logits, np.float64) / t)
    order = np.argsort(-q)
    n = int(np.searchsorted(np.cumsum(q[order]), p) + 1)
    out = np.zeros_like(q)
    out[order[:n]] = q[order[:n]]
    return out / out.sum()


def by_hand(ref, got, t, p):
    """[(zone, largest relative L2, raw total variation)] of one position, every state and both distributions."""
    pairs = [(ref.blocks[k], got.blocks[k]) for k in ref.blocks]
    pairs += [(ref.norm_input, got.norm_input), (ref.norm_output, got.norm_output)]
    out = []
    for a, b in pairs:
        a, b = (np.asarray(v.float().numpy(), np.float64) for v in (a, b))
        l2 = np.linalg.norm(b - a) / np.linalg.norm(a)
        cos = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
        peak = np.abs(b - a).max() / np.sqrt(np.mean(a * a))
        out.append((max((zone(l2, L2), zone(cos, COS, True), zone(peak, PEAK)), key=["green", "investigate", "fail"].index), l2, None))
    x, y = (np.asarray(v.logits.float().numpy(), np.float64) for v in (ref, got))
    raw = np.abs(softmax(x) - softmax(y)).sum() / 2
    top = np.abs(nucleus(x, t, p) - nucleus(y, t, p)).sum() / 2
    out.append((max(zone(raw, RAW), zone(top, TOP), key=["green", "investigate", "fail"].index), None, raw))
    return out


@pytest.mark.parametrize("name", ["qualified_world", "drifted_world", "failed_world"])
def test_the_recorded_batch_comparisons_equal_an_independent_calculation(request, name):
    """From the stored states themselves: the zones of every pair, their number and the worst values."""
    w = request.getfixturevalue(name)
    e = RC.evidence_of(w.source())
    rows = [o for x in e.found.values() for o in x if o.kind == "numerical" and o.report]
    s = w.manifest.sampling
    checked = 0
    for c in w.plan.cases:
        if c.group != "cache_free" or c.case_id not in e.found:
            continue
        reader = next(iter(e.readers.values()))
        for _, r in reader._evidence(c.compare_with[0], 0):
            reader = e.reader(r)
        for o in [o for o in rows if o.case_id == c.case_id]:
            at = reader.establish(c.compare_with[0], o.sequence_index)
            p = len(at.facts.prompt_ids)
            want = {"green": 0, "investigate": 0, "fail": 0}
            l2 = tv = 0.0
            real = reader.realized(at, reader.reference_cases(c.compare_with[0])["isolated_prefix"].case_id)
            for i in real.coordinates(None):
                ref = reader.references.state(reader.identity(at.facts.logical_ids[:p + i + 1], "isolated_prefix",
                                                              f"{at.case_id}#{at.index}"), p + i)
                got = reader.original_states(at, [i])[0][i]
                for z, a, b in by_hand(ref, got, s["temperature"], s["top_p"]):
                    want[z] += 1
                    l2, tv, checked = max(l2, a or 0), max(tv, b or 0), checked + 1
            t = o.report["A-B"]
            assert {k: n for k, n in t["zones"].items() if n} == {k: n for k, n in want.items() if n}, (c.case_id, t["zones"], want)
            assert t["worst"]["relative_l2"] == pytest.approx(l2, rel=1e-6, abs=1e-12)
            assert t["worst"]["raw_tv"] == pytest.approx(tv, rel=1e-6, abs=1e-12)
    assert checked > 100


@pytest.mark.parametrize("size,status", [(0.0, "pass"), (0.00499, "pass"), (0.00501, "investigate"), (0.0199, "investigate"),
                                         (0.0201, "fail")])
def test_both_sides_of_the_error_limit_reach_the_status_of_an_observation(size, status):
    torch = pytest.importorskip("torch")
    flat = torch.ones(512) * torch.where(torch.arange(512) % 2 == 0, 1.0, -1.0)     # its peak error is its relative error
    logits = torch.linspace(-4, 4, 64)
    state = lambda x: CacheFreeState(blocks={0: x}, norm_input=flat, norm_output=flat, logits=logits)  # noqa: E731
    t = Tally()
    for row in compare_states(state(flat), state(flat * (1 + size)), Distribution(1.0, 0.95)):
        t.add(row, index=0)
    assert Q._numbers({"A-B": t.report()})[0] == status == {"green": "pass"}.get(zone(size, L2), zone(size, L2))


# -- identities, one at a time ------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("field,value", [
    ("model_files_sha256", "2" * 64), ("tokenizer_files_sha256", "2" * 64), ("prompt_template_sha256", "2" * 64),
    ("implementation_commit", "2" * 40), ("software_sha256", "2" * 64), ("device", "cuda:another"), ("device_memory_bytes", 7),
    ("attention_backend", "eager")])
def test_every_part_of_the_environment_is_part_of_the_configuration(qualified_world, field, value):
    d = qualified_world.source().documents[0]
    other = d.model_copy(update={"environment": d.environment.model_copy(update={field: value})})
    assert Q.configuration_identity(other, "1" * 64) != Q.configuration_identity(d, "1" * 64)


def test_the_configuration_is_everything_but_the_workload(qualified_world):
    d = qualified_world.source().documents[0]
    base = Q.configuration_identity(d, "1" * 64)
    for field, value in {"model_id": "another", "model_revision": "2" * 40, "tokenizer_revision": "2" * 40, "architecture_sha256": "2" * 64,
                         "precision": "bf16", "generation_config_sha256": "2" * 64, "capture_config_sha256": "2" * 64}.items():
        assert Q.configuration_identity(d.model_copy(update={field: value}), "1" * 64) != base, field
    assert Q.configuration_identity(d, "2" * 64) != base                                            # another storage
    assert Q.configuration_identity(d.model_copy(update={"case_ids": ("x",), "resource_allocation_sha256": "2" * 64}), "1" * 64) == base


@pytest.mark.parametrize("field", ["technical_plan_sha256", "configuration_sha256", "numerical_policy_sha256", "reference_policy_sha256",
                                   "procedure_sha256", "campaign_id", "scope", "evidence"])
def test_an_acceptance_covers_exactly_one_verdict(qualified_world, field):
    """The subject id alone is right; every other stated part is compared as well."""
    from selfcorr.authorization.trust import load_synthetic_trust

    w = qualified_world
    q, log = w.qualify(), list(w.log)
    value = {"campaign_id": "tvc-another", "scope": ("24x1",), "evidence": ("2" * 64,)}.get(field, "2" * 64)
    try:
        s = Q.acceptance_subject(q)
        d = w.decide("accept_qualification", s.model_copy(update={field: value}))
        assert Q.accepted_by(q, [d], load_synthetic_trust(w.trust), w.provider.now())[0] is None
        good = w.decide("accept_qualification", s)
        assert Q.accepted_by(q, [d, good], load_synthetic_trust(w.trust), w.provider.now())[0] == good.decision.reconciliation_id
    finally:
        w.log, w.decisions = log, tuple(log)


# -- the rule about checks --------------------------------------------------------------------------------------------------------------------


def test_order_repetition_and_strange_cells_of_checks(qualified_world):
    w = qualified_world
    q = w.qualify()
    scope, checks = qualification_scope(w.plan, miniature=True), list(q.checks)
    needed = {"24x1", "24x2", "48x1"}
    rule = lambda c, **kw: judge(w.plan, scope, c, needed=needed, **kw)  # noqa: E731
    assert rule(checks) == rule(checks[::-1]) and rule(checks).verdict == "full"
    assert rule([]).verdict == "none" and rule([*checks, checks[0]]).verdict == "none"
    for k, c in enumerate(checks):                     # each single check is needed
        got = rule(checks[:k] + checks[k + 1:])
        assert got.verdict != "full" or scope[c.check_id].requirement == "optional", c.check_id
        assert not c.cell or c.cell not in got.supported_cells
    cell = next(c for c in checks if c.cell == "24x1")
    strange = Check.model_validate({**cell.model_dump(), "cell": "24x64"})
    assert rule([*checks, strange]).verdict == "none"
    assert rule(checks, claimed_cells=[]).verdict == "none"


def test_a_stored_severity_or_category_changes_no_state(failed_world):
    """Incidents are derived from the committed results; a softened copy is not read by anything."""
    w = failed_world
    q = w.qualify()
    soft = q.model_copy(update={"incidents": tuple({**i, "severity": 4, "disposition": "diagnostic", "state": "resolved"} for i in q.incidents)})
    assert soft.sha256 != q.sha256 and w.qualify().sha256 == q.sha256
    assert w.qualify().verdict.verdict == "restricted" and {i["state"] for i in w.qualify().incidents} == {"open"}
    assert M.QUALIFICATION == "execution_configuration_validation"


def test_an_omission_that_the_record_does_not_mention_is_found(qualified_world):
    """One row fewer in every number of the stored inventory, consistently. Only the committed ids and the layers contradict."""
    import copy

    w = qualified_world
    e = RC.evidence_of(w.source())
    c = next(x for x in w.plan.cases if x.group == "natural")
    r = next(r for _, r in next(iter(e.readers.values()))._evidence(c.case_id, 0))
    pos, x = next((i, x) for i, x in enumerate(r.content["sequences"]) if x["case_id"] == c.case_id)

    def statuses(content):
        return [o.status for o in e._generated(c, 0, r._replace(content=content), pos, x) if o.kind == "integrity" and "rows" in o.detail]

    content = copy.deepcopy(dict(r.content))
    assert statuses(content) == ["pass"]
    for k in ("expected", "verified", "declared"):
        content["verification"]["store"][k] -= 1
    assert statuses(content) == ["fail"]
