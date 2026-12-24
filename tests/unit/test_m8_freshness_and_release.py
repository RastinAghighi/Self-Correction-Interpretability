"""M8 evidence freshness in words, the offline outcome and the reviewed-release inventory (D-322, D-328, D-332)."""

from __future__ import annotations

import hashlib
import importlib.util
import shutil
import subprocess

import pytest

from selfcorr.contracts.operation_readiness import REQUIREMENT_DEPENDENCIES
from selfcorr.testing import m8_authorization as A
from selfcorr.testing import target_builders as tb
from selfcorr.validation.acceptance import AREAS, AreaResult, CapabilityState, OfflineAcceptance, offline_acceptance
from selfcorr.validation.freshness import assess_freshness, implementation_identity
from tests.unit.test_m8_readiness import BOUND, contexts, everything, record, req_of

# M8.1 (D-348): readiness now requires each record's supporting report to exist and be intact. These tests are about
# other rules, so every record gets an intact report; missing and modified reports: test_m81_evidence_integrity.py.
assess_freshness = tb.with_intact_reports(assess_freshness)
RUN, RID = "execution_configuration_validation", "multi_metric_numerics"
pytestmark = pytest.mark.usefixtures("derivable_qualification")     # TV-I2.3: see test_m8_readiness.py
DEPS = {"model": BOUND["model_id"], "prompt_template": "tmpl-1", "capture_implementation": "hooks-1",
        "precision": "FP16", "backend": "transformers", "storage_backend": "local-1", "judge_config": "judge-1",
        "annotation_policy": "pol-1", "label_derivation": "v2", "population": "pop-1", "training_membership": "mem-1",
        "numerical_policy": "limits-1", "reference_policy": "isolated-1", "measurement_procedure": "procedure-1",
        "execution_environment": "env-1", "qualified_scope": "512x1"}


def deps_for(rid, deps):
    return {f: deps[f] for f in REQUIREMENT_DEPENDENCIES.get(rid, ()) if f in deps}


def evidence(deps=DEPS, skip=()):
    out = []
    for e in everything(skip=skip):
        d = deps_for(e.requirement_id, deps)
        out.append(record(e.operation, req_of(e.operation, e.requirement_id),
                          **({"details": {"dependencies": d}} if d else {})))
    return out


def ctx(deps=DEPS):
    return {op: c.model_copy(update={"dependencies": dict(deps)}) for op, c in contexts().items()}


def test_a_precision_change_is_explained_without_hashes():
    ev = evidence()
    assert assess_freshness(ev, ctx()).finding(RID, RUN).status == "CURRENT"
    r = assess_freshness(ev, ctx({**DEPS, "precision": "BF16"}))
    f = r.finding(RID, RUN)
    assert f.status == "STALE" and f.reasons == ["Execution precision changed from FP16 to BF16"]
    assert {"pilot_2k", "bulk_natural_generation"} <= set(f.affected) and f.required.startswith("Repeat:")
    assert "Source inventory validation" in r.unaffected and f.title == "Multi-metric qualification"
    entry = r.text().split("Multi-metric qualification\n", 1)[1].split("\n\n")[0]
    for line in ("Status:     STALE", "Reason:     Execution precision changed from FP16 to BF16", "Why:", "Affected:",
                 "pilot generation", "bulk collection", "Required:", "Unaffected:"):
        assert line in entry
    body = "\n".join(x for x in r.text().splitlines() if "Reference:" not in x)
    assert not any(len(w) >= 24 and all(c in "0123456789abcdef" for c in w) for w in body.replace("_", " ").split())


@pytest.mark.parametrize("field", sorted(set(DEPS) - {"model"}))
def test_each_component_change_reaches_exactly_the_results_that_depend_on_it(field):
    ev = evidence()
    r = assess_freshness(ev, ctx({**DEPS, field: "changed"}))
    stale = {f.requirement_id for f in r.findings if f.status == "STALE"}
    assert stale == {rid for rid, need in REQUIREMENT_DEPENDENCIES.items() if field in need} & \
        {f.requirement_id for f in r.findings}
    assert stale and "source_admission" not in stale


def test_unknown_missing_modified_failed_and_conflicting_evidence(tmp_path):
    ev = evidence()
    silent = [e if (e.operation, e.requirement_id) != (RUN, RID) else
              record(RUN, req_of(RUN, RID), details={"dependencies": {}}) for e in ev]
    f = assess_freshness(silent, ctx()).finding(RID, RUN)
    assert f.status == "UNKNOWN" and "does not state" in f.reasons[0]              # never assumed equal
    # artifacts: missing, then modified
    e = next(x for x in ev if (x.operation, x.requirement_id) == (RUN, RID))
    f = assess_freshness(ev, ctx(), artifact_root=tmp_path).finding(RID, RUN)
    assert f.status != "CURRENT" and "missing" in f.reasons[-1]
    p = tmp_path / e.report_ref
    p.parent.mkdir(parents=True, exist_ok=True)
    original = tb.readiness_report(e) + "original"           # M8.1 (D-348): a report names the result it documents
    p.write_bytes(original.encode("utf-8"))
    good = record(RUN, req_of(RUN, RID), report_ref=e.report_ref, details={
        **e.details, "report_sha256": hashlib.sha256(original.encode("utf-8")).hexdigest()})
    rest = [x for x in ev if x is not e]
    at = lambda: assess_freshness([*rest, good], ctx(), artifact_root=tmp_path).finding(RID, RUN)      # noqa: E731
    assert at().status == "CURRENT"
    p.write_text("edited", "utf-8")
    assert at().status != "CURRENT" and "modified" in at().reasons[-1]
    # a failure alone, a failure with a pass, and nothing at all
    bad = record(RUN, req_of(RUN, RID), status="failed", details={"dependencies": deps_for(RID, DEPS)})
    assert assess_freshness([*rest, bad], ctx()).finding(RID, RUN).status == "FAILED"
    c = assess_freshness([*rest, bad, e], ctx()).finding(RID, RUN)
    assert c.status == "CONFLICT" and "signed owner decision" in c.required and set(c.evidence_ids) == {
        bad.evidence_id, e.evidence_id}
    assert assess_freshness(rest, ctx()).finding(RID, RUN).status == "NOT PERFORMED"


def test_a_signed_reconciliation_unblocks_and_keeps_the_history(tmp_path):
    from selfcorr.authorization.trust import load_synthetic_trust

    owner = A.DisposableSigner(tmp_path / "k")
    trust = load_synthetic_trust(owner.trust_directory(tmp_path / "t"))
    op, rid = "offline_infrastructure_tests", "offline_suite"
    ok, bad = record(op, req_of(op, rid)), record(op, req_of(op, rid), status="failed")
    ev = [*everything(skip={(op, rid)}), ok, bad]
    kw = dict(trust=trust, now=A.T0 + (A.timedelta(days=1)))
    assert assess_freshness(ev, contexts(), **kw).finding(rid, op).status == "CONFLICT"
    f = assess_freshness(ev, contexts(), reconciliations=[owner.decide(A.failure_decision(bad, ok))],
                         **kw).finding(rid, op)
    assert f.status == "CURRENT" and bad.evidence_id in f.evidence_ids


def test_the_implementation_identity_ignores_documentation_and_line_endings(tmp_path):
    for d in ("src/pkg", "configs", "docs", "tests"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "src/pkg/a.py").write_bytes(b"x = 1\ny = 2\n")
    (tmp_path / "configs/a.yaml").write_bytes(b"a: 1\n")
    a = implementation_identity(tmp_path)
    (tmp_path / "docs/r.md").write_text("text", "utf-8")
    (tmp_path / "tests/t.py").write_text("pass", "utf-8")
    (tmp_path / "src/pkg/a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    assert implementation_identity(tmp_path) == a
    (tmp_path / "configs/a.yaml").write_bytes(b"a: 2\n")
    b = implementation_identity(tmp_path)
    (tmp_path / "configs/a.yaml").rename(tmp_path / "configs/b.yaml")
    assert len({a, b, implementation_identity(tmp_path)}) == 3


# ------------------------------------------------------------------------------------------------ offline outcome
def test_absent_or_deferred_areas_are_never_passed_and_nothing_is_authorized():
    ok = [AreaResult(area=a, outcome="passed", summary="s", evidence=["tests"]) for a in AREAS]
    assert offline_acceptance(ok).offline_complete
    r = offline_acceptance(ok[:-1])
    assert not r.offline_complete and r.areas[-1].outcome == "not_performed"
    for o in ("failed", "blocked", "not_performed", "deferred"):
        x = AreaResult(area="recovery", outcome=o, summary="s", evidence=["e"])
        assert not offline_acceptance([x, *[a for a in ok if a.area != "recovery"]]).offline_complete
    assert not offline_acceptance([AreaResult(area=a, outcome="not_applicable", summary="s") for a in AREAS]
                                  ).offline_complete
    with pytest.raises(ValueError, match="names its evidence"):
        AreaResult(area="recovery", outcome="passed", summary="s")
    with pytest.raises(ValueError):
        OfflineAcceptance(areas=offline_acceptance(ok).areas, authorizes_scientific_operation=True)
    with pytest.raises(ValueError, match="twice"):
        offline_acceptance([ok[0], ok[0]])
    text = offline_acceptance(ok, [CapabilityState(capability="Pilot", states=["blocked",
                                                                              "owner authorization required"])]).text()
    assert "authorizes no scientific operation" in text and "Independent acceptance is pending" in text


# ------------------------------------------------------------------------------------------------ release inventory
@pytest.fixture
def release(tmp_path, repo_root, monkeypatch):
    """The script over a small disposable repository (never this one)."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    (root / "configs").mkdir()
    (root / "src/a.py").write_bytes(b"x = 1\r\n")
    (root / "configs/c.yaml").write_bytes(b"k: 1\n")
    (root / "README.md").write_bytes(b"hello\n")
    (root / "stray note").write_bytes(b"mine\n")

    def run(*a):
        subprocess.run([git, "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                        "-c", "core.autocrlf=false", "-c", "commit.gpgsign=false", *a], check=True, capture_output=True)
    run("init", "-q")
    run("add", "src", "README.md")
    run("commit", "-q", "-m", "start")
    spec = importlib.util.spec_from_file_location("release_inventory", repo_root / "scripts/release_inventory.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "ROOT", root)
    return mod, root, run, tmp_path / "inventory.json"


def test_the_published_commit_is_compared_with_the_reviewed_tree(release, capsys):
    import json

    mod, root, run, inv = release
    skip = ["--exclude", "stray note"]
    assert mod.main(["--write", str(inv), *skip]) == 0
    d = json.loads(inv.read_text("utf-8"))
    assert set(d["files"]) == {"src/a.py", "configs/c.yaml", "README.md"}       # untracked new files are reviewed too
    assert d["published_commit"] is None and d["implementation_identity"] == implementation_identity(root)
    assert mod.main(["--verify", str(inv), *skip]) == 0
    assert mod.main(["--verify", str(inv), "--commit", "HEAD"]) == 1            # not yet published
    assert "missing: configs/c.yaml" in capsys.readouterr().out
    (root / "src/a.py").write_bytes(b"x = 1\n")                                 # only the line endings differ
    run("add", "src", "configs")
    run("commit", "-q", "-m", "publish")
    assert mod.main(["--verify", str(inv), "--commit", "HEAD"]) == 0
    (root / "src/a.py").write_bytes(b"x = 2\n")
    assert mod.main(["--verify", str(inv), *skip]) == 1 and "changed: src/a.py" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        mod.main(["--write", str(root / "inventory.json")])                     # never inside what it describes
    assert not (root / "inventory.json").exists()
