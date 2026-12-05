"""Global deduplication of the shared master pool (Stage 3 revised in M2) on bounded fixtures with planted
duplicates: prepare-all, dedup run (exact identity, normalized/MinHash/semantic candidate retrieval through real HTTP
backends against a loopback stub, two-dimensional verification), resume, validated releases, historical cleaned-export
compatibility (publish/fetch) and model-loading safety.

Migrated in M2 from the slot-era engine (allocation priority, keep_one, 80/10/10 split, per-dataset cleaned exports).
Every scientific assertion of the historical file is kept in its revised form: protected precedence, conservative
handling of unverified pairs, retrieval != verification, resumability, verifier provenance and invalidation, model
file integrity, release completeness discipline and tamper detection. See docs/M2_MASTER_DISCOVERY_POOL_AND_DEDUP_REPORT.md.
"""

from __future__ import annotations

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

np = pytest.importorskip("numpy", reason="global dedup needs the 'dedup' extra (numpy)")
pytest.importorskip("pyarrow", reason="Parquet fixtures need the 'data' extra")
pytest.importorskip("math_verify", reason="preparation needs the 'verify' extra")

from selfcorr.cli import main  # noqa: E402
from selfcorr.config.registry import Registry  # noqa: E402
from selfcorr.dedup.backends import (HashingEmbedder, OpenAIChatVerifier, OpenAIEmbeddingClient,  # noqa: E402
                                     SentenceTransformerEmbedder, git_blob_sha1, verify_model_files)
from selfcorr.dedup.distribute import completed_run, fetch, license_allows_publication, publish_dir  # noqa: E402
from selfcorr.dedup.engine import (DedupEngine, completeness_blockers, iter_cleaned, load_dedup_config,  # noqa: E402
                                   normalize, scope_datasets, verify_cleaned)
from selfcorr.dedup.inventory import load_pool_config  # noqa: E402
from selfcorr.dedup.minhash import native_params, native_signature  # noqa: E402
from selfcorr.dedup.relationships import (EquivalenceOnlyAdapter, OpenAIRelationshipVerifier,  # noqa: E402
                                          ScriptedRelationshipVerifier)
from selfcorr.dedup.release import load_release  # noqa: E402
from selfcorr.dedup.retrieval_eval import evaluate as evaluate_retrieval  # noqa: E402
from selfcorr.errors import ConfigError, SafetyGateError  # noqa: E402
from selfcorr.testing.dataset_fixtures import write_dedup_fixtures  # noqa: E402
from selfcorr.testing.guards import allow_loopback  # noqa: E402
from selfcorr.testing.pool_fixtures import historical_cleaned_run, pool_config_for_test  # noqa: E402

DISCOVERY = ["big_math_rl_verified", "deepmath_103k", "deepscaler_difficulty", "mathscaleqa_2m", "numinamath_1_5",
             "openmathreasoning", "s1_full59k"]


@pytest.fixture(scope="module")
def prepared_root(tmp_path_factory) -> Path:
    """Run `selfcorr dataset prepare-all` once over planted fixtures; tests get private copies."""
    base = tmp_path_factory.mktemp("dedup")
    reg = Registry.load()
    discovery, protected = scope_datasets(reg, load_pool_config(reg))
    write_dedup_fixtures(base / "fx", discovery + protected)
    assert main(["dataset", "prepare-all", "--fixtures", str(base / "fx"), "--data-root", str(base / "data"),
                 "--json"]) == 0
    return base / "data"


@pytest.fixture
def root(prepared_root, tmp_path) -> Path:
    target = tmp_path / "data"
    shutil.copytree(prepared_root, target)
    return target


def _engine(registry, root, cfg=None, cfg_sha=None, **kw):
    loaded, sha = load_dedup_config()
    cfg, sha = cfg or loaded, cfg_sha or sha
    kw.setdefault("embedder", HashingEmbedder())
    if kw.get("verifier") is None:
        kw.setdefault("verifier_choice", "none")
    kw.setdefault("cache_path", root / "dedup" / "verification_cache.sqlite")
    return DedupEngine(registry, root, cfg, sha, log=lambda m: None, **kw)


def _release(state):
    return load_release(Path(state["release"]["path"]))


def _questions(bundle) -> dict[str, object]:
    """question text -> canonical question (every member text maps to its question)."""
    return {m.question_text: q for q in bundle.questions for m in q.members}


def test_prepare_all_reports_blocked_procedural_and_is_idempotent(prepared_root, capsys):
    capsys.readouterr()
    assert main(["dataset", "prepare-all", "--fixtures", "unused", "--data-root", str(prepared_root), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["datasets"]["reasoning_gym"]["status"] == "blocked"
    assert out["datasets"]["gsm8k"]["status"] == "already_prepared" and out["protected_missing"] == []


SAM = "Sam has 3 pens and gets 2 more. How many pens?"
SAM_VARIANT = "  SAM has 3 pens and gets 2 more.   How many pens? "
SUM10 = "What is the sum of the first 10 positive integers?"
CUBE = "How many edges does a cube have?"


def test_cli_run_builds_a_validated_master_pool_release(root, registry, capsys):
    capsys.readouterr()
    code = main(["dedup", "run", "--embedding-backend", "hashing", "--allow-missing-discovery", "--verifier", "none",
                 "--data-root", str(root), "--json"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    rel = out["release"]
    # fixtures, nothing admitted (draft inventory), Reasoning Gym missing, no verifier: never a complete release
    assert rel["completeness"] == "incomplete" and rel["release_kind"] == "infrastructure_test"
    assert rel["state"] == "synthetic_fixture" and not rel["scientifically_approved"]
    assert any("no discovery source is admitted" in b for b in rel["blockers"])
    assert any("not verified (--verifier none)" in b for b in rel["blockers"])
    assert out["missing_discovery"] == {"reasoning_gym": "no complete full preparation under the data root"}
    bundle = load_release(Path(rel["path"]))          # checksums + complete cross-record validation
    qs = _questions(bundle)
    assert qs[CUBE].pool_status == "eligible"                                   # unique: eligible
    # byte-identical to a GSM8K train question: one canonical question with both memberships, protected, excluded
    sam = qs[SAM]
    assert {m.dataset_id for m in sam.members} == {"gsm8k", "numinamath_1_5"}
    # (protected and never eligible; here also pending, because its normalized-case variant is an unverified candidate)
    assert sam.protected_overlap and sam.pool_status in ("excluded", "pending_review")
    # normalized-exact (case/whitespace) variant is only a candidate: never merged, never eligible without a verdict
    assert qs[SAM_VARIANT] is not sam and qs[SAM_VARIANT].pool_status == "pending_review"
    # the MATH-500 near duplicate is a retrieval candidate, not proof: unresolved, never eligible
    garden = next(q for t, q in qs.items() if t.startswith("A rectangular garden") and not q.protected_overlap)
    assert garden.pool_status == "pending_review"
    # no ownership: a question present in DeepMath and NuminaMath keeps both source memberships (no priority winner)
    assert {m.dataset_id for m in qs[SUM10].members} == {"deepmath_103k", "numinamath_1_5"}
    assert qs[SUM10].references.agreement == "verified_agreement" and qs[SUM10].pool_status == "eligible"
    # No protected question (exact or normalized) is ever discovery-eligible.
    norm = load_dedup_config()[0].normalization
    protected_norm = {normalize(m.question_text, norm) for q in bundle.questions for m in q.members if m.protected}
    for q in bundle.questions:
        if q.pool_status == "eligible":
            assert not q.protected_overlap
            assert not any(normalize(m.question_text, norm) in protected_norm for m in q.members)
    capsys.readouterr()
    assert main(["dedup", "status", "--data-root", str(root), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)["runs"][0]
    from selfcorr.dedup.engine import ENGINE_ID

    assert status["complete"] is True and status["engine_id"] == ENGINE_ID
    capsys.readouterr()
    assert main(["dedup", "release", rel["path"], "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["release_id"] == rel["release_id"]


def test_interrupted_run_resumes_to_the_same_result(root, registry, tmp_path):
    reference = tmp_path / "ref"
    shutil.copytree(root, reference)
    ref_run = _engine(registry, reference).open_run(resume=False, allow_missing_discovery=True)
    ref_state = _engine(registry, reference).run(ref_run)

    engine = _engine(registry, root, crash_after="minhash")
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        engine.run(run)
    assert not (run.path / "release").exists()        # nothing published before the release stage
    with pytest.raises(ConfigError, match="--resume"):
        _engine(registry, root).open_run(resume=False, allow_missing_discovery=True)
    resumed = _engine(registry, root).open_run(resume=True, allow_missing_discovery=True)
    state = _engine(registry, root).run(resumed)
    assert resumed.run_id == ref_run.run_id and state["stages"]["release"] == "done"
    # identical inputs, configuration and provenance timestamps differ per run directory, so compare the populations
    a, b = _release(ref_state).manifest, _release(state).manifest
    for field in ("canonical_questions", "leakage_groups"):
        assert getattr(a, field).ids_sha256 == getattr(b, field).ids_sha256


def test_missing_inputs_are_refused(root, registry):
    with pytest.raises(ConfigError, match="discovery datasets not prepared"):
        _engine(registry, root).open_run(resume=False)
    shutil.rmtree(root / "prepared" / "math500")
    with pytest.raises(SafetyGateError, match="every protected evaluation dataset"):
        _engine(registry, root).open_run(resume=False, allow_missing_discovery=True)


def _as_scientific(monkeypatch):
    import selfcorr.dedup.engine as eng

    real = eng.select_inputs

    def scientific(*a, **k):
        inputs, missing = real(*a, **k)
        for i in inputs:
            i.namespace = "scientific"
        return inputs, missing

    monkeypatch.setattr(eng, "select_inputs", scientific)


def test_semantic_stage_needs_an_embedder_and_scientific_inputs_refuse_test_backends(root, registry, monkeypatch):
    with pytest.raises(ConfigError, match="embedding-backend"):
        _engine(registry, root, embedder=None).open_run(resume=False, allow_missing_discovery=True)
    _as_scientific(monkeypatch)
    with pytest.raises(SafetyGateError, match="test-only"):
        _engine(registry, root).open_run(resume=False, allow_missing_discovery=True)
    scripted = ScriptedRelationshipVerifier({})
    with pytest.raises(SafetyGateError, match="test-only relationship verifier"):
        _engine(registry, root, embedder=OpenAIEmbeddingClient("http://127.0.0.1:1", "BAAI/bge-m3"),
                verifier=scripted).open_run(resume=False, allow_missing_discovery=True)


# -- real HTTP backends against a loopback stub (OpenAI-compatible API, as served by vLLM / TEI) -----------------


class _Stub(BaseHTTPRequestHandler):
    chat_calls = 0

    def log_message(self, *args):  # keep test output clean
        pass

    def do_GET(self):
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps({"data": [{"id": "judge", "root": "/models/judge", "owned_by": "vllm"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/v1/embeddings":
            out = {"data": [{"index": i, "embedding": _stub_vector(t).tolist()} for i, t in enumerate(body["input"])]}
        elif self.path == "/v1/chat/completions":
            type(self).chat_calls += 1
            prompt = body["messages"][0]["content"]
            a, rest = prompt.split("Problem A:\n")[1].split("\n\nProblem B:\n")
            b = rest.split("\n\nReply")[0].split("\n\nAnswer")[0]
            same = "pages" in a.lower() and "pages" in b.lower()
            if "Reply with one JSON object" in prompt:            # two-dimensional relationship rubric
                verdict = {"equivalent": "yes" if same else "no", "leakage_relevant": "yes" if same else "no",
                           "basis": [], "explanation": "stub"}
                content = "<think>hmm</think>" + json.dumps(verdict)
            else:                                                   # historical single-dimension prompt
                content = "<think>hmm</think>YES" if same else "NO"
            out = {"choices": [{"message": {"content": content}}]}
        else:
            self.send_response(404)
            self.end_headers()
            return
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


_H = HashingEmbedder()


def _stub_vector(text: str):
    """Texts mentioning Lee share a topic vector (cosine ~0.9: verifier band); others are lexical."""
    key = "lee" if "lee" in text.lower() else " ".join(text.lower().split())
    v = _H.encode([key])[0] + 0.6 * _H.encode([text + " noise"])[0]
    return v / np.linalg.norm(v)


@pytest.fixture
def stub_server():
    _Stub.chat_calls = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    with allow_loopback():
        yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


LEE_PARAPHRASE = "Each day Lee gets through 4 pages; after 3 days how many pages has Lee read?"
LEE_DISTINCT = "Lee owns 4 cats and 3 dogs. How many pets does Lee own?"
GSM8K_LEE = "Lee reads 4 pages a day for 3 days. Pages?"
QWEN_REV = "9216db5781bf21249d130ec9da846c4624c16137"


def test_http_embedding_and_relationship_verifier_backends(root, registry, stub_server):
    embedder = OpenAIEmbeddingClient(stub_server, "BAAI/bge-m3", batch_size=4)
    verifier = OpenAIRelationshipVerifier(stub_server, "judge", max_workers=4)
    engine = _engine(registry, root, embedder=embedder, verifier=verifier)
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    state = engine.run(run)
    assert state["verification"]["verdict_states"]["verified"] >= 2
    assert state["judge_server"]["models"][0]["id"] == "judge"  # what the server reports is recorded
    qs = _questions(_release(state))
    para = qs[LEE_PARAPHRASE]                                   # verified equivalent to a GSM8K test question
    assert para.protected_overlap and para.pool_status == "excluded"
    assert {m.dataset_id for m in para.members} == {"deepscaler_difficulty", "gsm8k"}
    assert qs[LEE_DISTINCT].pool_status == "eligible"           # verified distinct and not leakage-relevant
    calls = _Stub.chat_calls
    _engine(registry, root, embedder=embedder, verifier=verifier).run(run)  # complete run: nothing re-asked
    assert _Stub.chat_calls == calls


def test_single_dimension_judge_never_establishes_leakage_irrelevance(root, registry, stub_server):
    """M2.1 (D-178): the historical YES/NO equivalence judge, read through the adapter.

    * without an acceptance record for this exact verifier its YES is historical evidence only: nothing merges;
    * with an acceptance record its YES establishes equivalence, and leakage relevance is *derived* from it (recorded
      as such, no second judge call); its NO never establishes leakage irrelevance (the pair stays unresolved)."""
    from selfcorr.dedup.relationships import EquivalenceAcceptance, verifier_fingerprint

    emb = OpenAIEmbeddingClient(stub_server, "BAAI/bge-m3")
    inner = OpenAIChatVerifier(stub_server, "judge", max_workers=2)
    unaccepted = _engine(registry, root, embedder=emb, verifier=EquivalenceOnlyAdapter(inner))
    run = unaccepted.open_run(resume=False, allow_missing_discovery=True)
    state = unaccepted.run(run)
    qs = _questions(_release(state))
    assert qs[LEE_PARAPHRASE] is not qs[GSM8K_LEE] and qs[LEE_PARAPHRASE].pool_status == "pending_review"
    assert state["verification"]["verdict_states"].get("verified", 0) == 0          # nothing resolved
    log = {r["relationship_id"]: r for r in _release(state).verification_log}
    assert any(r["verdict"] and r["verdict"]["equivalence"] == "equivalent" and not r["verdict"]["accepted"]
               for r in log.values())                                                # kept as historical evidence
    acceptance = EquivalenceAcceptance("mathematical-equivalence-v1", "fixture-rubric", verifier_fingerprint(
        inner.spec()), "test owner", "tests/fixture-acceptance")
    accepted = _engine(registry, root, embedder=emb, verifier=EquivalenceOnlyAdapter(inner, acceptance))
    state = accepted.run(run)                                     # verifier identity changed: re-verified
    bundle = _release(state)
    qs = _questions(bundle)
    para = qs[LEE_PARAPHRASE]
    assert para is qs[GSM8K_LEE] and para.protected_overlap and para.pool_status != "eligible"   # YES merged
    rel = next(r for r in bundle.relationships if r.relationship_id in para.equivalence_relationship_ids
               and r.verification.method == "equivalence_judge")
    assert rel.verification.leakage_assessment == "derived_from_equivalence" and rel.is_verified_leakage_relevance
    assert qs[LEE_DISTINCT].pool_status == "pending_review"                          # NO: leakage not assessed
    assert any("(incomplete)" in r for r in qs[LEE_DISTINCT].status_reasons)


def test_without_a_verifier_borderline_protected_pairs_fail_closed(root, registry, stub_server):
    engine = _engine(registry, root, embedder=OpenAIEmbeddingClient(stub_server, "BAAI/bge-m3"))
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    state = engine.run(run)
    bundle = _release(state)
    qs = _questions(bundle)
    # no verdict: neither treated as distinct (eligible) nor silently merged; protected screening stays incomplete
    assert qs[LEE_DISTINCT].pool_status == "pending_review" and not qs[LEE_DISTINCT].protected_overlap
    assert bundle.manifest.protected_screening.status == "incomplete"
    assert any("protected-overlap screening is incomplete" in b for b in bundle.manifest.blockers)


# -- historical distribution of slot-era cleaned exports ---------------------------------------------------------


def test_historical_cleaned_exports_stay_publishable_and_fetchable(root, registry, tmp_path, capsys):
    hist = historical_cleaned_run(root, registry)
    shared = tmp_path / "shared"
    with pytest.raises(SafetyGateError, match="not a final release"):
        publish_dir(registry, hist, shared)
    result = publish_dir(registry, hist, shared, infrastructure_test=True)
    assert result["datasets"]["deepmath_103k"] == "published" and result["release"] == "infrastructure_test"
    assert not (shared / "latest.json").exists()  # a partial run can never become the default release
    release_id = json.loads((shared / "infrastructure-test" / "latest.json").read_text())["run_id"]
    assert release_id.startswith(hist.name + "-j")
    index = json.loads((shared / "infrastructure-test" / release_id / "index.json").read_text())
    assert index["architecture"] == "historical_slot_era" and "slots" not in index
    assert publish_dir(registry, hist, shared, infrastructure_test=True)["datasets"]["deepmath_103k"] == \
        "already_published"
    dtm_root = tmp_path / "dtm"
    assert main(["dedup", "fetch", "--from", str(shared), "--dataset", "deepmath_103k", "--data-root",
                 str(dtm_root)]) == 2  # no final release published
    capsys.readouterr()
    assert main(["dedup", "fetch", "--from", str(shared), "--dataset", "DeepMath-103K", "--data-root", str(dtm_root),
                 "--infrastructure-test", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["status"] == "fetched" and got["records"] > 0 and got["release"] == "infrastructure_test"
    assert fetch(registry, str(shared), dtm_root, "deepmath_103k", infrastructure_test=True)["status"] == "already_present"
    assert verify_cleaned(Path(got["path"])) == []
    # M2: the slot selector is gone (D-133); a slot can no longer name what to fetch.
    with pytest.raises(SystemExit):
        main(["dedup", "fetch", "--from", str(shared), "--slot", "slot_01", "--data-root", str(dtm_root)])
    # Tampering is detected before use.
    shard = next(Path(got["path"]).glob("shards/*.jsonl"))
    shard.write_text(shard.read_text() + "\n", encoding="utf-8")
    with pytest.raises(SafetyGateError, match="verification"):
        list(iter_cleaned(Path(got["path"]), allow_infrastructure_test=True))


def test_master_pool_runs_are_not_slot_era_cleaned_exports(root, registry):
    run = _engine(registry, root).open_run(resume=False, allow_missing_discovery=True)
    _engine(registry, root).run(run)
    with pytest.raises(ConfigError, match="not complete"):
        completed_run(root, run.run_id)          # no per-dataset cleaned export exists or is produced
    assert not (run.path / "cleaned").exists()
    # and a historical cleaned directory is not a master-pool release
    hist = historical_cleaned_run(root, registry, release="final")
    with pytest.raises(SafetyGateError, match="not a master-pool release"):
        load_release(hist / "cleaned" / "deepmath_103k")


def test_hub_publication_requires_a_verified_license(registry):
    ok, _ = license_allows_publication(registry, "numinamath_1_5")
    assert ok
    unverified = [d.id for d in registry.datasets.values() if not d.license.verified or not d.license.spdx]
    for ds in unverified:
        assert license_allows_publication(registry, ds)[0] is False


def test_minhash_signature_separates_near_and_unrelated_text():
    cfg, _ = load_dedup_config()
    a, b = native_params(cfg.minhash.native)
    base = "a rectangular garden is 12 meters long and 7 meters wide; find the area of the surrounding path."
    near = base.replace("find", "what is")
    other = "how many edges does a cube have? give the count of all of its edges as an integer."
    assert (native_signature(base, a, b, 5) == native_signature(near, a, b, 5)).mean() > 0.7
    assert (native_signature(base, a, b, 5) == native_signature(other, a, b, 5)).mean() < 0.2


# -- MinHash backends: DataTrove (official) and native ------------------------------------------------------------


def test_controlled_retrieval_comparison_is_reproducible(capsys):
    """Pins the numbers reported in docs/DEDUP_RETRIEVAL_EVALUATION.md (controlled set, not full scale)."""
    r = evaluate_retrieval(load_dedup_config()[0].minhash)
    dt, nat = r["backends"]["datatrove"], r["backends"]["native"]
    assert (r["labelled_pairs"], r["duplicates"]) == (20, 11)
    assert (dt["tp"], dt["fp"], dt["fn"], dt["tn"]) == (7, 6, 4, 3)
    assert (nat["tp"], nat["fp"], nat["fn"], nat["tn"]) == (5, 7, 6, 2)
    # MinHash cannot tell a changed number from a duplicate: both retrieve it -> the judge must decide.
    assert dt["cases"]["diff_number_changed"]["retrieved"] and nat["cases"]["diff_number_changed"]["retrieved"]
    for cid in ("dup_paraphrase", "dup_variable_rename", "dup_unicode_times"):  # beyond lexical retrieval
        assert not dt["cases"][cid]["retrieved"] and not nat["cases"][cid]["retrieved"]
    assert set(r["disagreements"]) == {"dup_latex_spacing", "dup_dfrac", "dup_prefix_boilerplate",
                                       "dup_suffix_instruction", "diff_exponent"}
    assert main(["dedup", "evaluate-retrieval", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["backends"]["datatrove"]["tp"] == 7


@pytest.mark.parametrize("backend", ["datatrove", "native"])
def test_both_minhash_backends_feed_the_verifier(root, registry, backend):
    loaded, sha = load_dedup_config()
    cfg = loaded.model_copy(update={"minhash": loaded.minhash.model_copy(update={"backend": backend})})
    import hashlib

    engine = _engine(registry, root, cfg=cfg, cfg_sha=hashlib.sha256(f"{sha}-{backend}".encode()).hexdigest())
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    state = engine.run(run)
    assert state["backends"]["minhash"]["backend"] == backend
    assert state["metrics"]["candidate_pairs_by_channel"].get(f"minhash_{backend}", 0) >= 1
    # the MATH-500 near duplicate is a candidate, not proof; without a verifier it stays unresolved (never eligible)
    bundle = _release(state)
    garden = [q for q in bundle.questions for m in q.members
              if m.question_text.startswith("A rectangular garden") and not q.protected_overlap]
    assert garden and all(q.pool_status == "pending_review" for q in garden)
    rows = bundle.verification_log
    assert any(any(r["method"] == "minhash" for r in row["retrieval"]) and row["verdict"] is None for row in rows)


# -- release safeguards -------------------------------------------------------------------------------------------


def _pinned_embedder(cfg):
    files = {k: v.model_dump(exclude_none=True) for k, v in cfg.semantic.embedding_files.items()}
    return SentenceTransformerEmbedder(cfg.semantic.embedding_model, revision=cfg.semantic.embedding_revision,
                                       files=files)


def test_release_completeness_follows_the_master_pool_inventory(root, registry):
    cfg, _ = load_dedup_config()
    run = _engine(registry, root).open_run(resume=False, allow_missing_discovery=True)
    state = json.loads((run.path / "run.json").read_text())
    blockers, sci = completeness_blockers(registry, cfg, load_pool_config(registry), state)
    assert any("no discovery source is admitted (master-pool configuration status: draft)" in b for b in blockers)
    assert any("included sources are not admitted" in b for b in blockers)
    assert any("test-only" in s for s in sci) and any("not approved" in s for s in sci)
    assert any("D-008 parameters unset" in s for s in sci)
    # Admission (not registration or ownership) decides completeness: an admitted source that is missing blocks,
    # and the backup never substitutes for it.
    admitted = [d for d in DISCOVERY if d != "openmathreasoning"] + ["reasoning_gym"]
    pool = pool_config_for_test(registry, admitted=admitted, excluded=["openmathreasoning"])
    no_bigmath = dict(state, inputs=[i for i in state["inputs"] if i["dataset"] != "big_math_rl_verified"])
    blockers, _ = completeness_blockers(registry, cfg, pool, no_bigmath)
    missing = next(b for b in blockers if "admitted discovery sources missing" in b)
    assert "big_math_rl_verified" in missing and "reasoning_gym" in missing
    # Scientific-only conditions are reported, never silently waived.
    pinned = dict(state, backends={"embedding": _pinned_embedder(cfg).spec()},
                  judge_backend=OpenAIRelationshipVerifier("http://127.0.0.1:1", "Qwen/Qwen3-32B",
                                                           revision=QWEN_REV).spec())
    _, sci = completeness_blockers(registry, cfg, pool, pinned)
    assert not any("embedding model" in s for s in sci) and not any("not pinned" in s for s in sci)
    assert any("rubric is not approved" in s for s in sci)      # the draft rubric can never pass
    for disabled in ("exact", "minhash", "semantic"):
        off = cfg.model_copy(update={disabled: getattr(cfg, disabled).model_copy(update={"enabled": False})})
        assert any(f"{disabled} candidate retrieval is disabled" in b
                   for b in completeness_blockers(registry, off, pool, state)[0])


def test_verifier_none_run_is_never_complete(root, registry):
    engine = _engine(registry, root, verifier_choice="none")
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    state = engine.run(run)
    assert state["release"]["completeness"] == "incomplete"
    assert any("--verifier none" in b for b in state["release"]["blockers"])
    assert _release(state).manifest.details["verifier"] == {"backend": "none"}


class _FailingVerifier(OpenAIRelationshipVerifier):
    def verify(self, pairs):
        raise ConfigError("judge server unavailable")


def test_failed_verification_produces_no_release_and_resumes(root, registry, stub_server):
    emb = OpenAIEmbeddingClient(stub_server, "BAAI/bge-m3")
    engine = _engine(registry, root, embedder=emb, verifier=_FailingVerifier(stub_server, "judge"))
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    with pytest.raises(ConfigError, match="unavailable"):
        engine.run(run)
    state = json.loads((run.path / "run.json").read_text())
    assert "verify" not in state["stages"] and not (run.path / "release").exists()
    state = _engine(registry, root, embedder=emb, verifier=OpenAIRelationshipVerifier(stub_server, "judge")).run(run)
    assert state["stages"]["release"] == "done"


def test_changing_the_verifier_invalidates_verifier_dependent_results(root, registry, stub_server):
    emb = OpenAIEmbeddingClient(stub_server, "BAAI/bge-m3")
    run = _engine(registry, root, embedder=emb, verifier_choice="none").open_run(resume=False,
                                                                                allow_missing_discovery=True)
    first = _engine(registry, root, embedder=emb, verifier_choice="none").run(run)
    assert _questions(_release(first))[LEE_DISTINCT].pool_status == "pending_review"   # unverified: fail closed
    judge = OpenAIRelationshipVerifier(stub_server, "judge", revision=QWEN_REV)
    second = _engine(registry, root, embedder=emb, verifier=judge).run(run)
    assert second["release_id"] != first["release_id"] and len(second["invalidations"]) == 1
    assert list((run.path / "superseded").glob("*/release/drel_*/release_manifest.json"))
    assert _questions(_release(second))[LEE_DISTINCT].pool_status == "eligible"   # verified distinct
    calls = _Stub.chat_calls
    _engine(registry, root, embedder=emb, verifier=judge).run(run)  # same verifier: nothing re-asked
    assert _Stub.chat_calls == calls
    changed = OpenAIRelationshipVerifier(stub_server, "judge", revision=QWEN_REV, max_tokens=16)  # decoding changed
    third = _engine(registry, root, embedder=emb, verifier=changed).run(run)
    assert third["judge_fp"] != second["judge_fp"] and _Stub.chat_calls > calls     # no stale verdict reused


# -- model loading safety ---------------------------------------------------------------------------------------


def test_model_files_are_verified_against_pinned_hashes(tmp_path):
    (tmp_path / "config.json").write_text("hello\n", encoding="utf-8", newline="\n")
    (tmp_path / "pytorch_model.bin").write_bytes(b"weights")
    import hashlib

    assert git_blob_sha1(tmp_path / "config.json") == "ce013625030ba8dba906f756967f9e9ca394464a"  # `git hash-object`
    files = {"config.json": {"size": 6, "git_sha1": "ce013625030ba8dba906f756967f9e9ca394464a"},
             "pytorch_model.bin": {"size": 7, "sha256": hashlib.sha256(b"weights").hexdigest()}}
    assert verify_model_files(tmp_path, files) == []
    (tmp_path / "pytorch_model.bin").write_bytes(b"WEIGHTS")
    assert verify_model_files(tmp_path, files) == ["sha256 mismatch pytorch_model.bin"]
    assert verify_model_files(tmp_path, {"missing.json": {"size": 1, "git_sha1": "0" * 40}}) == ["missing missing.json"]
    cfg, _ = load_dedup_config()
    spec = _pinned_embedder(cfg).spec()
    assert spec["revision"] == "5617a9f61b028005a4858fdac845db406aefb181" and spec["files_manifest_sha256"]
    assert spec["pickle_files"] == ["pytorch_model.bin"] and spec["pickle_loading"] == "torch weights_only"
    assert not any(f.endswith((".pt", ".onnx")) for f in cfg.semantic.embedding_files)  # dense model files only


class _CountingEmbedder(HashingEmbedder):
    calls = 0

    def encode(self, texts):
        type(self).calls += 1
        return super().encode(texts)


def test_sequential_gpu_phases(root, registry, stub_server):
    """embed -> stop; knn (no embedder load) -> stop; verify with a server started afterwards."""
    _CountingEmbedder.calls = 0
    e1 = _engine(registry, root, embedder=_CountingEmbedder(), stop_after="embed", verifier_choice=None)
    run = e1.open_run(resume=False, allow_missing_discovery=True)
    assert e1.run(run)["stages"].get("knn") is None and _CountingEmbedder.calls > 0
    calls = _CountingEmbedder.calls
    e2 = _engine(registry, root, embedder=_CountingEmbedder(), stop_after="knn", verifier_choice=None)
    assert e2.open_run(resume=True, allow_missing_discovery=True).run_id == run.run_id
    assert e2.run(run)["stages"]["knn"] == "done" and _CountingEmbedder.calls == calls  # nothing re-embedded
    with pytest.raises(ConfigError, match="explicit relationship-verifier choice"):
        _engine(registry, root, embedder=_CountingEmbedder(), verifier_choice=None).run(run)
    verifier = OpenAIRelationshipVerifier(stub_server, "judge", max_workers=2)
    state = _engine(registry, root, embedder=_CountingEmbedder(), verifier=verifier).run(run)
    assert state["stages"]["release"] == "done" and state["judge_backend"]["model"] == "judge"


def test_scientific_inputs_need_an_explicit_evaluated_operation(root, registry, monkeypatch):
    """Real (non-test) backends over scientific-namespace inputs: the run gate is operation-specific (M2.8)."""
    import selfcorr.dedup.engine as eng

    _as_scientific(monkeypatch)
    monkeypatch.setattr(eng, "git_state", lambda _root: {"commit": "a" * 40, "dirty": False})
    emb = OpenAIEmbeddingClient("http://127.0.0.1:1", "BAAI/bge-m3", revision="a" * 40)   # never contacted here
    ver = OpenAIRelationshipVerifier("http://127.0.0.1:1", "judge", revision=QWEN_REV)
    with pytest.raises(SafetyGateError, match="explicit operation"):
        _engine(registry, root, embedder=emb, verifier=ver).open_run(resume=False, allow_missing_discovery=True)
    with pytest.raises(SafetyGateError, match="not executed in M2"):        # production execution: always refused
        _engine(registry, root, embedder=emb, verifier=ver, operation="global_dedup_execution",
                execution_scope="production").open_run(resume=False, allow_missing_discovery=True)
    with pytest.raises(SafetyGateError, match="bounded_dedup_validation refused"):   # no evidence, no authorization
        _engine(registry, root, embedder=emb, verifier=ver, operation="bounded_dedup_validation",
                execution_scope="bounded-1").open_run(resume=False, allow_missing_discovery=True)
    with pytest.raises(SafetyGateError, match="binds its relationship verifier"):
        _engine(registry, root, embedder=emb, operation="bounded_dedup_validation",
                execution_scope="bounded-1").open_run(resume=False, allow_missing_discovery=True)
    assert not (root / "dedup").exists() or not list((root / "dedup").glob("dedup-*"))   # nothing was started


# -- M2.1: execution boundary (C3) and prepared-input integrity (C6) ----------------------------------------------


class _SpyEmbedder(HashingEmbedder):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        return super().encode(texts)


class _SpyVerifier(ScriptedRelationshipVerifier):
    def __init__(self):
        super().__init__({})


def _rewrite_state(run, **changes):
    state = json.loads((run.path / "run.json").read_text())
    state.update(changes)
    (run.path / "run.json").write_text(json.dumps(state), encoding="utf-8")


def test_existing_scientific_runs_cannot_resume_or_be_entered_below_open_run(root, registry):
    emb, ver = _SpyEmbedder(), _SpyVerifier()
    eng = _engine(registry, root, embedder=emb, verifier=ver)
    run = eng.open_run(resume=False, allow_missing_discovery=True)
    # a run whose state is scientific (e.g. created elsewhere, or relabelled) is refused before any stage/backend
    _rewrite_state(run, namespace="scientific", synthetic=False,
                   operation={"operation": "bounded_dedup_validation"})
    from selfcorr.dedup.engine import DedupRun

    with pytest.raises(SafetyGateError, match="bounded_dedup_validation refused"):
        _engine(registry, root, embedder=emb, verifier=ver).run(DedupRun(run.path))   # lower-level entry
    with pytest.raises(SafetyGateError, match="not executed in M2"):
        _engine(registry, root, embedder=emb, verifier=ver,
                readiness_authorizations=[]).run(run)                                    # resume
    assert emb.calls == 0 and ver.calls == [] and not (run.path / "work.sqlite").exists()


def test_resume_under_a_different_engine_identity_is_refused(root, registry):
    run = _engine(registry, root, stop_after="collect").open_run(resume=False, allow_missing_discovery=True)
    _engine(registry, root, stop_after="collect").run(run)
    cfg, sha = load_dedup_config()
    import hashlib

    other = cfg.model_copy(update={"semantic": cfg.semantic.model_copy(update={"top_k": 3})})
    with pytest.raises(SafetyGateError, match="dedup configuration differs"):
        _engine(registry, root, cfg=other, cfg_sha=hashlib.sha256(b"other").hexdigest()).run(run)
    with pytest.raises(SafetyGateError, match="retrieval backends differ"):
        _engine(registry, root, embedder=HashingEmbedder(dim=128)).run(run)
    state = _engine(registry, root).run(run)                       # the matching engine resumes normally
    assert state["stages"]["release"] == "done"


def _prepared_manifest(root, ds):
    return next((root / "prepared" / ds).rglob("manifest.json"))


@pytest.mark.parametrize("damage, match", [
    ("manifest", "prepared manifest changed"),
    ("revision", "source revision"),
    ("count", "recorded count"),
    ("missing_shard", "missing shard"),
])
def test_changed_prepared_inputs_cannot_run_under_the_old_identity(root, registry, damage, match):
    eng = _engine(registry, root, stop_after="collect")
    run = eng.open_run(resume=False, allow_missing_discovery=True)
    eng.run(run)
    manifest = _prepared_manifest(root, "deepmath_103k")
    state = json.loads((run.path / "run.json").read_text())
    if damage == "manifest":
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["created_at"] = "2099-01-01T00:00:00+00:00"
        manifest.write_text(json.dumps(data), encoding="utf-8")
    elif damage == "revision":
        for i in state["inputs"]:
            if i["dataset"] == "deepmath_103k":
                i["revision"] = "f" * 40
        _rewrite_state(run, inputs=state["inputs"])
    elif damage == "count":
        for i in state["inputs"]:
            if i["dataset"] == "deepmath_103k":
                i["records"] += 1
        _rewrite_state(run, inputs=state["inputs"])
    else:
        next(manifest.parent.glob("shards/*.jsonl")).unlink()
    with pytest.raises(SafetyGateError, match=match):
        _engine(registry, root).run(run)
    assert (run.path / "run.json").is_file()                         # the existing run is preserved


def test_corrupted_shards_are_rejected_before_collection(root, registry):
    eng = _engine(registry, root)
    run = eng.open_run(resume=False, allow_missing_discovery=True)
    shard = next(_prepared_manifest(root, "numinamath_1_5").parent.glob("shards/*.jsonl"))
    shard.write_text(shard.read_text(encoding="utf-8").replace("cube", "cubE"), encoding="utf-8")
    with pytest.raises(SafetyGateError, match="checksum mismatch"):
        eng.run(run)
    assert "collect" not in json.loads((run.path / "run.json").read_text())["stages"]


def test_scientific_run_with_an_engineering_operation_label_is_still_refused(root, registry):
    """M2.1 additional finding: a scientific-namespace run state labelled with the engineering operation
    ``synthetic_fixture_dedup`` must be gated as a scientific operation, not waved through."""
    emb = _SpyEmbedder()
    run = _engine(registry, root, embedder=emb).open_run(resume=False, allow_missing_discovery=True)
    _rewrite_state(run, namespace="scientific", synthetic=False, operation={"operation": "synthetic_fixture_dedup"})
    with pytest.raises(SafetyGateError, match="global_dedup_execution refused"):
        _engine(registry, root, embedder=emb).run(run)
    assert emb.calls == 0
