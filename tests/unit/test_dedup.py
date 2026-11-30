"""Stage 3 global deduplication on bounded fixtures with planted duplicates: prepare-all, dedup run (exact,
MinHash, semantic via real HTTP backends against a loopback stub), resume, cleaned exports, publish and fetch."""

from __future__ import annotations

import dataclasses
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
from selfcorr.contracts.problem import ProblemRecord  # noqa: E402
from selfcorr.dedup.backends import (HashingEmbedder, OpenAIChatVerifier, OpenAIEmbeddingClient,  # noqa: E402
                                     SentenceTransformerEmbedder, git_blob_sha1, verify_model_files)
from selfcorr.dedup.distribute import fetch, license_allows_publication, publish_dir  # noqa: E402
from selfcorr.dedup.engine import (DedupEngine, iter_cleaned, load_dedup_config, normalize,  # noqa: E402
                                   release_status, required_discovery_datasets, scope_datasets, verify_cleaned)
from selfcorr.dedup.minhash import native_params, native_signature  # noqa: E402
from selfcorr.dedup.retrieval_eval import evaluate as evaluate_retrieval  # noqa: E402
from selfcorr.errors import ConfigError, SafetyGateError  # noqa: E402
from selfcorr.testing.dataset_fixtures import write_dedup_fixtures  # noqa: E402
from selfcorr.testing.guards import allow_loopback  # noqa: E402


@pytest.fixture(scope="module")
def prepared_root(tmp_path_factory) -> Path:
    """Run `selfcorr dataset prepare-all` once over planted fixtures; tests get private copies."""
    base = tmp_path_factory.mktemp("dedup")
    reg = Registry.load()
    cfg, _ = load_dedup_config()
    discovery, protected = scope_datasets(reg, cfg)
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
    return DedupEngine(registry, root, cfg, sha, log=lambda m: None, **kw)


def _cleaned(run_path: Path, ds: str) -> dict[str, ProblemRecord]:
    return {r.question: r for r in iter_cleaned(run_path / "cleaned" / ds, allow_infrastructure_test=True)}


def _exclusions(run_path: Path, ds: str) -> list[dict]:
    return [json.loads(x) for x in (run_path / "cleaned" / ds / "exclusions.jsonl").read_text().splitlines()]


def test_prepare_all_reports_blocked_procedural_and_is_idempotent(prepared_root, capsys):
    capsys.readouterr()
    assert main(["dataset", "prepare-all", "--fixtures", "unused", "--data-root", str(prepared_root), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["datasets"]["reasoning_gym"]["status"] == "blocked"
    assert out["datasets"]["gsm8k"]["status"] == "already_prepared" and out["protected_missing"] == []


def test_cli_run_resolves_planted_duplicates(root, registry, capsys):
    capsys.readouterr()
    code = main(["dedup", "run", "--embedding-backend", "hashing", "--allow-missing-discovery", "--verifier", "none",
                 "--data-root", str(root), "--json"])
    assert code == 0
    out = json.loads(capsys.readouterr().out)
    run = Path(out["path"])
    assert out["release"]["final"] is False  # fixtures, Reasoning Gym missing, test-only embedder
    with pytest.raises(SafetyGateError, match="infrastructure-test"):
        next(iter_cleaned(run / "cleaned" / "numinamath_1_5"))
    assert out["missing_discovery"] == {"reasoning_gym": "no complete full preparation under the data root"}
    numina = _cleaned(run, "numinamath_1_5")
    deepmath = _cleaned(run, "deepmath_103k")
    reasons = {e["reason"] for e in _exclusions(run, "numinamath_1_5")}
    assert {"protected_overlap", "cross_experiment_duplicate", "within_dataset_duplicate"} <= reasons
    assert "How many edges does a cube have?" in numina                                  # unique: kept
    assert "Sam has 3 pens and gets 2 more. How many pens?" not in numina                # exact dup of GSM8K
    assert not any(q.startswith("A rectangular garden") for q in numina)                 # near dup of MATH-500
    assert "What is the sum of the first 10 positive integers?" in deepmath              # priority: DeepMath first
    assert "What is the sum of the first 10 positive integers?" not in numina
    assert not any("sam has 3 pens" in q.lower() for q in deepmath)                      # normalized-exact dup
    for rec in list(numina.values()) + list(deepmath.values()):
        assert rec.generation_clearance == "cleared" and rec.split in ("train", "validation", "test")
        assert rec.duplicate_group_id and not rec.protected_evaluation
    # No protected question survives (normalized) in any cleaned dataset.
    protected_q = {normalize(r.question, load_dedup_config()[0].normalization)
                   for ds in registry.collection.protected_evaluation_datasets
                   for p in (root / "prepared" / ds).rglob("shards/*.jsonl")
                   for r in (ProblemRecord.model_validate_json(x) for x in p.read_text(encoding="utf-8").splitlines())}
    for ds_dir in (run / "cleaned").iterdir():
        if ds_dir.is_dir():
            for rec in iter_cleaned(ds_dir, allow_infrastructure_test=True):
                assert normalize(rec.question, load_dedup_config()[0].normalization) not in protected_q
    freeze = json.loads((run / "protected" / "gsm8k" / "manifest.json").read_text())
    assert freeze["discovery_items_excluded_for_overlap"]["numinamath_1_5"] == 1 and len(freeze["content_sha256"]) == 64
    capsys.readouterr()
    assert main(["dedup", "status", "--data-root", str(root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["runs"][0]["complete"] is True


def test_interrupted_run_resumes_to_the_same_result(root, registry, tmp_path):
    reference = tmp_path / "ref"
    shutil.copytree(root, reference)
    ref_run = _engine(registry, reference).open_run(resume=False, allow_missing_discovery=True)
    _engine(registry, reference).run(ref_run)

    engine = _engine(registry, root, crash_after="minhash")
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        engine.run(run)
    with pytest.raises(ConfigError, match="--resume"):
        _engine(registry, root).open_run(resume=False, allow_missing_discovery=True)
    resumed = _engine(registry, root).open_run(resume=True, allow_missing_discovery=True)
    state = _engine(registry, root).run(resumed)
    assert resumed.run_id == ref_run.run_id and state["stages"]["export"] == "done"
    for ds in ("numinamath_1_5", "deepmath_103k", "s1_full59k"):
        a = json.loads((ref_run.path / "cleaned" / ds / "manifest.json").read_text())
        b = json.loads((resumed.path / "cleaned" / ds / "manifest.json").read_text())
        assert [s["sha256"] for s in a["shards"]] == [s["sha256"] for s in b["shards"]]


def test_missing_inputs_are_refused(root, registry):
    with pytest.raises(ConfigError, match="discovery datasets not prepared"):
        _engine(registry, root).open_run(resume=False)
    shutil.rmtree(root / "prepared" / "math500")
    with pytest.raises(SafetyGateError, match="every protected evaluation dataset"):
        _engine(registry, root).open_run(resume=False, allow_missing_discovery=True)


def test_semantic_stage_needs_an_embedder_and_scientific_inputs_refuse_the_test_embedder(root, registry, monkeypatch):
    with pytest.raises(ConfigError, match="embedding-backend"):
        _engine(registry, root, embedder=None).open_run(resume=False, allow_missing_discovery=True)
    import selfcorr.dedup.engine as eng

    real = eng.select_inputs

    def scientific(*a, **k):
        inputs, missing = real(*a, **k)
        for i in inputs:
            i.namespace = "scientific"
        return inputs, missing

    monkeypatch.setattr(eng, "select_inputs", scientific)
    with pytest.raises(SafetyGateError, match="test-only"):
        _engine(registry, root).open_run(resume=False, allow_missing_discovery=True)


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
            a, b = prompt.split("Problem A:\n")[1].split("\n\nProblem B:\n")
            same = "pages" in a.lower() and "pages" in b.split("\n\nAnswer")[0].lower()
            out = {"choices": [{"message": {"content": "<think>hmm</think>YES" if same else "NO"}}]}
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


def test_http_embedding_and_verifier_backends(root, registry, stub_server):
    embedder = OpenAIEmbeddingClient(stub_server, "BAAI/bge-m3", batch_size=4)
    verifier = OpenAIChatVerifier(stub_server, "judge", max_workers=4)
    engine = _engine(registry, root, embedder=embedder, verifier=verifier)
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    state = engine.run(run)
    assert state["judge"]["verdicts"]["duplicate"] >= 1 and state["judge"]["verdicts"]["distinct"] >= 1
    assert state["judge_server"]["models"][0]["id"] == "judge"  # what the server reports is recorded
    assert LEE_PARAPHRASE not in _cleaned(run.path, "deepscaler_difficulty")   # judged duplicate of GSM8K test
    assert LEE_DISTINCT in _cleaned(run.path, "deepmath_103k")                  # judged distinct: kept
    calls = _Stub.chat_calls
    _engine(registry, root, embedder=embedder, verifier=verifier).run(run)  # complete run: nothing re-asked
    assert _Stub.chat_calls == calls


def test_without_a_verifier_borderline_protected_pairs_are_conservatively_duplicates(root, registry, stub_server):
    engine = _engine(registry, root, embedder=OpenAIEmbeddingClient(stub_server, "BAAI/bge-m3"))
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    engine.run(run)
    assert LEE_DISTINCT not in _cleaned(run.path, "deepmath_103k")
    assert {"reason": "protected_overlap"}.items() <= next(
        e for e in _exclusions(run.path, "deepmath_103k") if e["reason"] == "protected_overlap").items()


# -- distribution -------------------------------------------------------------------------------------------------


def test_publish_to_shared_storage_and_fetch(root, registry, tmp_path, capsys):
    run = _engine(registry, root).open_run(resume=False, allow_missing_discovery=True)
    release_id = _engine(registry, root).run(run)["release_id"]
    shared = tmp_path / "shared"
    with pytest.raises(SafetyGateError, match="not a final release"):
        publish_dir(registry, run.path, shared)
    result = publish_dir(registry, run.path, shared, infrastructure_test=True)
    assert result["datasets"]["numinamath_1_5"] == "published" and result["release"] == "infrastructure_test"
    assert not (shared / "latest.json").exists()  # a partial run can never become the default release
    assert json.loads((shared / "infrastructure-test" / "latest.json").read_text())["run_id"] == release_id
    assert release_id.startswith(run.run_id + "-j")  # run id + judge fingerprint
    assert publish_dir(registry, run.path, shared, infrastructure_test=True)["datasets"]["numinamath_1_5"] == \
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
    # A slot whose dataset is still OPEN (D-001) cannot be resolved implicitly.
    assert main(["dedup", "fetch", "--from", str(shared), "--slot", "slot_01", "--data-root", str(dtm_root),
                 "--infrastructure-test"]) == 2
    # Tampering is detected before use.
    shard = next(Path(got["path"]).glob("shards/*.jsonl"))
    shard.write_text(shard.read_text() + "\n", encoding="utf-8")
    with pytest.raises(SafetyGateError, match="verification"):
        list(iter_cleaned(Path(got["path"]), allow_infrastructure_test=True))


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
def test_both_minhash_backends_feed_the_judge(root, registry, backend):
    loaded, sha = load_dedup_config()
    cfg = loaded.model_copy(update={"minhash": loaded.minhash.model_copy(update={"backend": backend})})
    engine = _engine(registry, root, cfg=cfg, cfg_sha=f"{sha}-{backend}")
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    state = engine.run(run)
    assert state["backends"]["minhash"]["backend"] == backend
    assert state["judge"]["counts"]["by_method"].get(f"minhash_{backend}", 0) >= 1
    # the MATH-500 near duplicate is a candidate, not proof; without a judge the conservative policy excludes it
    assert not any(q.startswith("A rectangular garden") for q in _cleaned(run.path, "numinamath_1_5"))
    rows = [json.loads(x) for x in (run.path / "verification.jsonl").read_text().splitlines()]
    assert any(f"minhash_{backend}" in r["retrieval"] and r["verdict"] is None for r in rows)


# -- release safeguards -------------------------------------------------------------------------------------------

QWEN_REV = "9216db5781bf21249d130ec9da846c4624c16137"


def _pinned_embedder(cfg):
    files = {k: v.model_dump(exclude_none=True) for k, v in cfg.semantic.embedding_files.items()}
    return SentenceTransformerEmbedder(cfg.semantic.embedding_model, revision=cfg.semantic.embedding_revision,
                                       files=files)


def _complete(registry, cfg, state, **overrides):
    required, _ = required_discovery_datasets(registry)
    present = {i["dataset"] for i in state["inputs"]}
    full = dict(state, namespace="scientific",
                inputs=state["inputs"] + [{"dataset": d} for d in required if d not in present],
                backends={"embedding": _pinned_embedder(cfg).spec()},
                stages={**state["stages"], "judge": "done"},
                judge_backend=OpenAIChatVerifier("http://127.0.0.1:1", "Qwen/Qwen3-32B", revision=QWEN_REV).spec(),
                judge={"verdicts": {"duplicate": 3, "distinct": 5, "uncertain": 0, "unverified": 0}})
    full.update(overrides)
    return full


def test_release_requires_complete_verified_scientific_run(root, registry):
    cfg, _ = load_dedup_config()
    run = _engine(registry, root).open_run(resume=False, allow_missing_discovery=True)
    state = json.loads((run.path / "run.json").read_text())
    final, blockers = release_status(registry, cfg, state)
    assert not final and any("namespace" in b for b in blockers) and any("reasoning_gym" in b for b in blockers)
    assert any("has not completed" in b for b in blockers)
    assert release_status(registry, cfg, _complete(registry, cfg, state)) == (True, [])

    def blocked(match, **over):
        ok, why = release_status(registry, cfg, _complete(registry, cfg, state, **over))
        assert not ok and any(match in b for b in why), why

    blocked("--verifier none", judge_backend={"backend": "none"})
    blocked("uncertain", judge={"verdicts": {"duplicate": 1, "distinct": 1, "uncertain": 2, "unverified": 0}})
    blocked("unverified", judge={"verdicts": {"duplicate": 1, "distinct": 1, "uncertain": 0, "unverified": 4}})
    blocked("has not completed", stages={k: v for k, v in state["stages"].items() if k != "judge"})
    blocked("judge model revision", judge_backend=OpenAIChatVerifier("http://127.0.0.1:1", "Qwen/Qwen3-32B").spec())
    blocked("weights are not verified",
            backends={"embedding": OpenAIEmbeddingClient("http://x", "BAAI/bge-m3", revision="a" * 40).spec()})
    auto = cfg.model_copy(update={"verification": cfg.verification.model_copy(update={"semantic_auto_accept": 0.97})})
    ok, why = release_status(registry, auto, _complete(registry, auto, state))
    assert not ok and any("auto-accept" in b for b in why)
    # The backup dataset never substitutes for a missing selected dataset.
    no_bigmath = [i for i in _complete(registry, cfg, state)["inputs"] if i["dataset"] != "big_math_rl_verified"]
    blocked("big_math_rl_verified", inputs=no_bigmath + [{"dataset": "openmathreasoning"}])


def test_completeness_follows_the_experiment_registry(registry):
    required, problems = required_discovery_datasets(registry)
    assert problems == [] and set(required) == {d.id for d in registry.datasets.values() if d.role == "discovery"}
    # An approved replacement is a deliberate registry edit (here: Big-Math removed from every slot's candidates).
    edited = dataclasses.replace(registry, experiments={
        sid: slot.model_copy(update={"candidate_datasets": [d for d in slot.candidate_datasets
                                                            if d != "big_math_rl_verified"]})
        for sid, slot in registry.experiments.items()})
    assert "big_math_rl_verified" not in required_discovery_datasets(edited)[0]
    # Naming a non-discovery dataset in a slot is reported, never silently accepted.
    backup = dataclasses.replace(registry, experiments={
        **registry.experiments, "slot_07": registry.experiments["slot_07"].model_copy(
            update={"candidate_datasets": ["openmathreasoning"]})})
    assert any("openmathreasoning" in p for p in required_discovery_datasets(backup)[1])


def test_verifier_none_run_is_never_final(root, registry):
    engine = _engine(registry, root, verifier_choice="none")
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    state = engine.run(run)
    assert state["release"]["final"] is False
    assert any("--verifier none" in b for b in state["release"]["blockers"])
    man = json.loads((run.path / "cleaned" / "numinamath_1_5" / "manifest.json").read_text())
    assert man["release"] == "infrastructure_test" and man["provenance"]["judge"] == {"backend": "none"}


class _FailingVerifier(OpenAIChatVerifier):
    def verify(self, pairs):
        raise ConfigError("judge server unavailable")


def test_failed_verification_produces_no_outputs_and_resumes(root, registry, stub_server):
    engine = _engine(registry, root, verifier=_FailingVerifier(stub_server, "judge"))
    run = engine.open_run(resume=False, allow_missing_discovery=True)
    with pytest.raises(ConfigError, match="unavailable"):
        engine.run(run)
    state = json.loads((run.path / "run.json").read_text())
    assert "judge" not in state["stages"] and not (run.path / "cleaned").exists()
    assert any("has not completed" in b for b in release_status(registry, load_dedup_config()[0], state)[1])
    state = _engine(registry, root, verifier=OpenAIChatVerifier(stub_server, "judge")).run(run)
    assert state["stages"]["export"] == "done"


def test_changing_the_judge_invalidates_judge_dependent_results(root, registry, stub_server):
    emb = OpenAIEmbeddingClient(stub_server, "BAAI/bge-m3")
    run = _engine(registry, root, embedder=emb, verifier_choice="none").open_run(resume=False,
                                                                                allow_missing_discovery=True)
    first = _engine(registry, root, embedder=emb, verifier_choice="none").run(run)
    assert LEE_DISTINCT not in _cleaned(run.path, "deepmath_103k")  # policy: unjudged protected pair = duplicate
    judge = OpenAIChatVerifier(stub_server, "judge", revision=QWEN_REV)
    second = _engine(registry, root, embedder=emb, verifier=judge).run(run)
    assert second["release_id"] != first["release_id"] and len(second["invalidations"]) == 1
    assert list((run.path / "superseded").glob("*/cleaned/numinamath_1_5/manifest.json"))
    assert LEE_DISTINCT in _cleaned(run.path, "deepmath_103k")  # judged distinct
    calls = _Stub.chat_calls
    _engine(registry, root, embedder=emb, verifier=judge).run(run)  # same judge: cached verdicts, nothing re-asked
    assert _Stub.chat_calls == calls
    changed = OpenAIChatVerifier(stub_server, "judge", revision=QWEN_REV, max_tokens=16)  # decoding changed
    third = _engine(registry, root, embedder=emb, verifier=changed).run(run)
    assert third["judge_fp"] != second["judge_fp"] and _Stub.chat_calls > calls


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
    """embed -> stop; knn (no embedder load) -> stop; judge with a server started afterwards."""
    _CountingEmbedder.calls = 0
    e1 = _engine(registry, root, embedder=_CountingEmbedder(), stop_after="embed", verifier_choice=None)
    run = e1.open_run(resume=False, allow_missing_discovery=True)
    assert e1.run(run)["stages"].get("knn") is None and _CountingEmbedder.calls > 0
    calls = _CountingEmbedder.calls
    e2 = _engine(registry, root, embedder=_CountingEmbedder(), stop_after="knn", verifier_choice=None)
    assert e2.open_run(resume=True, allow_missing_discovery=True).run_id == run.run_id
    assert e2.run(run)["stages"]["knn"] == "done" and _CountingEmbedder.calls == calls  # nothing re-embedded
    with pytest.raises(ConfigError, match="explicit choice"):
        _engine(registry, root, embedder=_CountingEmbedder(), verifier_choice=None).run(run)
    verifier = OpenAIChatVerifier(stub_server, "judge", max_workers=2)
    state = _engine(registry, root, embedder=_CountingEmbedder(), verifier=verifier).run(run)
    assert state["stages"]["export"] == "done" and state["judge_backend"]["model"] == "judge"
    assert LEE_DISTINCT in _cleaned(run.path, "deepmath_103k")
