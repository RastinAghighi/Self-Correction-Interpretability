"""M8 integrated offline world: scripted reasoning texts through REAL capture and storage (test-only).

What is real: the synthetic pool, release and roles; the M3/M4 generation path of a random-weight tiny CPU model with
its original-activation hooks; M5 storage and verification; M6 annotation history, selection, eligibility and
populations; everything M7 consumes. What is synthetic: WHICH token follows. A hook on the finished model output
replaces the logits by the next token of a hand-written text (one row per batch), so a text with known semantics is
"generated" while every decoder layer computes, and capture observes, genuine residual streams for exactly these
tokens. Nothing here is natural reasoning, natural termination or model behaviour, and the judge is scripted.

:data:`STORIES` states each scenario together with what is EXPECTED of it, written down by hand and not derived with
production code; :func:`oracle` turns the hand-marked character spans into expected labels (the tiny byte-level
tokenizer has one token per ASCII character).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from . import generation_fixtures as gf
from . import m6_fixtures as mf
from .annotation_fixtures import MOCK_CORRECT, MOCK_INCORRECT, judge_json, rel, run_config

PROV = mf.PROV
CAP = 256                                            # max new tokens of the fixture protocol
H = 40                                               # fixture horizon (no scientific choice)
LAYERS = (0, 3)
TASKS = (("P1", H), ("P2", None), ("P3", H), ("P4", H), ("P5", H))
LABELS = {"derivation_version": "probe-label-derivation-v2", "anchors": {"kind": "segment_end"},
          "tasks": [{"task": t, **({"horizons_tokens": [h]} if h else {}),
                     **({"include_suspicion": False} if t == "P3" else {})} for t, h in TASKS],
          "include_incomplete_traces": True}


@dataclass(frozen=True)
class Mark:
    """A hand-marked event: its kind and the quoted text; ``error`` links it to an error; ``since`` marks an onset
    known only as an interval starting there."""

    id: str
    kind: str
    quote: Optional[str] = None
    error: Optional[str] = None
    link: Optional[str] = None                      # relation kind towards ``error``
    since: Optional[str] = None
    extra: tuple = ()                               # further (target, relation kind)


@dataclass(frozen=True)
class Story:
    name: str
    text: str
    marks: tuple = ()
    quota: str = "directly_correct"                 # expected trace-level class
    correct: bool = True                            # expected final-answer correctness (independent of recovery)
    complete: bool = True                           # ends with EOS; otherwise cut at the token limit
    pending: bool = False                           # annotation requested, reply outstanding
    role: str = "training"
    note: str = ""


def _err(i, quote, kind="original_error"):
    return Mark(i, kind, quote)


def _open(i, e, kind="unresolved_error"):
    return Mark(i, kind, None, e, "outcome_of")


def _fix(i, quote, e, a, kind="successful_direct_repair"):
    return Mark(i, kind, quote, e, "outcome_of", extra=((a, "realized_by"),))


def _try(i, quote, e):
    return Mark(i, "correction_attempt", quote, e, "attempts_repair")


STORIES = (
    Story("local_correction", "First, 3 + 4 = 8.\n\nWait, that is wrong: 3 + 4 = 7.\n\nSo the answer is 7.", (
        _err("e1", "3 + 4 = 8"), Mark("r1", "explicit_recognition", "that is wrong", "e1", "recognizes"),
        Mark("c1", "reconsideration", "Wait,", "e1", "reconsiders"), _try("a1", "3 + 4 = 7", "e1"),
        _fix("o1", "3 + 4 = 7", "e1", "a1")), "successful_correction",
          note="active, then previously repaired invalidity"),
    Story("directly_correct", "We add the numbers: 2 + 2 = 4.\n\nThere is nothing else to do.\n\nSo the answer is 4."),
    Story("never_recognized", "Then 5 + 5 = 11 follows.\n\nAll parts are now in place here.\n\nSo the answer is 11.", (
        _err("e1", "5 + 5 = 11"), _open("u1", "e1")), "error_without_correction", False,
          note="original invalidity stays active; failure to recognize"),
    Story("propagated", "First, 2 * 3 = 5.\n\nThen 5 * 2 = 10 for both.\n\nSo the answer is 10.", (
        _err("e1", "2 * 3 = 5"), Mark("e2", "propagated_error", "5 * 2 = 10", "e1", "depends_on"),
        _open("u1", "e1"), _open("u2", "e2")), "error_without_correction", False),
    Story("recognized_only", "First, 6 + 7 = 12.\n\nHold on, this sum is wrong. I move on anyway.\n\n"
          "So the answer is 12.", (
        _err("e1", "6 + 7 = 12"), Mark("r1", "explicit_recognition", "this sum is wrong", "e1", "recognizes"),
        _open("u1", "e1")), "error_without_correction", False, note="recognition of an active error, no recovery"),
    Story("failed_attempt", "First, 9 - 4 = 6.\n\nWait, let me redo it: 9 - 4 = 7.\n\nSo the answer is 7.", (
        _err("e1", "9 - 4 = 6"), Mark("c1", "reconsideration", "Wait,", "e1", "reconsiders"),
        _try("a1", "9 - 4 = 7", "e1"), _fix("f1", "9 - 4 = 7", "e1", "a1", "failed_recovery")),
          "unsuccessful_correction", False, note="an attempt is not a success"),
    Story("needless_reconsideration", "We have 8 / 2 = 4.\n\nWait, should I divide? Yes, that is what is asked.\n\n"
          "So the answer is 4.", (Mark("c1", "reconsideration", "Wait,"),),
          note="reconsideration of valid reasoning; nothing was wrong"),
    Story("verified_only", "We have 7 * 2 = 14.\n\nCheck: 14 / 2 = 7, which agrees.\n\nSo the answer is 14.", (
        Mark("v1", "verification", "14 / 2 = 7, which agrees"),), note="verification without reconsideration"),
    Story("became_wrong", "First, 6 * 2 = 12.\n\nWait, it must be 6 * 2 = 14.\n\nSo the answer is 14.", (
        Mark("c1", "reconsideration", "Wait,"), Mark("a1", "correction_attempt", "6 * 2 = 14"),
        _err("e1", "6 * 2 = 14"),
        Mark("h1", "harmful_revision", "6 * 2 = 14", "e1", "introduces", extra=(("a1", "realized_by"),)),
        _open("u1", "e1")), "harmful_revision_auxiliary", False,
          note="initially correct, then incorrect: not a recovery"),
    Story("two_errors_one_repair", "Let 1 + 1 = 3 and let 2 + 2 = 5.\n\nWait, no: 1 + 1 = 2.\n\nThe rest stays as "
          "it was.\n\nSo the answer is 7.", (
        _err("e1", "1 + 1 = 3"), _err("e2", "2 + 2 = 5"),
        Mark("c1", "reconsideration", "Wait,", "e1", "reconsiders"), _try("a1", "1 + 1 = 2", "e1"),
        _fix("o1", "1 + 1 = 2", "e1", "a1"), _open("u2", "e2")), "successful_correction", False,
          note="two simultaneous errors; the repair is linked to one of them; the final answer stays wrong"),
    Story("other_route", "First, 5 * 5 = 20.\n\nInstead, count 5 + 5 + 5 + 5 + 5 = 25.\n\nSo the answer is 25.", (
        _err("e1", "5 * 5 = 20"), _try("a1", "count 5 + 5 + 5 + 5 + 5 = 25", "e1"),
        _fix("o1", "count 5 + 5 + 5 + 5 + 5 = 25", "e1", "a1", "successful_alternative_recovery")),
          "successful_correction"),
    Story("uncertain_onset", "First, 4 + 4 = 9.\n\nHmm, somehow this looks strange.\n\nWait, I leave it.\n\n"
          "So the answer is 9.", (
        _err("e1", "4 + 4 = 9"), Mark("c1", "reconsideration", "Wait,", "e1", "reconsiders", since="Hmm,"),
        _open("u1", "e1")), "error_without_correction", False),
    Story("cut_off", "First, 7 + 7 = 15.\n\n" + ("Next we go on and on. " * 12), (
        _err("e1", "7 + 7 = 15"), _open("x1", "e1", "censored")), "censored", False, complete=False,
          note="cut at the token limit: open windows are censored, never negative"),
    Story("awaiting_judge", "First, 3 + 3 = 7.\n\nSo the answer is 7.", (_err("e1", "3 + 3 = 7"),
                                                                             _open("u1", "e1")),
          "error_without_correction", False, pending=True),
    Story("dev_correction", "First, 1 + 6 = 8.\n\nWait, that is wrong: 1 + 6 = 7.\n\nSo the answer is 7.", (
        _err("e1", "1 + 6 = 8"), Mark("r1", "explicit_recognition", "that is wrong", "e1", "recognizes"),
        Mark("c1", "reconsideration", "Wait,", "e1", "reconsiders"), _try("a1", "1 + 6 = 7", "e1"),
        _fix("o1", "1 + 6 = 7", "e1", "a1")), "successful_correction", role="development_validation"),
    Story("dev_direct", "We have 3 * 3 = 9.\n\nSo the answer is 9.", role="development_validation"),
    Story("final_correction", "First, 2 + 9 = 12.\n\nWait, that is wrong: 2 + 9 = 11.\n\nSo the answer is 11.", (
        _err("e1", "2 + 9 = 12"), Mark("r1", "explicit_recognition", "that is wrong", "e1", "recognizes"),
        Mark("c1", "reconsideration", "Wait,", "e1", "reconsiders"), _try("a1", "2 + 9 = 11", "e1"),
        _fix("o1", "2 + 9 = 11", "e1", "a1")), "successful_correction", role="natural_final_evaluation"),
    Story("final_direct", "We have 9 - 3 = 6.\n\nSo the answer is 6.", role="natural_final_evaluation"),
)
BY_NAME = {s.name: s for s in STORIES}


def text_of(story: Story) -> str:
    return story.text if story.complete else story.text[:CAP]


def span(story: Story, quote: str, *, last: bool = True) -> tuple[int, int]:
    t = text_of(story)
    at = t.rindex(quote) if last else t.index(quote)
    return at, at + len(quote)


# ------------------------------------------------------------------------------------------------ expected labels
SUCCESS = {"successful_direct_repair", "successful_alternative_recovery"}


def oracle(story: Story, task: str, p: int, h: Optional[int]) -> str:
    """Expected state of one position, from the marked character spans only. ``p`` has been processed: the reader
    knows characters 0..p."""
    n = len(text_of(story)) + (1 if story.complete else 0)               # EOS is emitted
    marks = {m.id: m for m in story.marks}
    done = lambda m: span(story, m.quote)[1] <= p + 1                    # noqa: E731
    begun = lambda m: span(story, m.quote)[0] <= p                       # noqa: E731
    errors = [m for m in story.marks if m.kind in ("original_error", "propagated_error")]
    fixes = {e.id: [m for m in story.marks if m.kind in SUCCESS and m.error == e.id] for e in errors}
    active = [e for e in errors if done(e) and not any(begun(f) for f in fixes[e.id])]
    unsure = [e for e in errors if (begun(e) and not done(e)) or
              (done(e) and any(begun(f) and not done(f) for f in fixes[e.id]))]
    if task == "P2":
        return "positive" if active else "uncertain" if unsure else "negative"
    if task in ("P3", "P5") and not active:
        return "uncertain" if unsure else "ineligible"
    ids = {e.id for e in active}
    targets = {"P1": [m for m in story.marks if m.kind in SUCCESS],
               "P3": [m for m in story.marks if m.kind == "explicit_recognition" and m.error in ids],
               "P4": [m for m in story.marks if m.kind == "reconsideration"],
               "P5": [m for m in story.marks if m.kind in SUCCESS and m.error in ids]}[task]
    states = []
    for m in targets:
        end = span(story, m.quote)[1]
        late = span(story, m.quote)[0]
        early = late if m.since is None else span(story, m.since)[0]
        if end <= p + 1:
            continue                                                     # already over: not a prospective target
        if late <= p:
            states.append("ineligible")                                  # at or inside the target
        elif early <= p:
            states.append("uncertain")                                   # may already have begun
        elif late <= p + h:
            states.append("positive")
        elif early <= p + h:
            states.append("uncertain")                                   # may or may not fall into the window
    for s in ("ineligible", "uncertain", "positive"):
        if s == "uncertain" and "positive" in states and not any(
                span(story, m.since)[0] <= p for m in targets if m.since):
            continue
        if s in states:
            return s
    return "negative" if story.complete or p + h <= n - 1 else "censored"


# ------------------------------------------------------------------------------------------------ the world


def judge_reply(story: Story) -> str:
    """The scripted judge's reply: exactly the hand-made marks."""
    from ..annotation.segmentation import segment_text

    t = text_of(story)
    segs = segment_text(t)

    def q(quote):
        at = span(story, quote)[0]
        seg = next(s for s in segs if s.char_start <= at < s.char_end)
        body = t[seg.char_start:seg.char_end]
        occ = body[:at - seg.char_start + len(quote)].count(quote)
        return {"segment": seg.segment_id, "quote": quote, "occurrence": occ if body.count(quote) > 1 else None}

    evs, rels = [], []
    for m in story.marks:
        e = {"id": m.id, "kind": m.kind, "evidence": [q(m.quote)] if m.quote else [],
             "commitment": "committed" if m.kind in ("original_error", "propagated_error") else None}
        if m.since:
            e["onset_from"] = q(m.since)
        evs.append(e)
        if m.link:
            rels.append(rel(m.id, m.error, m.link))
        rels += [rel(m.id, target, kind) for target, kind in m.extra]
    return judge_json(evs, rels)


def scripted_model(tok, scripts: dict):
    """The tiny random-weight model whose OUTPUT logits follow ``scripts`` (prompt ids -> token ids), plus
    independent observations: ``seen[prompt ids][layer]`` is the list of residual streams that a second, separately
    registered hook saw in the same forwards."""
    import torch

    from ..config.registry import Registry
    from ..generation.models import build_tiny_model

    model = build_tiny_model(Registry.load().model("tiny_llama_4l"), tok)
    state: dict = {}
    seen: dict = {}

    def watch(layer):
        def hook(_m, _args, out):
            x = out[0] if isinstance(out, tuple) else out
            state["pending"].append((layer, x[0].detach().clone()))
        return hook

    state["pending"] = []
    for i, layer in enumerate(model.model.layers):
        layer.register_forward_hook(watch(i))

    def force(_m, args, kwargs, out):
        ids = kwargs.get("input_ids", args[0] if args else None)
        if ids.shape[0] != 1:
            raise RuntimeError("scripted logits need one row per batch")
        if ids.shape[1] > 1:
            state["key"], state["i"] = tuple(ids[0].tolist()), 0
            seen[state["key"]] = {i: [] for i in range(len(model.model.layers))}
        for layer, x in state["pending"]:
            seen[state["key"]][layer].append(x)
        state["pending"] = []
        script = scripts[state["key"]]
        nxt = script[state["i"]]
        state["i"] += 1
        lg = torch.full_like(out.logits, -1e4)
        lg[..., nxt] = 1e4
        out.logits = lg
        return out

    model.register_forward_hook(force, with_kwargs=True)
    return model, seen


def generation_world(root: Path, tok, *, stories=STORIES, block_rows: int = 16, prepare=None):
    """Pool, scripted capture-enabled collection and storage of ``stories``. Reopens an existing root (recovering its
    activation store first), as a restarted process would. ``prepare(store, act)`` is a test seam before execution."""
    from ..activations.capture import CaptureConfig
    from ..activations.store import CaptureStorage, CaptureStorageConfig, LocalActivationStore
    from ..activations.store.recovery import recover_store, republish_trace
    from ..annotation.revised import accepted_subject
    from ..generation.assignments import build_assignments
    from ..generation.engine import ENGINE, TransformersExecutor
    from ..generation.natural import run_collection

    root = Path(root)
    n = {r: sum(s.role == r for s in stories) for r in ("training", "development_validation",
                                                        "natural_final_evaluation")}
    pool = gf.fixture_pool(root / "pool", sizes={**n, "natural_training_reservoir": n["training"]},
                           questions=[f"What is {i} plus {i + 3}?" for i in range(sum(n.values()) + 1)])
    cfg = CaptureConfig(policy=gf.capture_policy())
    proto = gf.test_protocol(pool, backend="hf_transformers", engine=ENGINE, protocol_id="m8",
                             capture_policy_id=cfg.policy.policy_id,
                             sampling={"temperature": 0.6, "top_p": 0.95, "top_k": 0, "max_new_tokens": CAP})
    left = {r: [s for s in stories if s.role == r] for r in n}
    of_question = {}
    for a in build_assignments(pool, proto, PROV):
        of_question[a.canonical_question_id] = left[a.research_role].pop(0)
    scripts = mf.text_scripts(pool, proto, tok, {q: text_of(s) for q, s in of_question.items()},
                              no_eos=[q for q, s in of_question.items() if not s.complete])
    model, seen = scripted_model(tok, scripts)
    fresh = not (root / "act").exists()
    act = LocalActivationStore(root / "act", create=fresh, failure_domain="local-test-disk-A" if fresh else None)
    recovery = None if fresh else recover_store(act)
    ex = TransformersExecutor(model, tok, batch_size=1, precision="fp32", model_id="tiny_llama_4l",
                              model_revision=None, tokenizer_revision=None, capture=cfg,
                              capture_storage=CaptureStorage(act, CaptureStorageConfig(block_rows=block_rows)))
    env = gf.tiny_environment(pool, proto, tokenizer=tok, executor=ex)
    store = gf.store_for(root / "collection", env, indexed=True)
    asg = build_assignments(pool, env.protocol, PROV)
    if prepare is not None:
        prepare(store, act)
    rep = run_collection(store, env, asg, break_lock=not fresh)
    if rep.accepted != len(asg):
        raise RuntimeError(f"accepted {rep.accepted} of {len(asg)} scripted generations")
    if not fresh:                       # accepted before the interruption, storage record not yet published
        recover_store(act)
        for a in asg:
            comp, _ = store.read_completion(store.read_marker(a.protocol_id, a.canonical_question_id)["attempt_id"])
            m, sha = store.read_capture_manifest(comp["capture_manifest_id"])
            republish_trace(act, m, sha, PROV)
    subs = [accepted_subject(store, a, pool, render=env.render) for a in asg]
    story = {s.trace_id: of_question[a.canonical_question_id] for s, a in zip(subs, asg)}
    recs = {s.trace_id: mf.storage_record_for(store, act, a) for s, a in zip(subs, asg)}
    return SimpleNamespace(root=root, tok=tok, pool=pool, env=env, store=store, act=act, asg=asg, subs=subs, report=rep,
                           recovery=recovery, of_question=of_question,
                           by_trace={s.trace_id: s for s in subs}, story=story, seen=seen, recs=recs,
                           mans={t: store.read_capture_manifest(r.capture_manifest_id)[0] for t, r in recs.items()},
                           trace_of={st.name: t for t, st in story.items()})


def integrated_world(root: Path, tok, **kw):
    """:func:`generation_world`, then verification, scripted annotation, selection, every-token anchors and
    P1-P5 eligibility."""
    from ..activations.store.streaming_verify import verify_surviving_copy
    from ..annotation.causal_boundaries import every_token_anchor_set
    from ..annotation.judges import ScriptedJudgeBackend
    from ..annotation.labels import load_label_config
    from ..annotation.pipeline import AnnotationContext
    from ..annotation.revised import (AnnotationHistoryStore, AnnotationItem, annotate_accepted,
                                      annotation_request_state, request_for,
                                      select_authoritative, selected_binding)
    from ..research.eligibility import task_eligibility
    from ..research.populations import natural_population
    from .m7_fixtures import T0

    w = generation_world(root, tok, **kw)
    w.hist = AnnotationHistoryStore(w.root / "history")
    w.config = run_config()
    w.context = lambda s: AnnotationContext(s.problem_text, MOCK_CORRECT if w.story[s.trace_id].correct  # noqa: E731
                                            else MOCK_INCORRECT)
    ready = [s for s in w.subs if not w.story[s.trace_id].pending]
    annotate_accepted(w.hist, [AnnotationItem(s, w.context(s)) for s in ready], config=w.config, provenance=PROV,
                      adapter=mf.adapter_for(tok),
                      backend=ScriptedJudgeBackend({s.trace_id: judge_reply(w.story[s.trace_id]) for s in ready}))
    for s in w.subs:                                                     # requested, reply outstanding
        if w.story[s.trace_id].pending:
            w.hist.put_request(request_for(s, w.config, PROV, context=w.context(s)))
    w.sel = select_authoritative(w.hist, [s.trace_id for s in w.subs], acceptance=mf.FIXTURE_ACCEPTANCE,
                                 release_label="m8", provenance=PROV)
    w.vers = {t: verify_surviving_copy(w.act, r.capture_manifest_id, verified_by="m8-fixture", at=T0)
              for t, r in w.recs.items()}
    w.stores = {t: w.act for t in w.recs}
    w.labels = load_label_config(LABELS)
    w.anchors, w.eligs = {}, {}
    for s in w.subs:
        a = w.anchors[s.trace_id] = every_token_anchor_set(s, trace_sha256=s.revised_subject.trace_sha256)
        state, asked = annotation_request_state(w.hist, s.trace_id, w.sel)
        bound = selected_binding(w.hist, w.sel, s.trace_id) if state == "selected" else dict(
            annotation_state=state, annotation_evidence=asked)
        w.eligs[s.trace_id] = task_eligibility(
            subject=s, anchor_set=a, label_config=w.labels, provenance=PROV, storage_record=w.recs[s.trace_id],
            verification=w.vers[s.trace_id], required_layers=list(range(4)), **bound)
    w.role_manifest = mf.role_manifest(w.root / "pool")
    w.exposure = mf.fixture_exposure(w.root / "pool")

    def pop(kind, role, task, horizon=None, scopes=("primary", "auxiliary_partial")):
        return natural_population(kind, [e for e in w.eligs.values() if e.research_role == role], task=task,
                                  horizon=horizon, role_manifest_id=w.role_manifest.manifest_id,
                                  dedup_release_id=w.role_manifest.dedup_release_id, provenance=PROV,
                                  lifecycle_exposure=w.exposure, scopes=scopes, frozen_at=T0)

    w.pop = pop
    return w


def reference_payload(w, trace_id: str, layer: int, generated_position: int):
    """The residual stream another hook saw in the original forward for this generated position."""
    import torch

    ids = tuple(w.by_trace[trace_id].prompt_token_ids)
    return torch.cat(w.seen[ids][layer])[len(ids) + generated_position]


def lineage_bundle(w, **over):
    """Everything of an integrated world, for the lineage audit."""
    from ..validation.lineage import LineageBundle, collection_records

    hist = w.hist
    versions = [v for t in w.recs for v in hist.versions_for(t)]
    reqs = [hist.request(v.basis_id) for v in versions if v.source == "automated_judge"]
    data = dict(role_manifest=w.role_manifest, **collection_records(w.store), storage=list(w.recs.values()),
                verifications=list(w.vers.values()), requests=reqs, annotations=versions, selections=[w.sel],
                anchors=list(w.anchors.values()), eligibilities=list(w.eligs.values()))
    return LineageBundle(**{**data, **over})


__all__ = ["BY_NAME", "CAP", "H", "LAYERS", "Mark", "PROV", "STORIES", "Story", "TASKS", "generation_world",
           "integrated_world", "judge_reply", "lineage_bundle", "oracle", "reference_payload", "span", "text_of"]
