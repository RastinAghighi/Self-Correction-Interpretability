"""TV-I1 independent oracle, checkpoint rules and sampler (small hand-written cases)."""

from __future__ import annotations

from importlib.util import find_spec

import pytest

if find_spec("torch"):  # tests that use it ask for needs_torch or needs_models
    import torch

from selfcorr.errors import SafetyGateError
from selfcorr.testing.capture_fixtures import requests, run_session, tiny
from selfcorr.validation.technical import reference as R

EOS = 9


def facts(*rows, cap=6):
    return [R.SequenceFacts(f"s{i}", tuple(p), tuple(e), cap) for i, (p, e) in enumerate(rows)]


def test_the_oracle_shares_no_code_with_production_capture_or_storage():
    import re
    from pathlib import Path

    from selfcorr.validation.technical import numerics as N

    for module in (R, N):
        text = Path(module.__file__).read_text(encoding="utf-8")
        assert not re.search(r"import .*(activations|alignment)|from \S*(activations|alignment|generation\.(engine|sampling))", text)


def test_the_oracle_by_hand():
    f = facts(([1, 2], [3, 4, 5]), ([1], [EOS]), ([1, 2, 3], [4, 5, 6, EOS]), cap=8)
    w = R.expected_forwards(f)
    assert [(e.width, e.cache_length_before, len(e.rows), e.kept_rows) for e in w] == \
        [(3, 0, 3, None), (1, 3, 2, (0, 2)), (1, 4, 2, (0, 1)), (1, 5, 1, (1,))]
    assert [(r.sequence_id, r.column_start) for r in w[0].rows] == [("s0", 1), ("s1", 2), ("s2", 0)]
    assert w[1].rows[1] == R.ExpectedRow("s2", 1, 0, 3, (4,)) and w[3].rows[0] == R.ExpectedRow("s2", 0, 0, 5, (6,))
    assert R.expected_coordinates(f, 1) == {("s0", 0): [2, 3], ("s1", 0): [], ("s2", 0): [3, 4, 5]}
    assert R.compaction_events(f)["s2"] == {"before_removal": [-1, 1], "after_removal": [0, 2],
                                            "next_after_removal": [1, 3], "row_change": [0, 2]}


def test_oracle_boundaries():
    one = facts(([1, 2], [7]), cap=1)                  # single emission: nothing generated was processed
    assert one[0].processed_generated == 0 and len(R.expected_forwards(one)) == 1
    assert not R.termination_problems(one, [EOS])
    assert R.termination_problems(facts(([1], [3, EOS, 4])), [EOS])          # work after the end of a sequence
    assert R.termination_problems(facts(([1], [3, 4])), [EOS])               # stopped without a reason
    assert R.termination_problems(facts(([1], [])), [EOS])


@pytest.mark.usefixtures("needs_models")
def test_identical_prompts_keep_their_own_identity():
    model, tok = tiny()
    reqs = requests([[5, 6, 7]] * 3, cap=4)
    with R.ForwardRecorder(model) as rec:
        run = run_session(model, tok, reqs, eos=[263])
    f = [R.SequenceFacts(o.sequence_id, tuple(o.prompt_token_ids), tuple(o.generated_token_ids), 4) for o in run.outcomes]
    assert R.check_execution(rec.forwards, f, eos_ids=[263], num_layers=4) == []
    assert len({x.emitted_ids for x in f}) == 3        # own generators
    swapped = [f[1], f[0], f[2]]
    assert any("input tokens" in p for p in R.check_execution(rec.forwards, swapped, eos_ids=[263], num_layers=4))
    assert not any(b._forward_hooks for b in model.model.layers) and not model._forward_pre_hooks


@pytest.mark.usefixtures("needs_models")
def test_hidden_states_never_replace_the_raw_last_block(monkeypatch):
    model, _ = tiny()
    assert R.hidden_state_problems(model, [5, 6, 7, 8]) == []
    monkeypatch.setattr(model.model.norm, "forward", lambda x: x)            # raw output would now pass for normalized
    assert any("equals raw block 3" in p for p in R.hidden_state_problems(model, [5, 6, 7, 8]))


@pytest.mark.usefixtures("needs_models")
def test_references_run_on_offline_fixtures_only():
    model, _ = tiny()
    model.config._name_or_path = "some/pretrained-model"
    with pytest.raises(SafetyGateError, match="pretrained name"):
        R.cache_free_state(model, [1, 2])
    assert R.CacheFreeState({}, None).origin == "technical_reference_never_an_original"


def test_checkpoint_rule():
    kw = dict(cap=2048, seed=3, sequence_id="a")
    full = R.select_checkpoints(2047, **kw)
    index = [c["index"] for c in full["selected"]]
    fixed = {0, 1, 2, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2046}
    assert fixed < set(index) and len(index) == len(fixed) + 4 and not full["unreached"]
    assert R.select_checkpoints(2047, **kw) == full
    assert R.select_checkpoints(2047, **{**kw, "sequence_id": "b"}) != full
    short = R.select_checkpoints(3, events={"after_removal": [1, 900], "block_transition": [-1, 2]}, **kw)
    assert short["selected"] == [{"index": 0, "reasons": ["early"]}, {"index": 1, "reasons": ["after_removal", "early"]},
                                 {"index": 2, "reasons": ["block_transition", "early", "last_processed"]}]
    assert {"index": 900, "reason": "after_removal"} in short["unreached"]
    assert {"index": 1023, "reason": "geometric"} in short["unreached"]
    nothing = R.select_checkpoints(0, cap=1, seed=3, sequence_id="a")
    assert nothing == {"selected": [], "unreached": []}


@pytest.mark.usefixtures("needs_torch")
def test_the_nucleus_is_the_smallest_sufficient_set():
    p = torch.tensor([0.1, 0.5, 0.15, 0.25], dtype=torch.float64)
    kept = lambda top_p: torch.isfinite(R.nucleus_scores(torch.log(p), temperature=1.0, top_p=top_p)).tolist()  # noqa: E731
    assert kept(0.4) == [False, True, False, False] and kept(0.6) == [False, True, False, True]
    assert kept(0.95) == [True] * 4 and kept(1e-9) == [False, True, False, False]
