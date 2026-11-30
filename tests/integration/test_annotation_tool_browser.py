"""Opt-in (``pytest -m browser``): scripted headless run of the annotation and adjudication pages in a locally
installed Chrome or Edge, followed by canonical imports. Automated browser execution, not usability testing."""

from __future__ import annotations

import pytest

from selfcorr.annotation.human.headless_check import find_browser, full_check

pytestmark = pytest.mark.browser


@pytest.mark.skipif(find_browser() is None, reason="no local Chrome/Edge")
def test_annotation_pages_in_a_headless_browser(tmp_path):
    out = full_check(tmp_path)
    steps = out["annotate"] + out["adjudicate"]
    assert all(s["ok"] for s in steps), [s for s in steps if not s["ok"]]
    assert {"draft_resumed_events", "cross_segment_selection_refused", "impossible_relation_detected"} <= {s["step"] for s in steps}
    assert out["adjudication"].endswith("resolved") and out["status"][0]["ready_for_adjudication"]
