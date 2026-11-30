"""Scripted headless-browser check of the offline annotation pages (Stage 5C verification).

This is **automated execution in a real browser engine** (Chrome/Edge ``--headless``) of scripted interactions:
programmatic text selection, button clicks, kind and relation edits, abstention, draft saving and export. The
exported file is then imported through the canonical Python path. It is **not** human usability testing and does
not replace the manual checklist in ``docs/HUMAN_ANNOTATION_GUIDE.md``. It needs a locally installed Chrome or Edge;
nothing is downloaded or installed.

Mechanics: the rendered page is copied with two injected scripts: a hook in ``<head>`` (captures ``alert`` and
downloads) and a scenario after the tool scripts. The browser runs with ``--virtual-time-budget`` and
``--dump-dom``, and the scenario writes its results into ``<pre id="harness-result">``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

HOOK = """<script>
window.__exports = []; window.__alerts = [];
window.alert = function (m) { window.__alerts.push(String(m)); };
URL.createObjectURL = function (b) { window.__lastBlob = b; return "blob:harness"; };
HTMLAnchorElement.prototype.click = function () {
  var name = this.download, b = window.__lastBlob;
  if (b) { b.text().then(function (t) { window.__exports.push({ name: name, text: t }); }); }
};
</script>"""

COMMON = """
const sleep = ms => new Promise(r => setTimeout(r, ms));
const R = { steps: [], alerts: [], exports: [] };
function step(name, ok, detail) { R.steps.push({ step: name, ok: !!ok, detail: detail === undefined ? "" : String(detail) }); }
function $(id) { return document.getElementById(id); }
function fire(el, type) { el.dispatchEvent(new Event(type, { bubbles: true })); }
function selectText(seg, quote, endSeg, endQuote) {
  function locate(segId, q, atEnd) {
    const el = document.querySelector('.segtext[data-seg="' + segId + '"]');
    const w = document.createTreeWalker(el, NodeFilter.SHOW_TEXT); let pos = 0, n;
    const target = el.textContent.indexOf(q) + (atEnd ? q.length : 0);
    while ((n = w.nextNode())) {
      if (target <= pos + n.textContent.length) { return [n, target - pos]; }
      pos += n.textContent.length;
    }
    throw new Error("quote not found: " + q);
  }
  const s = locate(seg, quote, false), e = locate(endSeg === undefined ? seg : endSeg, endQuote || quote, true);
  const r = document.createRange(); r.setStart(s[0], s[1]); r.setEnd(e[0], e[1]);
  const sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(r);
}
async function waitExports(n) { for (let i = 0; i < 100 && window.__exports.length < n; i++) { await sleep(100); } }
function errors() { return Array.from(document.querySelectorAll("#validation .errs li")).map(li => li.textContent); }
function finish() {
  R.alerts = window.__alerts; R.exports = window.__exports;
  const pre = document.createElement("pre"); pre.id = "harness-result"; pre.textContent = JSON.stringify(R);
  document.body.appendChild(pre);
}
"""

ANNOTATE_SCENARIO = COMMON + """
(async function () {
  try {
    await sleep(100);
    const t = DATA.tasks[0], segs = t.segments;
    const q = i => segs[i].text.trim().slice(0, 12);
    step("segments_rendered", document.querySelectorAll("#segments .segtext").length === segs.length, segs.length);
    step("blind_header", $("mode").textContent.indexOf("other annotations are hidden") >= 0, $("mode").textContent);
    $("newEv").click(); await sleep(20);
    step("event_created", document.querySelectorAll("#events .ev").length === 1 && !$("editor").hidden);
    $("edKind").value = "verification"; fire($("edKind"), "change"); await sleep(20);
    step("kind_edited", $("edCommit").disabled, "commitment disabled for behaviour kinds");
    selectText(0, q(0)); await sleep(50); $("addQuote").click(); await sleep(20);
    selectText(1, q(1)); await sleep(50); $("addQuote").click(); await sleep(20);
    step("two_noncontiguous_quotes", $("edQuotes").querySelectorAll(".row").length === 2);
    step("quotes_highlighted", document.querySelectorAll("#segments mark").length === 2);
    step("valid_after_quotes", errors().length === 0 && !$("export").disabled, errors().join(" | "));
    selectText(0, q(0), 1, q(1)); await sleep(50); $("addQuote").click(); await sleep(20);
    step("cross_segment_selection_refused", window.__alerts.length === 1 && $("edQuotes").querySelectorAll(".row").length === 2,
         window.__alerts.join(" | "));
    $("newEv").click(); await sleep(20);                       // e2: committed original_error (default)
    selectText(2, q(2)); await sleep(50); $("addQuote").click(); await sleep(20);
    step("missing_outcome_detected", errors().some(e => e.indexOf("needs an outcome") >= 0) && $("export").disabled,
         errors().join(" | "));
    $("newEv").click(); await sleep(20);                       // e3: unresolved outcome (no evidence)
    $("edKind").value = "unresolved_error"; fire($("edKind"), "change"); await sleep(20);
    $("edUnsure").checked = true; fire($("edUnsure"), "change"); await sleep(20);
    $("relSrc").value = "e3"; $("relKind").value = "outcome_of"; $("relTgt").value = "e2"; $("addRel").click(); await sleep(20);
    step("relation_added", $("rels").textContent.indexOf("e3 —outcome_of→ e2") >= 0, $("rels").textContent);
    step("valid_with_relation", errors().length === 0 && !$("export").disabled, errors().join(" | "));
    $("relSrc").value = "e2"; $("relKind").value = "recognizes"; $("relTgt").value = "e1"; $("addRel").click(); await sleep(20);
    step("impossible_relation_detected", errors().some(e => e.indexOf("impossible relation") >= 0), errors().join(" | "));
    Array.from($("rels").querySelectorAll("button")).pop().click(); await sleep(20);
    step("relation_removed", errors().length === 0, errors().join(" | "));
    $("abstain").checked = true; fire($("abstain"), "change"); await sleep(20);
    step("abstention_needs_reason", errors().some(e => e.indexOf("needs a reason") >= 0), errors().join(" | "));
    $("abstainReason").value = "demo reason"; fire($("abstainReason"), "input"); fire($("abstainReason"), "change"); await sleep(20);
    step("abstention_valid_with_reason", errors().length === 0, errors().join(" | "));
    $("abstain").checked = false; fire($("abstain"), "change"); await sleep(20);
    $("comments").value = "headless scripted check"; fire($("comments"), "input");
    $("saveDraft").click(); await sleep(20);
    let stored = null; try { stored = localStorage.getItem("annot-draft:" + DATA.participant_id + ":" + t.task_id); } catch (e) {}
    step("draft_saved", stored !== null && JSON.parse(stored).events.length === 3, $("saved").textContent);
    step("export_enabled_before_click", !$("export").disabled, errors().join(" | "));
    $("export").click(); await waitExports(1);
    step("response_exported", window.__exports.length === 1,
         "exports=" + window.__exports.length + " blob=" + !!window.__lastBlob);
  } catch (e) { R.steps.push({ step: "exception", ok: false, detail: String(e && e.stack || e) }); }
  finish();
})();
"""

RESUME_SCENARIO = COMMON + """
(async function () {
  try {
    await sleep(100);
    step("draft_resumed_events", document.querySelectorAll("#events .ev").length === 3,
         document.querySelectorAll("#events .ev").length);
    step("draft_resumed_comment", $("comments").value === "headless scripted check", $("comments").value);
    step("draft_resumed_relation", $("rels").textContent.indexOf("e3 —outcome_of→ e2") >= 0, $("rels").textContent);
  } catch (e) { R.steps.push({ step: "exception", ok: false, detail: String(e && e.stack || e) }); }
  finish();
})();
"""

ADJUDICATE_SCENARIO = COMMON + """
(async function () {
  try {
    await sleep(100);
    step("adjudication_mode", $("mode").textContent.indexOf("Adjudication") === 0, $("mode").textContent);
    step("submissions_shown", $("others").querySelectorAll("b").length === DATA.packet.submissions.length);
    const boxes = Array.from($("resolutions").children);
    step("disagreements_listed", boxes.length === DATA.packet.disagreements.length && boxes.length > 0, boxes.length);
    const adopt = DATA.packet.submissions[0].submission_id;
    for (const b of boxes) {
      const [dec, ad] = b.querySelectorAll("select"); const just = b.querySelectorAll("textarea")[0];
      dec.value = "adopt_one"; fire(dec, "change"); await sleep(10);
    }
    step("justification_required", errors().some(e => e.indexOf("justification required") >= 0), errors().join(" | "));
    for (const b of Array.from($("resolutions").children)) {
      const [dec, ad] = b.querySelectorAll("select"); const just = b.querySelectorAll("textarea")[0];
      ad.value = adopt; fire(ad, "change"); await sleep(10);
    }
    for (const b of Array.from($("resolutions").children)) {
      const just = b.querySelectorAll("textarea")[0];
      just.value = "scripted justification: the recheck value is still wrong"; fire(just, "input"); fire(just, "change"); await sleep(10);
    }
    step("resolutions_valid", errors().length === 0 && !$("export").disabled, errors().join(" | "));
    $("export").click(); await waitExports(1);
    step("adjudication_exported", window.__exports.length === 1, window.__exports.length);
  } catch (e) { R.steps.push({ step: "exception", ok: false, detail: String(e && e.stack || e) }); }
  finish();
})();
"""

BROWSER_CANDIDATES = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
)


def find_browser() -> Optional[str]:
    for name in ("chrome", "google-chrome", "chromium", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    return next((p for p in BROWSER_CANDIDATES if Path(p).exists()), None)


def run_scenario(page: Path, scenario: str, *, browser: Optional[str] = None, budget_ms: int = 20000,
                 profile_dir: Optional[Path] = None, harness_path: Optional[Path] = None) -> dict:
    """``profile_dir`` keeps browser storage between runs (draft resumption); ``harness_path`` fixes the page URL
    (local storage is per file URL)."""
    browser = browser or find_browser()
    if browser is None:
        raise FileNotFoundError("no Chrome or Edge installation found")
    html = Path(page).read_text(encoding="utf-8")
    html = html.replace("</head>", HOOK + "\n</head>", 1)
    idx = html.rindex("</body>")
    html = html[:idx] + "<script>" + scenario + "</script>\n" + html[idx:]
    with tempfile.TemporaryDirectory() as tmp:
        harness = Path(harness_path) if harness_path else Path(tmp) / "harness.html"
        harness.write_text(html, encoding="utf-8")
        profile = Path(profile_dir) if profile_dir else Path(tmp) / "profile"
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
               "--disable-extensions", f"--user-data-dir={profile}", "--allow-file-access-from-files",
               f"--virtual-time-budget={budget_ms}", "--dump-dom", harness.as_uri()]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=120)
    dom = res.stdout
    start = dom.find('<pre id="harness-result">')
    if start < 0:
        raise RuntimeError(f"no harness result in the dumped DOM (exit {res.returncode}): {res.stderr[-800:]}")
    import html as _html

    body = dom[start + len('<pre id="harness-result">'):dom.index("</pre>", start)]
    out = json.loads(_html.unescape(body))
    out["browser"] = Path(browser).name
    return out


def full_check(work_dir: Path, *, browser: Optional[str] = None) -> dict:
    """Demo assignment → scripted annotation in the browser → canonical import → independent P02 submission →
    adjudication page in the browser → adjudication import. Returns a summary; raises on any failure."""
    from datetime import datetime, timezone

    from ...contracts.common import RecordProvenance
    from .demo import build_demo
    from .operator import import_adjudication, import_response, render_adjudication, status
    from .tasks import task_id_for

    work_dir = Path(work_dir)
    prov = RecordProvenance(run_id="run_20261201T000000Z_00000000_000000", code_commit=None, code_dirty=None,
                            package_version="headless-check", config_digest=None, created_at=datetime.now(timezone.utc),
                            namespace="test", synthetic=True)
    demo = build_demo(work_dir / "demo", provenance=prov)
    d = demo["dir"]
    files = dict(traces=d / "traces.jsonl", external=d / "external.jsonl")
    summary: dict = {"browser": None, "annotate": None, "adjudicate": None}
    profile, harness = work_dir / "browser_profile", work_dir / "P01_harness.html"
    ann = run_scenario(demo["pages"]["P01"], ANNOTATE_SCENARIO, browser=browser, profile_dir=profile, harness_path=harness)
    resumed = run_scenario(demo["pages"]["P01"], RESUME_SCENARIO, browser=browser, profile_dir=profile, harness_path=harness)
    ann["steps"] += resumed["steps"]
    summary["browser"] = ann["browser"]
    summary["annotate"] = ann["steps"]
    bad = [s for s in ann["steps"] if not s["ok"]]
    if bad:
        raise AssertionError(f"annotation page scenario failed: {bad}")
    exported = json.loads(ann["exports"][0]["text"])
    resp_file = work_dir / "P01_response.json"
    resp_file.write_text(json.dumps(exported, ensure_ascii=False), encoding="utf-8")
    store = work_dir / "store"
    summary["p01_submission"] = import_response(d / "plan.json", resp_file, store, provenance=prov, **files)
    from ...contracts.human_validation import AssignmentPlan

    plan = AssignmentPlan.from_json((d / "plan.json").read_text(encoding="utf-8"))
    item = next(a.item_id for a in plan.assignments if task_id_for(a) == exported["task_id"])
    p02 = next(a for a in plan.for_participant("P02") if a.item_id == item)
    summary["p02_submission"] = import_response(d / "plan.json", demo["p02_responses"] / f"response_{task_id_for(p02)}.json",
                                                store, provenance=prov, **files)
    page = render_adjudication(d / "plan.json", item, store, "P03", work_dir / "adjudication.html",
                               problems=d / "problems.jsonl", **files)
    adj = run_scenario(page, ADJUDICATE_SCENARIO, browser=browser)
    summary["adjudicate"] = adj["steps"]
    bad = [s for s in adj["steps"] if not s["ok"]]
    if bad:
        raise AssertionError(f"adjudication page scenario failed: {bad}")
    adj_file = work_dir / "adjudication.json"
    adj_file.write_text(adj["exports"][0]["text"], encoding="utf-8")
    summary["adjudication"] = import_adjudication(d / "plan.json", adj_file, store, provenance=prov, **files)
    summary["status"] = [r for r in status(d / "plan.json", store) if r["item_id"] == item]
    summary["exported_events"] = [(e["id"], e["kind"], len(e["evidence"])) for e in exported["output"]["events"]]
    return summary


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Scripted headless-browser check of the annotation pages.")
    ap.add_argument("--work-dir", help="empty directory for the run (default: a temporary directory)")
    ap.add_argument("--browser", help="path to chrome.exe / msedge.exe")
    args = ap.parse_args(argv)
    if args.work_dir:
        print(json.dumps(full_check(Path(args.work_dir), browser=args.browser), indent=2))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            print(json.dumps(full_check(Path(tmp), browser=args.browser), indent=2))
    return 0
