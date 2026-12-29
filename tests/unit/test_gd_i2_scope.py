"""GD-I2: the active inventory from existing evidence (IA1-IA13). The evidence here is invented and has the form of the accepted one."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from selfcorr.data.store import atomic_write_json, sha256_file
from selfcorr.dedup.v0 import scope as S
from selfcorr.errors import SafetyGateError, SchemaError
from selfcorr.storage.ids import content_digest

A, FILE = "numinamath_1_5", "data/a.parquet"
E1, E2, C6 = "E1_reference_with_gaps", "E2_reference_is_an_option_letter", "C6_missing_attachment"
sha = lambda x: hashlib.sha256(str(x).encode()).hexdigest()  # noqa: E731


class World:
    """20 active rows (0-19), 3 deferred, 2 retired, 4 protected of two sources. Rows 0-2 are excluded (2: quarantined), 2-7 carry diagnostic codes."""

    codes = {2: [E1], 3: [E1], 4: [E2, C6], 5: [C6], 6: ["C1_other"], 7: [E2]}

    def __init__(self, root: Path):
        self.char, self.screen = root / "c", root / "s"
        self.char.mkdir()
        self.screen.mkdir()
        rows = [(A, 0, "train", FILE, f"{FILE}#{i}", None, f"prob_a{i:02d}", sha(f"q{i}"), sha(f"n{i}"), sha(f"t{i}"), "eligible", 50) for i in range(20)]
        rows.append((A, 0, "train", FILE, f"{FILE}#20", None, "prob_a20", sha("p0"), sha("np0"), sha("tp0"), "eligible", 50))                 # the text of a protected question
        rows.append((A, 0, "train", FILE, f"{FILE}#21", None, "prob_a21", sha("q21"), sha("n21"), sha("t21"), "rejected", 50))
        rows += [("deepmath_103k", 0, "train", "d", f"d#{i}", None, f"prob_d{i}", sha(f"q{i + 9}"), sha(f"n{i + 9}"), sha(f"t{i + 9}"), "eligible", 50) for i in range(3)]
        rows += [("deepscaler_difficulty", 0, "train", "e", f"e#{i}", None, f"prob_e{i}", sha(f"x{i}"), sha(f"x{i}"), sha(f"x{i}"), "eligible", 50) for i in range(2)]
        rows += [("gsm8k", 1, "test", "g", f"g#{i}", None, f"prob_g{i}", sha(f"p{i}"), sha(f"np{i}"), sha(f"tp{i}"), "excluded", 50) for i in range(3)]
        rows += [("lemma", 1, "train", "l", "l#0", None, "prob_l0", sha("p2"), sha("np2"), sha("tl0"), "excluded", 50)]                       # the same text in two protected sources
        self.rows = rows
        self.frame = [r for r in rows if r[0] == A and r[6] <= "prob_a19"]
        self.write_characterization()
        self.write_screening()

    def write_characterization(self) -> None:
        (self.char / "work.sqlite").unlink(missing_ok=True)
        with closing(sqlite3.connect(self.char / "work.sqlite")) as db:
            db.execute("CREATE TABLE rec (ds TEXT, prot INT, split TEXT, file TEXT, loc TEXT, bad TEXT, id TEXT, q TEXT, n TEXT, t TEXT, d TEXT, tok INT)")
            db.executemany("INSERT INTO rec VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", self.rows)
            db.commit()
        self.accepted = S.evidence_rows_sha256(self.char / "work.sqlite")
        count = {}
        for r in self.rows:
            count[r[0]] = count.get(r[0], 0) + 1
        self.report = {"identity": {"implementation_sha256": "1" * 64}, "evidence": "synthetic_fixture", "reconciled": True, "completeness": {"protected_inventory": {"complete": True}},
                       "sources": {k: {"kind": "protected" if k in ("gsm8k", "lemma") else "discovery", "revision": sha(k)[:40], "rows": n} for k, n in count.items()}}
        self.report["result_sha256"] = content_digest(self.report)
        atomic_write_json(self.char / "report.json", self.report)
        self.count = count

    def write_screening(self, excluded=(0, 1, 2)) -> None:
        by = {int(r[6][6:]): r for r in self.frame}
        ids = S.ids_digest(r[6] for r in self.frame)
        same = {"source": A, "candidate_frame_size": len(self.frame), "candidate_frame_record_ids_sha256": ids, "characterization_result_sha256": self.report["result_sha256"],
                "audit_worksheet_sha256": "2" * 64, "characterization_implementation_sha256": "1" * 64}
        rev = self.report["sources"][A]["revision"]
        entry = lambda i: {**same, "revision": rev, "record_id": by[i][6], "locator": by[i][4], "question_sha256": by[i][7], "collection": "olympiads"}  # noqa: E731
        n, d = S.write_jsonl(self.screen / "v0_generation_exclusions.jsonl", ({**entry(i), "reasons": [{"code": "x", "origin": "researcher_quarantine" if i == 2 else "screen"}]} for i in excluded))
        _, g = S.write_jsonl(self.screen / "v0_diagnostic_only.jsonl", ({**entry(i), "suspicions": [{"code": c} for c in cs], "also_proposed_for_exclusion": i in excluded} for i, cs in self.codes.items()))
        gone = {by[i][6] for i in excluded}
        left = [r[6] for r in self.frame if r[6] not in gone]
        atomic_write_json(self.screen / "v0_generation_exclusions.json", {**same, "revision": rev, "entries": n, "entries_sha256": d, "excluded_record_ids_sha256": S.ids_digest(gone),
                                                                          "remaining": len(left), "remaining_record_ids_sha256": S.ids_digest(left)})
        self.anchors = {**{k: v for k, v in same.items() if k.startswith(("characterization", "audit"))}, "frame_records": len(self.frame), "frame_record_ids_sha256": ids,
                        "exclusions_header_sha256": sha256_file(self.screen / "v0_generation_exclusions.json"), "exclusions_sha256": d, "exclusions": n, "remaining_record_ids_sha256": S.ids_digest(left),
                        "diagnostics_sha256": g}

    def scope(self, **over) -> S.V0Scope:
        return S.V0Scope.model_validate({
            "schema_version": 1, "scope_id": "v0-discovery-universe-1-test", "evidence_status": "synthetic_fixture", "active_source": A, "collections": ["olympiads"], "deferred": {"deepmath_103k": "later"},
            "retired": {"deepscaler_difficulty": "no"}, "protected": ["gsm8k", "lemma"], "historical_rows": self.count, "excluded_diagnostic_codes": [E1, E2, C6], "evidence": {"characterization_rows_sha256": self.accepted, **self.anchors},
            "expected_active": {"minimum": 13, "maximum": 13}, **over})

    def collections(self, wanted):
        for name, rows in wanted.items():
            for r in rows:
                yield f"{name}#{r}", "olympiads"

    def run(self, out: Path, scope=None, collections=None, **kw) -> dict:
        return S.reconcile(scope or self.scope(), self.char, self.screen, collections or self.collections, out, **kw)


@pytest.fixture
def world(tmp_path):
    return World(tmp_path)


def test_the_union_is_counted_by_record_and_overlaps_once(world, tmp_path):
    h = world.run(tmp_path / "i")
    d = h["derivation"]
    # by hand: 20 in the frame, 3 excluded, of 5 records with a policy code one is excluded already, one has two codes -> 4 more
    assert (d["candidate_frame"], d["excluded_by_screening"], d["remaining"], d["quarantined_by_researcher"], d["union_of_codes"], d["active"]) == (20, 3, 17, 1, 4, 13)
    assert d["codes"] == {E1: {"listed": 2, "retained_before": 1}, E2: {"listed": 2, "retained_before": 2}, C6: {"listed": 2, "retained_before": 2}} and d["records_with_several_codes"] == 1
    inv = S.Inventory(tmp_path / "i")
    active = {r["id"] for r in inv.rows("active.jsonl")}
    assert active == {f"prob_a{i:02d}" for i in (6, *range(8, 20))}                 # the record with another diagnostic code stays
    assert h["active"]["by_collection"] == {"olympiads": 13} and h["active"]["by_file"] == {FILE: 13} and h["historical"]["rows"] == len(world.rows)
    assert {k: v["state"] for k, v in h["historical"]["sources"].items()} == {A: "active_source", "deepmath_103k": "deferred", "deepscaler_difficulty": "retired_from_active_v0", "gsm8k": "protected", "lemma": "protected"}


def test_protected_memberships_are_kept_and_archived_overlaps_recorded(world, tmp_path):
    h = world.run(tmp_path / "i")
    inv = S.Inventory(tmp_path / "i")
    prot = list(inv.rows("protected.jsonl"))
    assert len(prot) == 4 and [r["n"] for r in prot].count(sha("np2")) == 2 and len({r["t"] for r in prot}) == 4      # the same text, two memberships, two contexts
    links = list(inv.rows("archived_overlap.jsonl"))
    assert {(x["archived"], x["in_scope_first"]) for x in links if x["kind"] == "identical_question"} == {("prob_d0", "prob_a09"), ("prob_d1", "prob_a10"), ("prob_d2", "prob_a11"), ("prob_a20", "prob_g0")}
    assert any("archived" in x for x in h["limits"])


def test_repetition_gives_the_same_identity_and_nothing_is_overwritten(world, tmp_path):
    a = world.run(tmp_path / "i")
    assert world.run(tmp_path / "j", expect=a["inventory_sha256"]) == a
    with pytest.raises(SafetyGateError, match="never overwritten"):
        world.run(tmp_path / "i")
    with pytest.raises(SchemaError, match="another inventory than the approved"):
        world.run(tmp_path / "k", expect="0" * 64)
    assert not (tmp_path / "k" / "inventory.json").exists()


@pytest.mark.parametrize("name", ["v0_generation_exclusions.json", "v0_generation_exclusions.jsonl", "v0_diagnostic_only.jsonl"])
def test_missing_and_edited_screening_evidence_is_refused(world, tmp_path, name):
    f = world.screen / name
    data = f.read_bytes()
    f.write_bytes(data.replace(b"olympiads", b"olympiadz", 1) if b"olympiads" in data else data + b" ")
    with pytest.raises(SchemaError, match="not the approved file"):
        world.run(tmp_path / "i")
    f.unlink()
    with pytest.raises(SchemaError, match="is missing"):
        world.run(tmp_path / "j")


def test_a_quarantined_record_cannot_come_back(world, tmp_path):
    approved = world.scope()
    world.write_screening(excluded=(0, 1))                                          # consistent files that no longer name the quarantined record
    with pytest.raises(SchemaError, match="not the approved file"):
        world.run(tmp_path / "i", approved)
    # even with the new files anchored, the approved remaining population does not fit
    e = {**approved.evidence.model_dump(), **world.anchors, "remaining_record_ids_sha256": approved.evidence.remaining_record_ids_sha256}
    with pytest.raises(SchemaError, match="another remaining population"):
        world.run(tmp_path / "i", world.scope(evidence=e))


@pytest.mark.parametrize("change, text", [
    ({"expected_active": {"minimum": 14, "maximum": 20}}, "outside the expected range"), ({"expected_active": {"minimum": 1, "maximum": 12}}, "outside the expected range"),
    ({"excluded_diagnostic_codes": [E1, "Z9_unknown"]}, "no entry for"), ({"collections": ["cn_k12"]}, "outside the scope")])
def test_a_wrong_union_or_scope_is_refused(world, tmp_path, change, text):
    with pytest.raises(SchemaError, match=text):
        world.run(tmp_path / "i", world.scope(**change))


def test_wrong_identities_of_source_frame_and_characterization(world, tmp_path):
    good = world.scope().model_dump(mode="json")
    for change, text in (({"evidence": {**good["evidence"], "characterization_result_sha256": "3" * 64}}, "another characterization"),
                         ({"evidence": {**good["evidence"], "characterization_implementation_sha256": "3" * 64}}, "another implementation"),
                         ({"evidence": {**good["evidence"], "frame_record_ids_sha256": "3" * 64}}, "candidate_frame_record_ids_sha256"),
                         ({"historical_rows": {**good["historical_rows"], "gsm8k": 2}}, "row counts")):
        with pytest.raises(SchemaError, match=text):
            world.run(tmp_path / "i", S.V0Scope.model_validate({**good, **change}))
    world.rows[0] = (*world.rows[0][:7], sha("another question"), *world.rows[0][8:])       # the same record ids, another question
    world.write_characterization()
    world.anchors["characterization_result_sha256"] = world.report["result_sha256"]
    with pytest.raises(SchemaError):
        world.run(tmp_path / "i")


def test_edited_report_missing_database_and_lost_protected_source(world, tmp_path):
    text = (world.char / "report.json").read_text(encoding="utf-8")
    (world.char / "report.json").write_text(text.replace('"reconciled": true', '"reconciled": false'), encoding="utf-8")
    with pytest.raises(SchemaError, match="changed after it was written"):
        world.run(tmp_path / "i")
    (world.char / "report.json").write_text(text, encoding="utf-8")
    (world.char / "work.sqlite").rename(world.char / "other")
    with pytest.raises(SchemaError, match="work.sqlite is missing"):
        world.run(tmp_path / "i")
    (world.char / "other").rename(world.char / "work.sqlite")
    with closing(sqlite3.connect(world.char / "work.sqlite")) as db:
        db.execute("DELETE FROM rec WHERE id = 'prob_l0'")
        db.commit()
    with pytest.raises(SchemaError, match="rows of work.sqlite are not the accepted ones"):
        world.run(tmp_path / "i")
    accepted = {**world.scope().evidence.model_dump(), "characterization_rows_sha256": S.evidence_rows_sha256(world.char / "work.sqlite")}
    with pytest.raises(SchemaError, match="other sources than the scope"):          # also if somebody had accepted the smaller file
        world.run(tmp_path / "i", world.scope(evidence=accepted))


@pytest.mark.parametrize("change", ("t = 'x' WHERE id = 'prob_a10'", "n = 'x' WHERE id = 'prob_g1'", "d = 'rejected' WHERE id = 'prob_d1'", "split = 'x' WHERE id = 'prob_l0'"))
def test_any_edited_row_of_the_characterization_is_refused(world, tmp_path, change):
    with closing(sqlite3.connect(world.char / "work.sqlite")) as db:
        db.execute(f"UPDATE rec SET {change}")
        db.commit()
    with pytest.raises(SchemaError, match="rows of work.sqlite are not the accepted ones"):
        world.run(tmp_path / "i")


def test_an_incomplete_protected_inventory_is_refused(world, tmp_path):
    r = {k: v for k, v in world.report.items() if k != "result_sha256"}
    r["completeness"] = {"protected_inventory": {"complete": False}}
    world.report = {**r, "result_sha256": content_digest(r)}
    atomic_write_json(world.char / "report.json", world.report)
    world.write_screening()                                                          # everything else fits the new report
    with pytest.raises(SchemaError, match="protected inventory is incomplete"):
        world.run(tmp_path / "i")


def test_the_collection_of_every_record_has_to_be_known(world, tmp_path):
    with pytest.raises(SchemaError, match="could not be read"):
        world.run(tmp_path / "i", collections=lambda wanted: [])


@pytest.mark.parametrize("name", S.FILES)
def test_a_written_inventory_is_checked_on_every_read(world, tmp_path, name):
    world.run(tmp_path / "i")
    f = tmp_path / "i" / name
    lines = f.read_bytes().splitlines(keepends=True)
    f.write_bytes(b"".join(lines[1:]))
    with pytest.raises(SchemaError, match="missing or was changed"):
        S.Inventory(tmp_path / "i")
    f.write_bytes(b"".join(lines))
    h = json.loads((tmp_path / "i" / "inventory.json").read_text(encoding="utf-8"))
    h["active"]["records"] += 1
    atomic_write_json(tmp_path / "i" / "inventory.json", h)
    with pytest.raises(SchemaError, match="header was changed"):
        S.Inventory(tmp_path / "i")


def test_the_approved_scope_names_the_accepted_evidence(repo_root):
    s, digest = S.load_scope(repo_root / "configs" / "dedup" / "v0_scope.yaml")
    assert not s.synthetic and (s.active_source, list(s.deferred), list(s.retired)) == (A, ["deepmath_103k"], ["deepscaler_difficulty"])
    assert set(s.collections) == {"cn_k12", "olympiads", "aops_forum", "cn_contest", "amc_aime", "inequalities", "olympiads_ref", "number_theory"}
    assert sum(s.historical_rows.values()) == 1_142_472 and sum(s.historical_rows[p] for p in s.protected) == 102_927 and len(s.protected) == 6
    e = s.evidence
    assert e.frame_records - e.exclusions == 124_936 and (s.expected_active.minimum, s.expected_active.maximum) == (124_936 - 232 - 638 - 99, 124_936 - 638)
    assert set(s.excluded_diagnostic_codes) == {E1, E2, C6} and len(digest) == 64
    from selfcorr.dedup import characterize

    assert characterize.implementation_sha256() == e.characterization_implementation_sha256          # GD-I2 changed no file that the accepted evidence depends on


@pytest.mark.parametrize("change", [{"deferred": {"gsm8k": "x"}}, {"historical_rows": {A: 1}}, {"collections": ["olympiads", "olympiads"]}, {"expected_active": {"minimum": 3, "maximum": 2}}])
def test_an_inconsistent_scope_is_no_scope(world, change):
    with pytest.raises(ValueError):
        world.scope(**change)
