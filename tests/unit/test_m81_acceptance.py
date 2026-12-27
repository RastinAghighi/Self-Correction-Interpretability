"""M8.1 C7.1: offline completion needs all twelve mandatory areas (D-353)."""

from __future__ import annotations

import pytest

from selfcorr.validation.acceptance import AREAS, AreaResult, SubCheck, offline_acceptance

ALL = [AreaResult(area=a, outcome="passed", summary="s", evidence=["tests"]) for a in AREAS]


def with_first(outcome):
    kw = {"evidence": ["e"]} if outcome in ("passed", "failed") else {}
    return [AreaResult(area=ALL[0].area, outcome=outcome, summary="why", **kw), *ALL[1:]]


def test_twelve_passed_areas_are_complete_and_authorize_nothing():
    r = offline_acceptance(ALL)
    assert len(AREAS) == 12 and r.offline_complete and not r.incomplete_areas and not r.authorizes_scientific_operation


@pytest.mark.parametrize("outcome", ["failed", "blocked", "deferred", "not_performed", "not_applicable"])
def test_any_other_outcome_of_one_area_is_incomplete_and_named(outcome):
    r = offline_acceptance(with_first(outcome))
    assert not r.offline_complete and any(ALL[0].area in x for x in map(str, r.incomplete_areas))


def test_one_passed_and_eleven_not_applicable_is_not_complete():
    r = offline_acceptance([ALL[0], *[AreaResult(area=a.area, outcome="not_applicable", summary="s") for a in ALL[1:]]])
    assert not r.offline_complete and len(r.incomplete_areas) == 11


def test_a_missing_area_is_not_performed_and_a_repeated_one_is_refused():
    assert offline_acceptance(ALL[1:]).incomplete_areas
    with pytest.raises(ValueError, match="twice"):
        offline_acceptance([*ALL, ALL[0]])


def test_a_subordinate_check_may_be_inapplicable_with_a_reason():
    sub = SubCheck(name="multi-GPU placement", outcome="not_applicable", reason="one device in the offline environment")
    ran = SubCheck(name="single-device placement", outcome="passed")
    first = AreaResult(area=ALL[0].area, outcome="passed", summary="s", evidence=["e"], checks=[ran, sub])
    r = offline_acceptance([first, *ALL[1:]])
    assert r.offline_complete
    with pytest.raises(ValueError):                   # nothing but inapplicable checks is no passed area
        AreaResult(area=ALL[0].area, outcome="passed", summary="s", evidence=["e"], checks=[sub])
    with pytest.raises(ValueError):                   # a passed area cannot contain a failed check
        AreaResult(area=ALL[0].area, outcome="passed", summary="s", evidence=["e"],
                   checks=[SubCheck(name="x", outcome="failed", reason="broken")])
