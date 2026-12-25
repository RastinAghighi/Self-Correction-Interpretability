"""TV-1-P3: the accepted reproductions of R1 to R4 with a researcher's launch in place of the owner's signature. The functions
are those of TV-1-P2.1 to P2.3, not copies; only the campaign underneath differs. OFFLINE / SYNTHETIC."""

from __future__ import annotations

import pytest

import test_tv_p21_reproductions as P21
import test_tv_p22_reproductions as P22
import test_tv_p23_reproductions as P23
from selfcorr.authorization.researcher import initialize_workspace, load_workspace
from selfcorr.contracts.execution_plan import ResearcherLaunch
from selfcorr.testing import tv_execution_world as W
from selfcorr.testing.tv_researcher_world import ResearcherCampaign
from selfcorr.validation.technical.campaign_ledger import CampaignRefused


@pytest.fixture(scope="module")
def base(needs_models, tmp_path_factory):
    return ResearcherCampaign(tmp_path_factory.mktemp("p3r"), dtype="float32")


class _Shared:
    @pytest.fixture
    def w(self, base, tmp_path):
        out = base.fresh(tmp_path)
        out.quote, out.resources = W.QUOTE, W.mini_resources(out, primary={"money_minor_units": 700, "gpu_seconds": 1800})
        return out


def _tests(module):
    return {k: staticmethod(v) for k, v in vars(module).items() if k.startswith("test_")}


TestR1R2 = type("TestR1R2", (_Shared,), _tests(P21))
TestR3 = type("TestR3", (_Shared,), _tests(P22))
TestR4 = type("TestR4", (), {**_tests(P23), "w": pytest.fixture(lambda self, base, tmp_path: P23.priced(base, tmp_path))})


@pytest.fixture
def w(base, tmp_path):
    return P23.priced(base, tmp_path)


def test_these_campaigns_are_launched_and_not_signed(w):
    _, authority = w.signed("main", [P23.A])
    assert isinstance(authority.approval, ResearcherLaunch) and authority.mode == "researcher_controlled"


@pytest.mark.parametrize("billed, admitted", [(606, True), (607, False)])
def test_exactly_700_cents_are_admitted_and_701_are_not(w, billed, admitted):
    """606 + 67 for the session + 27 for the shutdown are 700."""
    P23.on(w, "A", 0, billed)
    ledger = P23.opened(w)
    if admitted:
        P23.session(ledger)
    else:
        with pytest.raises(CampaignRefused, match="money_minor_units: 701"):
            P23.session(ledger)
    ledger.close()


def test_a_settlement_is_charged_once(w):
    ledger = P23.opened(w)
    key = P23.session(ledger)
    for _ in range(2):
        ledger.settle_overhead(key, gpu_seconds=30, money_minor_units=7, evidence="test")
        used = ledger.phase_use(w.resources.phase)[0]
        assert (used.gpu_seconds, used.money_minor_units) == (30, 7)
    ledger.close()


def test_the_same_place_cannot_start_a_second_history(w):
    P23.on(w, "A", 0, 650)
    with P23.opened(w):
        pass
    place = w.root / "researcher"
    with pytest.raises(Exception, match="never replaced"):
        initialize_workspace(place, "somebody else", purpose="synthetic_test")
    for p in (place / "accounting").glob("campaign-*"):          # the history disappears, the launch and its memory stay
        p.rename(place.parent / p.name)
    with pytest.raises(CampaignRefused):
        P23.opened(w)
    assert load_workspace(place).lost_campaign(w.campaign_id)


def test_the_managed_identity_and_a_launch_do_not_share_a_campaign(w):
    """The records of one governance put into the accounting of the other are refused, in both directions."""
    with P23.opened(w):
        pass
    _, managed = W.SyntheticCampaign.signed(w, "main", [P23.A, P23.B])
    source = next((w.root / "researcher" / "accounting").glob("campaign-*"))
    managed.trust().accounting_root.mkdir(exist_ok=True)
    source.rename(managed.trust().accounting_root / source.name)
    with pytest.raises(CampaignRefused):
        w.ledger(managed)
