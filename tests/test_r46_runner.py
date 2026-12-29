"""R46: runner of the campaign "which plan settles the parameters" -- design, plans, rules, plumbing.

No test in this file estimates anything on a registered base setting. Decision rules are checked on
fabricated cells, the pipeline on pilot settings with shortened plans.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import re
import sys
from itertools import product
from math import comb, exp, fsum, log
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "docs" / "HYBRID_DESIGN_PROTOCOL.md"
IDS = [f"H{i}" for i in range(77, 84)]


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


dc = _load("hybrid_design_campaign")
hb, hc, hf, fc = dc.hb, dc.hc, dc.hf, dc.fc


# ------------------------------------------------------------------------------------- the design
def test_seeds_and_base_settings_are_new():
    old = (4520261228, 900050, fc.BASE_SEED, fc.PILOT_SEED, fc.hm.BASE_SEED, hc.BASE_SEED, 900060)
    drawn = [hc.draw_bases(s) for s in (dc.BASE_SEED, dc.PILOT_SEED, *old)]
    values = [b["k01"] * b["k10"] * b["bias_drift_var"] for group in drawn for b in group]
    assert len(set(values)) == len(values) == 9 * 64


def _frozen() -> str:
    text = PROTOCOL.read_text(encoding="utf-8")
    return text[: text.index("\n## Deviations")]


def test_protocol_and_runner_state_the_same_setting():
    bases = hc.draw_bases(dc.BASE_SEED)
    assert _load("verify_preregistration").r46_protocol_setting(PROTOCOL.read_text(encoding="utf-8")) == {
        "base_seed": dc.BASE_SEED,
        "bases": len(bases),
        "levels": [hc.LEVELS[k] for k in dc.LEVELS],
        "readings": dc.READINGS,
        "many": dc.MANY,
        "few": dc.FEW,
        "information": dc.INFORMATION,
        "cut": dc.CUT,
        "backaction": dc.KINDS["backaction"][1],
        "noise": dc.KINDS["noise"][1],
        "design_digest": hc.design_digest(bases),
    }


def test_protocol_lists_the_drawn_base_settings():
    rows = re.findall(r"^\| (\d+) \| (yes|no) \| (.+) \|\r?$", _frozen(), re.M)
    assert len(rows) == 64
    keys = ("k01", "k10", "prior_one", "bias_prior_var", "bias_drift_var", "bias_ar")
    for (index, anchored, rest), b in zip(rows, hc.draw_bases(dc.BASE_SEED), strict=True):
        cells = [x.strip() for x in rest.split("|")]
        assert int(index) == b["index"] and (anchored == "yes") is b["anchored"]
        assert [float(x) for x in cells[:6]] == [b[k] for k in keys]
        assert cells[6:] == [" ".join(x[0] for x in b["long_cycle"])]


def test_protocol_and_runner_state_the_same_rules():
    rows = re.findall(r"^\| (H\d+) \| (.+?) \| (.+?) \| ([^|]+) \|\r?$", _frozen(), re.M)
    assert [r[0] for r in rows] == IDS == sorted(dc.FORECAST)
    assert {r[0]: float(r[3]) for r in rows} == dc.FORECAST
    rule = {r[0]: r[2] for r in rows}
    assert rule["H77"].endswith(f"ends at most at {dc.NO_WORSE:g}")
    assert rule["H81"].endswith(f"ends at most at {dc.RATES_NO_WORSE:g}")
    assert rule["H83"].endswith(f"begins at least at {dc.NOISE_LOSS:g}")
    assert rule["H78"] == rule["H79"] == rule["H80"] == "the sign test counts"
    text = " ".join(_frozen().split())
    for phrase in (
        "Holm family at level 0.05",
        "at least 8 base settings",
        "need at least 30 values",
        f"at most {dc.RIGHT_MOST} of the 128 right laboratories",
        *(f"| `{a}` | `{c}`" for a, c in (("mixed", dc.MIXED), ("other", dc.OTHER), ("sharp", dc.SHARP))),
    ):
        assert phrase in text, phrase
    assert (dc.ALPHA, dc.LEVEL, fc.MIN_CLUSTERS, fc.MIN_BASES) == (0.05, 0.05, 8, 30)
    more = fsum(comb(128, k) * 0.05**k * 0.95 ** (128 - k) for k in range(dc.RIGHT_MOST + 1, 129))
    assert round(more, 3) == 0.002


# ------------------------------------------------------------------------------------- the plans
def test_the_cycles_are_all_words_up_to_rotation():
    cycles = dc.cycles()
    assert len(cycles) == 51  # (3**5 + 4 * 3) / 5
    turned = [w[i:] + w[:i] for w in cycles for i in range(5)]
    assert set(turned) == {"".join(w) for w in product("fpr", repeat=5)}
    assert {dc.MIXED, dc.OTHER, dc.SHARP} <= {w[i:] + w[:i] for w in cycles for i in range(5)}
    assert dc.plan_of("frppr") == ("fast", "reference", "precise", "precise", "reference") * 20


def _model():
    return hb.model_of(hc.cell_setting(hc.draw_bases(dc.PILOT_SEED)[0], 2))


def test_the_information_agrees_with_the_public_function(monkeypatch):
    """The same sessions the other way: the merged likelihood and its own slopes."""
    monkeypatch.setattr(dc, "INFORMATION", 60)
    model = _model()
    own = dc.information(model, "frppr", 1)
    other = hf.session_information(model, dc.plan_of("frppr"), sessions=60, seed=1)
    for j in range(5):
        assert own[j][j] == pytest.approx(other.information[j][j], rel=0.01)
    got = dc.variances(own)
    theirs = [other.std_error(n, 1) ** 2 for n in hf.FREE]
    assert got["all"] == pytest.approx(fsum(theirs) / 5, rel=0.01)
    assert got["rates"] == pytest.approx(max(theirs[j] for j in (0, 1, 4)), rel=0.01)


def test_a_cycle_without_information_is_never_chosen():
    """Reference readings alone say nothing about the bit."""
    assert dc.variances(dc.information(_model(), "rrrrr", 1)) == {"all": None, "rates": None}


def test_the_loss_counts_a_runaway_as_a_factor_of_twenty():
    errors = {"k01": 0.5, "k10": -20.0, "prior_one": 0.0, "bias_prior_var": 1.0, "bias_drift_var": 3.0}
    assert dc.loss(errors, dc.FREE) == pytest.approx((0.25 + 9 + 0 + 1 + 9) / 5)
    assert dc.loss(errors, dc.RATES) == pytest.approx((0.25 + 9 + 9) / 3)


def test_laboratories_differ_from_the_model_in_one_value():
    model = _model()
    own = hf.hybrid_parameters(model)
    assert dc.laboratory(model, "right") is model
    for kind in ("backaction", "noise"):
        name, factor = dc.KINDS[kind]
        theirs = hf.hybrid_parameters(dc.laboratory(model, kind))
        assert {n for n in own if own[n] != theirs[n]} == {name}
        assert theirs[name] == pytest.approx(factor * own[name])


# --------------------------------------------------------------------------------- decision rules
def _campaign(change=None) -> list[dict]:
    """Everything as predicted, with a little scatter between base settings."""
    size = {"mixed": 1.0, "other": 1.1, "sharp": 1.5, "random": 1.5, "chosen_all": 1.0, "chosen_rates": 1.2}
    rate = {"mixed": 1.0, "other": 1.5, "sharp": 0.8, "random": 1.8, "chosen_all": 1.2, "chosen_rates": 0.9}
    cells = []
    for b in range(64):
        for level in dc.LEVELS:
            wobble = 1.0 + 0.01 * (b % 7)
            fits = {
                f"{a}/{n}": {
                    "all": size[a] * wobble ** (a == "random") * 24 / n,
                    "rates": rate[a] * 24 / n,
                    "at_edge": [],
                    "converged": True,
                }
                for a in dc.ARMS
                for n in (dc.MANY, dc.FEW)
            }
            checks = {}
            if level == dc.LEVELS[b % 3]:
                checks = {
                    "right/mixed": 0.01 if b % 20 == 0 else 0.5,
                    "right/sharp": 0.5,
                    "backaction/mixed": 0.01 if b % 2 else 0.5,
                    "backaction/sharp": 0.5,
                    "noise/mixed": 0.01 if b % 8 else 0.5,
                    "noise/sharp": 0.01 if b % 16 else 0.5,
                }
            cells.append({"base": b, "level": level, "fits": fits, "checks": checks})
    for c in cells:
        if change:
            change(c)
    return cells


def _verdicts(cells) -> dict:
    return {hid: p["verdict"] for hid, p in dc.decide(cells)["predictions"].items()}


def _scale(key, what, factor):
    return lambda c: c["fits"][key].update({what: c["fits"][key][what] * factor})


def _says(key, p):
    return lambda c: c["checks"].update({key: p}) if c["checks"] else None


def test_a_campaign_as_predicted_confirms_everything():
    assert _verdicts(_campaign()) == dict.fromkeys(IDS, "CONFIRMED")


@pytest.mark.parametrize(
    ("hid", "change"),
    [
        ("H77", _scale("chosen_all/24", "all", 0.79)),
        ("H78", _scale("random/24", "all", 0.6)),
        ("H79", _scale("sharp/24", "all", 0.6)),
        ("H80", _scale("sharp/8", "rates", 1.4)),
        ("H81", _scale("chosen_rates/24", "rates", 0.73)),
        ("H82", _says("backaction/sharp", 0.01)),
        ("H83", lambda c: _says("noise/mixed", 0.5)(c) if c["base"] % 3 == 0 else None),
    ],
)
def test_every_prediction_can_fail_alone(hid, change):
    verdicts = _verdicts(_campaign(change))
    assert verdicts.pop(hid) == "REFUTED" and set(verdicts.values()) == {"CONFIRMED"}


def test_a_failed_control_voids_every_verdict():
    cells = _campaign()
    checked = [c for c in cells if c["checks"]]
    for k, c in enumerate(checked):
        c["checks"] |= {"right/mixed": 0.5, "right/sharp": 0.05 if k < dc.RIGHT_MOST else 0.0501}
    assert dc.decide(cells)["control"]["pass"]
    checked[-1]["checks"]["right/mixed"] = 0.05
    d = dc.decide(cells)
    assert d["control"]["rejected"] == dc.RIGHT_MOST + 1 and set(_verdicts(cells).values()) == {"VOID"}
    assert {p["verdict_without_control"] for p in d["predictions"].values()} == {"CONFIRMED"}
    assert set(_verdicts(_campaign(_scale("mixed/8", "all", 0.3))).values()) == {"VOID"}


def test_ratios_are_geometric_means_over_levels_and_base_settings():
    cells = [c for c in _campaign() if c["base"] < 2]
    for c, f in zip(cells, (1.0, 2.0, 4.0, 1.0, 1.0, 8.0), strict=True):
        c["fits"]["sharp/24"]["all"] = f * c["fits"]["mixed/24"]["all"]
    values = dc.log_ratios(cells, "all", 24, "sharp", "mixed")
    assert values == pytest.approx([log(2.0), log(2.0)])
    r = dc.ratio(cells, "all", 24, "sharp", "mixed")
    assert r["mean"] == pytest.approx(2.0) and not r["enough"]
    assert exp(fsum(values) / 2) == pytest.approx(r["mean"])


# --------------------------------------------------------------------------------------- the pipeline
@pytest.fixture(scope="module")
def small(tmp_path_factory):
    """Two pilot base settings with short sessions, once in one process and once from the journal."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dc, "MANY", 4)
        mp.setattr(dc, "FEW", 2)
        mp.setattr(dc, "INFORMATION", 6)
        mp.setattr(dc, "READINGS", 20)
        mp.setattr(dc, "SIGN_TESTS", {h: (w, 4 if n == 24 else 2, a, b) for h, (w, n, a, b) in dc.SIGN_TESTS.items()})
        folder = tmp_path_factory.mktemp("r46")
        bases = hc.draw_bases(dc.PILOT_SEED)[:2]
        one = dc.run(dc.PILOT_SEED, bases, folder / "a.journal", 1)
        again = dc.run(dc.PILOT_SEED, bases, folder / "a.journal", 2)
    return one, again


def test_the_small_campaign_is_complete_and_restartable(small):
    one, again = small
    assert one["cells"] == again["cells"] and one["predictions"] == again["predictions"]
    assert len(one["cells"]) == 6 and json.dumps(one, allow_nan=False) and one["status"].startswith("exploration")
    for c in one["cells"]:
        assert set(c["fits"]) == {f"{a}/{n}" for a in dc.ARMS for n in (4, 2)}
        assert len(c["checks"]) == (6 if c["level"] == dc.LEVELS[c["base"] % 3] else 0)
        for what in ("all", "rates"):
            best = c["information"][c["plans"][f"chosen_{what}"]][what]
            assert best == min(v[what] for v in c["information"].values() if v[what] is not None)


# --------------------------------------------------------------------------------------- the exploration
def _explored() -> dict:
    return json.loads((ROOT / "docs" / "HYBRID_DESIGN_EXPLORATION.json").read_text(encoding="utf-8"))


def test_no_registered_base_setting_was_explored():
    r = _explored()
    assert r["setting"]["base_seed"] == dc.PILOT_SEED != dc.BASE_SEED and not r["provenance"]["dirty"]
    assert r["setting"]["bases"] == hc.draw_bases(dc.PILOT_SEED)[: dc.EXPLORE_BASES]


def _same(new, old) -> None:
    """Equal up to the last digits: another math library rounds ``log`` and ``exp`` differently."""
    if isinstance(old, dict):
        assert set(new) == set(old)
        for key in old:
            _same(new[key], old[key])
    elif isinstance(old, float):
        assert new == pytest.approx(old, rel=1e-9, abs=1e-12)
    else:
        assert new == old


def test_protocol_quotes_the_exploration_as_stored():
    r, text = _explored(), _frozen()
    _same(dc.describe(copy.deepcopy(r["cells"])), r["reported"])
    for arm in dc.ARMS[1:]:
        q = [r["reported"]["losses"][f"{arm}/{n}"]["against_mixed"][w] for n in (24, 8) for w in ("all", "rates")]
        cells = " | ".join(f"{x['mean']:.2f} ({x['low']:.2f} to {x['high']:.2f})" for x in q)
        assert f"| `{arm}` | {cells} |" in text
    n = r["reported"]["rejected"]
    said = ", ".join(
        f"{label} {n[f'{k}/mixed']} and {n[f'{k}/sharp']}"
        for k, label in (("right", "right"), ("backaction", "back-action"), ("noise", "noise"))
    )
    assert said in text
