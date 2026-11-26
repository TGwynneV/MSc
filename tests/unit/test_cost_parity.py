"""H2-parity analysis: prediction to 32 layers, the validation checks and the bf16 ratios."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from daimonion.evaluation.cost_parity import (
    analyse_parity,
    combos,
    linearity_error,
    per_item_times,
    predict_full_depth,
)

pytestmark = pytest.mark.unit

IDS = [f"i{k}" for k in range(40)]


def test_prediction_is_exact_on_a_straight_line() -> None:
    assert predict_full_depth([8, 16, 24], [1.0 + 0.5 * 8, 1.0 + 0.5 * 16, 1.0 + 0.5 * 24]) == (
        pytest.approx(1.0 + 0.5 * 32)
    )


def test_combos_skip_endogenous_depths_below_the_probe_layer() -> None:
    endo = combos("endogenous", probe_layer=14)
    assert {c.depth for c in endo if c.arm == "N"} == {16, 24}
    assert {c.depth for c in endo if c.arm == "J"} == {8, 16, 24}
    assert len(combos("exogenous")) == 12


def _rows(pair: str, arm: str, variant: str, precision: str, per_layer: float, base: float,
          noise: float = 0.0) -> list[dict[str, object]]:  # fmt: skip
    rng = np.random.default_rng(0)
    out = []
    for repeat in range(3):
        for depth in (8, 16, 24):
            for k, i in enumerate(IDS):
                seconds = (base + per_layer * depth) * (1 + k / 100) + rng.normal(0, noise)
                out.append({"pair": pair, "arm": arm, "variant": variant, "precision": precision,
                            "depth": depth, "repeat": repeat, "pass": 0, "example_id": i,
                            "seconds": seconds})  # fmt: skip
    return out


def _blocks(pair: str, arm: str, variant: str, precision: str, per_layer: float) -> list[dict]:
    return [
        {"pair": pair, "arm": arm, "variant": variant, "precision": precision, "depth": d,
         "repeat": r, "net_energy_per_item_j": per_layer * d, "flagged": False}
        for r in range(3) for d in (8, 16, 24)
    ]  # fmt: skip


def _exogenous() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = (
        _rows("exogenous", "E", "full", "bf16", 0.001, 0.01)
        + _rows("exogenous", "E", "full", "w8", 0.002, 0.01)
        + _rows("exogenous", "J", "judge", "bf16", 0.05, 0.1)
        + _rows("exogenous", "J", "judge", "w8", 0.25, 0.1)
    )
    blocks = _blocks("exogenous", "E", "full", "bf16", 0.5) + _blocks(
        "exogenous", "J", "judge", "bf16", 10.0
    )
    # H2's measured 32-layer w8 times: exactly what the w8 lines predict.
    h2 = pd.DataFrame(
        [{"pair": "exogenous", "arm": "E", "variant": "full", "repeat": 0, "example_id": i,
          "seconds": (0.01 + 0.002 * 32) * (1 + k / 100)} for k, i in enumerate(IDS)]
        + [{"pair": "exogenous", "arm": "J", "variant": "judge", "repeat": 0, "example_id": i,
            "seconds": (0.1 + 0.25 * 32) * (1 + k / 100)} for k, i in enumerate(IDS)]
    )  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(blocks), h2


def test_exogenous_bf16_ratio_validation_and_w8_penalty() -> None:
    items, blocks, h2 = _exogenous()
    out = analyse_parity(items, blocks, h2, {"exogenous": dict.fromkeys(IDS, 200)}, n_boot=200)
    ex = out["exogenous"]
    assert ex["validation"]["passed"] is True
    assert ex["validation"]["probe_w8_vs_h2_median_rel_error"] == pytest.approx(0.0, abs=1e-9)
    expected = (0.01 + 0.001 * 32) / (0.1 + 0.05 * 32)
    assert ex["probe"]["latency_ratio_bf16"]["estimate"] == pytest.approx(expected, rel=1e-6)
    assert ex["probe"]["energy_ratio_bf16"]["mean"] == pytest.approx(0.05)
    assert ex["w8_penalty"]["J@L24"] == pytest.approx((0.1 + 0.25 * 24) / (0.1 + 0.05 * 24))
    assert ex["primary_test"]["cheaper"] is True
    assert ex["primary_test"]["claim_allowed"] is True


def test_a_prediction_far_from_h2_blocks_the_claim() -> None:
    items, blocks, h2 = _exogenous()
    h2.loc[h2["arm"] == "J", "seconds"] *= 1.5  # w8 prediction now 33% off the measured time
    out = analyse_parity(items, blocks, h2, {"exogenous": dict.fromkeys(IDS, 200)}, n_boot=200)
    assert out["exogenous"]["validation"]["passed"] is False
    assert out["exogenous"]["primary_test"]["claim_allowed"] is False


def test_linearity_error_detects_a_curve() -> None:
    rows = _rows("p", "J", "judge", "bf16", 0.05, 0.1)
    times = per_item_times(pd.DataFrame(rows))
    assert linearity_error(times, "J", "judge", "bf16") == pytest.approx(0.0, abs=1e-9)
    curved = pd.DataFrame(rows)
    curved.loc[curved["depth"] == 16, "seconds"] *= 0.8
    assert linearity_error(per_item_times(curved), "J", "judge", "bf16") > 0.05


def test_endogenous_cost_is_probed_minus_plain_and_flagged_blocks_are_refused() -> None:
    rows = []
    for variant, extra in (("plain", 0.0), ("probed", 0.001)):
        for r in _rows("endogenous", "N", variant, "bf16", 0.01, 0.05):
            if r["depth"] != 8:
                r["seconds"] = float(r["seconds"]) + extra
                rows.append(r)
    rows += _rows("endogenous", "J", "judge", "bf16", 0.05, 0.1)
    rows += _rows("endogenous", "J", "judge", "w8", 0.25, 0.1)
    blocks = pd.DataFrame(
        [b for b in _blocks("endogenous", "N", "plain", "bf16", 1.0) if b["depth"] != 8]
        + [{**b, "net_energy_per_item_j": b["net_energy_per_item_j"] + 0.2}
           for b in _blocks("endogenous", "N", "probed", "bf16", 1.0) if b["depth"] != 8]
        + _blocks("endogenous", "J", "judge", "bf16", 10.0)
    )  # fmt: skip
    h2 = pd.DataFrame(
        [{"pair": "endogenous", "arm": "J", "variant": "judge", "repeat": 0, "example_id": i,
          "seconds": (0.1 + 0.25 * 32) * (1 + k / 100)} for k, i in enumerate(IDS)]
    )  # fmt: skip
    out = analyse_parity(pd.DataFrame(rows), blocks, h2, {"endogenous": dict.fromkeys(IDS, 140)},
                         n_boot=200)["endogenous"]  # fmt: skip
    assert out["probe"]["added_latency_p50_s"] == pytest.approx(0.001, abs=1e-9)
    assert out["probe"]["energy_ratio_bf16"]["mean"] == pytest.approx(0.2 / (10.0 * 32))
    blocks.loc[0, "flagged"] = True
    with pytest.raises(ValueError, match="busy"):
        analyse_parity(pd.DataFrame(rows), blocks, h2, {"endogenous": dict.fromkeys(IDS, 140)})
