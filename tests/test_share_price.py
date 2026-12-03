"""Unit tests for share-price residual builder."""

from __future__ import annotations

import pandas as pd

from src.models.share_price import BLANK_NOTIONAL_MINUTES, compute_share_price


def _toy_mid_gw() -> pd.DataFrame:
    # Two MIDs play; one blanks. Active rates 0.1 and 0.2 → mu=0.15.
    return pd.DataFrame(
        {
            "season": ["2025-26"] * 3,
            "element": [1, 2, 3],
            "name": ["A", "B", "C"],
            "team": ["X", "Y", "Z"],
            "position": ["MID"] * 3,
            "gw": [1, 1, 1],
            "minutes": [90.0, 45.0, 0.0],
            "total_points": [9.0, 9.0, 0.0],
        }
    )


def test_active_contrib_and_blank_penalty():
    out = compute_share_price(_toy_mid_gw())
    mu = 0.15
    a = out.set_index("element").loc[1]
    b = out.set_index("element").loc[2]
    c = out.set_index("element").loc[3]
    assert abs(float(a["rate"]) - 0.1) < 1e-12
    assert abs(float(b["rate"]) - 0.2) < 1e-12
    assert float(c["rate"]) == 0.0
    assert abs(float(a["contrib"]) - (0.1 - mu) * 90.0) < 1e-9
    assert abs(float(b["contrib"]) - (0.2 - mu) * 45.0) < 1e-9
    assert abs(float(c["contrib"]) - (-BLANK_NOTIONAL_MINUTES * mu)) < 1e-9


def test_active_rate_residuals_mean_zero():
    """μ is the unweighted mean of active rates, so mean(r−μ)≈0; contrib×minutes need not sum to 0."""
    out = compute_share_price(_toy_mid_gw())
    active = out[out["minutes"] > 0]
    assert abs(float((active["rate"] - active["mu_pos"]).mean())) < 1e-12


def test_season_cumsum_and_blank_pulls_price_down():
    rows = pd.DataFrame(
        {
            "season": ["2025-26"] * 4,
            "element": [1, 1, 2, 2],
            "name": ["A", "A", "B", "B"],
            "team": ["X", "X", "Y", "Y"],
            "position": ["MID"] * 4,
            "gw": [1, 2, 1, 2],
            "minutes": [90.0, 0.0, 90.0, 90.0],
            "total_points": [9.0, 0.0, 9.0, 9.0],
        }
    )
    out = compute_share_price(rows).sort_values(["element", "gw"])
    a2 = out[(out["element"] == 1) & (out["gw"] == 2)].iloc[0]
    assert float(a2["price"]) < float(out[(out["element"] == 1) & (out["gw"] == 1)].iloc[0]["price"])
    assert float(a2["contrib"]) < 0.0
