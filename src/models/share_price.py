"""Position-relative share-price series from rate residuals × minutes.

Locked definition (share-price residual track):
  - rate ``r = total_points / minutes`` when minutes > 0, else ``r = 0``
  - ``mu_pos`` = (sum of position points that GW) / (sum of position minutes that GW)
    i.e. the minutes-weighted / pooled rate — not the unweighted mean of player rates
  - contrib = ``(r - mu_pos) * minutes`` when minutes > 0
    (= ``total_points - mu_pos * minutes``); active contribs sum to 0 within GW×position
  - blank (minutes == 0): contrib = ``-90 * mu_pos`` (notional full match at rate 0)
  - price = season cumulative sum of contrib (resets each season)

DGW rows are summed to one player-GW before the rate is formed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
PROCESSED = ROOT / "data" / "processed"
PLOTS = ROOT / "data" / "plots"

POS_MAP = {"GK": "GKP", "GKP": "GKP", "DEF": "DEF", "MID": "MID", "FWD": "FWD"}
BLANK_NOTIONAL_MINUTES = 90.0


def load_player_gw(season: str) -> pd.DataFrame:
    """Load Vaastav merged_gw and collapse DGW fixtures to one row per player-GW."""
    stem = season.replace("-", "_")
    path = CACHE / f"merged_gw_{stem}.csv"
    raw = pd.read_csv(path)
    gw = pd.to_numeric(raw.get("GW", raw.get("round")), errors="coerce")
    frame = pd.DataFrame(
        {
            "season": season,
            "element": pd.to_numeric(raw["element"], errors="coerce"),
            "name": raw["name"].astype(str),
            "team": raw["team"].astype(str),
            "position": raw["position"].map(lambda p: POS_MAP.get(str(p).upper())),
            "gw": gw,
            "minutes": pd.to_numeric(raw["minutes"], errors="coerce").fillna(0.0),
            "total_points": pd.to_numeric(raw["total_points"], errors="coerce").fillna(0.0),
        }
    )
    frame = frame.dropna(subset=["element", "position", "gw"]).copy()
    frame["element"] = frame["element"].astype(int)
    frame["gw"] = frame["gw"].astype(int)
    # Sum fixtures within a GW so rate uses combined minutes/points.
    agg = (
        frame.groupby(["season", "element", "name", "team", "position", "gw"], as_index=False)
        .agg(minutes=("minutes", "sum"), total_points=("total_points", "sum"))
        .sort_values(["element", "gw"], kind="mergesort")
        .reset_index(drop=True)
    )
    return agg


def compute_share_price(df: pd.DataFrame) -> pd.DataFrame:
    """Add rate, mu_pos, contrib, and season cumulative price columns."""
    out = df.copy()
    minutes = out["minutes"].to_numpy(dtype=float)
    points = out["total_points"].to_numpy(dtype=float)
    rate = np.zeros(len(out), dtype=float)
    played = minutes > 0
    rate[played] = np.maximum(points[played] / minutes[played], 0.0)
    out["rate"] = rate

    # Pooled rate: Σ points / Σ minutes over the position×GW (zeros do not change the ratio).
    pooled = (
        out.groupby(["gw", "position"], sort=False)
        .agg(pts=("total_points", "sum"), mins=("minutes", "sum"))
        .reset_index()
    )
    pooled["mu_pos"] = np.where(pooled["mins"] > 0, pooled["pts"] / pooled["mins"], np.nan)
    out = out.merge(pooled[["gw", "position", "mu_pos"]], on=["gw", "position"], how="left")

    minutes = out["minutes"].to_numpy(dtype=float)
    rate = out["rate"].to_numpy(dtype=float)
    mu = out["mu_pos"].to_numpy(dtype=float)
    played = minutes > 0
    contrib = np.zeros(len(out), dtype=float)
    contrib[played] = (rate[played] - mu[played]) * minutes[played]
    blank = (~played) & np.isfinite(mu)
    contrib[blank] = -BLANK_NOTIONAL_MINUTES * mu[blank]
    out["contrib"] = contrib
    out["price"] = out.groupby("element", sort=False)["contrib"].cumsum()
    return out


def build_season(season: str) -> pd.DataFrame:
    return compute_share_price(load_player_gw(season))


def write_season(season: str, *, path: Path | None = None) -> pd.DataFrame:
    sheet = build_season(season)
    stem = season.replace("-", "_")
    out = path or (PROCESSED / f"share_price_{stem}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out, index=False)
    return sheet


def pick_players_by_name(sheet: pd.DataFrame, names: list[str]) -> list[int]:
    """Resolve display substrings to element ids (first unique match each)."""
    ids: list[int] = []
    seen: set[int] = set()
    for needle in names:
        hit = sheet[sheet["name"].str.contains(needle, case=False, na=False)]
        if hit.empty:
            continue
        element = int(hit["element"].iloc[0])
        if element not in seen:
            seen.add(element)
            ids.append(element)
    return ids


def plot_share_prices(
    sheet: pd.DataFrame,
    elements: list[int],
    *,
    title: str,
    path: Path,
) -> Path:
    """Line chart of cumulative share price for selected players."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=140)
    for element in elements:
        rows = sheet[sheet["element"] == element].sort_values("gw")
        if rows.empty:
            continue
        label = f"{rows['name'].iloc[0]} ({rows['team'].iloc[0]})"
        ax.plot(rows["gw"], rows["price"], label=label, linewidth=1.8)
    ax.axhline(0.0, color="0.5", linewidth=0.8, linestyle="--")
    ax.set_xlabel("GW")
    ax.set_ylabel("Share price (cumsum residual pts)")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def main() -> None:
    season = "2025-26"
    sheet = write_season(season)
    mids = [
        "Mohamed Salah",
        "Cole Palmer",
        "Bukayo Saka",
        "Bruno Borges Fernandes",
        "Declan Rice",
        "Bryan Mbeumo",
        "Morgan Gibbs-White",
        "Florian Wirtz",
    ]
    elements = pick_players_by_name(sheet[sheet["position"] == "MID"], mids)
    plot_path = PLOTS / "share_price_mids_2025_26.png"
    plot_share_prices(
        sheet,
        elements,
        title="2025-26 MID share price (rate residual × minutes; blanks −90·μ)",
        path=plot_path,
    )
    print(f"wrote {PROCESSED / 'share_price_2025_26.csv'} rows={len(sheet)}")
    print(f"wrote {plot_path} players={len(elements)}")


if __name__ == "__main__":
    main()
