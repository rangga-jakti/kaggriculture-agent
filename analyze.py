"""
Analisis dataset Kaggriculture Episodes (episodes.csv + episode_features.csv +
teams.csv) buat cari tau: apa yang beneran membedakan bot yang menang vs kalah
di ladder asli.

Cara pakai:
    pip install pandas
    python analyze.py

Jalanin dari folder mana aja, asal DATA_DIR di bawah nunjuk ke folder yang
benar (D:\\Kaggriculture\\data).
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(r"D:\Kaggriculture\data")

# Ganti ini ke nama tim kamu persis seperti yang muncul di leaderboard
# (dari screenshot: "Mirangga Jakti"), biar bisa lihat spesifik game kita.
MY_TEAM_NAME = "Mirangga Jakti"

pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


def load():
    episodes = pd.read_csv(DATA_DIR / "episodes.csv")
    features = pd.read_csv(DATA_DIR / "episode_features.csv")
    teams = pd.read_csv(DATA_DIR / "teams.csv")
    return episodes, features, teams


def to_long(episodes):
    """Reshape episodes.csv (1 row/episode, 2 seats as columns) into
    1 row per (episode, seat) so it can be merged with episode_features."""
    eps = episodes[
        (episodes.type == "EPISODE_TYPE_PUBLIC") & (episodes.state == "COMPLETED")
    ].copy()

    rows = []
    for seat in (0, 1):
        opp = 1 - seat
        d = pd.DataFrame({
            "episode_id": eps.episode_id,
            "seat": seat,
            "sub_id": eps[f"sub_{seat}"],
            "team_id": eps[f"team_{seat}"],
            "bank": eps[f"bank_{seat}"],
            "rating": eps[f"rating_{seat}"],
            "opp_bank": eps[f"bank_{opp}"],
            "opp_rating": eps[f"rating_{opp}"],
            "end_time": eps.end_time,
        })
        rows.append(d)
    long = pd.concat(rows, ignore_index=True)
    long["win"] = (long.bank > long.opp_bank).astype(int)
    long["tie"] = (long.bank == long.opp_bank).astype(int)
    return long


def main():
    print("Loading CSVs...")
    episodes, features, teams = load()
    print(f"  episodes.csv: {len(episodes):,} rows")
    print(f"  episode_features.csv: {len(features):,} rows")
    print(f"  teams.csv: {len(teams):,} rows")

    long = to_long(episodes)
    df = long.merge(features, on=["episode_id", "seat"], how="inner")
    df = df.merge(teams[["team_id", "team_name", "ladder_score"]], on="team_id", how="left")
    print(f"\nMerged: {len(df):,} (episode, seat) rows with features")

    # Balance patched engines mid-competition (per README: cutover to 1.32.7 on
    # Aug 15) - mixing them would confound everything below, so use only the
    # current engine version.
    latest_version = df.engine_version.value_counts().idxmax()
    before = len(df)
    df = df[df.engine_version == latest_version].copy()
    print(f"Filtered to engine_version={latest_version}: {len(df):,} rows "
          f"(dropped {before - len(df):,} from older versions)")

    plant_cols = [c for c in df.columns if c.startswith("plants_")]
    df["dominant_crop"] = df[plant_cols].idxmax(axis=1).str.replace("plants_", "")
    df.loc[df.tiles_planted == 0, "dominant_crop"] = "NONE"

    print("\n" + "=" * 70)
    print("1. TOTAL_HIRES (cumulative hires over 30 days) vs win rate / bank")
    print("=" * 70)
    df["hires_bucket"] = pd.cut(df.total_hires, bins=[-1, 0, 20, 40, 60, 80, 100, 10**6],
                                 labels=["0", "1-20", "21-40", "41-60", "61-80", "81-100", "100+"])
    print(df.groupby("hires_bucket", observed=True).agg(
        n=("win", "size"), win_rate=("win", "mean"), avg_bank=("bank", "mean")
    ).round(3))

    print("\n" + "=" * 70)
    print("2. PEAK_CREW (max concurrent hired hands) vs win rate / bank")
    print("=" * 70)
    print(df.groupby("peak_crew").agg(
        n=("win", "size"), win_rate=("win", "mean"), avg_bank=("bank", "mean")
    ).round(3))

    print("\n" + "=" * 70)
    print("3. TILES_PLANTED (total PLANT orders issued) vs win rate / bank")
    print("=" * 70)
    df["tiles_bucket"] = pd.cut(df.tiles_planted, bins=[-1, 10, 30, 60, 100, 150, 200, 10**6],
                                 labels=["0-10", "11-30", "31-60", "61-100", "101-150", "151-200", "200+"])
    print(df.groupby("tiles_bucket", observed=True).agg(
        n=("win", "size"), win_rate=("win", "mean"), avg_bank=("bank", "mean")
    ).round(3))

    print("\n" + "=" * 70)
    print("4. ELBOW_DAY (day bank first crosses 10% of final) vs win rate / bank")
    print("   Lower = compounds faster / scales earlier")
    print("=" * 70)
    print(df.groupby("elbow_day").agg(
        n=("win", "size"), win_rate=("win", "mean"), avg_bank=("bank", "mean")
    ).round(3).head(20))

    print("\n" + "=" * 70)
    print("5. FIRST_LAND_DAY vs win rate / bank (blank = never attempted BUY_LAND)")
    print("=" * 70)
    df["land_bucket"] = df.first_land_day.apply(
        lambda x: "never" if pd.isna(x) else ("day 0-3" if x <= 3 else ("day 4-7" if x <= 7 else "day 8+"))
    )
    print(df.groupby("land_bucket").agg(
        n=("win", "size"), win_rate=("win", "mean"), avg_bank=("bank", "mean")
    ).round(3))

    print("\n" + "=" * 70)
    print("6. DOMINANT CROP vs win rate / bank")
    print("=" * 70)
    print(df.groupby("dominant_crop").agg(
        n=("win", "size"), win_rate=("win", "mean"), avg_bank=("bank", "mean")
    ).round(3).sort_values("avg_bank", ascending=False))

    print("\n" + "=" * 70)
    print("7. Correlation of each feature with WIN (simple linear corr, -1..1)")
    print("=" * 70)
    corr_cols = ["total_hires", "peak_crew", "tiles_planted", "elbow_day",
                 "first_land_day"] + plant_cols
    corr = df[corr_cols + ["win", "bank"]].corr(numeric_only=True)
    print(corr["win"].drop(["win"]).sort_values(ascending=False).round(3))

    print("\n" + "=" * 70)
    print("8. TOP 50 teams by CURRENT ladder_score vs REST: average stats")
    print("=" * 70)
    top_team_ids = teams.sort_values("ladder_score", ascending=False).head(50).team_id
    df["is_top50"] = df.team_id.isin(top_team_ids)
    print(df.groupby("is_top50").agg(
        n=("win", "size"), win_rate=("win", "mean"), avg_bank=("bank", "mean"),
        avg_hires=("total_hires", "mean"), avg_peak_crew=("peak_crew", "mean"),
        avg_tiles=("tiles_planted", "mean"), avg_elbow=("elbow_day", "mean"),
    ).round(2))

    print("\n" + "=" * 70)
    print(f"9. OUR OWN GAMES (team_name == '{MY_TEAM_NAME}')")
    print("=" * 70)
    mine = df[df.team_name == MY_TEAM_NAME]
    if len(mine) == 0:
        print(f"  Nggak ketemu game dengan team_name '{MY_TEAM_NAME}' di data ini.")
        print(f"  Coba cek ejaan persis di teams.csv, atau mungkin belum ke-crawl.")
    else:
        print(f"  {len(mine)} game ketemu. Win rate: {mine.win.mean():.3f}")
        print(mine[["episode_id", "bank", "opp_bank", "win", "total_hires",
                     "peak_crew", "tiles_planted", "dominant_crop", "elbow_day",
                     "first_land_day"]].to_string(index=False))
        print("\n  Rata-rata kita vs rata-rata top50:")
        my_avg = mine[["total_hires", "peak_crew", "tiles_planted", "elbow_day"]].mean()
        top_avg = df[df.is_top50][["total_hires", "peak_crew", "tiles_planted", "elbow_day"]].mean()
        comparison = pd.DataFrame({"kita": my_avg, "top50": top_avg})
        print(comparison.round(2))

    print("\nSelesai. Copy semua output di atas dan kirim balik ke Claude.")


if __name__ == "__main__":
    main()
