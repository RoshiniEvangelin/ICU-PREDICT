"""Build the ICU cohort and an hourly patient timeline from MIMIC-IV.

Reads (from `mimic_dir`):
    hosp/patients, hosp/admissions, hosp/labevents
    icu/icustays, icu/chartevents, icu/inputevents
(.csv.gz or .csv). The big tables are scanned with DuckDB, filtered to the
item IDs we need, so full MIMIC-IV (~30 GB of chartevents) fits on a laptop.

Writes (to `processed_dir`):
    cohort.parquet    one row per ICU stay (static info, outcomes)
    timeline.parquet  one row per stay-hour, hourly median of each variable

Hour h of a stay covers [intime + h, intime + h + 1). A prediction "at hour t"
is made at the END of hour t and may only use rows with hour <= t.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from icu_predict.config import (CHART_ITEMS, DYNAMIC_VARS, LAB_ITEMS, VALID_RANGES,
                                VASOPRESSOR_ITEMS, load_config)


def _find(mimic_dir: Path, rel: str) -> Path:
    for ext in (".csv.gz", ".csv"):
        p = mimic_dir / f"{rel}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find {rel}.csv(.gz) under {mimic_dir}. Set paths.mimic_dir in config.yaml "
        f"to your MIMIC-IV root (the folder containing hosp/ and icu/), or run with --demo.")


def _scan_events(path: Path, time_col: str, id_cols: list[str], itemids: list[int]) -> pd.DataFrame:
    """Return id_cols + [time, itemid, valuenum] for the requested item IDs."""
    try:
        import duckdb
    except ImportError:  # pragma: no cover - slow fallback
        return _scan_events_pandas(path, time_col, id_cols, itemids)
    ids = ",".join(str(i) for i in itemids)
    id_sel = ", ".join(f"TRY_CAST({c} AS BIGINT) AS {c}" for c in id_cols)
    q = f"""
        SELECT {id_sel},
               TRY_CAST({time_col} AS TIMESTAMP) AS charttime,
               TRY_CAST(itemid AS INTEGER)      AS itemid,
               TRY_CAST(valuenum AS DOUBLE)     AS valuenum
        FROM read_csv('{path.as_posix()}', header=true, all_varchar=true)
        WHERE TRY_CAST(itemid AS INTEGER) IN ({ids})
          AND TRY_CAST(valuenum AS DOUBLE) IS NOT NULL
    """
    con = duckdb.connect()
    try:
        return con.execute(q).df()
    finally:
        con.close()


def _scan_events_pandas(path, time_col, id_cols, itemids):
    parts = []
    for chunk in pd.read_csv(path, usecols=id_cols + [time_col, "itemid", "valuenum"], chunksize=5_000_000):
        chunk = chunk[chunk["itemid"].isin(itemids) & chunk["valuenum"].notna()]
        parts.append(chunk.rename(columns={time_col: "charttime"}))
    df = pd.concat(parts, ignore_index=True)
    df["charttime"] = pd.to_datetime(df["charttime"])
    return df


def build_cohort(mimic_dir: Path, cfg: dict) -> pd.DataFrame:
    c = cfg["cohort"]
    stays = pd.read_csv(_find(mimic_dir, "icu/icustays"), parse_dates=["intime", "outtime"])
    pats = pd.read_csv(_find(mimic_dir, "hosp/patients"), usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    adm = pd.read_csv(_find(mimic_dir, "hosp/admissions"),
                      usecols=["hadm_id", "admission_type", "deathtime", "hospital_expire_flag"],
                      parse_dates=["deathtime"])
    df = stays.merge(pats, on="subject_id", how="left").merge(adm, on="hadm_id", how="left")
    df["age"] = df["anchor_age"] + (df["intime"].dt.year - df["anchor_year"])
    df["icu_hours"] = (df["outtime"] - df["intime"]).dt.total_seconds() / 3600
    df = df[(df["age"] >= c["min_age"]) & (df["icu_hours"] >= c["min_icu_hours"])].copy()
    if c.get("first_stay_only"):
        df = df.sort_values("intime").groupby("subject_id", as_index=False).first()
    # Death counts as an ICU outcome if it happens before (or within 6 h of) ICU discharge
    died_in_icu = df["deathtime"].notna() & (df["deathtime"] <= df["outtime"] + pd.Timedelta(hours=6))
    df["death_hour"] = np.where(died_in_icu, np.floor((df["deathtime"] - df["intime"]).dt.total_seconds() / 3600), np.nan)
    df["n_hours"] = np.minimum(np.ceil(df["icu_hours"]), c["max_hours"]).astype(int)
    df["emergency_admission"] = df["admission_type"].fillna("").str.contains("EMER|URGENT").astype(int)
    df["male"] = (df["gender"] == "M").astype(int)
    keep = ["stay_id", "subject_id", "hadm_id", "intime", "outtime", "icu_hours", "n_hours", "age", "male",
            "first_careunit", "admission_type", "emergency_admission", "death_hour", "hospital_expire_flag"]
    return df[keep].reset_index(drop=True)


def _to_hours(events: pd.DataFrame, cohort: pd.DataFrame, key: str) -> pd.DataFrame:
    ev = events.merge(cohort[["stay_id", "subject_id", "intime", "outtime", "n_hours"]] if key == "subject_id"
                      else cohort[["stay_id", "intime", "outtime", "n_hours"]], on=key)
    ev["hour"] = np.floor((ev["charttime"] - ev["intime"]).dt.total_seconds() / 3600)
    return ev


def build_timeline(mimic_dir: Path, cohort: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    item_to_var = {i: v for v, ids in CHART_ITEMS.items() for i in ids}
    print("[extract] scanning chartevents ...")
    ch = _scan_events(_find(mimic_dir, "icu/chartevents"), "charttime", ["stay_id"], list(item_to_var))
    ch = ch[ch["stay_id"].isin(cohort["stay_id"])]
    ch["var"] = ch["itemid"].map(item_to_var)
    f = ch["var"] == "temp_f"
    ch.loc[f, "valuenum"] = (ch.loc[f, "valuenum"] - 32) * 5 / 9
    ch.loc[f, "var"] = "temp_c"
    ch = _to_hours(ch, cohort, "stay_id")
    ch = ch[(ch["hour"] >= 0) & (ch["hour"] < ch["n_hours"])]

    lab_to_var = {i: v for v, ids in LAB_ITEMS.items() for i in ids}
    print("[extract] scanning labevents ...")
    lb = _scan_events(_find(mimic_dir, "hosp/labevents"), "charttime", ["subject_id"], list(lab_to_var))
    lb = lb[lb["subject_id"].isin(cohort["subject_id"])]
    lb["var"] = lb["itemid"].map(lab_to_var)
    lb = _to_hours(lb, cohort, "subject_id")
    # labs drawn up to 6 h before ICU admission are attributed to hour 0
    lb = lb[(lb["hour"] >= -6) & (lb["hour"] < lb["n_hours"])]
    lb["hour"] = lb["hour"].clip(lower=0)

    ev = pd.concat([ch[["stay_id", "hour", "var", "valuenum"]], lb[["stay_id", "hour", "var", "valuenum"]]])
    # drop physiologically implausible values (charting errors)
    lo = ev["var"].map(lambda v: VALID_RANGES.get(v, (-np.inf, np.inf))[0])
    hi = ev["var"].map(lambda v: VALID_RANGES.get(v, (-np.inf, np.inf))[1])
    gcs_part = ev["var"].str.startswith("gcs_")
    ev = ev[gcs_part | ((ev["valuenum"] >= lo) & (ev["valuenum"] <= hi))]
    hourly = ev.pivot_table(index=["stay_id", "hour"], columns="var", values="valuenum", aggfunc="median")
    if {"gcs_eye", "gcs_verbal", "gcs_motor"} <= set(hourly.columns):
        hourly["gcs_total"] = hourly["gcs_eye"] + hourly["gcs_verbal"] + hourly["gcs_motor"]
    hourly = hourly.reset_index()

    # complete stay-hour grid so missing hours are explicit
    grid = cohort[["stay_id", "n_hours"]].loc[cohort.index.repeat(cohort["n_hours"])].copy()
    grid["hour"] = grid.groupby("stay_id").cumcount()
    tl = grid[["stay_id", "hour"]].merge(hourly, on=["stay_id", "hour"], how="left")
    for v in DYNAMIC_VARS:
        if v not in tl.columns:
            tl[v] = np.nan
    tl = tl[["stay_id", "hour"] + DYNAMIC_VARS]

    print("[extract] scanning inputevents (vasopressors) ...")
    inp = pd.read_csv(_find(mimic_dir, "icu/inputevents"), usecols=["stay_id", "starttime", "endtime", "itemid"],
                      parse_dates=["starttime", "endtime"])
    inp = inp[inp["itemid"].isin(VASOPRESSOR_ITEMS.values())].merge(cohort[["stay_id", "intime"]], on="stay_id")
    inp["start_h"] = np.floor((inp["starttime"] - inp["intime"]).dt.total_seconds() / 3600).clip(lower=0)
    inp["end_h"] = np.floor((inp["endtime"] - inp["intime"]).dt.total_seconds() / 3600)
    tl["vasopressor"] = 0
    if len(inp):
        on = tl.merge(inp[["stay_id", "start_h", "end_h"]], on="stay_id")
        on = on[(on["hour"] >= on["start_h"]) & (on["hour"] <= on["end_h"])][["stay_id", "hour"]].drop_duplicates()
        on["_v"] = 1
        tl = tl.merge(on, on=["stay_id", "hour"], how="left")
        tl["vasopressor"] = tl["_v"].fillna(0).astype(int)
        tl = tl.drop(columns="_v")
    first_vaso = inp.groupby("stay_id")["start_h"].min().rename("vaso_start_hour")
    cohort = cohort.drop(columns="vaso_start_hour", errors="ignore").merge(first_vaso, on="stay_id", how="left")
    return cohort, tl.sort_values(["stay_id", "hour"]).reset_index(drop=True)


def run(cfg: dict, use_demo: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    mimic_dir = Path(cfg["paths"]["demo_dir"] if use_demo else cfg["paths"]["mimic_dir"])
    out = Path(cfg["paths"]["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)
    cohort = build_cohort(mimic_dir, cfg)
    print(f"[extract] cohort: {len(cohort):,} ICU stays from {cohort['subject_id'].nunique():,} patients")
    cohort, timeline = build_timeline(mimic_dir, cohort, cfg)
    cohort.to_parquet(out / "cohort.parquet", index=False)
    timeline.to_parquet(out / "timeline.parquet", index=False)
    obs = timeline[DYNAMIC_VARS].notna().mean().round(3)
    print(f"[extract] timeline: {len(timeline):,} stay-hours. Fraction of hours observed:\n{obs.to_string()}")
    return cohort, timeline


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    run(load_config(a.config), a.demo)
