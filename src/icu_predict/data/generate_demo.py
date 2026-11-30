"""Generate a synthetic stand-in dataset laid out exactly like MIMIC-IV.

MIMIC-IV is credentialed (PhysioNet DUA), so it cannot ship with this repo.
This generator writes files with the same names, columns and item IDs as the
real tables, so every downstream step runs unchanged on either source:

    <demo_dir>/hosp/patients.csv.gz
    <demo_dir>/hosp/admissions.csv.gz
    <demo_dir>/hosp/labevents.csv.gz
    <demo_dir>/icu/icustays.csv.gz
    <demo_dir>/icu/chartevents.csv.gz
    <demo_dir>/icu/inputevents.csv.gz

Physiology is driven by a hidden "severity" process. Some stays have a
deterioration episode whose early signs build up over several hours, so the
6-hour prediction task is learnable but not trivial. Numbers produced on this
data say nothing about real clinical performance.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from icu_predict.config import load_config

CAREUNITS = [
    "Medical Intensive Care Unit (MICU)",
    "Surgical Intensive Care Unit (SICU)",
    "Cardiac Vascular Intensive Care Unit (CVICU)",
    "Medical/Surgical Intensive Care Unit (MICU/SICU)",
    "Trauma SICU (TSICU)",
]
ADMISSION_TYPES = ["EW EMER.", "URGENT", "ELECTIVE", "OBSERVATION ADMIT", "DIRECT EMER."]


def _severity_path(rng: np.random.Generator, n_hours: int, deteriorates: bool) -> tuple[np.ndarray, int | None]:
    """Hidden severity per hour (0 = stable; ~2.5+ = crisis)."""
    base = rng.normal(0.0, 0.35)
    s = np.empty(n_hours)
    x = base
    for h in range(n_hours):  # Ornstein-Uhlenbeck around patient baseline
        x += 0.25 * (base - x) + rng.normal(0, 0.22)
        s[h] = x
    onset = None
    if deteriorates and n_hours > 14:
        onset = int(rng.integers(8, n_hours - 4))
        ramp = int(rng.integers(4, 11))            # early warning signs build over 4-10 h
        peak = rng.uniform(2.3, 4.0)
        recovery = rng.uniform(0.05, 0.2)
        for h in range(n_hours):
            if onset - ramp <= h < onset:
                s[h] += peak * ((h - (onset - ramp)) / ramp) ** 1.7
            elif h >= onset:
                s[h] += peak * np.exp(-recovery * (h - onset))
    return s, onset


def _simulate_stay(rng, stay_hours):
    deteriorates = rng.random() < 0.38
    s, _ = _severity_path(rng, stay_hours, deteriorates)
    hr_off, bp_off = rng.normal(0, 8), rng.normal(0, 10)
    fever = rng.random() < 0.5
    vaso_start, death_hour = None, None
    low_map_run = 0
    vitals = []
    for h in range(stay_hours):
        sv = s[h]
        if vaso_start is not None and h > vaso_start:   # treatment pulls severity down
            sv -= min(0.12 * (h - vaso_start), 1.5)
        sbp = 122 + bp_off - 23 * sv + rng.normal(0, 7)
        dbp = 68 + bp_off * 0.5 - 10 * sv + rng.normal(0, 5)
        vit = {
            "heart_rate": 80 + hr_off + 24 * sv + rng.normal(0, 6),
            "sbp": sbp,
            "dbp": dbp,
            "map": dbp + (sbp - dbp) / 3 + rng.normal(0, 2),
            "resp_rate": 17 + 5.5 * sv + rng.normal(0, 2),
            "spo2": min(100.0, 97.5 - 3.2 * max(sv, 0) + rng.normal(0, 1)),
            "temp_c": 37.0 + (0.55 if fever else -0.35) * max(sv, 0) + rng.normal(0, 0.25),
            "gcs": int(np.clip(15 - round(1.8 * max(sv - 1.2, 0)) - (rng.random() < 0.05), 3, 15)),
            "lactate": max(0.4, 1.1 + 1.25 * max(sv, 0) ** 1.5 + rng.normal(0, 0.3)),
            "creatinine": max(0.3, 1.0 + 0.35 * max(sv, 0) + rng.normal(0, 0.15)),
            "wbc": max(1.0, 9 + 2.5 * max(sv, 0) + rng.normal(0, 2)),
            "hemoglobin": max(5.0, 11 - 0.4 * max(sv, 0) + rng.normal(0, 0.6)),
            "platelets": max(10.0, 230 - 25 * max(sv, 0) + rng.normal(0, 30)),
            "potassium": 4.1 + 0.15 * sv + rng.normal(0, 0.3),
            "sodium": 139 + rng.normal(0, 3),
            "bicarbonate": 24 - 2.2 * max(sv, 0) + rng.normal(0, 1.5),
            "glucose": max(50.0, 130 + 15 * max(sv, 0) + rng.normal(0, 25)),
            "bun": max(3.0, 20 + 4 * max(sv, 0) + rng.normal(0, 4)),
            "fio2": 40 + 15 * max(sv - 1, 0) if sv > 0.8 else 21,
        }
        vitals.append(vit)
        low_map_run = low_map_run + 1 if vit["map"] < 62 else 0
        if vaso_start is None and low_map_run >= 2 and rng.random() < 0.75:
            vaso_start = h
        if sv > 3.0 and rng.random() < 0.10:
            death_hour = h
            break
    return vitals, vaso_start, death_hour


def generate_demo(out_dir: str | Path, n_patients: int = 600, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir)
    (out_dir / "hosp").mkdir(parents=True, exist_ok=True)
    (out_dir / "icu").mkdir(parents=True, exist_ok=True)

    patients, admissions, stays, chart, labs, inputs = [], [], [], [], [], []
    chart_items = {"heart_rate": 220045, "resp_rate": 220210, "spo2": 220277, "map_nbp": 220181,
                   "map_art": 220052, "sbp_nbp": 220179, "sbp_art": 220050, "dbp_nbp": 220180,
                   "dbp_art": 220051, "temp_c": 223762, "temp_f": 223761, "fio2": 223835}
    lab_items = {"lactate": 50813, "creatinine": 50912, "wbc": 51301, "hemoglobin": 51222,
                 "platelets": 51265, "potassium": 50971, "sodium": 50983, "bicarbonate": 50882,
                 "glucose": 50931, "bun": 51006}
    labevent_id = 1
    for i in range(n_patients):
        subject_id = 10_000_000 + i
        anchor_year = int(rng.integers(2110, 2190))
        age = int(np.clip(rng.normal(64, 16), 16, 91))
        n_adm = 1 if rng.random() < 0.85 else 2
        dod = None
        intime = pd.Timestamp(f"{anchor_year}-01-01") + pd.Timedelta(hours=float(rng.uniform(0, 24 * 300)))
        for a in range(n_adm):
            hadm_id = 20_000_000 + i * 10 + a
            stay_id = 30_000_000 + i * 10 + a
            admittime = intime - pd.Timedelta(hours=float(rng.uniform(1, 30)))
            stay_hours = int(np.clip(rng.lognormal(3.9, 0.6), 8, 260))
            vitals, vaso_start, death_hour = _simulate_stay(rng, stay_hours)
            n_hours = len(vitals)
            outtime = intime + pd.Timedelta(hours=n_hours - (0 if death_hour is None else 1) + float(rng.uniform(0, 0.9)))
            deathtime = None
            if death_hour is not None:
                deathtime = intime + pd.Timedelta(hours=death_hour + float(rng.uniform(0, 0.9)))
                outtime = deathtime
                dod = deathtime.normalize()
            dischtime = deathtime if deathtime is not None else outtime + pd.Timedelta(hours=float(rng.uniform(24, 120)))
            admissions.append(dict(subject_id=subject_id, hadm_id=hadm_id, admittime=admittime, dischtime=dischtime,
                                   deathtime=deathtime, admission_type=rng.choice(ADMISSION_TYPES),
                                   admission_location="EMERGENCY ROOM", discharge_location="DIED" if deathtime else "HOME",
                                   insurance="Other", race="UNKNOWN", hospital_expire_flag=int(deathtime is not None)))
            stays.append(dict(subject_id=subject_id, hadm_id=hadm_id, stay_id=stay_id,
                              first_careunit=(cu := rng.choice(CAREUNITS)), last_careunit=cu,
                              intime=intime, outtime=outtime, los=(outtime - intime).total_seconds() / 86400))
            art_line = rng.random() < 0.45
            temp_in_f = rng.random() < 0.6
            for h, v in enumerate(vitals):
                hour_start = intime + pd.Timedelta(hours=h)

                def t(minute_max=59):
                    return hour_start + pd.Timedelta(minutes=float(rng.uniform(0, minute_max)))

                def add(itemid, val, uom, when=None):
                    when = when or t()
                    chart.append((subject_id, hadm_id, stay_id, when, itemid, round(float(val), 1), uom))

                if rng.random() < 0.93:
                    when = t()
                    add(chart_items["heart_rate"], v["heart_rate"], "bpm", when)
                    add(chart_items["resp_rate"], v["resp_rate"], "insp/min", when)
                    if rng.random() < 0.95:
                        add(chart_items["spo2"], v["spo2"], "%", when)
                    pre = "art" if art_line else "nbp"
                    add(chart_items[f"sbp_{pre}"], v["sbp"], "mmHg", when)
                    add(chart_items[f"dbp_{pre}"], v["dbp"], "mmHg", when)
                    add(chart_items[f"map_{pre}"], v["map"], "mmHg", when)
                    if rng.random() < 0.02:  # occasional charting error
                        add(chart_items["heart_rate"], 999, "bpm")
                if h % 4 == 0 or rng.random() < 0.08:
                    if temp_in_f:
                        add(chart_items["temp_f"], v["temp_c"] * 9 / 5 + 32, "°F")
                    else:
                        add(chart_items["temp_c"], v["temp_c"], "°C")
                    when = t()
                    gcs = v["gcs"]
                    eye = min(4, max(1, round(gcs * 4 / 15)))
                    verbal = min(5, max(1, round(gcs * 5 / 15)))
                    motor = max(1, min(6, gcs - eye - verbal))
                    for itemid, val in ((220739, eye), (223900, verbal), (223901, motor)):
                        chart.append((subject_id, hadm_id, stay_id, when, itemid, float(val), None))
                if v["fio2"] > 21 and rng.random() < 0.3:
                    add(chart_items["fio2"], v["fio2"], "%")
                lab_due = (h % int(rng.integers(6, 13)) == 0) or rng.random() < 0.04
                lactate_due = lab_due or (v["lactate"] > 2.5 and rng.random() < 0.35)
                if lab_due or lactate_due:
                    when = t(30)
                    for name, itemid in lab_items.items():
                        if name == "lactate" and not lactate_due:
                            continue
                        if name != "lactate" and not lab_due:
                            continue
                        labs.append((labevent_id, subject_id, hadm_id if rng.random() < 0.7 else None, itemid,
                                     when, round(float(v[name]), 1)))
                        labevent_id += 1
            if vaso_start is not None:
                st = intime + pd.Timedelta(hours=vaso_start + float(rng.uniform(0.2, 0.95)))
                en = min(st + pd.Timedelta(hours=float(rng.uniform(4, 36))), outtime)
                itemid = int(rng.choice([221906, 221906, 221906, 222315, 221749]))
                inputs.append(dict(subject_id=subject_id, hadm_id=hadm_id, stay_id=stay_id, starttime=st, endtime=en,
                                   itemid=itemid, amount=round(float(rng.uniform(1, 20)), 2), amountuom="mg",
                                   rate=round(float(rng.uniform(0.02, 0.4)), 3), rateuom="mcg/kg/min"))
            # occasional unrelated fluid input, so the table isn't vasopressor-only
            inputs.append(dict(subject_id=subject_id, hadm_id=hadm_id, stay_id=stay_id,
                               starttime=intime + pd.Timedelta(hours=1), endtime=intime + pd.Timedelta(hours=2),
                               itemid=225158, amount=500, amountuom="ml", rate=500, rateuom="mL/hour"))
            intime = outtime + pd.Timedelta(days=float(rng.uniform(30, 400)))
            if dod is not None:
                break
        patients.append(dict(subject_id=subject_id, gender=rng.choice(["M", "F"]), anchor_age=age,
                             anchor_year=anchor_year, anchor_year_group="2011 - 2013", dod=dod))

    chart_df = pd.DataFrame(chart, columns=["subject_id", "hadm_id", "stay_id", "charttime", "itemid", "valuenum", "valueuom"])
    chart_df.insert(3, "caregiver_id", 1)
    chart_df["storetime"] = chart_df["charttime"] + pd.Timedelta(minutes=5)
    chart_df["value"] = chart_df["valuenum"].astype(str)
    chart_df["warning"] = 0
    chart_df = chart_df[["subject_id", "hadm_id", "stay_id", "caregiver_id", "charttime", "storetime", "itemid",
                         "value", "valuenum", "valueuom", "warning"]]
    lab_df = pd.DataFrame(labs, columns=["labevent_id", "subject_id", "hadm_id", "itemid", "charttime", "valuenum"])
    lab_df["specimen_id"] = lab_df["labevent_id"]
    lab_df["value"] = lab_df["valuenum"].astype(str)
    lab_df["valueuom"] = None
    lab_df["flag"] = None

    pd.DataFrame(patients).to_csv(out_dir / "hosp/patients.csv.gz", index=False)
    pd.DataFrame(admissions).to_csv(out_dir / "hosp/admissions.csv.gz", index=False)
    lab_df.to_csv(out_dir / "hosp/labevents.csv.gz", index=False)
    pd.DataFrame(stays).to_csv(out_dir / "icu/icustays.csv.gz", index=False)
    chart_df.to_csv(out_dir / "icu/chartevents.csv.gz", index=False)
    pd.DataFrame(inputs).to_csv(out_dir / "icu/inputevents.csv.gz", index=False)
    print(f"[demo] wrote {len(stays)} ICU stays, {len(chart_df):,} chartevents, {len(lab_df):,} labevents -> {out_dir}")
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    generate_demo(cfg["paths"]["demo_dir"], cfg["demo"]["n_patients"], cfg["demo"]["seed"])
