"""Phase 0: loading and time alignment of NIST NZERTF year-2 data, PVGIS-ERA5 and the event log.

All NIST series are put on one fixed-EST (UTC-5) hourly index. PVGIS is relabelled to the same index.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
EST = "Etc/GMT+5"  # fixed UTC-5 (sign is inverted in tz database names)
LOAD_SUBSYSTEMS = ["Electrical", "Lighting", "HVAC", "Ventilation", "DHW", "SHW"]
HVAC_EXTRA = ["HVAC_HeatPumpIndoorUnitPower", "HVAC_HeatPumpOutdoorUnitPower", "HVAC_DehumidifierPower"]
PV_AC = ["PV_PVSystem1ACPowerOSPACPV1OS", "PV_PVSystem2ACPowerOSPACPV2OS"]
PV_TBACK = ["PV_PVBacksideTemp2", "PV_PVBacksideTemp3", "PV_PVBacksideTemp4", "PV_PVBacksideTemp7"]


def load_config(path: str | pathlib.Path | None = None) -> dict:
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def _read_nist(name: str, raw: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(raw / name)
    ts = pd.to_datetime(df.pop("Timestamp"), utc=True).dt.tz_convert(EST)
    df.index = pd.DatetimeIndex(ts, name="t_est")
    return df


def load_nist(cfg: dict | None = None) -> dict[str, pd.DataFrame]:
    """Return dict of raw NIST hourly frames indexed by fixed-EST hour-start."""
    cfg = cfg or load_config()
    raw = ROOT / cfg["paths"]["raw"]
    out = {k: _read_nist(f, raw) for k, f in
           [("pv", "PV-hour.csv"), ("elec", "Elec-hour.csv"), ("hvac", "HVAC-hour.csv"), ("env", "OutEnv-hour.csv")]}
    return out


def load_metadata(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    md = pd.read_csv(ROOT / cfg["paths"]["raw"] / "Metadata-hour.csv", index_col=0)
    md["Subsystem"] = md["Subsystem"].str.strip()
    return md


def load_channels(elec_cols, md: pd.DataFrame) -> list[str]:
    m = md.loc[[c for c in elec_cols if c in md.index]]
    sel = m[(m.Units == "W") & (m.Parameter == "Power_Electrical") & (m.Subsystem.isin(LOAD_SUBSYSTEMS))]
    return list(sel.index)


def build_nist_table(cfg: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Hourly table: G_wm2, t_mod, p_ac_kwh, load_kwh (NaN where invalid), t_out, plus QC flags and an audit dict."""
    cfg = cfg or load_config()
    d = load_nist(cfg)
    md = load_metadata(cfg)
    pv, el, hv, env = d["pv"], d["elec"], d["hvac"], d["env"]
    area = cfg["array"]["area_m2"]

    t = pd.DataFrame(index=pv.index)
    t["G"] = pv["PV_PVInsolationHArray"] * 1000.0 / area          # kWh/h over array -> W/m2
    t["t_mod"] = pv[PV_TBACK].mean(axis=1)
    p_ac = pv[PV_AC].clip(lower=0).sum(axis=1, min_count=2)        # W; NaN if either missing
    t["pv_kwh"] = p_ac / 1000.0                                    # hourly mean W -> kWh in the hour
    t["t_out"] = env["OutEnv_OutdoorAmbTemp"]

    ch = load_channels(el.columns, md)
    parts = el[ch].copy()
    parts_h = hv[HVAC_EXTRA]
    allp = pd.concat([parts, parts_h], axis=1)
    bad = (allp.isna() | (allp < 0)).any(axis=1)
    t["load_kwh_raw"] = allp.sum(axis=1, min_count=1) / 1000.0
    t["load_invalid"] = bad
    t["load_kwh"] = t["load_kwh_raw"].where(~bad)                  # gap filling is done later with a documented rule

    # screening flags from the log
    day = t.index.tz_localize(None).normalize()
    snow = np.zeros(len(t), bool)
    for a, b in cfg["screening"]["snow_ice_days"]:
        snow |= (day >= pd.Timestamp(a)) & (day <= pd.Timestamp(b))
    outage = np.isin(day, [pd.Timestamp(x) for x in cfg["screening"]["outage_days"]])
    shut = np.zeros(len(t), bool)
    for a, b in cfg["screening"]["shutdown_days"]:
        shut |= (day >= pd.Timestamp(a)) & (day <= pd.Timestamp(b))
    t["flag_snow"], t["flag_outage"], t["flag_shutdown"] = snow, outage, shut
    t["pv_invalid"] = t["pv_kwh"].isna() | t["G"].isna() | t["t_mod"].isna()
    t["excluded_day"] = snow | outage | shut

    audit = {"n_load_channels_elec": len(ch), "n_load_channels_total": len(ch) + len(HVAC_EXTRA)}
    return t, audit


def load_pvgis(cfg: dict | None = None) -> pd.DataFrame:
    """PVGIS-ERA5 hourly: G (W/m2 plane of array) and T2m, relabelled to fixed-EST hour-start.

    PVGIS stamps are UTC and mark the middle of the hour (HH:30). EST hour-start = floor(stamp to the hour) expressed
    in UTC-5, which is the same as "subtract 5 h 30 min" on the wall-clock label (not applied twice).
    """
    cfg = cfg or load_config()
    path = ROOT / cfg["paths"]["raw"] / "pvgis.csv"
    df = pd.read_csv(path, skiprows=8, usecols=["time", "Gb(i)", "Gd(i)", "Gr(i)", "T2m", "WS10m"], low_memory=False)
    df = df[df["time"].str.match(r"^\d{8}:\d{4}$")].copy()
    ts = pd.to_datetime(df.pop("time"), format="%Y%m%d:%H%M", utc=True)
    # HH:30 UTC is the middle of the UTC hour; the same hour in EST starts at HH:00 UTC converted to UTC-5
    df.index = pd.DatetimeIndex(ts.dt.floor("h").dt.tz_convert(EST), name="t_est")
    df = df.astype(float)
    df["G"] = df["Gb(i)"] + df["Gd(i)"] + df["Gr(i)"]
    return df[["G", "T2m", "WS10m"]]


def load_eia_md_residential(cfg: dict | None = None) -> pd.Series:
    cfg = cfg or load_config()
    d = pd.read_excel(ROOT / cfg["paths"]["raw"] / "avgprice_annual.xlsx", header=1)
    d = d[(d["State"] == "MD") & (d["Industry Sector Category"] == "Total Electric Industry")]
    return d.set_index("Year")["Residential"].astype(float).sort_index()


def load_cpi(cfg: dict | None = None) -> pd.Series:
    cfg = cfg or load_config()
    d = pd.read_csv(ROOT / cfg["paths"]["raw"] / "cpi_u_annual.csv")
    return d.set_index("year").iloc[:, 0].astype(float)
