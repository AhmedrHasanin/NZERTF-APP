"""Phase 2: site adaptation of ERA5 plane-of-array irradiance to the NZERTF measurement, with cross-validation.

Candidates (simplest first): M0 one factor | M1 factor per season | M2 factor per hour-of-day block |
M3 affine (a + b G) | M4 empirical quantile mapping. Folds: leave-one-week-out and leave-one-month-out.
Metrics on held-out data only: irradiation bias (sum), daily RMSE, hourly RMSE.
"""
import json
import numpy as np
import pandas as pd
from data_io import ROOT, build_nist_table, load_pvgis, load_config
from baseline import valid_mask
from pv_model import pvwatts_ac_kwh

def prep(cfg):
    t, _ = build_nist_table(cfg); pg = load_pvgis(cfg)
    m = valid_mask(t, "pv_only")                       # PV, G, T valid and day not excluded
    d = t[m].join(pg.rename(columns={"G": "G_era", "T2m": "T_era"}), how="inner")
    d = d.dropna(subset=["G", "G_era", "T_era", "t_mod"])
    loc = d.index.tz_localize(None)
    d["hod"] = loc.hour; d["month"] = loc.month; d["week"] = ((loc - loc[0]).days // 7).astype(int)
    d["season"] = (loc.month % 12) // 3                # 0 DJF,1 MAM,2 JJA,3 SON
    d["date"] = loc.normalize()
    return d

# ---- candidate fits: each returns a predictor f(G_era_array, rows)->G_corrected
def fit_m0(tr):
    k = tr["G"].sum() / tr["G_era"].sum(); return lambda x, r: k * x
def fit_m1(tr):
    k = tr.groupby("season").apply(lambda g: g["G"].sum() / g["G_era"].sum(), include_groups=False)
    k0 = tr["G"].sum() / tr["G_era"].sum()
    return lambda x, r: x * r["season"].map(k).fillna(k0).values
def fit_m2(tr):
    b = lambda h: np.digitize(h, [9, 12, 15])         # 4 daylight blocks
    k = tr.groupby(b(tr["hod"])).apply(lambda g: g["G"].sum() / max(g["G_era"].sum(), 1e-9), include_groups=False)
    return lambda x, r: x * pd.Series(b(r["hod"].values)).map(k).values
def fit_m3(tr):
    A = np.c_[np.ones(len(tr)), tr["G_era"].values]; co = np.linalg.lstsq(A, tr["G"].values, rcond=None)[0]
    return lambda x, r: np.maximum(co[0] + co[1] * x, 0) * (x > 0)
def fit_m4(tr):
    q = np.linspace(0, 1, 201); th = 5.0            # daylight threshold W/m2 for both series
    qe = np.quantile(tr["G_era"][tr["G_era"] > th], q); qm = np.quantile(tr["G"][tr["G"] > th], q)
    return lambda x, r: np.where(x > th, np.interp(x, qe, qm), 0.0)
MODELS = {"M0 single factor": fit_m0, "M1 season factor": fit_m1, "M2 hour-block factor": fit_m2,
          "M3 affine": fit_m3, "M4 quantile map": fit_m4}

def cv(d, fold_col):
    folds = sorted(d[fold_col].unique()); out = {}
    for name, fit in MODELS.items():
        pred = pd.Series(index=d.index, dtype=float)
        for f in folds:
            te = d[fold_col] == f
            pred[te] = fit(d[~te])(d.loc[te, "G_era"].values, d[te])
        e = pred - d["G"]
        dd = pd.DataFrame({"p": pred, "o": d["G"], "date": d["date"]}).groupby("date").sum() / 1000.0   # kWh/m2/day
        out[name] = dict(bias_pct=100 * e.sum() / d["G"].sum(), rmse_hourly=float(np.sqrt((e ** 2).mean())),
                         rmse_daily_kwh_m2=float(np.sqrt(((dd.p - dd.o) ** 2).mean())),
                         rmse_daily_rel_pct=float(100 * np.sqrt(((dd.p - dd.o) ** 2).mean()) / dd.o.mean()))
    raw = d["G_era"] - d["G"]
    dd = pd.DataFrame({"p": d["G_era"], "o": d["G"], "date": d["date"]}).groupby("date").sum() / 1000.0
    out["uncorrected ERA5"] = dict(bias_pct=100 * raw.sum() / d["G"].sum(), rmse_hourly=float(np.sqrt((raw ** 2).mean())),
                                   rmse_daily_kwh_m2=float(np.sqrt(((dd.p - dd.o) ** 2).mean())),
                                   rmse_daily_rel_pct=float(100 * np.sqrt(((dd.p - dd.o) ** 2).mean()) / dd.o.mean()))
    return out

def fit_tmod(d):
    """Module temperature on daylight hours (G>100 W/m2): T = Tair + c*G  versus  T = Tair + a + c*G. Week-fold CV."""
    res = {}
    dd = d[d["G"] > 100]
    for src, col in (("ERA5 T2m", "T_era"), ("measured roof T", "t_out")):
        y = (dd["t_mod"] - dd[col]).values; x = dd["G"].values; wk = dd["week"].values
        for form in ("origin", "intercept"):
            err = []
            for f in np.unique(wk):
                te = wk == f
                if form == "origin": c = (x[~te] * y[~te]).sum() / (x[~te] ** 2).sum(); a = 0.0
                else: c, a = np.polyfit(x[~te], y[~te], 1)
                err.append(y[te] - (a + c * x[te]))
            e = np.concatenate(err)
            if form == "origin": c_all, a_all = (x * y).sum() / (x ** 2).sum(), 0.0
            else: c_all, a_all = np.polyfit(x, y, 1)
            res[f"{src} | {form}"] = dict(c=float(c_all), a=float(a_all), cv_rmse_C=float(np.sqrt((e ** 2).mean())), cv_bias_C=float(e.mean()))
    return res

def paired(d, nb=5000, seed=2):
    """Paired bootstrap over weeks: difference in daily MSE, M0 minus M1 (positive = M1 better)."""
    P = {}
    for name, fit in (("M0", fit_m0), ("M1", fit_m1)):
        p = pd.Series(index=d.index, dtype=float)
        for f in sorted(d["week"].unique()):
            te = d["week"] == f; p[te] = fit(d[~te])(d.loc[te, "G_era"].values, d[te])
        P[name] = p
    df = pd.DataFrame({"o": d["G"], "m0": P["M0"], "m1": P["M1"], "date": d["date"], "week": d["week"]})
    day = df.groupby("date").agg(o=("o", "sum"), m0=("m0", "sum"), m1=("m1", "sum"), week=("week", "first")) / 1000.0
    day["week"] = df.groupby("date")["week"].first()
    day["dse"] = (day.m0 - day.o) ** 2 - (day.m1 - day.o) ** 2
    w = day.groupby("week")["dse"].agg(["sum", "count"]); rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(w), (nb, len(w))); diff = w["sum"].values[ix].sum(1) / w["count"].values[ix].sum(1)
    return dict(mean_mse_gain=float(day["dse"].mean()), ci95=[float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))])

def boot_factor(d, nboot=10000, seed=1):
    """Weekly block bootstrap of the single site factor k = sum(G)/sum(G_era)."""
    rng = np.random.default_rng(seed)
    w = d.groupby("week").agg(g=("G", "sum"), e=("G_era", "sum"))
    idx = rng.integers(0, len(w), size=(nboot, len(w)))
    k = w["g"].values[idx].sum(1) / w["e"].values[idx].sum(1)
    return k

def annual_table(cfg, k, c, src="T_era"):
    pg = load_pvgis(cfg); a = cfg["array"]
    G = pg["G"] * k; T = pg["T2m"] + c * G
    e = pvwatts_ac_kwh(G.values, T.values, a["kwp"], a["eta_stc_pvwatts"], a["gamma_pmp_per_K"], a["t_ref_c"], a["inverter_ac_kw"])
    yr = pg.index.year
    # PVGIS series starts 19:00 EST on 31 Dec 2012: use calendar years 2013-2022 (complete) + 2023 up to 31 Dec 18:00; drop 2012 stub
    tab = pd.DataFrame({"year": yr, "ERA5_raw_kwh_m2": pg["G"].values / 1000, "G_kwh_m2": G.values / 1000, "E_ac_kwh": e}).groupby("year").sum()
    n = pd.Series(yr).value_counts().sort_index()
    return tab.loc[[y for y in tab.index if 2013 <= y <= 2023 and n[y] >= 8700]]

def main():
    cfg = load_config(); d = prep(cfg)
    res = {"n_hours_fit": int(len(d)), "n_weeks": int(d["week"].nunique())}
    res["cv_leave_one_week_out"] = cv(d, "week")
    res["cv_leave_one_month_out"] = cv(d, "month")
    res["tmod"] = fit_tmod(d)
    res["paired_M0_vs_M1"] = paired(d)
    k_all = d["G"].sum() / d["G_era"].sum()
    kb = boot_factor(d)
    res["k_single"] = float(k_all); res["k_boot_pct"] = {p: float(np.percentile(kb, p)) for p in (5, 50, 95)}; res["k_boot_sd"] = float(kb.std())
    c = res["tmod"]["ERA5 T2m | origin"]["c"]
    tab = annual_table(cfg, k_all, c)
    res["annual_kwh_m2_raw_mean"] = float(tab["ERA5_raw_kwh_m2"].mean()); res["annual_kwh_m2_raw_sd"] = float(tab["ERA5_raw_kwh_m2"].std())
    res["annual_E_ac_pvwatts_mean_kwh"] = float(tab["E_ac_kwh"].mean()); res["annual_E_ac_sd_kwh"] = float(tab["E_ac_kwh"].std())
    res["annual_table"] = tab.round(1).reset_index().to_dict("records")
    # position of the measured year within the 11 ERA5 years (same Feb-Jan window is not available: use calendar 2015)
    res["test_year_era_rank"] = int(tab["ERA5_raw_kwh_m2"].rank().loc[2015])
    json.dump(res, open(ROOT / "outputs/site_adapt.json", "w"), indent=1)
    d.to_pickle(ROOT / "outputs/siteadapt_frame.pkl")
    return res

if __name__ == "__main__":
    r = main()
    for k in ("cv_leave_one_week_out", "cv_leave_one_month_out"):
        print(k); print(pd.DataFrame(r[k]).T.round(3).to_string())
    print(json.dumps({k: r[k] for k in ("n_hours_fit", "n_weeks", "tmod", "k_single", "k_boot_pct", "k_boot_sd", "annual_kwh_m2_raw_mean", "annual_kwh_m2_raw_sd", "annual_E_ac_pvwatts_mean_kwh", "annual_E_ac_sd_kwh", "test_year_era_rank")}, indent=1))
    print(pd.DataFrame(r["annual_table"]).to_string(index=False))
