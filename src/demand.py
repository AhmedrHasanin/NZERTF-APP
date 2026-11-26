"""Phase 3: demand sampler joint with weather (analog days) and its cross-validation.

Pool = measured NZERTF days (365). For any ERA5 day we pick one of its K nearest pool days by
daily-mean ERA5 T2m (same source on both sides, so no bias correction is needed), optionally plus
day type, season distance and daily irradiation. The hourly load profile of the chosen day is used.
"""
import json
import numpy as np
import pandas as pd
from data_io import ROOT, build_nist_table, load_pvgis, load_config

DROP_RANGES = [("2015-02-05", "2015-02-06"),   # log: thermostat set-point/time-response test
               ("2015-05-30", "2015-06-01")]   # log: heat pump out of service

def era5_days(cfg):
    """ERA5 as (n_days, 24) arrays of G and T2m, EST days, Feb 29 dropped. Index: dates."""
    pg = load_pvgis(cfg); pg = pg.copy(); pg.index = pg.index.tz_localize(None)
    pg = pg[(pg.index >= "2013-01-01") & (pg.index < "2024-01-01")]
    pg = pg[~((pg.index.month == 2) & (pg.index.day == 29))]
    full = pd.date_range("2013-01-01", "2023-12-31 23:00", freq="h"); full = full[~((full.month == 2) & (full.day == 29))]
    pg = pg.reindex(full); pg["G"] = pg["G"].fillna(0.0); pg["T2m"] = pg["T2m"].ffill()   # last 5 evening hours of 2023 missing: G=0
    dates = pg.index.normalize().unique()
    G = pg["G"].values.reshape(len(dates), 24); T = pg["T2m"].values.reshape(len(dates), 24)
    return pd.DatetimeIndex(dates), G, T

def measured_pool(cfg):
    t, _ = build_nist_table(cfg); t = t.copy(); t.index = t.index.tz_localize(None)
    t["date"] = t.index.normalize(); t["hod"] = t.index.hour
    ninv = t.groupby("date")["load_invalid"].sum()
    # gap fill (<=3 invalid h in a day): mean of valid hours with same month, hour of day, day type
    t["wk"] = t.index.dayofweek >= 5
    key = [t.index.month, t["hod"], t["wk"]]
    mean_ref = t["load_kwh"].groupby(key).transform("mean")
    filled = t["load_kwh"].fillna(mean_ref)
    L = filled.values.reshape(-1, 24); dates = pd.DatetimeIndex(sorted(t["date"].unique()))
    keep = (ninv.reindex(dates).values <= 3)
    for a, b in DROP_RANGES: keep &= ~((dates >= a) & (dates <= b))
    return dates, L, keep, ninv.reindex(dates).values

def crps_ens(ens, y):
    """ens (n,K), y (n,). Mean CRPS of an ensemble forecast."""
    a = np.abs(ens - y[:, None]).mean(1)
    b = np.abs(ens[:, :, None] - ens[:, None, :]).mean((1, 2))
    return a - 0.5 * b

def feats(dates, T, G, w_doy, w_dt, w_g, sT, sG):
    Tm = T.mean(1); Gd = G.sum(1) / 1000.0
    doy = dates.dayofyear.values.astype(float); wk = (dates.dayofweek.values >= 5).astype(float)
    return Tm, Gd, doy, wk

def knn(tgt, pool, K, w_doy, w_dt, w_g, sT, sG, exclude=None, w_dow=0.0):
    """Indices (n_tgt,K) of nearest pool days. tgt/pool: dict Tm,Gd,doy,wk. exclude: boolean (n_tgt,n_pool) mask."""
    d = np.abs(tgt["Tm"][:, None] - pool["Tm"][None, :]) / sT
    dd = np.abs(tgt["doy"][:, None] - pool["doy"][None, :]); dd = np.minimum(dd, 365 - dd)
    d = d + w_doy * dd / 30.0 + w_dt * (tgt["wk"][:, None] != pool["wk"][None, :]) + w_g * np.abs(tgt["Gd"][:, None] - pool["Gd"][None, :]) / sG
    if w_dow: d = d + w_dow * (tgt["dow"][:, None] != pool["dow"][None, :])
    if exclude is not None: d = np.where(exclude, np.inf, d)
    return np.argsort(d, axis=1)[:, :K]

def run_cv(cfg):
    dates_e, Ge, Te = era5_days(cfg)
    dm, L, keep, ninv = measured_pool(cfg)
    pos = {d: i for i, d in enumerate(dates_e)}; ix = np.array([pos[d] for d in dm])
    Tm = Te[ix].mean(1); Gd = Ge[ix].sum(1) / 1000.0
    f = dict(Tm=Tm, Gd=Gd, doy=dm.dayofyear.values.astype(float), wk=(dm.dayofweek.values >= 5).astype(float), dow=dm.dayofweek.values.astype(float))
    yday = L.sum(1)                                    # actual daily kWh
    P = np.where(keep)[0]; sT = Tm[P].std(); sG = Gd[P].std()
    sub = lambda m: {k: v[m] for k, v in f.items()}
    tg, pl = sub(P), sub(P)
    doyd = np.abs(tg["doy"][:, None] - pl["doy"][None, :]); doyd = np.minimum(doyd, 365 - doyd)
    excl = doyd <= 3                                   # leave-neighbourhood-out (+-3 days) to avoid leakage
    out = {}
    def score(name, K, w_doy=0., w_dt=0., w_g=0., w_dow=0.):
        nn = knn(tg, pl, K, w_doy, w_dt, w_g, sT, sG, excl, w_dow)
        ens = yday[P][nn]; c = crps_ens(ens, yday[P])
        out[name] = dict(K=K, w_doy=w_doy, w_dt=w_dt, w_g=w_g, crps=float(c.mean()), rmse_mean=float(np.sqrt(((ens.mean(1) - yday[P]) ** 2).mean())), _c=c)
    # A0: no temperature information (same season only): window by day of year
    nn = np.argsort(np.where(excl, np.inf, doyd), axis=1)[:, :30]; ens = yday[P][nn]; c = crps_ens(ens, yday[P])
    out["A0 season only (30 nearest in doy)"] = dict(K=30, crps=float(c.mean()), rmse_mean=float(np.sqrt(((ens.mean(1) - yday[P]) ** 2).mean())), _c=c)
    for K in (3, 5, 10, 20): score(f"A1 T only K={K}", K)
    for K in (5, 10): score(f"A1b T+doy(0.5) K={K}", K, w_doy=0.5)
    for K in (5, 10, 15, 20): score(f"A1c T+daytype(hard) K={K}", K, w_dt=100.0)
    for K in (5, 10, 15, 20): score(f"A1d T+dayofweek(hard) K={K}", K, w_dow=100.0)
    for K in (10, 15): score(f"A1e T+daytype+doy(0.5) K={K}", K, w_dt=100.0, w_doy=0.5)
    for K in (10, 15): score(f"A2 T+daytype+G(0.5) K={K}", K, w_dt=100.0, w_g=0.5)
    base = out["A1c T+daytype(hard) K=10"]["_c"]; rep = {}
    rng = np.random.default_rng(3)
    for k, v in out.items():
        diff = v["_c"] - base                             # >0 means worse than reference A1c K=10
        bs = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
        rep[k] = {kk: vv for kk, vv in v.items() if kk != "_c"}; rep[k]["crps_minus_ref_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    # joint-behaviour test: seasonal correlation of daily load with daily irradiation
    nn = knn(tg, pl, 10, 0, 100.0, 0, sT, sG, excl); pred = yday[P][nn].mean(1)
    nn0 = np.argsort(np.where(excl, np.inf, doyd), axis=1)[:, :30]; pred0 = yday[P][nn0].mean(1)
    seas = ((dm[P].month % 12) // 3).values; g = Gd[P]
    jt = {}
    for s, nm in enumerate(["DJF", "MAM", "JJA", "SON"]):
        m = seas == s
        jt[nm] = dict(actual=float(np.corrcoef(g[m], yday[P][m])[0, 1]), A1=float(np.corrcoef(g[m], pred[m])[0, 1]), A0=float(np.corrcoef(g[m], pred0[m])[0, 1]))
    # weekday effect on residual of load vs T
    co = np.polyfit(Tm[P], yday[P], 2); res = yday[P] - np.polyval(co, Tm[P]); wk = f["wk"][P] == 1
    day_eff = dict(weekday_resid_mean=float(res[~wk].mean()), weekend_resid_mean=float(res[wk].mean()), resid_sd=float(res.std()))
    # T range coverage of ERA5 days
    Tall = Te.mean(1); lo, hi = Tm[P].min(), Tm[P].max()
    cov = dict(pool_T_range=[float(lo), float(hi)], era5_share_below=float((Tall < lo - 1).mean()), era5_share_above=float((Tall > hi + 1).mean()))
    info = dict(n_pool=int(len(P)), n_dropped=int((~keep).sum()), annual_kwh_filled=float(L.sum()), daily_kwh_mean=float(yday[P].mean()), daily_kwh_sd=float(yday[P].std()))
    return dict(info=info, cv=rep, joint=jt, day_effect=day_eff, coverage=cov)

if __name__ == "__main__":
    cfg = load_config(); r = run_cv(cfg)
    json.dump(r, open(ROOT / "outputs/demand_cv.json", "w"), indent=1)
    print(r["info"]); print(pd.DataFrame(r["cv"]).T[["crps", "rmse_mean", "crps_minus_ref_ci95"]].round(3).to_string())
    print(pd.DataFrame(r["joint"]).T.round(2).to_string()); print(r["day_effect"]); print(r["coverage"])


# ---------------------------------------------------------------- production sampler and its validation
K_SEL = 10   # chosen by cross-validation (T + hard day type, K=10)

def build_analogs(cfg, K=K_SEL):
    """Analog table for every ERA5 day: K nearest pool days (same day type) by daily-mean ERA5 T2m."""
    dates_e, Ge, Te = era5_days(cfg); dm, L, keep, _ = measured_pool(cfg)
    pos = {d: i for i, d in enumerate(dates_e)}; ix = np.array([pos[d] for d in dm])
    P = np.where(keep)[0]
    pool = dict(Tm=Te[ix].mean(1)[P], Gd=np.zeros(len(P)), doy=dm.dayofyear.values[P].astype(float), wk=(dm.dayofweek.values[P] >= 5).astype(float))
    tgt = dict(Tm=Te.mean(1), Gd=np.zeros(len(dates_e)), doy=dates_e.dayofyear.values.astype(float), wk=(dates_e.dayofweek.values >= 5).astype(float))
    nn = knn(tgt, pool, K, 0, 100.0, 0, pool["Tm"].std(), 1.0)
    np.savez_compressed(ROOT / "outputs/analogs.npz", pool_load=L[P], cand=nn, dates=dates_e.values.astype("datetime64[D]"), G=Ge, T=Te,
                        pool_dates=dm[P].values.astype("datetime64[D]"), pool_T=pool["Tm"])
    return L[P], nn, dates_e, Ge, Te

def validate_synthetic(cfg, nrep=200, seed=7):
    L, nn, dates_e, Ge, Te = build_analogs(cfg); rng = np.random.default_rng(seed)
    dm, Lm, keep, _ = measured_pool(cfg); P = np.where(keep)[0]; ym = Lm.sum(1)
    yrs = dates_e.year.values; res = {}
    ann = []
    for _ in range(nrep):
        pick = nn[np.arange(len(nn)), rng.integers(0, nn.shape[1], len(nn))]
        d = L[pick].sum(1); ann.append(pd.Series(d).groupby(yrs).sum().values)
    ann = np.array(ann)
    res["annual_load_kwh"] = dict(measured_filled=float(Lm.sum()), synth_mean=float(ann.mean()), synth_sd_total=float(ann.std()),
                                  sd_between_weather_years=float(ann.mean(0).std(ddof=1)), sd_within_year_picks=float(ann.std(0).mean()),
                                  per_year_mean=[float(x) for x in ann.mean(0)])
    # daily-kWh quantiles per season: measured pool vs synthetic
    pick = nn[np.arange(len(nn)), rng.integers(0, K_SEL, len(nn))]; syn = L[pick].sum(1)
    seas_e = ((dates_e.month % 12) // 3).values; seas_m = ((dm[P].month % 12) // 3).values
    q = {}
    for s, nm in enumerate(["DJF", "MAM", "JJA", "SON"]):
        q[nm] = dict(meas=[float(x) for x in np.percentile(ym[P][seas_m == s], [10, 50, 90])], synth=[float(x) for x in np.percentile(syn[seas_e == s], [10, 50, 90])])
    res["daily_kwh_p10_50_90"] = q
    # mean diurnal profile (weekday), relative RMSE
    wkm = dm[P].dayofweek.values < 5; wke = dates_e.dayofweek.values < 5
    pm = L[wkm[: len(L)]].mean(0) if False else Lm[P][wkm].mean(0); ps = L[pick][wke].mean(0)
    res["diurnal_weekday_rel_rmse"] = float(np.sqrt(((pm - ps) ** 2).mean()) / pm.mean())
    # joint behaviour with single random draws: corr(daily G, daily load) per season; ERA5 weather of the measured dates
    pos = {d: i for i, d in enumerate(dates_e)}; ixm = np.array([pos[d] for d in dm[P]])
    g = Ge[ixm].sum(1) / 1000.0; jt = {}
    nnm = nn[ixm]; cs = []
    for _ in range(nrep):
        pk = nnm[np.arange(len(nnm)), rng.integers(0, K_SEL, len(nnm))]; cs.append(L[pk].sum(1))
    cs = np.array(cs)
    # independent sampling (same season, no T): random pool day within +-15 doy
    doyp = dm[P].dayofyear.values; ci = []
    for _ in range(nrep):
        pk = np.array([rng.choice(np.where(np.minimum(abs(doyp - d), 365 - abs(doyp - d)) <= 15)[0]) for d in doyp]); ci.append(ym[P][pk])
    ci = np.array(ci)
    for s, nm in enumerate(["DJF", "MAM", "JJA", "SON"]):
        m = seas_m == s
        jt[nm] = dict(actual=float(np.corrcoef(g[m], ym[P][m])[0, 1]), analog=float(np.mean([np.corrcoef(g[m], c[m])[0, 1] for c in cs])),
                      independent=float(np.mean([np.corrcoef(g[m], c[m])[0, 1] for c in ci])))
    res["corr_G_load_single_draw"] = jt
    # corr of daily T with load
    res["corr_T_load"] = dict(actual=float(np.corrcoef(Te[ixm].mean(1), ym[P])[0, 1]), analog=float(np.mean([np.corrcoef(Te[ixm].mean(1), c)[0, 1] for c in cs])),
                              independent=float(np.mean([np.corrcoef(Te[ixm].mean(1), c)[0, 1] for c in ci])))
    return res

if __name__ == "__main__" and True:
    v = validate_synthetic(load_config()); json.dump(v, open(ROOT / "outputs/demand_validation.json", "w"), indent=1)
    print(json.dumps({k: v[k] for k in v if k != "annual_load_kwh"}, indent=1)); a = dict(v["annual_load_kwh"]); a.pop("per_year_mean"); print(a)
