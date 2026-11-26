"""Phase 4: tariff price path, model error, snow loss and capex diagnostics (data-driven where possible)."""
import json
import numpy as np
import pandas as pd
from scipy import stats
from data_io import ROOT, load_config, load_eia_md_residential, load_cpi, build_nist_table, load_pvgis
from pv_model import pvwatts_ac_kwh
from baseline import valid_mask

def real_changes(cfg):
    p = load_eia_md_residential(cfg); c = load_cpi(cfg)
    real = p * c.loc[2020] / c.reindex(p.index)          # real 2020 USD cents/kWh
    g = real.pct_change().dropna()
    # out-of-sample check 2020 -> 2025 (EIA annual final values; CPI-U from FRED)
    ce = cfg["cpi_extra"]; e = cfg["eia_md_residential_cents"]
    real_2024 = e["y2024"] * c.loc[2020] / (ce["y2024"] * c.loc[2020] / c.loc[2020]) if False else None
    cum_2020_2025 = (e["y2025"] / p.loc[2020]) / (ce["y2025"] / c.loc[2020]) - 1.0
    cum_2020_2024 = (e["y2024"] / p.loc[2020]) / (ce["y2024"] / c.loc[2020]) if False else (e["y2024"] / p.loc[2020]) / (ce["y2024"] / c.loc[2020]) - 1.0
    ch_2025 = (e["y2025"] / e["y2024"]) / (ce["y2025"] / ce["y2024"]) - 1.0
    return real, g, dict(cum_2020_2025=float(cum_2020_2025), cum_2020_2024=float(cum_2020_2024), change_2024_2025=float(ch_2025))

def mbb_paths(g, n_years, n, b, rng):
    """Moving-block bootstrap of annual changes. Returns (n, n_years) change paths."""
    g = np.asarray(g); m = len(g); nb = int(np.ceil(n_years / b))
    st = rng.integers(0, m - b + 1, size=(n, nb))
    idx = (st[:, :, None] + np.arange(b)[None, None, :]).reshape(n, -1)[:, :n_years]
    return g[idx]

def crps_sample(ens, y):
    ens = np.sort(ens); m = len(ens)
    a = np.abs(ens - y).mean()
    # E|X-X'| via sorted formula
    b = (2 * np.sum((np.arange(1, m + 1) * 2 - m - 1) * ens)) / (m * m)
    return a - 0.5 * b

def cv_block_length(g, horizon=5, bs=(1, 2, 3, 5), origins=range(2000, 2016), nsamp=2000, seed=11):
    """Rolling-origin CV: predict the cumulative log real change over `horizon` years from data up to the origin."""
    rng = np.random.default_rng(seed); res = {b: [] for b in bs}
    for T in origins:
        tr = g[g.index <= T].values; y = np.log1p(g.loc[T + 1: T + horizon].values).sum()
        for b in bs:
            p = np.log1p(mbb_paths(tr, horizon, nsamp, b, rng)).sum(1); res[b].append(crps_sample(p, y))
    return {int(b): float(np.mean(v)) for b, v in res.items()}, {int(b): v for b, v in res.items()}

def price_path_diag(cfg):
    real, g, oos = real_changes(cfg); rng = np.random.default_rng(5)
    cv_mean, cv_all = cv_block_length(g)
    out = dict(n_changes=int(len(g)), mean_real_change=float(g.mean()), sd_real_change=float(g.std()), skew=float(stats.skew(g)),
               lag1_autocorr=float(g.autocorr(1)), cv_crps_by_block=cv_mean, out_of_sample=oos)
    # paired differences vs b=1 over origins
    out["cv_crps_diff_vs_b1_mean"] = {b: float(np.mean(np.array(cv_all[b]) - np.array(cv_all[1]))) for b in cv_all}
    # 25-year cumulative real factor, full pool vs pool without the 2006-2009 regime jump
    for nm, pool in (("full", g), ("without_2006_2009", g[~g.index.isin([2006, 2007, 2008, 2009])])):
        f = np.expm1(np.log1p(mbb_paths(pool.values, 25, 20000, 3, rng)).sum(1))
        out[f"cum25_real_change_{nm}"] = {f"P{p}": float(np.percentile(f, p)) for p in (10, 50, 90)}
    # where does the realised 2020->2025 change sit in the bootstrap distribution of 5-year changes?
    f5 = np.expm1(np.log1p(mbb_paths(g.values, 5, 20000, 3, rng)).sum(1))
    out["oos_percentile_2020_2025"] = float((f5 < oos["cum_2020_2025"]).mean())
    out["regime_years"] = {int(y): float(v) for y, v in g.loc[2005:2010].items()}
    return out, g

def model_error_and_snow(cfg, nboot=10000, seed=21):
    """Model error r = E_meas/E_sim (weekly block bootstrap) and snow-loss profile from the log-flagged snow days."""
    from site_adapt import prep
    d = prep(cfg); a = cfg["array"]
    sim = pvwatts_ac_kwh(d["G"], d["t_mod"], a["kwp"], a["eta_stc_pvwatts"], a["gamma_pmp_per_K"], a["t_ref_c"], a["inverter_ac_kw"])
    d = d.assign(sim=sim)
    wk = d.groupby("week").agg(m=("pv_kwh", "sum"), s=("sim", "sum")); rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(wk), (nboot, len(wk))); r = wk["m"].values[ix].sum(1) / wk["s"].values[ix].sum(1)
    # snow: expected energy from ERA5 (site-adjusted) vs measured PV, on valid PV hours of flagged snow days
    t, _ = build_nist_table(cfg); pg = load_pvgis(cfg); k = d["G"].sum() / d["G_era"].sum(); c = 0.0279
    t = t.join(pg.rename(columns={"G": "G_era", "T2m": "T_era"}), how="inner")
    t["exp"] = pvwatts_ac_kwh(k * t["G_era"], t["T_era"] + c * k * t["G_era"], a["kwp"], a["eta_stc_pvwatts"], a["gamma_pmp_per_K"], a["t_ref_c"], a["inverter_ac_kw"]) * r.mean()
    ok = ~t["pv_invalid"]
    loc = t.index.tz_localize(None); t["month"] = loc.month
    sn = t[ok & t["flag_snow"]]; allv = t[ok & ~t["flag_outage"] & ~t["flag_shutdown"]]
    lost = (sn["exp"] - sn["pv_kwh"]).groupby(sn["month"]).sum()
    tot = allv["exp"].groupby(allv["month"]).sum()
    prof = (lost / tot).reindex(range(1, 13)).fillna(0.0)
    ann = float(lost.sum() / allv["exp"].sum())
    return r, dict(r_mean=float(r.mean()), r_sd=float(r.std()), r_p5_p95=[float(np.percentile(r, 5)), float(np.percentile(r, 95))],
                   snow_loss_month_frac={int(m): float(v) for m, v in prof.items()}, snow_loss_annual_frac=ann,
                   snow_days_pv_hours=int(len(sn)), snow_exp_kwh=float(sn["exp"].sum()), snow_meas_kwh=float(sn["pv_kwh"].sum()))

def capex_check(cfg):
    q = np.array(cfg["capex"]["usd_per_w_p20_p50_p80_2024usd"]); cp = cfg["cpi_extra"]; c = load_cpi(cfg)
    to2025 = cp["y2025"] / cp["y2024"]; q = q * to2025
    mu = np.log(q[1]); s20 = (mu - np.log(q[0])) / stats.norm.ppf(0.8); s80 = (np.log(q[2]) - mu) / stats.norm.ppf(0.8)
    sig = 0.5 * (s20 + s80)
    fit = np.exp(mu + sig * stats.norm.ppf([0.2, 0.5, 0.8]))
    nist_2014 = 28608 / 10240; nist_2025 = nist_2014 * cp["y2025"] / c.loc[2014]
    return dict(q2025_usd_w=[float(x) for x in q], mu=float(mu), sigma=float(sig), sigma_lo_hi=[float(s20), float(s80)], refit_quantiles=[float(x) for x in fit],
                nist_2014_usd_w=float(nist_2014), nist_in_2025usd_w=float(nist_2025), cpi_ratio_2024_2025=float(to2025),
                om_2025usd=float(cfg["om_usd_per_year_2014"] * cp["y2025"] / c.loc[2014]), inverter_2025usd=float(cfg["inverter"]["cost_usd_2014"] * cp["y2025"] / c.loc[2014]))

if __name__ == "__main__":
    cfg = load_config(); pp, g = price_path_diag(cfg); r, ms = model_error_and_snow(cfg); cx = capex_check(cfg)
    np.save(ROOT / "outputs/price_changes.npy", g.values); np.save(ROOT / "outputs/price_change_years.npy", g.index.values)
    np.save(ROOT / "outputs/r_boot.npy", r)
    json.dump(dict(price_path=pp, model_error_snow=ms, capex=cx), open(ROOT / "outputs/inputs_phase4.json", "w"), indent=1)
    print(json.dumps(dict(price_path=pp, model_error_snow=ms, capex=cx), indent=1))
