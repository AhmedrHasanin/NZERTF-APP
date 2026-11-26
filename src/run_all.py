"""Phase 5/6: main Monte Carlo, convergence, Sobol, netting error, sensitivity appendix, figures."""
import copy, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data_io import ROOT, load_config
from mc import default_params, run, summarize, convergence, sobol, evaluate, layout

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
BLUE, ORANGE = "#2a78d6", "#eb6834"
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
                     "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 8, "lines.linewidth": 1.6})
OUT = {"E1": ("Annual AC energy, year 1", "MWh", 1e-3), "bill1": ("Annual bill with PV, year 1", "USD", 1.0),
       "npv": ("NPV, 25 years", "kUSD", 1e-3), "lcoe": ("LCOE", "USD/kWh", 1.0)}

def fig_dists(o, path):
    fig, ax = plt.subplots(2, 4, figsize=(7.2, 3.5))
    for j, (k, (ttl, unit, sc)) in enumerate(OUT.items()):
        x = o[k] * sc; a, b = ax[0, j], ax[1, j]
        a.hist(x, bins=50, color=BLUE, edgecolor=SURF, linewidth=0.4); a.set_title(ttl, fontsize=8, color=INK); a.set_yticks([])
        a.set_xlim(np.percentile(x, 0.2), np.percentile(x, 99.8)); a.sharex(b); a.tick_params(labelbottom=False)
        xs = np.sort(x); ex = 100 * (1 - np.arange(1, len(xs) + 1) / len(xs)); b.plot(xs, ex, color=BLUE)
        for p, ls in ((10, ":"), (50, "-"), (90, ":")):
            v = np.percentile(x, 100 - p); b.vlines(v, 0, p, color=INK2, lw=0.7); b.hlines(p, xs[0], v, color=INK2, lw=0.7)
        b.set_xlabel(unit); b.set_ylim(0, 100); b.set_yticks([10, 50, 90]); b.set_yticklabels(["P10", "P50", "P90"] if j == 0 else ["10", "50", "90"])
        if j == 0: b.set_ylabel("exceedance (%)")
    fig.tight_layout(); fig.savefig(path); plt.close(fig)

def fig_sobol(S, path):
    names = {"weather": "weather year", "demand": "demand draw", "site": "site factor", "model": "model error", "snow": "snow", "degradation": "degradation",
             "capex": "capex", "discount": "discount rate", "price": "price path", "inverter": "inverter", "share": "credit share"}
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 3.0), sharey=True)
    order = sorted(S["npv"], key=lambda g: -S["npv"][g]["ST"]); y = np.arange(len(order))
    for j, (k, (ttl, _, _)) in enumerate(OUT.items()):
        a = ax[j]
        a.barh(y - 0.18, [S[k][g]["S1"] for g in order], height=0.32, color=BLUE, label="first order $S_i$", edgecolor=SURF, linewidth=1)
        a.barh(y + 0.18, [S[k][g]["ST"] for g in order], height=0.32, color=ORANGE, label="total order $S_{Ti}$", edgecolor=SURF, linewidth=1)
        for dy, key in ((-0.18, "S1"), (0.18, "ST")):
            lo = np.array([S[k][g][key + "_ci"][0] for g in order]); hi = np.array([S[k][g][key + "_ci"][1] for g in order])
            a.hlines(y + dy, lo, hi, color=INK, lw=0.8)
        a.set_title(ttl, fontsize=8, color=INK); a.set_xlim(0, 1.0); a.grid(axis="y", visible=False)
    ax[0].set_yticks(y); ax[0].set_yticklabels([names[g] for g in order]); ax[0].invert_yaxis()
    ax[0].legend(frameon=False, fontsize=7, loc="lower right"); fig.supxlabel("variance share", fontsize=8, color=INK2)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)

def fig_price(p, path):
    g = p["g"]; sl, M = layout(p); rng = np.random.default_rng(3); n = 20000; b = p["block"]
    nb = int(np.ceil(25 / b)); st = rng.integers(0, len(g) - b + 1, (n, nb)); idx = (st[:, :, None] + np.arange(b)).reshape(n, -1)[:, :25]
    path_ = p["p0"] * 100 * np.concatenate([np.ones((n, 1)), np.cumprod(1 + g[idx][:, :24], axis=1)], 1)
    yrs = 2025 + np.arange(25); fig, ax = plt.subplots(figsize=(3.5, 2.5))
    ax.fill_between(yrs, np.percentile(path_, 10, 0), np.percentile(path_, 90, 0), color=BLUE, alpha=0.18, lw=0)
    ax.plot(yrs, np.percentile(path_, 50, 0), color=BLUE); ax.set_xlabel("year"); ax.set_ylabel("real price, cents/kWh (2025 USD)")
    ax.text(2049.5, np.percentile(path_, 90, 0)[-1], "P10 (exceeded 10%)", ha="right", va="bottom", fontsize=7, color=INK2)
    ax.text(2049.5, np.percentile(path_, 50, 0)[-1], "median", ha="right", va="bottom", fontsize=7, color=INK2)
    ax.text(2049.5, np.percentile(path_, 10, 0)[-1], "P90", ha="right", va="top", fontsize=7, color=INK2)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)

def fig_validation(path):
    sa = json.load(open(ROOT / "outputs/site_adapt.json")); dm = json.load(open(ROOT / "outputs/demand_cv.json"))
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5))
    cv = sa["cv_leave_one_week_out"]; names = list(cv); vals = [cv[n]["rmse_daily_rel_pct"] for n in names]; y = np.arange(len(names))
    ax[0].hlines(y, 15, vals, color=GRID, lw=1); ax[0].plot(vals, y, "o", color=BLUE, ms=6, mec=SURF, mew=1.2)
    ax[0].set_yticks(y); ax[0].set_yticklabels([n.replace("uncorrected ERA5", "no correction") for n in names], fontsize=7)
    ax[0].invert_yaxis(); ax[0].set_xlabel("daily irradiation RMSE, % of mean (leave-one-week-out)"); ax[0].set_xlim(15, 18.5); ax[0].grid(axis="y", visible=False)
    for yy, v in zip(y, vals): ax[0].text(v + 0.1, yy, f"{v:.1f}", va="center", fontsize=7, color=INK2)
    c = dm["cv"]; keys = ["A0 season only (30 nearest in doy)", "A1 T only K=10", "A1c T+daytype(hard) K=10", "A2 T+daytype+G(0.5) K=10"]
    lab = ["season only", "temperature", "temperature + day type", "temp. + day type + irradiation"]; v2 = [c[k]["crps"] for k in keys]; y2 = np.arange(4)
    ax[1].hlines(y2, 0, v2, color=GRID, lw=1); ax[1].plot(v2, y2, "o", color=BLUE, ms=6, mec=SURF, mew=1.2)
    ax[1].set_yticks(y2); ax[1].set_yticklabels(lab, fontsize=7); ax[1].invert_yaxis(); ax[1].grid(axis="y", visible=False); ax[1].set_xlim(0, 5)
    ax[1].set_xlabel("CRPS of daily load, kWh (lower is better)")
    for yy, v in zip(y2, v2): ax[1].text(v + 0.1, yy, f"{v:.2f}", va="center", fontsize=7, color=INK2)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)

def main():
    cfg = load_config(); p = default_params(cfg); res = {}
    o = run(p, cfg["monte_carlo"]["n_runs"]); res["summary"] = {k: summarize(o[k]) for k in OUT}
    res["p_npv_positive"] = float((o["npv"] > 0).mean()); res["bill0_mean"] = float(o["bill0"].mean())
    res["capex_usd"] = summarize(o["capex"])
    # normal-fit P90 versus empirical P90 (Dobos et al.)
    e = o["E1"]; res["E1_p90_normal_fit"] = float(e.mean() - 1.2816 * e.std(ddof=1)); res["E1_p90_empirical"] = float(np.percentile(e, 10))
    np.savez_compressed(ROOT / "outputs/mc_main.npz", **o)
    res["convergence"] = convergence(p, (2000, 5000, 10000, 20000))
    cv = res["convergence"]; mx = 0
    for k in cv[10000]:
        for q in cv[10000][k]: mx = max(mx, abs(cv[5000][k][q] / cv[10000][k][q] - 1) if abs(cv[10000][k][q]) > 1e-9 else 0)
    res["convergence_max_rel_change_5k_to_10k_P10_P50_P90"] = float(mx)
    # netting error: annual vs monthly (paired, same draws) and net-metering year start
    sl, M = layout(p); U = np.random.default_rng(cfg["random_seed"]).random((10000, M))
    base = evaluate(U, p); pa = copy.deepcopy(p); pa["netting"] = "annual"; ann = evaluate(U, pa); pj = copy.deepcopy(p); pj["start_month"] = 1; jan = evaluate(U, pj)
    res["netting_error"] = {"annual_minus_monthly_npv_mean": float((ann["npv"] - base["npv"]).mean()), "annual_minus_monthly_npv_absmax": float(np.abs(ann["npv"] - base["npv"]).max()),
                            "jan_start_minus_may_start_npv_mean": float((jan["npv"] - base["npv"]).mean()), "jan_start_minus_may_start_bill1_mean": float((jan["bill1"] - base["bill1"]).mean()),
                            "annual_minus_monthly_bill1_mean": float((ann["bill1"] - base["bill1"]).mean())}
    # sensitivity appendix: fixed structural alternatives (each still stochastic in all inputs)
    sc = {}
    def scen(name, f):
        q = copy.deepcopy(p); f(q); r = run(q, 10000); sc[name] = dict(E1=float(r["E1"].mean()), npv_mean=float(r["npv"].mean()), npv_sd=float(r["npv"].std(ddof=1)),
                                                                   p_pos=float((r["npv"] > 0).mean()), lcoe_mean=float(r["lcoe"].mean()), bill1_mean=float(r["bill1"].mean()))
    scen("base", lambda q: None)
    scen("capex -0.5 USD/W (LBNL 2025 installs, median shift)", lambda q: q.update(capex_shift_w=-0.5))
    scen("retail level Pepco 23.0 c/kWh, same credit 10.4-12.8 c", lambda q: q.update(p0=0.23, share=[10.4 / 23.0, 12.77 / 23.0]))
    def nopool(q):
        keep = ~np.isin(q["g_years"], [2006, 2007, 2008, 2009]); q["g"] = q["g"][keep]; q["g_years"] = q["g_years"][keep]
    scen("price pool without 2006-2009", nopool)
    scen("weather resampled by month blocks", lambda q: q.update(weather_unit="month"))
    scen("price block length 1", lambda q: q.update(block=1))
    scen("discount rate fixed 3.0% (DOE/FEMP)", lambda q: q.update(disc=[0.03, 0.03]))
    scen("credit share 0.45 (Pepco SOS/all-in, summer 2025)", lambda q: q.update(share=[0.45, 0.45]))
    scen("no snow loss", lambda q: q.update(snow_prof=np.zeros(12)))
    scen("price history window 2000-2020", lambda q: q.update(price_from=2000))
    res["sensitivity"] = sc
    res["sobol"] = sobol(p, N=4096)
    json.dump(res, open(ROOT / "outputs/results.json", "w"), indent=1)
    fig_dists(o, ROOT / "report/figs/dists.pdf"); fig_sobol(res["sobol"], ROOT / "report/figs/sobol.pdf"); fig_price(p, ROOT / "report/figs/price.pdf"); fig_validation(ROOT / "report/figs/validation.pdf")
    return res

if __name__ == "__main__":
    import time; t = time.time(); r = main(); print("done %.0f s" % (time.time() - t))
    for k, v in r["summary"].items(): print(k, {a: round(b, 3) for a, b in v.items()})
    print("P(NPV>0)", r["p_npv_positive"], "| E1 P90 normal-fit vs empirical", r["E1_p90_normal_fit"], r["E1_p90_empirical"])
    print("conv", r["convergence_max_rel_change_5k_to_10k_P10_P50_P90"]); print("netting", r["netting_error"])
    for k, v in r["sensitivity"].items(): print(f"{k:58s}", {a: round(b, 3) for a, b in v.items()})
    for k in ("E1", "bill1", "npv", "lcoe"): print(k, {g: (round(s["S1"], 3), round(s["ST"], 3)) for g, s in sorted(r["sobol"][k].items(), key=lambda t: -t[1]["ST"])})
