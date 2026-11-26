"""Phase 5: vectorised Monte Carlo and Saltelli/Sobol indices.

The whole model is a deterministic map  U (n x M uniforms)  ->  (E1, bill1, NPV, LCOE).
Input groups own disjoint blocks of columns of U, so the same code serves plain MC, Sobol and the GUI.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import qmc
from data_io import ROOT, load_config, load_cpi
from banks import KGRID

NY = 25
MONTHS_OF_DEMAND_RES = 12

def default_params(cfg=None):
    cfg = cfg or load_config(); cp = cfg["cpi_extra"]; c = load_cpi(cfg)
    inp = json.load(open(ROOT / "outputs/inputs_phase4.json")); cx = inp["capex"]; ms = inp["model_error_snow"]
    g = np.load(ROOT / "outputs/price_changes.npy"); gy = np.load(ROOT / "outputs/price_change_years.npy")
    b = np.load(ROOT / "outputs/banks.npz"); infl = cp["y2025"] / c.loc[2014]
    return dict(
        life=cfg["life_years"], p0=cfg["eia_md_residential_cents"]["y2025"] / 100.0, fixed_month=cfg["tariff"]["fixed_usd_per_month"],
        om=cfg["om_usd_per_year_2014"] * infl, inv_cost=cfg["inverter"]["cost_usd_2014"] * infl, inv_range=cfg["inverter"]["replace_year_range"],
        kwp_w=cfg["array"]["kwp"] * 1000.0, capex_mu=cx["mu"], capex_sigma=cx["sigma"], capex_shift_w=cfg["capex"]["shift_usd_per_w"],
        disc=cfg["discount_rate_real"] and [cfg["discount_rate_real"]["low"], cfg["discount_rate_real"]["high"]],
        deg=[x / 100 for x in cfg["degradation_pct_per_year_range"]], share=cfg["net_metering"]["credit_share_range"],
        start_month=cfg["net_metering"]["net_year_start_month"], netting="monthly", block=3,
        k_boot=np.load(ROOT / "outputs/k_boot.npy"), r_boot=np.load(ROOT / "outputs/r_boot.npy"),
        snow_prof=np.array([ms["snow_loss_month_frac"][str(m)] for m in range(1, 13)]),
        g=g, g_years=gy, price_from=int(gy.min()), price_to=int(gy.max()),
        pvm=b["pvm"], lb=b["lb"], years=b["years"], weather_years=list(b["years"]), weather_unit="year",
        stochastic=dict(weather=True, demand=True, site=True, model=True, snow=True, degradation=True, capex=True, discount=True,
                        price=True, inverter=True, share=True))

def layout(params):
    nb = int(np.ceil(NY / params["block"])); wcols = NY * (12 if params["weather_unit"] == "month" else 1)
    spec = [("weather", wcols), ("demand", NY), ("site", 1), ("model", 1), ("snow", NY), ("degradation", 1), ("capex", 1), ("discount", 1),
            ("price", nb), ("inverter", 1), ("share", 1)]
    sl = {}; i = 0
    for n, w in spec: sl[n] = slice(i, i + w); i += w
    return sl, i

def _ecdf_inv(sample, u):
    s = np.sort(sample); return s[np.minimum((u * len(s)).astype(int), len(s) - 1)]

def evaluate(U, p):
    """U: (n, M) uniforms in [0,1). Returns dict of arrays (n,)."""
    sl, M = layout(p); n = U.shape[0]; st_ = p["stochastic"]
    mid = lambda name: U[:, sl[name]] if st_[name] else np.full_like(U[:, sl[name]], 0.5)
    iw = [list(p["years"]).index(y) for y in p["weather_years"]]; nw = len(iw)
    # --- uncertain inputs
    k = _ecdf_inv(p["k_boot"], mid("site")[:, 0]) if st_["site"] else np.full(n, np.median(p["k_boot"]))
    r = _ecdf_inv(p["r_boot"], mid("model")[:, 0]) if st_["model"] else np.full(n, np.median(p["r_boot"]))
    deg = p["deg"][0] + (p["deg"][1] - p["deg"][0]) * mid("degradation")[:, 0]
    q = p["capex_mu"] + p["capex_sigma"] * stats.norm.ppf(np.clip(mid("capex")[:, 0], 1e-9, 1 - 1e-9))
    capex = (np.exp(q) + p["capex_shift_w"]) * p["kwp_w"]
    d = p["disc"][0] + (p["disc"][1] - p["disc"][0]) * mid("discount")[:, 0]
    s_credit = p["share"][0] + (p["share"][1] - p["share"][0]) * mid("share")[:, 0]
    y_inv = (p["inv_range"][0] + np.floor(mid("inverter")[:, 0] * (p["inv_range"][1] - p["inv_range"][0] + 1))).astype(int)
    # price path: moving-block bootstrap of annual real changes within the chosen history window
    gm = (p["g_years"] >= p["price_from"]) & (p["g_years"] <= p["price_to"]); g = p["g"][gm]; b = p["block"]
    ub = mid("price"); nb = ub.shape[1]
    st0 = np.minimum((ub * (len(g) - b + 1)).astype(int), len(g) - b)
    idx = (st0[:, :, None] + np.arange(b)[None, None, :]).reshape(n, -1)[:, :NY]
    gpath = g[idx]; growth = np.concatenate([np.ones((n, 1)), np.cumprod(1 + gpath[:, :NY - 1], axis=1)], axis=1)
    price = p["p0"] * growth                                        # (n,NY) USD/kWh, year-1 price = today's level
    # --- weather and demand draws per life year
    if st_["weather"]:
        uw = U[:, sl["weather"]]
        w = np.minimum((uw * nw).astype(int), nw - 1)
        w = w.reshape(n, NY, 12) if p["weather_unit"] == "month" else np.repeat(w[:, :, None], 12, 2)
        wi = np.array(iw)[w]                                         # indices into banks
    else:
        wi = None
    pos = (k - KGRID[0]) / (KGRID[1] - KGRID[0]); i0 = np.clip(np.floor(pos).astype(int), 0, len(KGRID) - 2); fr = np.clip(pos - i0, 0, 1)
    mm = np.arange(12)[None, None, :]
    if wi is not None:
        a0 = p["pvm"][wi, i0[:, None, None], mm]; a1 = p["pvm"][wi, i0[:, None, None] + 1, mm]
        pvm = (1 - fr)[:, None, None] * a0 + fr[:, None, None] * a1
        ns = p["lb"].shape[1]; s = np.minimum((mid("demand") * ns).astype(int), ns - 1) if st_["demand"] else np.full((n, NY), ns // 2)
        load = p["lb"][wi, s[:, :, None], mm]
    else:
        pm = p["pvm"][iw].mean(0); pvm = ((1 - fr)[:, None] * pm[i0] + fr[:, None] * pm[i0 + 1])[:, None, :].repeat(NY, 1)
        load = np.broadcast_to(p["lb"][iw].mean((0, 1))[None, None, :], (n, NY, 12)).copy()
    sev = mid("snow")                                                # (n,NY) severity multiplier in [0,1]
    pvm = pvm * r[:, None, None] * (1 - sev[:, :, None] * p["snow_prof"][None, None, :])
    pvm = pvm * ((1 - deg)[:, None] ** np.arange(NY)[None, :])[:, :, None]
    # --- net metering with carry-over inside a net-metering year starting at start_month
    order = (p["start_month"] - 1 + np.arange(12)) % 12
    net = (load - pvm)[:, :, order]
    if p["netting"] == "monthly":
        carry = np.zeros((n, NY)); billed = np.zeros((n, NY))
        for j in range(12):
            nj = net[:, :, j]; sur = np.maximum(-nj, 0); dfc = np.maximum(nj, 0); use = np.minimum(carry, dfc)
            carry = carry - use + sur; billed += dfc - use
        paid = carry
    else:                                                           # annual aggregate
        tot = net.sum(2); billed = np.maximum(tot, 0); paid = np.maximum(-tot, 0)
    Ltot = load.sum(2); E = pvm.sum(2)
    credit = s_credit[:, None]
    savings = price * (Ltot - billed) + credit * price * paid
    t = np.arange(1, NY + 1)[None, :]
    inv = np.where(t == y_inv[:, None], p["inv_cost"], 0.0)
    df = (1 + d)[:, None] ** (-t.astype(float)); life = p["life"]; df = df * (t <= life)
    cf = savings - p["om"] - inv
    npv = -capex + (cf * df).sum(1)
    lcoe = (capex + ((p["om"] + inv) * df).sum(1)) / (E * df).sum(1)
    bill1 = p["fixed_month"] * 12 + price[:, 0] * billed[:, 0] - credit[:, 0] * price[:, 0] * paid[:, 0]
    bill0 = p["fixed_month"] * 12 + price[:, 0] * Ltot[:, 0]
    return dict(E1=E[:, 0], bill1=bill1, npv=npv, lcoe=lcoe, bill0=bill0, capex=capex, disc=d)

def run(p, n=10000, seed=None, chunk=5000):
    seed = load_config()["random_seed"] if seed is None else seed
    sl, M = layout(p); rng = np.random.default_rng(seed); U = rng.random((n, M)); outs = []
    for a in range(0, n, chunk): outs.append(evaluate(U[a:a + chunk], p))
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}

def summarize(x):
    """Pxx = value exceeded with xx% probability (P90 is the 10th percentile)."""
    x = np.asarray(x); out = dict(mean=float(x.mean()), std=float(x.std(ddof=1)), skew=float(stats.skew(x)))
    for pxx in (10, 20, 50, 80, 90): out[f"P{pxx}"] = float(np.percentile(x, 100 - pxx))
    return out

def convergence(p, ns=(2000, 5000, 10000), seed=None):
    r = {}
    for nn in ns:
        o = run(p, nn, seed)
        r[nn] = {k: {f"P{q}": float(np.percentile(o[k], 100 - q)) for q in (10, 50, 90)} for k in ("E1", "bill1", "npv", "lcoe")}
    return r

def sobol(p, N=4096, seed=7, nboot=200, outputs=("E1", "bill1", "npv", "lcoe")):
    """Group Saltelli: first-order (Saltelli 2010) and total-order (Jansen) indices with bootstrap CIs."""
    sl, M = layout(p); names = [k for k in sl if p["stochastic"].get(k, True)]
    S = qmc.Sobol(d=2 * M, scramble=True, seed=seed).random(N); A, B = S[:, :M], S[:, M:]
    def ev(X):
        parts = [evaluate(X[a:a + 5000], p) for a in range(0, len(X), 5000)]
        return {k: np.concatenate([q[k] for q in parts]) for k in outputs}
    fA, fB = ev(A), ev(B); res = {k: {} for k in outputs}; rng = np.random.default_rng(seed)
    ABf = {}
    for g in names:
        AB = A.copy(); AB[:, sl[g]] = B[:, sl[g]]; ABf[g] = ev(AB)
    for k in outputs:
        mu = np.mean(np.concatenate([fA[k], fB[k]])); var = np.var(np.concatenate([fA[k], fB[k]]), ddof=1)
        for g in names:
            f0, f1, fab = fA[k] - mu, fB[k] - mu, ABf[g][k] - mu  # centring keeps the Saltelli estimator stable
            s1 = np.mean(f1 * (fab - f0)) / var; st = 0.5 * np.mean((f0 - fab) ** 2) / var
            bs1, bst = [], []
            for _ in range(nboot):
                i = rng.integers(0, N, N); v = np.var(np.concatenate([f0[i], f1[i]]), ddof=1)
                bs1.append(np.mean(f1[i] * (fab[i] - f0[i])) / v); bst.append(0.5 * np.mean((f0[i] - fab[i]) ** 2) / v)
            res[k][g] = dict(S1=float(s1), S1_ci=[float(np.percentile(bs1, 2.5)), float(np.percentile(bs1, 97.5))],
                             ST=float(st), ST_ci=[float(np.percentile(bst, 2.5)), float(np.percentile(bst, 97.5))])
    return res
