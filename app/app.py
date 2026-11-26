"""Interactive NZERTF stochastic techno-economic app.  Run:  streamlit run app/app.py"""
import io, sys, json, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from mc import default_params, run, summarize, sobol

st.set_page_config(page_title="NZERTF stochastic PV study", layout="wide")
OUT = {"E1": ("Annual energy, year 1", "kWh", 1.0), "bill1": ("Annual bill, year 1", "USD", 1.0), "npv": ("NPV, 25 years", "USD", 1.0), "lcoe": ("LCOE", "USD/kWh", 1.0)}
GROUPS = {"weather": "Weather year", "demand": "Demand draw", "site": "Site factor k", "model": "Model error", "snow": "Snow loss", "degradation": "Degradation",
          "capex": "Capex", "discount": "Discount rate", "price": "Price path", "inverter": "Inverter year", "share": "Credit share"}
BLUE, ORANGE, INK2, GRID = "#2a78d6", "#eb6834", "#52514e", "#e6e5e1"

@st.cache_resource
def base_params(): return default_params()

def hist_exceed(x, title, unit):
    fig, ax = plt.subplots(2, 1, figsize=(4.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    ax[0].hist(x, bins=50, color=BLUE, edgecolor="white", linewidth=0.4); ax[0].set_yticks([]); ax[0].set_title(title, fontsize=10)
    xs = np.sort(x); ex = 100 * (1 - np.arange(1, len(xs) + 1) / len(xs)); ax[1].plot(xs, ex, color=BLUE, lw=2)
    for p in (10, 50, 90):
        v = np.percentile(x, 100 - p); ax[1].vlines(v, 0, p, color=INK2, lw=0.8); ax[1].hlines(p, xs[0], v, color=INK2, lw=0.8)
    ax[1].set_yticks([10, 50, 90]); ax[1].set_yticklabels(["P10", "P50", "P90"]); ax[1].set_xlabel(unit); ax[1].set_ylabel("exceedance")
    for a in ax: a.grid(color=GRID, lw=0.6); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); return fig

def sobol_fig(S, key, title):
    order = sorted(S[key], key=lambda g: -S[key][g]["ST"]); y = np.arange(len(order)); fig, ax = plt.subplots(figsize=(4.2, 3.4))
    ax.barh(y - 0.18, [S[key][g]["S1"] for g in order], 0.32, color=BLUE, label="first order"); ax.barh(y + 0.18, [S[key][g]["ST"] for g in order], 0.32, color=ORANGE, label="total order")
    for dy, k in ((-0.18, "S1"), (0.18, "ST")):
        ax.hlines(y + dy, [S[key][g][k + "_ci"][0] for g in order], [S[key][g][k + "_ci"][1] for g in order], color="black", lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([GROUPS[g] for g in order]); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_title(title, fontsize=10); ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="x", color=GRID, lw=0.6); ax.spines[["top", "right"]].set_visible(False); fig.tight_layout(); return fig

def png(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=200); return b.getvalue()

P0 = base_params()
st.title("NZERTF 10.24 kWp PV: stochastic techno-economic study")
st.caption("Pxx is the value exceeded with xx% probability. All inputs and labels are in config.yaml and the report.")

with st.sidebar:
    st.header("Run")
    mode = st.radio("Source", ["Load saved results", "Re-run Monte Carlo"], index=1)
    n = st.select_slider("Runs", [2000, 5000, 10000, 20000, 50000], value=10000); seed = st.number_input("Seed", value=20260121, step=1)
    st.header("Stochastic inputs")
    stoch = {g: st.checkbox(lab, value=True, key="s_" + g) for g, lab in GROUPS.items()}
    st.header("Data windows")
    years = st.multiselect("Weather years", list(map(int, P0["years"])), default=list(map(int, P0["years"])))
    wunit = st.radio("Weather drawn by", ["year", "month"], horizontal=True)
    ymin, ymax = int(P0["g_years"].min()), int(P0["g_years"].max())
    pw = st.slider("Price-change history (years)", ymin, ymax, (ymin, ymax))
    block = st.slider("Price block length", 1, 5, int(P0["block"]))
    st.header("Economics")
    shift = st.slider("Capex shift (USD/W)", -2.0, 2.0, 0.0, 0.1)
    disc = st.slider("Real discount rate range (%)", 0.0, 8.0, (1.8, 3.0), 0.1)
    share = st.slider("Credit share range (of retail)", 0.0, 1.0, tuple(P0["share"]), 0.01)
    p1c = st.number_input("Retail level, year 1 (c/kWh)", value=float(P0["p0"] * 100), step=0.5)
    netting = st.radio("Netting", ["monthly", "annual"], horizontal=True); smonth = st.slider("Net-metering year starts in month", 1, 12, int(P0["start_month"]))

p = dict(P0); p["stochastic"] = dict(stoch); p["weather_years"] = years or list(map(int, P0["years"])); p["weather_unit"] = wunit
p.update(price_from=pw[0], price_to=pw[1], block=block, capex_shift_w=shift, disc=[disc[0] / 100, disc[1] / 100], share=list(share), p0=p1c / 100, netting=netting, start_month=smonth)
if len(p["g"][(p["g_years"] >= pw[0]) & (p["g_years"] <= pw[1])]) < block + 2: st.error("Price window too short for this block length."); st.stop()

if mode == "Load saved results":
    f = ROOT / "outputs/mc_main.npz"
    if not f.exists(): st.error("outputs/mc_main.npz not found. Run src/run_all.py or choose Re-run."); st.stop()
    o = dict(np.load(f)); t = 0.0
else:
    key = json.dumps([n, seed, stoch, years, wunit, pw, block, shift, disc, share, p1c, netting, smonth], default=str)
    if st.session_state.get("key") != key:
        t0 = time.time(); st.session_state["o"] = run(p, n, int(seed)); st.session_state["t"] = time.time() - t0; st.session_state["key"] = key; st.session_state.pop("S", None)
    o, t = st.session_state["o"], st.session_state["t"]
    st.caption(f"{len(o['npv']):,} runs in {t:.2f} s")

tab1, tab2, tab3 = st.tabs(["Distributions", "Sobol indices", "Export"])
with tab1:
    rows = []
    for k, (ttl, unit, _) in OUT.items():
        s = summarize(o[k]); rows.append({"Output": f"{ttl} ({unit})", **{c: s[c] for c in ("mean", "std", "skew", "P10", "P20", "P50", "P80", "P90")}})
    tbl = pd.DataFrame(rows).set_index("Output"); st.dataframe(tbl.style.format("{:,.3f}"), width="stretch")
    st.metric("P(NPV > 0)", f"{100 * (o['npv'] > 0).mean():.1f}%")
    cols = st.columns(4); figs = {}
    for c, (k, (ttl, unit, _)) in zip(cols, OUT.items()):
        figs[k] = hist_exceed(o[k], ttl, unit); c.pyplot(figs[k])
with tab2:
    N = st.select_slider("Base sample N (cost is N x (groups + 2) evaluations)", [512, 1024, 2048, 4096], value=2048)
    if st.button("Compute Sobol indices"):
        with st.spinner("Computing"):
            t0 = time.time(); st.session_state["S"] = sobol(p, N=N, nboot=100); st.caption(f"{time.time() - t0:.1f} s")
    S = st.session_state.get("S")
    if S:
        cols = st.columns(4); sfig = {}
        for c, (k, (ttl, _, _)) in zip(cols, OUT.items()): sfig[k] = sobol_fig(S, k, ttl); c.pyplot(sfig[k])
        st.dataframe(pd.DataFrame({f"{k} {a}": {GROUPS[g]: S[k][g][a] for g in S[k]} for k in S for a in ("S1", "ST")}).style.format("{:.3f}"), width="stretch")
    else: st.info("Press the button to compute first-order and total-order indices with 95% intervals.")
with tab3:
    df = pd.DataFrame({k: o[k] for k in ("E1", "bill1", "npv", "lcoe", "capex", "disc")})
    st.download_button("Runs (CSV)", df.to_csv(index=False), "mc_runs.csv", "text/csv")
    st.download_button("Summary table (CSV)", tbl.to_csv(), "mc_summary.csv", "text/csv")
    z = io.BytesIO()
    with zipfile.ZipFile(z, "w") as zf:
        for k, f in figs.items(): zf.writestr(f"dist_{k}.png", png(f))
        if st.session_state.get("S"):
            for k, f in sfig.items(): zf.writestr(f"sobol_{k}.png", png(f))
        zf.writestr("settings.json", json.dumps({"n": len(df), "seed": int(seed), "stochastic": stoch, "weather_years": p["weather_years"], "weather_unit": wunit, "price_window": pw,
                                                 "block": block, "capex_shift": shift, "discount_pct": disc, "credit_share": share, "retail_c": p1c, "netting": netting, "start_month": smonth}))
    st.download_button("Figures and settings (ZIP)", z.getvalue(), "figures.zip", "application/zip")
