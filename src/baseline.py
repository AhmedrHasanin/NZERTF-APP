"""Phase 1: deterministic baseline; reproduces the validation targets of the earlier report."""
import json
import numpy as np
from data_io import ROOT, build_nist_table, load_config
from pv_model import pvwatts_ac_kwh, grid_exchange_hourly

def valid_mask(t, variant="main"):
    base = ~t["excluded_day"] & ~t["pv_invalid"]
    if variant == "main":      # PV valid, day not excluded, load valid
        return base & ~t["load_invalid"]
    if variant == "pv_only":
        return base
    raise ValueError(variant)

def baseline(cfg=None, variant="main"):
    cfg = cfg or load_config(); a = cfg["array"]
    t, _ = build_nist_table(cfg)
    m = valid_mask(t, variant)
    d = t[m]
    sim = pvwatts_ac_kwh(d["G"], d["t_mod"], a["kwp"], a["eta_stc_pvwatts"], a["gamma_pmp_per_K"], a["t_ref_c"], a["inverter_ac_kw"])
    imp, exp, sc = grid_exchange_hourly(d["load_kwh"], d["pv_kwh"])
    r = dict(n_hours=int(m.sum()), consumption_kwh=float(d["load_kwh"].sum()), pv_meas_kwh=float(d["pv_kwh"].sum()),
             pv_sim_kwh=float(sim.sum()), import_kwh=float(imp.sum()), export_kwh=float(exp.sum()))
    r["self_consumption"] = float(sc.sum() / r["pv_meas_kwh"]); r["self_sufficiency"] = float(sc.sum() / r["consumption_kwh"])
    r["ratio_meas_sim"] = r["pv_meas_kwh"] / r["pv_sim_kwh"]
    return r, t, m

if __name__ == "__main__":
    cfg = load_config(); tg = cfg["validation_targets"]
    for v in ("main", "pv_only"):
        r, t, m = baseline(cfg, v)
        print(v, {k: round(x, 3) for k, x in r.items()})
    r, t, m = baseline(cfg, "main")
    print("targets", {k: tg[k] for k in tg if k not in ("tolerance",)})
    print("rel.err", {k: round(r[k] / tg[k] - 1, 4) for k in ("consumption_kwh","pv_meas_kwh","pv_sim_kwh","import_kwh","export_kwh","self_consumption","self_sufficiency","ratio_meas_sim")})
