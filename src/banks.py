"""Precomputed banks for the vectorised Monte Carlo: monthly PV energy per (weather year, site factor) and monthly demand per (weather year, analog sample)."""
import numpy as np
from data_io import ROOT, load_config
from pv_model import pvwatts_ac_kwh
from demand import era5_days, build_analogs, K_SEL

KGRID = np.linspace(0.88, 1.00, 25)
C_TMOD = 0.0279            # module temperature coefficient chosen in Phase 2 (ERA5 T2m, origin form)

def build_banks(cfg=None, n_samples=400, seed=123):
    cfg = cfg or load_config(); a = cfg["array"]
    L, cand, dates, G, T = build_analogs(cfg)
    yrs = dates.year.values; years = np.unique(yrs); months = dates.month.values
    nw = len(years); pvm = np.zeros((nw, len(KGRID), 12)); lb = np.zeros((nw, n_samples, 12)); pv_year = np.zeros((nw, len(KGRID)))
    pool_daily = L.sum(1); rng = np.random.default_rng(seed)
    for iw, y in enumerate(years):
        m = yrs == y; Gy, Ty, My = G[m], T[m], months[m]; cy = cand[m]
        onehot = np.eye(12)[My - 1]                                  # (365,12)
        for ik, k in enumerate(KGRID):
            e = pvwatts_ac_kwh(k * Gy, Ty + C_TMOD * k * Gy, a["kwp"], a["eta_stc_pvwatts"], a["gamma_pmp_per_K"], a["t_ref_c"], a["inverter_ac_kw"])
            pvm[iw, ik] = e.sum(1) @ onehot
        pick = rng.integers(0, K_SEL, (n_samples, m.sum()))
        idx = np.take_along_axis(np.broadcast_to(cy[None], (n_samples,) + cy.shape), pick[:, :, None], 2)[:, :, 0]
        lb[iw] = pool_daily[idx] @ onehot
    np.savez_compressed(ROOT / "outputs/banks.npz", pvm=pvm, lb=lb, years=years, kgrid=KGRID)
    return pvm, lb, years

if __name__ == "__main__":
    pvm, lb, years = build_banks()
    print(pvm.shape, lb.shape, years)
    print("annual PV kWh at k=0.945 (before r):", np.round(pvm[:, np.argmin(abs(KGRID - 0.945))].sum(1)))
    print("annual load bank mean/sd per year:", np.round(lb.sum(2).mean(1)), np.round(lb.sum(2).std(1)))
