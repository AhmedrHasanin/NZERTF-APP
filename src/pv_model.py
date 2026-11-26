"""PVWatts-type hourly AC model used throughout (no fitted parameter)."""
import numpy as np

def pvwatts_ac_kwh(G, t_mod, kwp=10.24, eta=0.955, gamma=-0.0038, t_ref=25.0, p_inv_kw=10.0):
    """E_ac [kWh per hour] = min(eta*kWp*G/1000*[1+gamma*(T-Tref)], P_inv). Works on arrays."""
    G = np.asarray(G, float); t_mod = np.asarray(t_mod, float)
    p_dc = eta * kwp * G / 1000.0 * (1.0 + gamma * (t_mod - t_ref))
    return np.minimum(np.maximum(p_dc, 0.0), p_inv_kw)

def grid_exchange_hourly(load, pv):
    """Hourly netting: import, export, self-consumed energy."""
    load = np.asarray(load, float); pv = np.asarray(pv, float)
    imp = np.maximum(load - pv, 0.0); exp = np.maximum(pv - load, 0.0)
    return imp, exp, pv - exp
