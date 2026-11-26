import sys, copy
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mc import default_params, layout, evaluate, run, sobol

def test_seed_determinism():
    p = default_params(); a = run(p, 2000, seed=5); b = run(p, 2000, seed=5)
    assert all(np.array_equal(a[k], b[k]) for k in ("E1", "npv", "lcoe"))

def test_monotone_in_capex():
    p = default_params(); sl, M = layout(p); U = np.random.default_rng(1).random((500, M))
    lo, hi = U.copy(), U.copy(); lo[:, sl["capex"]] = 0.1; hi[:, sl["capex"]] = 0.9
    assert np.all(evaluate(hi, p)["npv"] < evaluate(lo, p)["npv"]) and np.all(evaluate(hi, p)["lcoe"] > evaluate(lo, p)["lcoe"])

def test_switching_off_inputs_removes_variance():
    p = default_params()
    for k in p["stochastic"]: p["stochastic"][k] = False
    o = run(p, 500, seed=2)
    assert np.std(o["npv"]) < 1e-6 and np.std(o["E1"]) < 1e-6

def test_convergence_10k():
    p = default_params(); a = run(p, 10000, seed=3); b = run(p, 10000, seed=4)
    assert abs(np.mean(a["npv"]) - np.mean(b["npv"])) < 0.05 * np.std(a["npv"])
    assert abs(np.percentile(a["E1"], 10) - np.percentile(b["E1"], 10)) < 0.1 * np.std(a["E1"])

def test_sobol_indices_sane():
    S = sobol(default_params(), N=1024, nboot=20, outputs=("npv",))["npv"]
    assert S["capex"]["ST"] > 0.4 and 0.9 < sum(v["S1"] for v in S.values()) < 1.1
