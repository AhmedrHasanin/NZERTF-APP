"""Phase 0/1 tests: time alignment and the validation targets (tolerance from config.yaml)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
from data_io import build_nist_table, load_pvgis, load_config
from baseline import baseline

CFG = load_config()

def test_time_alignment_regular_unique():
    t, a = build_nist_table(CFG)
    assert t.index.is_unique and len(t) == 8760
    assert set(t.index.to_series().diff().dropna()) == {pd.Timedelta(hours=1)}
    assert a["n_load_channels_elec"] == 41

def test_pvgis_zero_lag_best():
    t, _ = build_nist_table(CFG); pg = load_pvgis(CFG)
    c = {k: t["G"].corr(pg["G"].shift(k).reindex(t.index)) for k in (-1, 0, 1)}
    assert c[0] > c[-1] and c[0] > c[1] and c[0] > 0.93

def test_validation_targets():
    r, _, _ = baseline(CFG); tg = CFG["validation_targets"]; tol = tg["tolerance"]
    for k in ("consumption_kwh", "pv_meas_kwh", "pv_sim_kwh", "import_kwh", "export_kwh", "self_consumption", "self_sufficiency", "ratio_meas_sim"):
        assert abs(r[k] / tg[k] - 1) < tol, (k, r[k], tg[k])
    assert abs(r["n_hours"] - tg["n_valid_hours_approx"]) <= 5
