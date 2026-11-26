"""Phase 0 audit: row counts, gaps, offsets, lag check. Writes outputs/audit_phase0.json."""
import json
import numpy as np
import pandas as pd
from data_io import ROOT, build_nist_table, load_pvgis, load_nist, load_eia_md_residential, load_cpi, load_config

def main():
    cfg = load_config()
    t, a = build_nist_table(cfg)
    raw = load_nist(cfg)
    res = {"nist_rows": {k: int(len(v)) for k, v in raw.items()}}
    off = pd.read_csv(ROOT / "data/raw/PV-hour.csv")["Timestamp"].str[-6:].value_counts().to_dict()
    res["utc_offsets_in_file"] = off
    idx = t.index
    full = pd.date_range(idx[0], idx[-1], freq="h")
    res["est_unique"] = bool(idx.is_unique); res["est_regular_missing"] = int(len(full.difference(idx)))
    res["est_first_last"] = [str(idx[0]), str(idx[-1])]
    res["pv_nan_hours"] = int(t["pv_invalid"].sum())
    res["load_invalid_hours"] = int(t["load_invalid"].sum())
    res["load_channels"] = a
    res["days_excluded"] = int(t.groupby(t.index.tz_localize(None).normalize())["excluded_day"].max().sum())
    res["hours_excluded_day"] = int(t["excluded_day"].sum())
    g = t["G"]; res["G_max_wm2"] = float(g.max()); res["G_neg_hours"] = int((g<0).sum())
    # PVGIS
    pg = load_pvgis(cfg)
    res["pvgis_rows"] = int(len(pg)); res["pvgis_first_last"] = [str(pg.index[0]), str(pg.index[-1])]
    res["pvgis_missing_hours"] = int(len(pd.date_range(pg.index[0], pg.index[-1], freq="h").difference(pg.index)))
    # lag check against measured G on overlapping hours
    both = t[["G","t_out"]].join(pg.rename(columns={"G":"G_era","T2m":"T_era"}), how="inner").dropna()
    res["lag_corr_G"] = {}
    for lag in (-2,-1,0,1,2):
        s = pg["G"].shift(lag).reindex(t.index)
        m = pd.concat([t["G"], s], axis=1).dropna()
        res["lag_corr_G"][lag] = round(float(m.corr().iloc[0,1]),4)
    res["corr_T"] = round(float(both[["t_out","T_era"]].corr().iloc[0,1]),4)
    res["mean_T_bias_C"] = round(float((both.T_era-both.t_out).mean()),3)
    res["n_overlap"] = int(len(both))
    # EIA, CPI
    p = load_eia_md_residential(cfg); c = load_cpi(cfg)
    res["eia_years"] = [int(p.index.min()), int(p.index.max()), int(len(p))]
    res["cpi_years"] = [int(c.index.min()), int(c.index.max())]
    json.dump(res, open(ROOT / "outputs/audit_phase0.json","w"), indent=1)
    print(json.dumps(res, indent=1))

if __name__ == "__main__":
    main()
