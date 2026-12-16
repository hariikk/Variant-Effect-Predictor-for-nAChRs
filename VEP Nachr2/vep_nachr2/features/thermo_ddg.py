"""ThermoMPNN stability ddG features (from data/processed/thermompnn_ssm.csv; see scripts/thermompnn_ssm.py).
Features: ddg_variant (ddG of this substitution), ddg_site_mean / ddg_site_max (mutational sensitivity of the site over
all 19 substitutions), ddg_rel (variant ddG minus site mean = how bad *this* substitution is for this site).
Label-free; positions without a structure chain mapping get column medians."""
import numpy as np, pandas as pd
from vep_nachr2.config import PROCESSED_DATA_DIR
NAMES = ["ddg_variant", "ddg_site_mean", "ddg_site_max", "ddg_rel"]

def thermo_features(df) -> np.ndarray:
    t = pd.read_csv(PROCESSED_DATA_DIR / "thermompnn_ssm.csv")
    site = t.groupby(["gene", "ref_pos"]).ddG_pred.agg(["mean", "max"])
    var = t.set_index(["gene", "ref_pos", "mt"]).ddG_pred
    X = np.full((len(df), 4), np.nan)
    for i, (g, p, m) in enumerate(zip(df["subunit"], df["position"], df["variant_aa"])):
        k = (g, int(p))
        if k in site.index and (g, int(p), m) in var.index:
            v = float(var.loc[(g, int(p), m)])
            X[i] = [v, site.loc[k, "mean"], site.loc[k, "max"], v - site.loc[k, "mean"]]
    med = np.nanmedian(X, axis=0)
    bad = np.isnan(X); X[bad] = np.take(med, np.where(bad)[1])
    return X
