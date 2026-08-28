                                         
                       

#!/usr/bin/env python3
"""Run repeated-measures Condition by Region analyses for each frequency band."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import pingouin as pg

                                                            
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = PROJECT_ROOT / "output"
IN_CSV   = OUT_BASE / "results" / "band_power.csv"
OUT_DIR  = OUT_BASE / "results" / "factorial_condition_region"
OUT_DIR.mkdir(parents=True, exist_ok=True)

CONDITIONS = [
    "savory_mukbang",
    "control_video",
    "sweet_mukbang",
]

REGIONS = {
    "frontal":   "power_front",
    "parietal":  "power_parietal",
    "occipital": "power_occipital",
}

BANDS = ["alpha", "beta", "gamma"]

EPS = 1e-12                

                                                             
def holm_correction(pvals):
    
    pvals = np.asarray(pvals, dtype=float)
    m = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]

    adjusted = np.empty(m, dtype=float)
    for i, p in enumerate(ranked):
        adjusted[i] = min((m - i) * p, 1.0)

                    
    for i in range(1, m):
        adjusted[i] = max(adjusted[i], adjusted[i - 1])

    out = np.empty(m, dtype=float)
    out[order] = adjusted
    return out

def to_long(df):
    rows = []
    for _, r in df.iterrows():
        for region, col in REGIONS.items():
            rows.append({
                "participant": r["participant"],
                "band": r["band"],
                "condition": r["event"],
                "region": region,
                "power": r[col],
            })
    out = pd.DataFrame(rows)
    out["log_power"] = np.log10(out["power"].astype(float) + EPS)
    return out

def paired_posthoc_condition(df_band_long, within_region=True):
    
    rows = []

    if within_region:
        for reg in REGIONS.keys():
            sub = df_band_long[df_band_long["region"] == reg].copy()
            pairs = list(itertools.combinations(CONDITIONS, 2))
            pvals = []
            temp_rows = []

            for a, b in pairs:
                pa = sub[sub["condition"] == a][["participant", "log_power"]].rename(columns={"log_power": "A"})
                pb = sub[sub["condition"] == b][["participant", "log_power"]].rename(columns={"log_power": "B"})
                merged = pa.merge(pb, on="participant", how="inner").dropna()

                if len(merged) < 2:
                    stat, p = np.nan, np.nan
                else:
                    stat, p = wilcoxon(merged["A"], merged["B"], alternative="two-sided")

                pvals.append(p)
                temp_rows.append({
                    "tipo": "condition_within_region",
                    "contexto": reg,
                    "comparacao": f"{a} vs {b}",
                    "n": len(merged),
                    "stat": stat,
                    "p_unc": p,
                })

            adj = holm_correction([x["p_unc"] if pd.notna(x["p_unc"]) else 1.0 for x in temp_rows])
            for row, p_corr in zip(temp_rows, adj):
                row["p_holm"] = p_corr
                rows.append(row)

    else:
        regioes = list(REGIONS.keys())
        for cond in CONDITIONS:
            sub = df_band_long[df_band_long["condition"] == cond].copy()
            pairs = list(itertools.combinations(regioes, 2))
            pvals = []
            temp_rows = []

            for a, b in pairs:
                pa = sub[sub["region"] == a][["participant", "log_power"]].rename(columns={"log_power": "A"})
                pb = sub[sub["region"] == b][["participant", "log_power"]].rename(columns={"log_power": "B"})
                merged = pa.merge(pb, on="participant", how="inner").dropna()

                if len(merged) < 2:
                    stat, p = np.nan, np.nan
                else:
                    stat, p = wilcoxon(merged["A"], merged["B"], alternative="two-sided")

                pvals.append(p)
                temp_rows.append({
                    "tipo": "region_within_condition",
                    "contexto": cond,
                    "comparacao": f"{a} vs {b}",
                    "n": len(merged),
                    "stat": stat,
                    "p_unc": p,
                })

            adj = holm_correction([x["p_unc"] if pd.notna(x["p_unc"]) else 1.0 for x in temp_rows])
            for row, p_corr in zip(temp_rows, adj):
                row["p_holm"] = p_corr
                rows.append(row)

    return pd.DataFrame(rows)

                                                          
df = pd.read_csv(IN_CSV)

                                                    
df = df[df["event"].isin(CONDITIONS)].copy()

               
df_long = to_long(df)
df_long.to_csv(OUT_DIR / "condition_region_long.csv", index=False)

                                                                    
anova_rows = []
all_posthoc = []

for band in BANDS:
    sub = df_long[df_long["band"] == band].copy()

                                          
    aov = pg.rm_anova(
        data=sub,
        dv="log_power",
        within=["condition", "region"],
        subject="participant",
        detailed=True
    )
    aov["band"] = band
    aov.to_csv(OUT_DIR / f"anova_condition_region_{band}.csv", index=False)
    anova_rows.append(aov)

                                       
                                              
    if "p_unc" in aov.columns:
        pcol = "p_unc"
    elif "p_GG_corr" in aov.columns:
        pcol = "p_GG_corr"
    elif "p-unc" in aov.columns:                                              
        pcol = "p-unc"
    elif "p-GG-corr" in aov.columns:                                          
        pcol = "p-GG-corr"
    elif "p-spher" in aov.columns:
        pcol = "p-spher"
    else:
        raise ValueError(f"No recognized p-value column em rm_anova: {list(aov.columns)}")

    effects = dict(zip(aov["Source"], aov[pcol]))

                                                   
                               
                                                   
    if ("condition * region" in effects and effects["condition * region"] < 0.05) or \
       ("condition" in effects and effects["condition"] < 0.05):
        ph1 = paired_posthoc_condition(sub, within_region=True)
        ph1["band"] = band
        all_posthoc.append(ph1)

                                                   
                               
                                                 
    if ("condition * region" in effects and effects["condition * region"] < 0.05) or \
       ("region" in effects and effects["region"] < 0.05):
        ph2 = paired_posthoc_condition(sub, within_region=False)
        ph2["band"] = band
        all_posthoc.append(ph2)

anova_all = pd.concat(anova_rows, ignore_index=True)
anova_all.to_csv(OUT_DIR / "anova_condition_region_all_bands.csv", index=False)

if all_posthoc:
    posthoc_all = pd.concat(all_posthoc, ignore_index=True)
    posthoc_all.to_csv(OUT_DIR / "posthoc_condition_region_all_bands.csv", index=False)
else:
    posthoc_all = pd.DataFrame()
    posthoc_all.to_csv(OUT_DIR / "posthoc_condition_region_all_bands.csv", index=False)

                                                            
print("\n===== FACTORIAL ANOVA CONDITION × REGION =====")
for band in BANDS:
    print(f"\n--- {band.upper()} ---")
    cols_show = ["Source"]
    for c in ["ddof1", "ddof2", "F", "p_unc", "p_GG_corr", "p-unc", "p-GG-corr", "p-spher", "ng2", "eps"]:
        if c in anova_all.columns:
            cols_show.append(c)

    tab = anova_all[anova_all["band"] == band][cols_show]
    print(tab.to_string(index=False))

print(f"\nFiles saved to: {OUT_DIR.resolve()}")
