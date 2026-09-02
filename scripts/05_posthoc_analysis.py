                                
                       

#!/usr/bin/env python3
"""Run paired post-hoc tests with effect sizes and bootstrap intervals."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon
from data_inputs import EEG_CSV, load_eeg

                                                            
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = PROJECT_ROOT / "output"
BASE_DIR = OUT_BASE / "results" / "factorial_condition_region"
BASE_DIR.mkdir(parents=True, exist_ok=True)
IN_LONG = EEG_CSV
OUT_CSV = BASE_DIR / "posthoc_condition_region_detailed_with_effect_ci.csv"

BANDS = ["alpha", "beta", "gamma"]
CONDITIONS = [
    "savory_mukbang",
    "control_video",
    "sweet_mukbang",
]
REGIONS = ["frontal", "parietal", "occipital"]

ALPHA = 0.05
N_BOOT = 5000
SEED = 42


                                                             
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


def paired_rank_biserial(diff):
    
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    diff_nz = diff[diff != 0]

    if diff_nz.size == 0:
        return np.nan, 0, 0.0, 0.0

    ranks = rankdata(np.abs(diff_nz), method="average")
    w_pos = float(ranks[diff_nz > 0].sum())
    w_neg = float(ranks[diff_nz < 0].sum())
    total = w_pos + w_neg

    if total == 0:
        return np.nan, diff_nz.size, w_pos, w_neg

    r_rb = (w_pos - w_neg) / total
    return float(r_rb), int(diff_nz.size), w_pos, w_neg


def bootstrap_ci_stat(values, func=np.median, alpha=0.05, n_boot=5000, rng=None):
    
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]

    if x.size < 2:
        return np.nan, np.nan

    if rng is None:
        rng = np.random.default_rng(SEED)

    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boots = func(x[idx], axis=1)
    lo = float(np.quantile(boots, alpha / 2))
    hi = float(np.quantile(boots, 1 - alpha / 2))
    return lo, hi


def classify_magnitude_rrb(r_rb):
    
    if pd.isna(r_rb):
        return "undefined"

    a = abs(r_rb)
    if a < 0.10:
        return "trivial"
    if a < 0.30:
        return "small"
    if a < 0.50:
        return "moderate"
    return "large"


def paired_wilcoxon_with_effect_ci(sub_a, sub_b, id_col="participant", value_col="log_power"):
    
    a = sub_a[[id_col, value_col]].rename(columns={value_col: "A"})
    b = sub_b[[id_col, value_col]].rename(columns={value_col: "B"})
    merged = a.merge(b, on=id_col, how="inner").dropna()

    n = len(merged)
    if n < 2:
        return {
            "n": n,
            "stat_w": np.nan,
            "p_unc": np.nan,
            "r_rb": np.nan,
            "r_rb_mag": "undefined",
            "n_nonzero": 0,
            "median_diff": np.nan,
            "mean_diff": np.nan,
            "ci95_low": np.nan,
            "ci95_high": np.nan,
        }

    diff = (merged["A"] - merged["B"]).to_numpy(dtype=float)
    diff_nz = diff[diff != 0]

                                                                          
    if diff_nz.size < 1:
        stat = 0.0
        p = 1.0
    else:
        stat, p = wilcoxon(merged["A"], merged["B"], alternative="two-sided", zero_method="wilcox")

    r_rb, n_nonzero, _, _ = paired_rank_biserial(diff)
    rng = np.random.default_rng(SEED)
    ci_low, ci_high = bootstrap_ci_stat(diff, func=np.median, alpha=ALPHA, n_boot=N_BOOT, rng=rng)

    return {
        "n": int(n),
        "stat_w": float(stat),
        "p_unc": float(p),
        "r_rb": r_rb,
        "r_rb_mag": classify_magnitude_rrb(r_rb),
        "n_nonzero": int(n_nonzero),
        "median_diff": float(np.median(diff)),
        "mean_diff": float(np.mean(diff)),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
    }


                                                          
df = load_eeg(IN_LONG)

required = {"participant", "band", "condition", "region", "log_power"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"File {IN_LONG} is missing required columns: {missing}")

rows = []

                                                                        
                                             
                                                                        
for band in BANDS:
    for region in REGIONS:
        sub = df[(df["band"] == band) & (df["region"] == region)].copy()

        comps = list(itertools.combinations(CONDITIONS, 2))
        tmp_rows = []

        for a, b in comps:
            sub_a = sub[sub["condition"] == a]
            sub_b = sub[sub["condition"] == b]

            res = paired_wilcoxon_with_effect_ci(sub_a, sub_b)
            tmp_rows.append({
                "band": band,
                "posthoc_type": "condition_within_region",
                "contexto": region,
                "comparacao": f"{a} vs {b}",
                **res,
            })

        pvals = [r["p_unc"] if pd.notna(r["p_unc"]) else 1.0 for r in tmp_rows]
        p_holm = holm_correction(pvals)

        for r, p_corr in zip(tmp_rows, p_holm):
            r["p_holm"] = p_corr
            r["sig_0_05"] = bool(p_corr < 0.05)
            rows.append(r)

                                                                        
                                             
                                                                        
for band in BANDS:
    for cond in CONDITIONS:
        sub = df[(df["band"] == band) & (df["condition"] == cond)].copy()

        comps = list(itertools.combinations(REGIONS, 2))
        tmp_rows = []

        for a, b in comps:
            sub_a = sub[sub["region"] == a]
            sub_b = sub[sub["region"] == b]

            res = paired_wilcoxon_with_effect_ci(sub_a, sub_b)
            tmp_rows.append({
                "band": band,
                "posthoc_type": "region_within_condition",
                "contexto": cond,
                "comparacao": f"{a} vs {b}",
                **res,
            })

        pvals = [r["p_unc"] if pd.notna(r["p_unc"]) else 1.0 for r in tmp_rows]
        p_holm = holm_correction(pvals)

        for r, p_corr in zip(tmp_rows, p_holm):
            r["p_holm"] = p_corr
            r["sig_0_05"] = bool(p_corr < 0.05)
            rows.append(r)

                                                                        
                                             
                                                                        
                             
for band in BANDS:
    sub = df[df["band"] == band].copy()

    comps = list(itertools.combinations(CONDITIONS, 2))
    tmp_rows = []

    for a, b in comps:
        a_mean = sub[sub["condition"] == a].groupby("participant", as_index=False)["log_power"].mean()
        b_mean = sub[sub["condition"] == b].groupby("participant", as_index=False)["log_power"].mean()

        res = paired_wilcoxon_with_effect_ci(a_mean, b_mean)
        tmp_rows.append({
            "band": band,
            "posthoc_type": "efeito_principal_condicao",
            "contexto": "colapsado_regioes",
            "comparacao": f"{a} vs {b}",
            **res,
        })

    pvals = [r["p_unc"] if pd.notna(r["p_unc"]) else 1.0 for r in tmp_rows]
    p_holm = holm_correction(pvals)

    for r, p_corr in zip(tmp_rows, p_holm):
        r["p_holm"] = p_corr
        r["sig_0_05"] = bool(p_corr < 0.05)
        rows.append(r)

                             
for band in BANDS:
    sub = df[df["band"] == band].copy()

    comps = list(itertools.combinations(REGIONS, 2))
    tmp_rows = []

    for a, b in comps:
        a_mean = sub[sub["region"] == a].groupby("participant", as_index=False)["log_power"].mean()
        b_mean = sub[sub["region"] == b].groupby("participant", as_index=False)["log_power"].mean()

        res = paired_wilcoxon_with_effect_ci(a_mean, b_mean)
        tmp_rows.append({
            "band": band,
            "posthoc_type": "efeito_principal_regiao",
            "contexto": "colapsado_condicoes",
            "comparacao": f"{a} vs {b}",
            **res,
        })

    pvals = [r["p_unc"] if pd.notna(r["p_unc"]) else 1.0 for r in tmp_rows]
    p_holm = holm_correction(pvals)

    for r, p_corr in zip(tmp_rows, p_holm):
        r["p_holm"] = p_corr
        r["sig_0_05"] = bool(p_corr < 0.05)
        rows.append(r)

                                                          
out = pd.DataFrame(rows)
out.to_csv(OUT_CSV, index=False)

for band in BANDS:
    out[out["band"] == band].to_csv(BASE_DIR / f"posthoc_{band}_with_effect_ci.csv", index=False)

                                                                  
print("\n===== POST-HOC CONDITION × REGION (with effect size and CI) =====")
for band in BANDS:
    print(f"\n--- {band.upper()} ---")

    sub = out[out["band"] == band].copy()

    for tipo in [
        "condition_within_region",
        "region_within_condition",
        "efeito_principal_condicao",
        "efeito_principal_regiao",
    ]:
        ss = sub[sub["posthoc_type"] == tipo]
        if ss.empty:
            continue

        print(f"\n[{tipo}]")
        cols = [
            "contexto", "comparacao", "n", "stat_w", "p_unc", "p_holm", "r_rb",
            "r_rb_mag", "median_diff", "ci95_low", "ci95_high", "sig_0_05"
        ]
        print(ss[cols].to_string(index=False))

print(f"\nFiles saved to: {BASE_DIR.resolve()}")
