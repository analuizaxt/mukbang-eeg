                     
                       

#!/usr/bin/env python3
"""Analyze questionnaire-group effects and generate effect-size heatmaps."""

from pathlib import Path
import re

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats


                           
        
                           

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = PROJECT_ROOT / "output"
EEG_CSV = OUT_BASE / "results" / "band_power.csv"
FORM_FILE = PROJECT_ROOT / "data" / "participant_groups.xlsx"

RESULTS_DIR = OUT_BASE / "results"
PLOTS_DIR = OUT_BASE / "plots" / "form"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

EVENTS_6 = [
    "baseline",
    "savory_mukbang",
    "red_cross_1",
    "control_video",
    "red_cross_2",
    "sweet_mukbang",
]

EVENTS_3 = [
    "savory_mukbang",
    "control_video",
    "sweet_mukbang",
]

EVENT_LABELS = {
    "baseline": "Baseline",
    "savory_mukbang": "Savory mukbang",
    "red_cross_1": "Red cross 1",
    "control_video": "Control video",
    "red_cross_2": "Red cross 2",
    "sweet_mukbang": "Sweet mukbang",
}

BANDS = ["alpha", "beta", "gamma"]
VALUE_COL = "power_mean"

ALPHA = 0.05


                           
         
                           

def norm_pid(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().upper()
    m = re.search(r"(\d+)", s)
    return f"P{int(m.group(1)):02d}" if m else s


def cohens_d(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]

    if len(a) < 2 or len(b) < 2:
        return np.nan

    m1, m2 = np.mean(a), np.mean(b)
    s1, s2 = np.std(a, ddof=1), np.std(b, ddof=1)

    pooled = np.sqrt(
        ((len(a) - 1) * s1**2 + (len(b) - 1) * s2**2)
        / (len(a) + len(b) - 2)
    )

    if pooled == 0:
        return np.nan

    return float((m1 - m2) / pooled)


def bh_fdr(pvals, alpha=0.05):
    p = np.asarray(pvals, dtype=float)
    sig = np.zeros(len(p), dtype=bool)

    valid = np.isfinite(p)
    if valid.sum() == 0:
        return sig

    p_valid = p[valid]
    order = np.argsort(p_valid)
    ranked = np.arange(1, len(p_valid) + 1)
    threshold = alpha * ranked / len(p_valid)

    passed = p_valid[order] <= threshold

    if not passed.any():
        return sig

    max_i = np.where(passed)[0].max()
    cutoff = p_valid[order][max_i]

    sig[valid] = p_valid <= cutoff
    return sig


def bh_fdr_adjusted(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full(len(p), np.nan)

    valid = np.isfinite(p)
    if valid.sum() == 0:
        return out

    pv = p[valid]
    order = np.argsort(pv)
    ranked = np.arange(1, len(pv) + 1)

    adj_sorted = pv[order] * len(pv) / ranked
    adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0, 1)

    adj = np.empty_like(adj_sorted)
    adj[order] = adj_sorted
    out[valid] = adj
    return out


def load_groups(path):
    
    raw = pd.read_excel(path, sheet_name=0, header=None)

    exp_map = {}
    pref_map = {}

    for col, label in [(0, "positive"), (1, "negative")]:
        ids = raw.iloc[2:, col].dropna().tolist()
        for pid in ids:
            exp_map[norm_pid(pid)] = label

    for col, label in [(3, "savory"), (4, "sweet"), (5, "none")]:
        ids = raw.iloc[2:, col].dropna().tolist()
        for pid in ids:
            pref_map[norm_pid(pid)] = label

    participants = sorted(set(exp_map) | set(pref_map))

    return pd.DataFrame({
        "participant": participants,
        "experience": [exp_map.get(p, np.nan) for p in participants],
        "preference": [pref_map.get(p, np.nan) for p in participants],
    })


def compute_effects(df, group_col, group_a, group_b, events):
    rows = []

    for band in BANDS:
        for event in events:
            sub = df[(df["band"] == band) & (df["event"] == event)]

            a = sub.loc[sub[group_col] == group_a, VALUE_COL].to_numpy(dtype=float)
            b = sub.loc[sub[group_col] == group_b, VALUE_COL].to_numpy(dtype=float)

            a = a[np.isfinite(a)]
            b = b[np.isfinite(b)]

            if len(a) >= 2 and len(b) >= 2:
                d = cohens_d(a, b)
                U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
            else:
                d = np.nan
                U = np.nan
                p = np.nan

            rows.append({
                "event": event,
                "event_label": EVENT_LABELS.get(event, event),
                "band": band,
                "group_col": group_col,
                "group_a": group_a,
                "group_b": group_b,
                "n_a": len(a),
                "n_b": len(b),
                "cohens_d": d,
                "U": U,
                "p_unc": p,
            })

    tab = pd.DataFrame(rows)
    tab["p_fdr_sig"] = False
    tab["p_fdr"] = np.nan

                                 
    for band in BANDS:
        mask = tab["band"] == band
        pvals = tab.loc[mask, "p_unc"].to_numpy(dtype=float)

        tab.loc[mask, "p_fdr_sig"] = bh_fdr(pvals, alpha=ALPHA)
        tab.loc[mask, "p_fdr"] = bh_fdr_adjusted(pvals)

    return tab


def plot_heatmap(tab, events, title, filename_stem, cbar_label="Cohen's d"):
    order_labels = [EVENT_LABELS[e] for e in events]

    heat = (
        tab.pivot(index="event_label", columns="band", values="cohens_d")
        .reindex(order_labels)
        .reindex(columns=BANDS)
    )

    sig_map = (
        tab.pivot(index="event_label", columns="band", values="p_fdr_sig")
        .reindex(order_labels)
        .reindex(columns=BANDS)
    )

    annot = heat.copy().astype(object)

    for i in range(annot.shape[0]):
        for j in range(annot.shape[1]):
            val = heat.iloc[i, j]
            sig = sig_map.iloc[i, j]

            if pd.isna(val):
                annot.iloc[i, j] = ""
            else:
                star = "*" if bool(sig) else ""
                annot.iloc[i, j] = f"{val:+.2f}{star}"

    sns.set_theme(style="white", context="talk")

    fig_h = 6.5 if len(events) == 6 else 4.5
    fig, ax = plt.subplots(figsize=(9, fig_h))

    sns.heatmap(
        heat,
        ax=ax,
        cmap="coolwarm_r",
        center=0,
        vmin=-0.8,
        vmax=0.8,
        linewidths=0.8,
        linecolor="white",
        annot=annot,
        fmt="",
        annot_kws={"size": 12, "weight": "bold"},
        cbar_kws={"label": cbar_label},
    )

    ax.set_title(title, pad=14)
    ax.set_xlabel("Frequency band")
    ax.set_ylabel("Experimental condition")
    ax.set_xticklabels([b.capitalize() for b in BANDS], rotation=0)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()

    out_png = PLOTS_DIR / f"{filename_stem}.png"
    out_pdf = PLOTS_DIR / f"{filename_stem}.pdf"

    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")

    plt.close(fig)

    return out_png, out_pdf


                           
           
                           

df_eeg = pd.read_csv(EEG_CSV)
df_eeg["participant"] = df_eeg["participant"].apply(norm_pid)

df_groups = load_groups(FORM_FILE)

df = df_eeg.merge(df_groups, on="participant", how="inner")

if df.empty:
    raise ValueError("Merge EEG + groups returned no rows. Check participant IDs.")

print("EEG participants:", df_eeg["participant"].nunique())
print("Questionnaire participants:", df_groups["participant"].nunique())
print("Participants after merge:", df["participant"].nunique())

                           
                                  
                           

for events, suffix, label in [
    (EVENTS_6, "6events", "six events"),
    (EVENTS_3, "main3", "main conditions"),
]:
    tab_exp = compute_effects(
        df=df[df["experience"].isin(["positive", "negative"])].copy(),
        group_col="experience",
        group_a="positive",
        group_b="negative",
        events=events,
    )

    out_csv = RESULTS_DIR / f"experience_effect_by_event_band_{suffix}.csv"
    tab_exp.to_csv(out_csv, index=False)

    plot_heatmap(
        tab=tab_exp,
        events=events,
        title=f"Experience groups: positive vs. negative ({label})",
        filename_stem=f"experience_effect_heatmap_{suffix}",
    )

                           
                             
                           

for events, suffix, label in [
    (EVENTS_6, "6events", "six events"),
    (EVENTS_3, "main3", "main conditions"),
]:
    tab_pref = compute_effects(
        df=df[df["preference"].isin(["savory", "sweet"])].copy(),
        group_col="preference",
        group_a="savory",
        group_b="sweet",
        events=events,
    )

    out_csv = RESULTS_DIR / f"preference_effect_by_event_band_{suffix}.csv"
    tab_pref.to_csv(out_csv, index=False)

    plot_heatmap(
        tab=tab_pref,
        events=events,
        title=f"Preference groups: savory vs. sweet ({label})",
        filename_stem=f"preference_effect_heatmap_{suffix}",
    )

print("\nFiles generated in:")
print(PLOTS_DIR)
print(RESULTS_DIR)
