                        
                       



#!/usr/bin/env python3
"""Generate descriptive topographic maps and condition contrasts."""

from typing import Any


import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne

                                                            
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = PROJECT_ROOT / "output"
DATA_DIR = OUT_BASE / "processed"

RESULTS_DIR = OUT_BASE / "results"
PLOTS_DIR = OUT_BASE / "plots" / "topomaps_anova_final_en"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

                                                     
                                                                              
                                 
EXCLUDE = set()

MAIN_CONDITIONS = [
    "savory_mukbang",
    "control_video",
    "sweet_mukbang",
]

CONDITION_LABELS = {
    "savory_mukbang": "Savory mukbang",
    "control_video": "Control video",
    "sweet_mukbang": "Sweet mukbang",
}

BANDS = ["alpha", "beta", "gamma"]

                                      
STD_CHS = ["FP1", "FPZ", "FP2", "F3", "FZ", "F4", "F7", "F8", "P3", "PZ", "P4", "O1", "OZ", "O2"]
MONTAGE = "standard_1020"

                                                  
REGION_GROUPS = {
    "frontal":   ["FP1", "FPZ", "FP2", "F3", "FZ", "F4", "F7", "F8"],
    "parietal":  ["P3", "PZ", "P4"],
    "occipital": ["O1", "OZ", "O2"],
}

                                            
CONTRASTS_BY_BAND = {
    "alpha": [
        ("control_video", "sweet_mukbang", "Control - Sweet"),
        ("savory_mukbang", "sweet_mukbang", "Savory - Sweet"),
    ],
    "beta": [
        ("savory_mukbang", "control_video", "Savory - Control"),
        ("savory_mukbang", "sweet_mukbang", "Savory - Sweet"),
        ("control_video", "sweet_mukbang", "Control - Sweet"),
    ],
    "gamma": [
        ("savory_mukbang", "control_video", "Savory - Control"),
        ("savory_mukbang", "sweet_mukbang", "Savory - Sweet"),
        ("control_video", "sweet_mukbang", "Control - Sweet"),
    ],
}

                                                                 
DRAW_REGION_MARKERS = True


                                                             
def normalize_pid(x):
    s = str(x).strip().upper()
    m = re.search(r"(\d+)", s)
    return f"P{int(m.group(1)):02d}" if m else s

def normalize_ch(x):
    return str(x).strip().upper()

def build_info(ch_names, sfreq=1000.0):
    info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    montage = mne.channels.make_standard_montage(MONTAGE)
    info.set_montage(montage, match_case=False, on_missing="ignore")
    return info

def power_per_channel_uv2(data_v):
    
    data_uv = data_v * 1e6
    return np.mean(data_uv ** 2, axis=1)

def log_power_per_channel(data_v, eps=1e-12):
    
    p_uv2 = power_per_channel_uv2(data_v)
    return np.log10(p_uv2 + eps)

def reindex_power_to_std(chs_file, pow_file, std_chs):
    out = np.full(len(std_chs), np.nan, dtype=float)
    idx_map = {normalize_ch(ch): i for i, ch in enumerate(chs_file)}
    for j, ch in enumerate(std_chs):
        if ch in idx_map:
            out[j] = pow_file[idx_map[ch]]
    return out

def region_mean_from_vector(vec, region_name):
    chans = REGION_GROUPS[region_name]
    idxs = [STD_CHS.index(ch) for ch in chans if ch in STD_CHS]
    vals = vec[idxs]
    vals = vals[np.isfinite(vals)]
    return np.nan if len(vals) == 0 else np.nanmean(vals)

def participants_intersection(subject_maps, band, cond_a, cond_b):
    pats_a = {k[2] for k in subject_maps if k[0] == band and k[1] == cond_a}
    pats_b = {k[2] for k in subject_maps if k[0] == band and k[1] == cond_b}
    return sorted(pats_a & pats_b)

def mark_regions(ax, info):
    if not DRAW_REGION_MARKERS:
        return

    pos = np.array([info["chs"][i]["loc"][:2] for i in range(len(info["chs"]))])

    for _, chans in REGION_GROUPS.items():
        idxs = [STD_CHS.index(ch) for ch in chans if ch in STD_CHS]
        xy = pos[idxs]
        if len(xy) == 0:
            continue

        ax.scatter(
            xy[:, 0], xy[:, 1],
            s=35, facecolors="none", edgecolors="black", linewidths=0.7, alpha=0.8
        )

def save_single_topomap(vals, info, outpath, title, cmap="viridis", vlim=None, cbar_label=""):
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    im, _ = mne.viz.plot_topomap(
        vals,
        info,
        axes=ax,
        show=False,
        contours=0,
        cmap=cmap,
        vlim=vlim,
        sensors=True,
        names=None,
    )
    mark_regions(ax, info)
    ax.set_title(title, fontsize=12, pad=10)

    cbar = fig.colorbar(im, ax=ax, shrink=0.82)
    if cbar_label:
        cbar.set_label(cbar_label)

    fig.tight_layout()
    fig.savefig(outpath.with_suffix(".png"), dpi=240, bbox_inches="tight")
    fig.savefig(outpath.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)

def save_grid_topomaps(vecs, titles, info, outpath, suptitle, cmap, vlim, cbar_label):
    n = len(vecs)
    fig, axes = plt.subplots(1, n, figsize=(4.0 * n + 1.0, 4.3), constrained_layout=False)

    if n == 1:
        axes = [axes]

    im = None
    for ax, vals, title in zip(axes, vecs, titles):
        im, _ = mne.viz.plot_topomap(
            vals,
            info,
            axes=ax,
            show=False,
            contours=0,
            cmap=cmap,
            vlim=vlim,
            sensors=True,
            names=None,
        )
        mark_regions(ax, info)
        ax.set_title(title, fontsize=11, pad=8)

    fig.subplots_adjust(left=0.04, right=0.88, bottom=0.10, top=0.83, wspace=0.30)
    cax = fig.add_axes([0.90, 0.20, 0.02, 0.45])
    cbar = fig.colorbar(im, cax=cax)
    if cbar_label:
        cbar.set_label(cbar_label, rotation=90, labelpad=8)

    fig.suptitle(suptitle, fontsize=14, y=0.93)
    fig.savefig(outpath.with_suffix(".png"), dpi=240, bbox_inches="tight")
    fig.savefig(outpath.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def safe_slug(text):
    return (
        text.lower()
        .replace(" ", "_")
        .replace("-", "minus")
        .replace("/", "_")
    )


                                                                     
rows_long = []
subject_maps = {}

for band in BANDS:
    for condition in MAIN_CONDITIONS:
        folder = DATA_DIR / f"{condition}_{band}"
        if not folder.exists():
            print(f"[WARN] Missing folder: {folder}")
            continue

        files = sorted(folder.glob("*.npz"))
        print(f"\nProcessing {condition}_{band} | files found: {len(files)}")

        for i, f in enumerate(files, start=1):
            participant = normalize_pid(f.stem)
            if participant in EXCLUDE:
                continue

            print(f"  [{i}/{len(files)}] {f.name}")

            with np.load(f, allow_pickle=True) as npz:
                if "raw_data" in npz.files:
                    data_v = npz["raw_data"]
                elif "data" in npz.files:
                    data_v = npz["data"]
                else:
                    print(f"[WARN] No compatible data array in {f.name}")
                    continue

                if "channels" not in npz.files:
                    print(f"[WARN] No channel vector in {f.name}")
                    continue

                chs = [normalize_ch(c) for c in npz["channels"].tolist()]

            log_pow_ch = log_power_per_channel(data_v)
            log_pow_std = reindex_power_to_std(chs, log_pow_ch, STD_CHS)

            subject_maps[(band, condition, participant)] = log_pow_std

            for ch, val in zip(STD_CHS, log_pow_std):
                rows_long.append({
                    "participant": participant,
                    "condition": condition,
                    "band": band,
                    "channel": ch,
                    "log_power_uv2": val,
                    "region": next((r for r, chans in REGION_GROUPS.items() if ch in chans), "other"),
                })

df_long = pd.DataFrame(rows_long)
df_long.to_csv(RESULTS_DIR / "topomap_log_power_by_channel_en.csv", index=False)


                                                                    
coverage_rows = []
for band in BANDS:
    for condition in MAIN_CONDITIONS:
        pats = sorted({k[2] for k in subject_maps if k[0] == band and k[1] == condition})
        coverage_rows.append({
            "band": band,
            "condition": condition,
            "n_participants": len(pats),
            "participants": ", ".join(pats),
        })

df_coverage = pd.DataFrame(coverage_rows)
df_coverage.to_csv(RESULTS_DIR / "topomap_participant_coverage_en.csv", index=False)


                                                                     
condition_means = {}
condition_region_means = []

for band in BANDS:
    for condition in MAIN_CONDITIONS:
        pats = sorted({k[2] for k in subject_maps if k[0] == band and k[1] == condition})
        mats = [subject_maps[(band, condition, p)] for p in pats]

        if not mats:
            continue

        mats = np.vstack(mats)
        mean_vec = np.nanmean(mats, axis=0)
        condition_means[(band, condition)] = mean_vec

        row = {"band": band, "condition": condition, "n": len(pats)}
        for region in REGION_GROUPS:
            row[f"mean_{region}"] = region_mean_from_vector(mean_vec, region)
        condition_region_means.append(row)

pd.DataFrame(condition_region_means).to_csv(
    RESULTS_DIR / "topomap_condition_region_means_en.csv", index=False
)


                                                                      
contrast_maps = {}
contrast_region_means = []

for band in BANDS:
    for cond_a, cond_b, label in CONTRASTS_BY_BAND.get(band, []):
        common_participants = participants_intersection(subject_maps, band, cond_a, cond_b)
        if not common_participants:
            continue

        diffs = []
        for p in common_participants:
            vec_a = subject_maps[(band, cond_a, p)]
            vec_b = subject_maps[(band, cond_b, p)]
            diffs.append(vec_a - vec_b)

        diffs = np.vstack(diffs)
        mean_diff = np.nanmean(diffs, axis=0)
        contrast_maps[(band, label)] = mean_diff

        row = {
            "band": band,
            "contrast": label,
            "condition_a": cond_a,
            "condition_b": cond_b,
            "n_paired": len(common_participants),
        }
        for region in REGION_GROUPS:
            row[f"mean_diff_{region}"] = region_mean_from_vector(mean_diff, region)
        contrast_region_means.append(row)

pd.DataFrame(contrast_region_means).to_csv(
    RESULTS_DIR / "topomap_contrast_region_means_en.csv", index=False
)


                                                           
info_std = build_info(STD_CHS)

for band in BANDS:
                                       
    vecs = []
    titles = []

    for condition in MAIN_CONDITIONS:
        key = (band, condition)
        if key in condition_means:
            vecs.append(condition_means[key])
            titles.append(CONDITION_LABELS[condition])

    if vecs:
        arr = np.concatenate([v[np.isfinite(v)] for v in vecs if np.isfinite(v).any()])
        vlim = (float(np.nanmin(arr)), float(np.nanmax(arr)))

        save_grid_topomaps(
            vecs=vecs,
            titles=titles,
            info=info_std,
            outpath=PLOTS_DIR / f"{band}_condition_means",
            suptitle=f"{band.capitalize()} — condition means (log-power)",
            cmap="viridis",
            vlim=vlim,
            cbar_label="log10 power (µV²)",
        )

                                          
    cvecs = []
    ctitles = []
    available_labels = []

    for _, _, label in CONTRASTS_BY_BAND.get(band, []):
        key = (band, label)
        if key in contrast_maps:
            cvecs.append(contrast_maps[key])
            ctitles.append(label)
            available_labels.append(label)

    if cvecs:
        arr = np.concatenate([v[np.isfinite(v)] for v in cvecs if np.isfinite(v).any()])
        vmax = float(np.nanmax(np.abs(arr)))
        vlim = (-vmax, vmax)

        save_grid_topomaps(
            vecs=cvecs,
            titles=ctitles,
            info=info_std,
            outpath=PLOTS_DIR / f"{band}_relevant_contrasts",
            suptitle=f"{band.capitalize()} — relevant paired contrasts",
            cmap="coolwarm",
            vlim=vlim,
            cbar_label="Δ log10 power (µV²)",
        )

        for label, vals in zip(available_labels, cvecs):
            save_single_topomap(
                vals=vals,
                info=info_std,
                outpath=PLOTS_DIR / f"{band}_{safe_slug(label)}",
                title=f"{band.capitalize()} — {label}",
                cmap="coolwarm",
                vlim=vlim,
                cbar_label="Δ log10 power (µV²)",
            )

print("\n✓ Adapted topographic maps generated successfully.")
print("Figures saved to:", PLOTS_DIR.resolve())
print("Tables saved to:", RESULTS_DIR.resolve())
