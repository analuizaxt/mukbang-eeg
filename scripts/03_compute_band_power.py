                       


#!/usr/bin/env python3
"""Compute participant-, event-, band-, and region-level EEG power."""

import re
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

sns.set_style("whitegrid")

                                                      
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_BASE = PROJECT_ROOT / "output"
DATA_DIR = OUT_BASE / "processed"
RESULTS = OUT_BASE / "results"; RESULTS.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = OUT_BASE / "plots" / "power"; PLOTS_DIR.mkdir(parents=True, exist_ok=True)

                                                                          
                                 
EXCLUDE = set()
                  
EVENTS = [
    "baseline",
    "savory_mukbang",
    "red_cross_1",
    "control_video",
    "red_cross_2",
    "sweet_mukbang",
]
BANDS = ["alpha", "beta", "gamma"]

                                     
DUR_REF_S = {
    "baseline": 120,
    "savory_mukbang": 120,
    "sweet_mukbang": 120,
    "control_video": 120,
    "red_cross_1": 60,
    "red_cross_2": 60,
}
TOL_FRAC_SHORT = 0.90                                                 

MAIN_CONDITIONS = [
    "savory_mukbang",
    "control_video",
    "sweet_mukbang",
]

EVENT_LABELS_EN = {
    "baseline": "Baseline",
    "savory_mukbang": "Savory mukbang",
    "red_cross_1": "Red cross 1",
    "control_video": "Control video",
    "red_cross_2": "Red cross 2",
    "sweet_mukbang": "Sweet mukbang",
}

                            
FRONT_SET = {"FP1", "FP2", "FPZ", "FZ", "F3", "F4", "F7", "F8"}
PARIETAL_SET = {"P3", "P4", "PZ"}
OCCIPITAL_SET = {"O1", "O2", "OZ"}


def _norm_pid(x):
    if pd.isna(x):
        return np.nan
    s = str(x).strip().upper()
    m = re.search(r"(\d+)", s)
    return f"P{int(m.group(1)):02d}" if m else s


def list_participants(base: Path) -> list[str]:
    pats = set()
    if not base.exists():
        return []
    for folder in base.iterdir():
        if not folder.is_dir() or "_" not in folder.name:
            continue
        for f in folder.glob("*.npz"):
            pats.add(_norm_pid(f.stem))
    return sorted(p for p in pats if p not in EXCLUDE)


def mean_power_uv2(arr_v: np.ndarray) -> float:
    
    if arr_v.size == 0:
        return np.nan
    arr_uv = arr_v * 1e6
    return float(np.mean(arr_uv ** 2))


def get_idxs(npz, channels):
    def safe_idx(name):
        try:
            return np.array(npz[name]).astype(int).tolist()
        except Exception:
            return None

    idx_fr = safe_idx("idx_frontal")
    idx_pa = safe_idx("idx_parietal")
    idx_oc = safe_idx("idx_occipital")
    idx_po = safe_idx("idx_posterior")

    if all(x is not None for x in [idx_fr, idx_pa, idx_oc, idx_po]):
        return idx_fr, idx_pa, idx_oc, idx_po

    chans_up = [str(c).upper() for c in channels]
    idx_fr = [i for i, c in enumerate(chans_up) if c in FRONT_SET]
    idx_pa = [i for i, c in enumerate(chans_up) if c in PARIETAL_SET]
    idx_oc = [i for i, c in enumerate(chans_up) if c in OCCIPITAL_SET]
    idx_po = sorted(set(idx_pa) | set(idx_oc))
    return idx_fr, idx_pa, idx_oc, idx_po


                                                                                 
participants = list_participants(DATA_DIR)
print(f"Detected participants (excluded {sorted(EXCLUDE)}): {participants}\n")

rows = []
usados_info = []
amp_rows = []

for part, evt, band in product(participants, EVENTS, BANDS):
    f = DATA_DIR / f"{evt}_{band}" / f"{part}.npz"
    if not f.exists():
        continue

    with np.load(f, allow_pickle=True) as npz:
        if "raw_data" in npz.files:
            data_v = np.array(npz["raw_data"])
        elif "data" in npz.files:
            data_v = np.array(npz["data"])
        else:
            raise ValueError(f"{f} does not contain raw_data/data for power calculation.")

        channels = list(npz["channels"])
        sfreq = float(npz["sfreq"]) if "sfreq" in npz.files else 1000.0
        idx_fr, idx_pa, idx_oc, idx_po = get_idxs(npz, channels)

        amp_clean_applied = bool(npz["amp_epoch_cleaning_applied"]) if "amp_epoch_cleaning_applied" in npz.files else False
        amp_epoch_len_s = float(npz["amp_epoch_len_s"]) if "amp_epoch_len_s" in npz.files else np.nan
        amp_abs_threshold_uv = float(npz["amp_abs_threshold_uv"]) if "amp_abs_threshold_uv" in npz.files else np.nan
        amp_ptp_threshold_uv = float(npz["amp_ptp_threshold_uv"]) if "amp_ptp_threshold_uv" in npz.files else np.nan
        n_epochs_total_amplitude = int(npz["n_epochs_total_amplitude"]) if "n_epochs_total_amplitude" in npz.files else np.nan
        n_bad_epochs_amplitude = int(npz["n_bad_epochs_amplitude"]) if "n_bad_epochs_amplitude" in npz.files else np.nan
        frac_bad_epochs_amplitude = float(npz["frac_bad_epochs_amplitude"]) if "frac_bad_epochs_amplitude" in npz.files else np.nan

    n_ref = int(DUR_REF_S[evt] * sfreq)
    n_t = data_v.shape[1]
    if n_t < int(TOL_FRAC_SHORT * n_ref):
        continue
    n_use = min(n_t, n_ref)
    data_v = data_v[:, :n_use]

    p_all = mean_power_uv2(data_v)
    p_fr = mean_power_uv2(data_v[idx_fr, :]) if idx_fr else np.nan
    p_pa = mean_power_uv2(data_v[idx_pa, :]) if idx_pa else np.nan
    p_oc = mean_power_uv2(data_v[idx_oc, :]) if idx_oc else np.nan
    p_po = mean_power_uv2(data_v[idx_po, :]) if idx_po else np.nan

    rows.append([part, evt, band, p_all, p_fr, p_pa, p_oc, p_po])
    usados_info.append([str(f), part, evt, band, data_v.shape[0], n_use / sfreq])
    amp_rows.append([
        part,
        evt,
        band,
        amp_clean_applied,
        amp_epoch_len_s,
        amp_abs_threshold_uv,
        amp_ptp_threshold_uv,
        n_epochs_total_amplitude,
        n_bad_epochs_amplitude,
        frac_bad_epochs_amplitude,
    ])

df = pd.DataFrame(
    rows,
    columns=[
        "participant",
        "event",
        "band",
        "power_mean",
        "power_front",
        "power_parietal",
        "power_occipital",
        "power_posterior",
    ],
)

           
pd.DataFrame(
    usados_info,
    columns=["file", "participant", "event", "band", "n_channels", "used_duration_s"],
).to_csv(RESULTS / "blocks_used.csv", index=False)

                                                                        
df_amp = pd.DataFrame(
    amp_rows,
    columns=[
        "participant",
        "event",
        "band",
        "amp_epoch_cleaning_applied",
        "amp_epoch_len_s",
        "amp_abs_threshold_uv",
        "amp_ptp_threshold_uv",
        "n_epochs_total_amplitude",
        "n_bad_epochs_amplitude",
        "frac_bad_epochs_amplitude",
    ],
)
df_amp.to_csv(RESULTS / "amplitude_cleaning_by_participant_event_band.csv", index=False)

                                                                                
if not df_amp.empty:
    df_amp_summary = (
        df_amp.groupby(["event", "band"], as_index=False)
        .agg(
            n_participants=("participant", "nunique"),
            amp_epoch_cleaning_applied=("amp_epoch_cleaning_applied", "max"),
            amp_epoch_len_s=("amp_epoch_len_s", "mean"),
            amp_abs_threshold_uv=("amp_abs_threshold_uv", "mean"),
            amp_ptp_threshold_uv=("amp_ptp_threshold_uv", "mean"),
            mean_n_epochs_total=("n_epochs_total_amplitude", "mean"),
            sd_n_epochs_total=("n_epochs_total_amplitude", "std"),
            mean_n_bad_epochs=("n_bad_epochs_amplitude", "mean"),
            sd_n_bad_epochs=("n_bad_epochs_amplitude", "std"),
            mean_frac_bad_epochs=("frac_bad_epochs_amplitude", "mean"),
            sd_frac_bad_epochs=("frac_bad_epochs_amplitude", "std"),
            median_frac_bad_epochs=("frac_bad_epochs_amplitude", "median"),
            min_frac_bad_epochs=("frac_bad_epochs_amplitude", "min"),
            max_frac_bad_epochs=("frac_bad_epochs_amplitude", "max"),
        )
    )
    df_amp_summary.to_csv(RESULTS / "amplitude_cleaning_by_condition_band.csv", index=False)

    df_amp_band_summary = (
        df_amp.groupby(["band"], as_index=False)
        .agg(
            n_blocks=("participant", "count"),
            n_participants=("participant", "nunique"),
            mean_frac_bad_epochs=("frac_bad_epochs_amplitude", "mean"),
            sd_frac_bad_epochs=("frac_bad_epochs_amplitude", "std"),
            median_frac_bad_epochs=("frac_bad_epochs_amplitude", "median"),
            mean_n_bad_epochs=("n_bad_epochs_amplitude", "mean"),
            mean_n_epochs_total=("n_epochs_total_amplitude", "mean"),
        )
    )
    df_amp_band_summary.to_csv(RESULTS / "amplitude_cleaning_by_band.csv", index=False)
else:
    df_amp_summary = pd.DataFrame()
    df_amp_band_summary = pd.DataFrame()

                
out_csv = RESULTS / "band_power.csv"
df.to_csv(out_csv, index=False)
print(f"[OK] Main table saved to {out_csv}")
print(f"[OK] Participant-by-event-by-band amplitude-cleaning table saved to {RESULTS / 'amplitude_cleaning_by_participant_event_band.csv'}")
if not df_amp.empty:
    print(f"[OK] Bad-epoch fraction summary by condition and band saved to {RESULTS / 'amplitude_cleaning_by_condition_band.csv'}")

                                                                                                  
def anova_por_metric(metric: str) -> pd.DataFrame:
    rows = []
    for band in BANDS:
        sub = df[df["band"] == band]
        groups = [sub.loc[sub["event"] == ev, metric].dropna().values for ev in EVENTS]
        groups = [g for g in groups if len(g) > 1]
        if len(groups) >= 2:
            F, p = stats.f_oneway(*groups)
        else:
            F, p = np.nan, np.nan
        rows.append(
            {
                "metric": metric,
                "band": band,
                "F": F,
                "p": p,
                "n_por_evento": {
                    ev: int(sub.loc[sub["event"] == ev, metric].notna().sum())
                    for ev in EVENTS
                },
            }
        )
    return pd.DataFrame(rows)


metrics = [
    "power_mean",
    "power_front",
    "power_parietal",
    "power_occipital",
    "power_posterior",
]
for m in metrics:
    tab = anova_por_metric(m)
    tab.to_csv(RESULTS / f"anova_{m}.csv", index=False)
    print(f"[Descriptive ANOVA] {m}\n", tab[["band", "F", "p"]], "\n")


                                            
def make_bar(metric: str, title: str, fname: str):
    plot_df = df.copy()
    plot_df["event_label"] = plot_df["event"].map(EVENT_LABELS_EN).fillna(plot_df["event"])
    event_order = [EVENT_LABELS_EN.get(ev, ev) for ev in EVENTS]
    plot_df["event_label"] = pd.Categorical(plot_df["event_label"], categories=event_order, ordered=True)

    plt.figure(figsize=(12, 4))
    sns.barplot(data=plot_df, x="event_label", y=metric, hue="band", errorbar="sd", palette="Set2")
    plt.xticks(rotation=35, ha="right")
    plt.ylabel("Power (µV²)")
    N = df["participant"].nunique()
    plt.title(f"{title} — N={N}")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / fname, dpi=160, bbox_inches="tight")
    plt.close()


make_bar("power_mean", "Global power by band and event", "bar_power_mean_all_bands.png")
make_bar("power_front", "Frontal power by band and event", "bar_power_frontal_all_bands.png")
make_bar("power_parietal", "Parietal power by band and event", "bar_power_parietal_all_bands.png")
make_bar("power_occipital", "Occipital power by band and event", "bar_power_occipital_all_bands.png")
make_bar("power_posterior", "Posterior power (P∪O) by band/event", "bar_power_posterior_all_bands.png")


                                                           
def melt_main_conditions(metric_map: dict[str, str]) -> pd.DataFrame:
    sub = df[df["event"].isin(MAIN_CONDITIONS)].copy()
    rows = []
    for _, r in sub.iterrows():
        for region, col in metric_map.items():
            rows.append(
                {
                    "participant": r["participant"],
                    "event_label": EVENT_LABELS_EN.get(r["event"], r["event"]),
                    "band": r["band"],
                    "region": region.capitalize(),
                    "power_uv2": r[col],
                }
            )
    return pd.DataFrame(rows)


df_regions = melt_main_conditions(
    {
        "frontal": "power_front",
        "parietal": "power_parietal",
        "occipital": "power_occipital",
    }
)

for band in BANDS:
    sub = df_regions[df_regions["band"] == band].copy()
    if sub.empty:
        continue

    g = sns.catplot(
        data=sub,
        x="event_label",
        y="power_uv2",
        col="region",
        kind="box",
        sharey=False,
        height=4.2,
        aspect=0.95,
        showfliers=False,
    )
    g.set_xticklabels(rotation=25, ha="right")
    g.set_ylabels("Power (µV²)")
    g.set_xlabels("")
    g.set_titles("Region = {col_name}")
    g.fig.subplots_adjust(top=0.82)
    g.fig.suptitle(f"{band.capitalize()} — distribution by condition and region")
    g.savefig(PLOTS_DIR / f"boxplot_{band}_condition_region.png", dpi=170, bbox_inches="tight")
    plt.close(g.fig)

print("[OK] Plots saved to", PLOTS_DIR.resolve())
