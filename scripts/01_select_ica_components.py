                                    
                       


#!/usr/bin/env python3
"""Interactively review ICA components and write the preprocessing configuration."""

import os, re, ast, csv, unicodedata
import numpy as np
import pandas as pd
import mne
from pathlib import Path
from mne.preprocessing import ICA
from datetime import datetime

                                                        
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

                                                                        
PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_DIRS = [PROJECT_ROOT / "data" / "raw"]
OUT_DIR = PROJECT_ROOT / "output" / "ica_review"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PLOTS_DIR  = OUT_DIR / "plots";  PLOTS_DIR.mkdir(parents=True, exist_ok=True)

SKIP_INITIAL_SEC = 0.0
MONTAGE         = "standard_1020"
RANDOM_STATE_ICA = 97
ICA_METHOD       = "fastica"

                                                                        
LOGS_DIR = PROJECT_ROOT / "config"; LOGS_DIR.mkdir(parents=True, exist_ok=True)
CSV_ICA_REMOVED  = LOGS_DIR / "ica_components.csv"                                                          
CSV_ICA_COMPAT = PROJECT_ROOT / "config" / "legacy_ica_components.csv"

FIXED_PARTICIPANTS  = None                                                                
EXTRA_MANUAL_PARTICIPANTS = []                                                 

BANDS = {
    "alpha": (8, 13),
    "beta" : (13, 30),
    "gamma": (30, 100),
}
BANDS_0_60   = {"alpha","beta"}
BANDS_60_100 = {"gamma"}

                                                                    
EVENT_PATTERN = re.compile(
    r'^\s*\d+[ºoO°]?\)?\s*[-–:]?\s*(.*?)\s*[-–]\s*(\d+)\s*min',
    re.IGNORECASE
)

def normalize_event_name(input_name: str) -> str:
    name = input_name.lower().strip()
    name = unicodedata.normalize('NFKD', name)
    name = name.replace('vídeo ', '').replace('video ', '')
    name = name.replace('mukbang ', 'mukbang_')
    name = name.replace(' ', '_').replace('intervalo', 'cruz_vermelha')
    name = re.sub(r'[^a-z0-9_]', '', name)
    aliases = {
        "basal": "baseline",
        "mukbang_comida_salgada": "savory_mukbang",
        "video_controle": "control_video",
        "mukbang_comida_doce": "sweet_mukbang",
        "cruz_vermelha_1": "red_cross_1",
        "cruz_vermelha_2": "red_cross_2",
    }
    return aliases.get(name, name)

                                                                         
def _score_edf_candidate(participant: str, p: Path) -> int:
    name = p.name.lower()
    s = 0
    if participant.lower() in name: s += 2
    if "clara" in name:          s += 2
    if name.endswith(".edf"):    s += 1
    return s

def _best_match(files: list[Path], participant: str) -> Path | None:
    if not files: return None
    files.sort(key=lambda p: (-_score_edf_candidate(participant, p), len(p.name)))
    return files[0]

def find_edf(participant: str) -> Path | None:
    candidates = []
    for base in BASE_DIRS:
        d = base / participant
        if not d.exists(): continue
        candidates += list(d.glob(f"{participant}*Clara*.edf"))
        candidates += list(d.glob(f"{participant}*clara*.edf"))
        candidates += list(d.glob(f"{participant}*.edf"))
        candidates += list(d.glob("*.edf"))
        candidates += list(d.glob("*.EDF"))
    return _best_match(candidates, participant)

def find_event_file(participant: str) -> Path | None:
    candidates = []
    for base in BASE_DIRS:
        d = base / participant
        if not d.exists(): continue
        candidates += list(d.glob(f"TXT*{participant}*.txt"))
        candidates += list(d.glob(f"*{participant}*.txt"))
        candidates += list(d.glob("TXT*.txt"))
        candidates += list(d.glob("*.txt"))
                                                 
    def score(p: Path) -> int:
        name = p.name.lower()
        s = 0
        if participant.lower() in name: s += 2
        if "txt" in name:            s += 1
        return s
    if not candidates: return None
    candidates.sort(key=lambda p: (-score(p), len(p.name)))
    return candidates[0]

def list_participants() -> list[str]:
    pats = set()
    for base in BASE_DIRS:
        if not base.exists(): continue
        for d in sorted(base.iterdir()):
            if d.is_dir() and d.name.startswith("P") and any(d.glob("*.edf")):
                pats.add(d.name)
    return sorted(pats)

                                                                          
def _parse_list_like(cell) -> list[int]:
    if pd.isna(cell): return []
    s = str(cell).strip()
    try:
        out = ast.literal_eval(s)
        if isinstance(out, (list, tuple, np.ndarray)):
            return [int(x) for x in out]
    except Exception:
        pass
    return [int(x) for x in re.findall(r"-?\d+", s)]

def load_ica_annotations() -> dict:
    
    mapa: dict[str, dict[str, list[int]]] = {}

                             
    if CSV_ICA_REMOVED.exists():
        df = pd.read_csv(CSV_ICA_REMOVED)
        if {'participant','branch','components'}.issubset(df.columns):
            df['components'] = df['components'].apply(_parse_list_like)
                                                         
            df = (df.sort_values('timestamp')
                    .groupby(['participant','branch'], as_index=False).tail(1))
            for _, r in df.iterrows():
                pid, branch, comps = str(r['participant']).strip(), str(r['branch']).strip(), r['components']
                mapa.setdefault(pid, {})[branch] = [int(c) for c in comps if isinstance(c, (int, np.integer))]

                                     
    if CSV_ICA_COMPAT.exists():
        with CSV_ICA_COMPAT.open(newline='', encoding='utf-8') as f:
            r = csv.DictReader(f)
            for row in r:
                pid = (row.get("participant") or "").strip()
                if not pid: continue
                def parse(col):
                    return [int(x) for x in re.findall(r"-?\d+", (row.get(col) or ""))]
                if parse("comp_0_60"):
                    mapa.setdefault(pid, {})["0_60"] = parse("comp_0_60")
                if parse("comp_60_100"):
                    mapa.setdefault(pid, {})["60_100"] = parse("comp_60_100")
    return mapa

def append_ica_removed_log(participant: str, branch: str, comps: list[int], n_ch: int, sfreq: float):
    CSV_ICA_REMOVED.parent.mkdir(parents=True, exist_ok=True)
    header = not CSV_ICA_REMOVED.exists()
    with CSV_ICA_REMOVED.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if header:
            w.writerow(["timestamp","participant","branch","components","n_channels","sfreq"])
        w.writerow([
            datetime.now().isoformat(), participant, branch,
            str([int(c) for c in comps]), int(n_ch), float(sfreq)
        ])

                                                                          
def rename_channels(raw: mne.io.BaseRaw):
    mapping = {ch: ch.replace('EEG ', '').split('-')[0] for ch in raw.ch_names}
    raw.rename_channels(mapping)

def apply_montage(raw: mne.io.BaseRaw, montagem=MONTAGE):
    raw.set_montage(mne.channels.make_standard_montage(montagem),
                    match_case=False, on_missing="ignore")

def apply_base_filters(raw: mne.io.BaseRaw):
    raw_0_60   = raw.copy().filter(l_freq=0.5, h_freq=60,  fir_design='firwin')
    raw_60_100 = raw.copy().filter(l_freq=60,  h_freq=100, fir_design='firwin')
    return raw_0_60, raw_60_100

                                                                          
def _decimate_for_plot_1d(x: np.ndarray, max_pts=6000) -> np.ndarray:
    n = x.size
    step = max(1, int(np.ceil(n / max_pts)))
    return x[::step]

def save_ica_topographies(ica: ICA, raw_filt: mne.io.BaseRaw, out_dir: Path, branch_label: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    n_comp = ica.n_components_
    for start in range(0, n_comp, 20):                
        picks = list(range(start, min(n_comp, start+20)))
        fig = ica.plot_components(picks=picks, inst=raw_filt, show=False)
        fig.suptitle(f"{branch_label} – ICA topographies (comp {picks[0]}–{picks[-1]})", fontsize=10)
        fig.savefig(out_dir / f"topos_{picks[0]:02d}_{picks[-1]:02d}.png", dpi=150)
        plt.close(fig)

def save_ica_timeseries(ica: ICA, raw_filt: mne.io.BaseRaw, out_dir: Path, branch_label: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    src = ica.get_sources(raw_filt).get_data()                        
    sf  = raw_filt.info['sfreq'];  n_comp = src.shape[0]

                        
    n_cols = 5
    n_rows = int(np.ceil(n_comp / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.0*n_cols, 1.8*n_rows), squeeze=False)
    t_full = np.arange(src.shape[1]) / sf
    for k in range(n_comp):
        r, c = divmod(k, n_cols); ax = axes[r, c]
        y = _decimate_for_plot_1d(src[k], max_pts=6000)
        t = np.linspace(t_full[0], t_full[-1], y.size)
        ax.plot(t, y, lw=0.6)
        ax.set_title(f"IC {k}", fontsize=8)
        ax.set_xlabel("s"); ax.set_ylabel("a.u.")
    for k in range(n_comp, n_rows*n_cols):
        r, c = divmod(k, n_cols); axes[r, c].axis("off")
    fig.suptitle(f"{branch_label} – ICA source time series", y=0.98)
    fig.tight_layout()
    fig.savefig(out_dir / "sources_grid.png", dpi=150)
    plt.close(fig)

                                          
    for k in range(n_comp):
        y = _decimate_for_plot_1d(src[k], max_pts=8000)
        t = np.linspace(t_full[0], t_full[-1], y.size)
        plt.figure(figsize=(10, 2.5))
        plt.plot(t, y, lw=0.7)
        plt.title(f"{branch_label} — Component {k}")
        plt.xlabel("Tempo (s)"); plt.ylabel("a.u.")
        plt.tight_layout()
        plt.savefig(out_dir / f"source_IC{k:02d}.png", dpi=150)
        plt.close()

def ica_manual_fit_selecionar(raw_filt: mne.io.BaseRaw, participant: str, branch_label: str, base_plot_dir: Path):
    
    n_chan = len(mne.pick_types(raw_filt.info, eeg=True))
    n_comp = max(1, n_chan)
    ica = ICA(n_components=n_comp, method=ICA_METHOD,
              random_state=RANDOM_STATE_ICA, max_iter='auto')
    ica.fit(raw_filt)

    diag_dir = base_plot_dir / participant / "ica" / branch_label
    save_ica_topographies(ica, raw_filt, diag_dir, f"{participant} • {branch_label}")
    save_ica_timeseries(ica, raw_filt, diag_dir, f"{participant} • {branch_label}")

    print(f"[MANUAL] {participant}/{branch_label}: diagnostics saved to: {diag_dir}")
    resp = input("         Components to remove (e.g. 0,1,5), or leave blank for none: ").strip()
    comps = [int(x) for x in re.findall(r"-?\d+", resp)] if resp else []

    ica.exclude = comps
    raw_corr = ica.apply(raw_filt.copy())
    append_ica_removed_log(participant, branch_label, comps, n_chan, raw_filt.info['sfreq'])
    return raw_corr

                                                                         
def parse_event_file(path_txt: Path) -> list[tuple[str, int]]:
    events = []
    if not path_txt.exists():
        print(f"[WARNING] TXT file not found: {path_txt}")
        return events
    for li in path_txt.read_text(encoding='utf-8', errors='ignore').splitlines():
        li = li.replace('\ufeff','').strip()
        li = unicodedata.normalize('NFKD', li)
        m  = EVENT_PATTERN.match(li)
        if m:
            name = normalize_event_name(m.group(1))
            duration_minutes = int(m.group(2))
            events.append((name, duration_minutes*60))
    if not events:
        print(f"[WARNING] TXT file has no compatible lines: {path_txt}")
    return events

def scale_durations_to_recording(total_seg: float, events: list[tuple[str,int]]) -> list[tuple[str,float]]:
    if not events: return []
    nom = np.array([max(0,int(d)) for _,d in events], dtype=float)
    if nom.sum() == 0: nom = np.ones_like(nom)
    scale = float(total_seg) / nom.sum()
    duration = nom * scale
    return [(evt, float(d)) for (evt,_), d in zip(events, duration)]

def split_by_event_order(raw: mne.io.BaseRaw, adjusted_events, skip_sec=0.0):
    t0   = float(skip_sec)
    tmax = raw.times[-1]
    blocks = []
    for name, duration in adjusted_events:
        t1 = min(t0 + float(duration), tmax)
        if t1 <= t0:
            blocks.append((name, None, None))
        else:
            blocks.append((name, t0, t1))
        t0 = t1
        if t0 >= tmax: break
    return blocks

def zscore_e_guardar_params(data: np.ndarray, eps=1e-12):
    
    mu = data.mean(axis=1)
    sigma = data.std(axis=1)
    sigma_safe = np.where(sigma < eps, 1.0, sigma)
    zscored_data = (data - mu[:, None]) / sigma_safe[:, None]
    return zscored_data, mu, sigma

                                                                         
def _decimate_for_plot(x: np.ndarray, max_pts=5000):
    n = x.shape[-1]
    step = max(1, int(np.ceil(n / max_pts)))
    return x[:, ::step], step

def save_time_plots(zscored_data: np.ndarray, channels: list[str], sfreq: float,
                       out_dir: Path, titulo: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    Y, step = _decimate_for_plot(zscored_data, max_pts=6000)
    t = np.arange(Y.shape[1]) / (sfreq / step)

    amp = np.nanpercentile(np.abs(Y), 95, axis=1)
    step_off = (np.median(amp) if np.isfinite(amp).any() else 1.0) * 6.0
    offsets = np.arange(len(channels))[::-1] * step_off

             
    plt.figure(figsize=(12, 6))
    for i, ch in enumerate(channels):
        y = Y[i] + offsets[i]
        plt.plot(t, y, lw=0.6)
    plt.yticks(offsets, channels)
    plt.xlabel("Tempo (s)")
    plt.title(f"{titulo} — sinais normalizados (z-score)")
    plt.tight_layout()
    plt.savefig(out_dir / "stacked.png", dpi=150)
    plt.close()

                  
    for i, ch in enumerate(channels):
        plt.figure(figsize=(10, 2.5))
        plt.plot(t, Y[i], lw=0.7)
        plt.xlabel("Tempo (s)"); plt.ylabel("z")
        plt.title(f"{titulo} — {ch}")
        plt.tight_layout()
        plt.savefig(out_dir / f"canal_{ch}.png", dpi=150)
        plt.close()

                                                                         
def save_npz_and_plots(event: str, band: str, participant: str,
                       raw_src: mne.io.BaseRaw, tmin: float, tmax: float,
                       lfhf: tuple[float,float], reference_channels: list[str]):
    pasta_data  = OUT_DIR / f"{event}_{band}"; pasta_data.mkdir(parents=True, exist_ok=True)
    pasta_plots = PLOTS_DIR / participant / f"{event}_{band}"; pasta_plots.mkdir(parents=True, exist_ok=True)

    raw_b = raw_src.copy().filter(l_freq=lfhf[0], h_freq=lfhf[1], fir_design='firwin')
    seg   = raw_b.copy().crop(tmin=tmin, tmax=tmax, include_tmax=False)
    data = seg.get_data()

                                 
    zscored_data, mu, sigma = zscore_e_guardar_params(data)

                                              
    np.savez(pasta_data / f"{participant}.npz",
             data=zscored_data, channels=np.array(reference_channels), mu=mu, sigma=sigma)

                          
    save_time_plots(zscored_data, reference_channels, seg.info['sfreq'],
                       pasta_plots, titulo=f"{participant} • {event} • {band}")

                                                                        
def apply_ica_workflow(participant: str, raw_band: mne.io.BaseRaw,
                          branch_label: str, annotation_map: dict) -> mne.io.BaseRaw:
    
    comps = annotation_map.get(participant, {}).get(branch_label, [])
    n_chan = len(mne.pick_types(raw_band.info, eeg=True))
    if comps:
        n_comp = max(min(max(comps)+1, n_chan), 1)
        ica = ICA(n_components=n_comp, method=ICA_METHOD,
                  random_state=RANDOM_STATE_ICA, max_iter='auto')
        ica.fit(raw_band)
        ica.exclude = [c for c in comps if 0 <= c < n_comp]
        raw_corr = ica.apply(raw_band.copy())
        append_ica_removed_log(participant, branch_label, ica.exclude, n_chan, raw_band.info['sfreq'])
        return raw_corr
    else:
                                                               
        return ica_manual_fit_selecionar(raw_band, participant, branch_label, base_plot_dir=PLOTS_DIR)

def process_participant(participant: str, annotation_map: dict, force=False):
    edf_path = find_edf(participant)
    txt_path = find_event_file(participant)

    if edf_path is None:
        print(f"[X] Missing EDF para {participant}. Searched: {[str(b/participant) for b in BASE_DIRS]}")
        return
    if txt_path is None:
        print(f"[WARNING] TXT file not found para {participant} — required for event order.")
        return

                                                     
    if not force and (OUT_DIR / "baseline_alpha" / f"{participant}.npz").exists():
        print(f"[SKIP] {participant}: already processed (force=False).")
        return

    print(f"\n=== {participant} ===")
    print(f"EDF: {edf_path.name} | TXT: {txt_path.name}")

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    rename_channels(raw)
    apply_montage(raw)
    if SKIP_INITIAL_SEC > 0:
        raw.crop(tmin=SKIP_INITIAL_SEC)

                  
    raw_0_60, raw_60_100 = apply_base_filters(raw)

                                                                 
    raw_0_60_corr   = apply_ica_workflow(participant, raw_0_60,   "0_60",   annotation_map)
    raw_60_100_corr = apply_ica_workflow(participant, raw_60_100, "60_100", annotation_map)

    reference_channels  = raw.ch_names[:]
    nominal_events = parse_event_file(txt_path)
    if not nominal_events:
        print(f"[WARNING] {participant}: empty TXT; nothing saved.")
        return

                                                                    
    dur_total   = float(raw.times[-1])
    adjusted_events = scale_durations_to_recording(dur_total, nominal_events)
    blocks      = split_by_event_order(raw, adjusted_events, skip_sec=0.0)

                            
    for event_name, tmin, tmax in blocks:
        if tmin is None or tmax is None:
            continue
        for band, (lf, hf) in BANDS.items():
            if band in BANDS_0_60:
                save_npz_and_plots(event_name, band, participant, raw_0_60_corr,
                                   tmin, tmax, (lf, hf), reference_channels)
            else:
                save_npz_and_plots(event_name, band, participant, raw_60_100_corr,
                                   tmin, tmax, (lf, hf), reference_channels)

    print(f"[OK] {participant}: blocks and plots saved em {OUT_DIR} e {PLOTS_DIR}")

                                                                        
def main(force=False):
    annotation_map = load_ica_annotations()                                                     

    participants = list_participants() if FIXED_PARTICIPANTS is None else FIXED_PARTICIPANTS[:]
                                                 
    for p in EXTRA_MANUAL_PARTICIPANTS:
        if p not in participants:
            participants.append(p)

    for participant in participants:
                                                                         
        if participant in EXTRA_MANUAL_PARTICIPANTS and participant not in annotation_map:
            print(f"[INFO] {participant}: manual workflow forced (no CSV annotations).")
        process_participant(participant, annotation_map, force=force)

if __name__ == "__main__":
                                                    
    main(force=False)
