                              
                       


#!/usr/bin/env python3
"""Run the EEG preprocessing pipeline used for the manuscript analysis."""

import re, ast, csv, unicodedata
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA

                                                                  
ROOT = Path(__file__).resolve().parents[1]
OUT_DIR   = ROOT / "output";           OUT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR  = OUT_DIR / "processed";       DATA_DIR.mkdir(parents=True, exist_ok=True)
LOGS_DIR  = OUT_DIR / "logs";       LOGS_DIR.mkdir(parents=True, exist_ok=True)

                                         
BASES_EDF = [ROOT / "data" / "raw"]

                                                                                               
CSV_ICA_REMOVED = ROOT / "config" / "ica_components.csv"

                                 
MONTAGE         = "standard_1020"
SKIP_INITIAL_SEC = 0.0
ICA_METHOD       = "fastica"
RANDOM_STATE_ICA = 97

                                                              
AMP_EPOCH_CLEANING = True
AMP_EPOCH_LEN_S = 1.0
AMP_ABS_THRESHOLD_UV = 150.0
AMP_PTP_THRESHOLD_UV = 300.0

                                                                                 
                                                                                  
                                                                     
                                                                                                
                                                                                          
                                                                                           
AMP_EXCLUDE_PATIENT_ENABLED = True
AMP_EXCLUDE_MAIN_EVENTS = (
    "savory_mukbang",
    "control_video",
    "sweet_mukbang",
)
AMP_EXCLUDE_MAX_BLOCK_FRAC = 0.015
AMP_EXCLUDE_MEAN_MAIN_FRAC = 0.007

                     
BANDS = {
    "alpha": (8, 13),
    "beta" : (13, 30),
    "gamma": (30, 100),
}
BANDS_0_60   = {"alpha", "beta"}
BANDS_60_100 = set()                                                                      

                                                  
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

def _parse_list(cell) -> list[int]:
    if pd.isna(cell): return []
    s = str(cell).strip()
    try:
        out = ast.literal_eval(s)
        if isinstance(out, (list, tuple, np.ndarray)):
            return [int(x) for x in out]
    except Exception:
        pass
    return [int(x) for x in re.findall(r"-?\d+", s)]

def load_ica_components(csv_path: Path) -> dict:
    
    mapa: dict[str, dict[str, list[int]]] = {}
    if not csv_path.exists():
        print(f"[WARNING] Could not find {csv_path}. Processing without component removal and recording the case.")
        return mapa
    df = pd.read_csv(csv_path)
               
    for col in ["participant","branch","components"]:
        if col not in df.columns:
            raise ValueError(f"CSV {csv_path} is missing required column: {col}")
    df["components"] = df["components"].apply(_parse_list)
                                 
    if "timestamp" in df.columns:
        df = df.sort_values("timestamp")
    df = df.groupby(["participant","branch"], as_index=False).tail(1)

    for _, r in df.iterrows():
        pid   = str(r["participant"]).strip()
        branch = str(r["branch"]).strip()
        comps = [int(c) for c in r["components"] if isinstance(c, (int, np.integer))]
        mapa.setdefault(pid, {})[branch] = comps
    return mapa

def find_edf(participant: str) -> Path | None:
    candidates = []
    for base in BASES_EDF:
        d = base / participant
        if not d.exists() or not d.is_dir():
            continue
                                                                                
        all_edf = [p for p in d.rglob("*") if p.is_file() and p.suffix.lower() == ".edf"]
        if not all_edf:
            continue
        candidates += [p for p in all_edf if participant.lower() in p.name.lower() and "clara" in p.name.lower()]
        candidates += [p for p in all_edf if participant.lower() in p.name.lower()]
        candidates += [p for p in all_edf if "clara" in p.name.lower()]
        candidates += all_edf
    if not candidates:
        return None
                                                                
    def score(p: Path) -> int:
        name = p.name.lower()
        s = 0
        if participant.lower() in name: s += 2
        if "clara" in name:          s += 2
        if name.endswith(".edf"):    s += 1
        return s
    candidates.sort(key=lambda p: (-score(p), len(p.name)))
    return candidates[0]

def find_event_file(participant: str) -> Path | None:
    candidates = []
    for base in BASES_EDF:
        d = base / participant
        if not d.exists() or not d.is_dir():
            continue
        candidates += list(d.glob(f"TXT*{participant}*.txt"))
        candidates += list(d.glob(f"*{participant}*.txt"))
        candidates += list(d.glob("TXT*.txt"))
        candidates += list(d.glob("*.txt"))
    if not candidates:
        return None
    def score(p: Path) -> int:
        name = p.name.lower()
        s = 0
        if participant.lower() in name: s += 2
        if "txt" in name:            s += 1
        return s
    candidates.sort(key=lambda p: (-score(p), len(p.name)))
    return candidates[0]

def list_participants() -> list[str]:
    pats = set()
    for base in BASES_EDF:
        if not base.exists(): continue
        for d in sorted(base.iterdir()):
            if not d.is_dir() or not d.name.upper().startswith("P"):
                continue
                                                                        
            if any(p.is_file() and p.suffix.lower() == ".edf" for p in d.rglob("*")):
                pats.add(d.name)
    return sorted(pats)

def parse_event_file(path_txt: Path) -> list[tuple[str, int]]:
    events = []
    if not path_txt or not path_txt.exists():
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
    if not events:
        return []
    nom = np.array([max(0,int(d)) for _,d in events], dtype=float)
    if nom.sum() == 0:
        nom = np.ones_like(nom)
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

def rename_channels(raw: mne.io.BaseRaw):
    mapping = {ch: ch.replace('EEG ', '').split('-')[0] for ch in raw.ch_names}
    raw.rename_channels(mapping)

def apply_montage(raw: mne.io.BaseRaw):
    raw.set_montage(mne.channels.make_standard_montage(MONTAGE),
                    match_case=False, on_missing="ignore")

def apply_base_filters(raw: mne.io.BaseRaw):
    r1 = raw.copy().filter(l_freq=0.5, h_freq=60,  fir_design='firwin')
    r2 = raw.copy().filter(l_freq=60,  h_freq=100, fir_design='firwin')
    return r1, r2

def zscore_por_canal(data: np.ndarray, eps=1e-12) -> np.ndarray:
    mu = data.mean(axis=1, keepdims=True)
    sd = data.std(axis=1, keepdims=True)
    sd = np.where(sd < eps, 1.0, sd)
    return (data - mu) / sd


def detect_bad_epochs_by_amplitude(data_v: np.ndarray,
                                        sfreq: float,
                                        epoch_len_s: float = AMP_EPOCH_LEN_S,
                                        abs_threshold_uv: float = AMP_ABS_THRESHOLD_UV,
                                        ptp_threshold_uv: float = AMP_PTP_THRESHOLD_UV) -> tuple[np.ndarray, dict]:
    
    if data_v.size == 0:
        meta = {
            "n_epochs_total": 0,
            "n_bad_epochs_amplitude": 0,
            "frac_bad_epochs_amplitude": 0.0,
            "epoch_len_s": float(epoch_len_s),
            "abs_threshold_uv": float(abs_threshold_uv),
            "ptp_threshold_uv": float(ptp_threshold_uv),
        }
        return np.zeros(0, dtype=bool), meta

    n_ch, n_t = data_v.shape
    n_ep_samp = max(int(round(epoch_len_s * sfreq)), 1)
    n_epochs = int(np.ceil(n_t / n_ep_samp))

    data_uv = data_v * 1e6
    bad = np.zeros(n_epochs, dtype=bool)

    for ei in range(n_epochs):
        s0 = ei * n_ep_samp
        s1 = min((ei + 1) * n_ep_samp, n_t)
        ep = data_uv[:, s0:s1]
        if ep.size == 0:
            continue

        cond_abs = np.any(np.abs(ep) > abs_threshold_uv)
        cond_ptp = np.any(np.ptp(ep, axis=1) > ptp_threshold_uv)
        bad[ei] = bool(cond_abs or cond_ptp)

    meta = {
        "n_epochs_total": int(n_epochs),
        "n_bad_epochs_amplitude": int(bad.sum()),
        "frac_bad_epochs_amplitude": float(bad.mean()) if n_epochs > 0 else 0.0,
        "epoch_len_s": float(epoch_len_s),
        "abs_threshold_uv": float(abs_threshold_uv),
        "ptp_threshold_uv": float(ptp_threshold_uv),
    }
    return bad, meta


def interpolate_bad_epochs(data_v: np.ndarray,
                            bad_epochs: np.ndarray,
                            sfreq: float,
                            epoch_len_s: float = AMP_EPOCH_LEN_S) -> np.ndarray:
    
    if data_v.size == 0 or bad_epochs.size == 0 or not np.any(bad_epochs):
        return data_v.copy()

    n_ch, n_t = data_v.shape
    n_ep_samp = max(int(round(epoch_len_s * sfreq)), 1)
    mask = np.zeros(n_t, dtype=bool)

    for ei, is_bad in enumerate(bad_epochs):
        if not is_bad:
            continue
        s0 = ei * n_ep_samp
        s1 = min((ei + 1) * n_ep_samp, n_t)
        mask[s0:s1] = True

    cleaned = data_v.copy()
    x = np.arange(n_t)
    good = ~mask

    if good.sum() < 2:
        return cleaned

    for ch in range(n_ch):
        y = cleaned[ch].copy()
        y[mask] = np.interp(x[mask], x[good], y[good])
        cleaned[ch] = y

    return cleaned


def apply_post_ica_amplitude_cleaning(data_v: np.ndarray, sfreq: float) -> tuple[np.ndarray, dict]:
    
    if not AMP_EPOCH_CLEANING:
        meta = {
            "n_epochs_total": 0,
            "n_bad_epochs_amplitude": 0,
            "frac_bad_epochs_amplitude": 0.0,
            "epoch_len_s": float(AMP_EPOCH_LEN_S),
            "abs_threshold_uv": float(AMP_ABS_THRESHOLD_UV),
            "ptp_threshold_uv": float(AMP_PTP_THRESHOLD_UV),
        }
        return data_v.copy(), meta

    bad_epochs, meta = detect_bad_epochs_by_amplitude(data_v=data_v, sfreq=sfreq)
    cleaned = interpolate_bad_epochs(data_v=data_v, bad_epochs=bad_epochs, sfreq=sfreq)
    return cleaned, meta

def extract_band_segment(raw_0_60_cor: mne.io.BaseRaw,
                          raw_60_100_cor: mne.io.BaseRaw,
                          band: str,
                          lf: float,
                          hf: float,
                          tmin: float,
                          tmax: float) -> mne.io.BaseRaw:
    
    if band != "gamma":
        return (
            raw_0_60_cor.copy()
            .filter(l_freq=lf, h_freq=hf, fir_design='firwin')
            .crop(tmin=float(tmin), tmax=float(tmax), include_tmax=False)
        )

    seg_30_60 = (
        raw_0_60_cor.copy()
        .filter(l_freq=30, h_freq=60, fir_design='firwin')
        .crop(tmin=float(tmin), tmax=float(tmax), include_tmax=False)
    )
    seg_60_100 = (
        raw_60_100_cor.copy()
        .filter(l_freq=60, h_freq=100, fir_design='firwin')
        .crop(tmin=float(tmin), tmax=float(tmax), include_tmax=False)
    )

    dados_gamma = seg_30_60.get_data() + seg_60_100.get_data()
    seg_gamma = seg_30_60.copy()
    seg_gamma._data = dados_gamma
    return seg_gamma

def define_channel_groups(chs: list[str]) -> dict[str, np.ndarray]:
    ch_up = [c.upper() for c in chs]
    def idx(names): return np.array([i for i,c in enumerate(ch_up) if c in names], dtype=int)
    frontal   = idx({'FP1','FPZ','FP2','F3','FZ','F4','F7','F8'})
    parietal  = idx({'P3','PZ','P4'})
    occipital = idx({'O1','OZ','O2'})
    posterior = np.unique(np.concatenate([parietal, occipital]))         
    return {
        "idx_frontal": frontal,
        "idx_parietal": parietal,
        "idx_occipital": occipital,
        "idx_posterior": posterior,
    }

def apply_ica(raw_band: mne.io.BaseRaw, comps: list[int]) -> mne.io.BaseRaw:
    
    if not comps:
        return raw_band.copy()
    n_chan = len(mne.pick_types(raw_band.info, eeg=True))
    comps = sorted({int(c) for c in comps if 0 <= int(c) < n_chan})
    if not comps:
        return raw_band.copy()
    n_comp = max(min(max(comps)+1, n_chan), 1)
    ica = ICA(n_components=n_comp, method=ICA_METHOD,
              random_state=RANDOM_STATE_ICA, max_iter='auto')
    ica.fit(raw_band)
    ica.exclude = comps
    return ica.apply(raw_band.copy())

                                                                     
def log_ica_applied(participant, branch, comps, n_ch, sfreq):
    f = LOGS_DIR / "ica_applied.csv"
    header = not f.exists()
    with f.open("a", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        if header:
            w.writerow(["participant","branch","n_removed","components","n_channels","sfreq"])
        w.writerow([participant, branch, len(comps), ",".join(map(str, comps)), n_ch, float(sfreq)])

def log_excluded_by_ica(participant, n0, n60):
    f = LOGS_DIR / "excluded_by_ica.csv"
    header = not f.exists()
    with f.open("a", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        if header:
            w.writerow(["participant","removed_0_60","removed_60_100","reason"])
        reason = ">=12 componentes removidos em alguma branch"
        w.writerow([participant, int(n0), int(n60), reason])

def log_excluded_by_amplitude(participant, n_blocks, mean_bad_frac, max_bad_frac, reason):
    f = LOGS_DIR / "excluded_by_amplitude.csv"
    header = not f.exists()
    with f.open("a", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        if header:
            w.writerow(["participant", "n_blocks", "mean_frac_bad_epochs", "max_frac_bad_epochs", "reason"])
        w.writerow([participant, int(n_blocks), float(mean_bad_frac), float(max_bad_frac), reason])

def log_missing_ica(participant, branch):
    f = LOGS_DIR / "missing_ica.csv"
    header = not f.exists()
    with f.open("a", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        if header:
            w.writerow(["participant","branch","info"])
        w.writerow([participant, branch, "no annotation in config/ica_components.csv"])

def _migrar_processed_log_se_necessario(path_csv: Path):
    
    if not path_csv.exists():
        return
    try:
        old = pd.read_csv(path_csv)
    except Exception:
        return
    if {"participant", "status", "reason"}.issubset(old.columns):
        return
    if "participant" not in old.columns:
        return
    mig = old[["participant"]].copy()
    mig["status"] = "processed"
    mig["reason"] = "legacy_entry"
    mig.to_csv(path_csv, index=False)

def log_processed(participant, status="processed", reason=""):
    f = LOGS_DIR / "processed_participants.csv"
    _migrar_processed_log_se_necessario(f)
    header = not f.exists()
    with f.open("a", newline="", encoding="utf-8") as h:
        w = csv.writer(h)
        if header:
            w.writerow(["participant", "status", "reason"])
        w.writerow([participant, status, reason])

def avaliar_exclusao_amplitude_main_events(
    frac_by_event_band: dict[tuple[str, str], float],
) -> tuple[bool, str, float, float]:
    
    if not AMP_EXCLUDE_PATIENT_ENABLED:
        return False, "", np.nan, np.nan

    required = {(e, b) for e in AMP_EXCLUDE_MAIN_EVENTS for b in BANDS}
    missing = required - set(frac_by_event_band.keys())
    if missing:
        miss_show = ", ".join(f"{e}/{b}" for e, b in sorted(missing)[:10])
        extra = f" (n_missing={len(missing)})" if len(missing) > 10 else ""
        return (
            True,
            f"incomplete_main_3x3: {miss_show}{extra}",
            np.nan,
            np.nan,
        )

    vals = np.asarray(
        [frac_by_event_band[k] for k in sorted(required)],
        dtype=float,
    )
    vals = vals[np.isfinite(vals)]
    if vals.size != len(required):
        return True, "incomplete_main_3x3: non-finite frac_bad_epochs", np.nan, np.nan

    mean_bad = float(vals.mean())
    max_bad = float(vals.max())

    reasons = []
    if max_bad > AMP_EXCLUDE_MAX_BLOCK_FRAC:
        reasons.append(
            f"max_block_main3x3={max_bad:.4f}>{AMP_EXCLUDE_MAX_BLOCK_FRAC:.4f}"
        )
    if mean_bad > AMP_EXCLUDE_MEAN_MAIN_FRAC:
        reasons.append(
            f"mean_main3x3={mean_bad:.4f}>{AMP_EXCLUDE_MEAN_MAIN_FRAC:.4f}"
        )
    if reasons:
        return True, " | ".join(reasons), mean_bad, max_bad
    return False, "", mean_bad, max_bad

                                                                         
def process_participant(participant: str, ica_map: dict, force: bool = False):
                                                     
    probe_out = DATA_DIR / "baseline_alpha" / f"{participant}.npz"
    if not force and probe_out.exists():
        print(f"[SKIP] {participant}: output already exists (force=False).")
        return

    edf_path = find_edf(participant)
    txt_path = find_event_file(participant)
    if edf_path is None:
        print(f"[X] Missing EDF para {participant}.")
        return
    if txt_path is None:
        print(f"[X] Missing TXT para {participant} (required for event order).")
        return

    print(f"\n=== {participant} ===")
    print(f"EDF: {edf_path}")
    print(f"TXT: {txt_path}")

    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    rename_channels(raw)
    apply_montage(raw)
    if SKIP_INITIAL_SEC > 0:
        raw.crop(tmin=SKIP_INITIAL_SEC)

                  
    raw_0_60, raw_60_100 = apply_base_filters(raw)

                                              
    comps_0 = ica_map.get(participant, {}).get("0_60", [])
    comps_6 = ica_map.get(participant, {}).get("60_100", [])

                                                
    if len(comps_0) >= 12 or len(comps_6) >= 12:
        log_excluded_by_ica(participant, len(comps_0), len(comps_6))
        log_processed(
            participant,
            status="excluded_ica",
            reason=f"removed_0_60={len(comps_0)};removed_60_100={len(comps_6)}",
        )
        print(f"[EXCL] {participant}: >=12 comps removidos (0_60={len(comps_0)}, 60_100={len(comps_6)}).")
        return

                                                                                                        
    if "0_60" not in ica_map.get(participant, {}):
        log_missing_ica(participant, "0_60")
    if "60_100" not in ica_map.get(participant, {}):
        log_missing_ica(participant, "60_100")

    raw_0_60_cor   = apply_ica(raw_0_60, comps_0)
    raw_60_100_cor = apply_ica(raw_60_100, comps_6)

    log_ica_applied(participant, "0_60", comps_0, len(raw.ch_names), raw.info["sfreq"])
    log_ica_applied(participant, "60_100", comps_6, len(raw.ch_names), raw.info["sfreq"])

    reference_channels = raw.ch_names[:]
    groups = define_channel_groups(reference_channels)

    idx_frontal   = groups["idx_frontal"]
    idx_parietal  = groups["idx_parietal"]
    idx_occipital = groups["idx_occipital"]
    idx_posterior = groups["idx_posterior"]

                                               
    nominal_events = parse_event_file(txt_path)
    if not nominal_events:
        print(f"[WARNING] {participant}: TXT has no usable events; nothing saved.")
        return
    dur_total   = float(raw.times[-1])
    adjusted_events = scale_durations_to_recording(dur_total, nominal_events)
    blocks      = split_by_event_order(raw, adjusted_events, skip_sec=0.0)

                                                                             
                                                                             
    pending_saves = []
    frac_bad_main_event_band: dict[tuple[str, str], float] = {}

                                   
    for event_name, tmin, tmax in blocks:
        if tmin is None or tmax is None:
            continue
        for band, (lf, hf) in BANDS.items():
            seg = extract_band_segment(
                raw_0_60_cor=raw_0_60_cor,
                raw_60_100_cor=raw_60_100_cor,
                band=band,
                lf=lf,
                hf=hf,
                tmin=float(tmin),
                tmax=float(tmax),
            )
            data_v = seg.get_data()                            
            data_v, amp_meta = apply_post_ica_amplitude_cleaning(data_v, float(seg.info['sfreq']))
            zscored_data = zscore_por_canal(data_v)                       
            if event_name in AMP_EXCLUDE_MAIN_EVENTS:
                frac_bad_main_event_band[(event_name, band)] = float(
                    amp_meta["frac_bad_epochs_amplitude"]
                )

            out_path = DATA_DIR / f"{event_name}_{band}" / f"{participant}.npz"
            payload = dict(
                raw_data=data_v,
                zscored_data=zscored_data,
                channels=np.array(reference_channels),
                sfreq=float(seg.info['sfreq']),
                banda_nome=band,
                banda_lf=float(lf),
                banda_hf=float(hf),
                gamma_reconstructed_from_two_clean_branches=bool(band == "gamma"),
                amp_epoch_cleaning_applied=bool(AMP_EPOCH_CLEANING),
                amp_epoch_len_s=float(amp_meta["epoch_len_s"]),
                amp_abs_threshold_uv=float(amp_meta["abs_threshold_uv"]),
                amp_ptp_threshold_uv=float(amp_meta["ptp_threshold_uv"]),
                n_epochs_total_amplitude=int(amp_meta["n_epochs_total"]),
                n_bad_epochs_amplitude=int(amp_meta["n_bad_epochs_amplitude"]),
                frac_bad_epochs_amplitude=float(amp_meta["frac_bad_epochs_amplitude"]),
                idx_frontal=groups["idx_frontal"],
                idx_parietal=groups["idx_parietal"],
                idx_occipital=groups["idx_occipital"],
                idx_posterior=groups["idx_posterior"],
            )
            pending_saves.append((out_path, payload))

    should_exclude_amp, reason_amp, mean_bad, max_bad = avaliar_exclusao_amplitude_main_events(
        frac_bad_main_event_band
    )
    if should_exclude_amp:
        log_excluded_by_amplitude(
            participant=participant,
            n_blocks=len(frac_bad_main_event_band),
            mean_bad_frac=mean_bad,
            max_bad_frac=max_bad,
            reason=reason_amp,
        )
        log_processed(
            participant,
            status="excluded_amplitude",
            reason=reason_amp,
        )
        print(f"[EXCL] {participant}: excluded due to residual amplitude. {reason_amp}")
        return

    for out_path, payload in pending_saves:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **payload)

    log_processed(participant, status="processed", reason="")
    print(f"[OK] {participant}: blocks saved em {DATA_DIR}")

                                                          
def main(force: bool = False, only: list[str] | None = None):
    ica_map = load_ica_components(CSV_ICA_REMOVED)
    participants = only[:] if only else list_participants()
    print(f"Pacientes detectados: {participants}")
    for pid in participants:
        process_participant(pid, ica_map, force=force)

if __name__ == "__main__":
                                                
    main(force=False)
