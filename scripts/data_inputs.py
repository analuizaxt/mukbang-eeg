"""Read the public EEG table without changing its supplied power values."""

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
EEG_CSV = DATA_DIR / "eeg_band_power.csv"
QUESTIONNAIRE_CSV = DATA_DIR / "questionnaire_responses.csv"
CONDITION_MAP = {
    "Savory Mukbang": "savory_mukbang",
    "Control": "control_video",
    "Sweet Mukbang": "sweet_mukbang",
}
REGIONS = ["frontal", "parietal", "occipital"]
BANDS = ["alpha", "beta", "gamma"]


def load_eeg(path=EEG_CSV):
    """Normalize public identifiers and retain the supplied log10 power."""
    df = pd.read_csv(path)
    required = {"participant_id", "condition", "region", "band", "power", "log_power"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"File {path} is missing columns: {sorted(missing)}")
    df = df.rename(columns={"participant_id": "participant"})
    if df[list(required - {"participant_id"}) + ["participant"]].isna().any().any():
        raise ValueError(f"File {path} contains missing EEG values or identifiers.")
    for column, allowed in [("condition", CONDITION_MAP), ("region", REGIONS), ("band", BANDS)]:
        unknown = set(df[column]) - set(allowed)
        if unknown:
            raise ValueError(f"Unknown {column} values in {path}: {sorted(unknown)}")
    df["condition"] = df["condition"].map(CONDITION_MAP)
    for column in ["power", "log_power"]:
        df[column] = pd.to_numeric(df[column], errors="raise")
        if not np.isfinite(df[column]).all():
            raise ValueError(f"Non-finite {column} values in {path}.")
    if (df["power"] <= 0).any():
        raise ValueError(f"Power must be positive in {path}.")
    if df.empty or df.duplicated(["participant", "condition", "region", "band"]).any():
        raise ValueError(f"File {path} is empty or contains duplicate EEG observations.")
    return df
