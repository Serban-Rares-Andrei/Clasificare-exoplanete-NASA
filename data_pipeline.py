import json
import os
import time
import numpy as np
import pandas as pd

# ==============================================================================
# SHARED DATA CONTRACT (Agreed upon by Person 1, Person 2, and Person 3)
# ==============================================================================
BASE_FEATURES = [
    "koi_period",     # Orbital period (days)
    "koi_time0bk",    # Transit epoch (BKJD)
    "koi_impact",     # Impact parameter
    "koi_duration",   # Transit duration (hours)
    "koi_depth",      # Transit depth (ppm)
    "koi_prad",       # Planetary radius (Earth radii)
    "koi_teq",        # Equilibrium temperature (K)
    "koi_insol",      # Insolation flux (Earth flux = 1.0)
    "koi_model_snr",  # Transit signal-to-noise ratio
    "koi_steff",      # Stellar effective temperature (K)
    "koi_slogg",      # Stellar surface gravity (log10(cm/s^2))
    "koi_srad",       # Stellar radius (Solar radii)
    "koi_kepmag",     # Kepler-band magnitude
]

DERIVED_FEATURES = [
    "radius_ratio",             # R_p / R_star
    "depth_consistency_ratio",  # Observed depth vs theoretical (R_p/R_star)^2 depth
    "duty_cycle",               # Fraction of orbit spent in transit
    "kepler_density_proxy",     # Stellar density proxy from Kepler's 3rd Law (P / T^3)
    "snr_per_hour",             # Signal clarity normalized by transit duration
    "stellar_surface_g",        # Linear surface gravity (10^koi_slogg)
]

ALL_FEATURES = BASE_FEATURES + DERIVED_FEATURES

# Columns that MUST NEVER be used as model inputs (NASA pre-computed scores/flags)
LEAKAGE_COLUMNS = [
    "koi_score",
    "koi_fpflag_nt",
    "koi_fpflag_ss",
    "koi_fpflag_co",
    "koi_fpflag_ec",
    "koi_pdisposition",
]

NASA_KOI_URL = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+*+from+cumulative&format=csv"
)


# ==============================================================================
# STEP 1: Download & Cache Raw NASA Data
# ==============================================================================
def load_nasa_koi_data(cache_dir: str = "data", max_age_hours: int = 24) -> pd.DataFrame:
    """Downloads the NASA Kepler KOI table or loads it from local cache."""
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "raw_kepler_koi.csv")

    if os.path.exists(cache_path):
        file_age_hours = (time.time() - os.path.getmtime(cache_path)) / 3600
        if file_age_hours < max_age_hours:
            print(f"[Cache] Loading NASA KOI data from '{cache_path}' ({file_age_hours:.1f}h old)...")
            return pd.read_csv(cache_path)

    print("[Network] Downloading fresh KOI catalog from NASA Exoplanet Archive...")
    df = pd.read_csv(NASA_KOI_URL)
    df.to_csv(cache_path, index=False)
    print(f"[Saved] Cached {len(df):,} raw rows to '{cache_path}'.")
    return df


# ==============================================================================
# STEP 2: Astrophysical Feature Engineering & Classification Tags
# ==============================================================================
def add_astrophysical_features(data: pd.DataFrame) -> pd.DataFrame:
    """
    Computes domain-specific astrophysical ratios based on transit geometry
    and Kepler's Third Law.
    """
    d = data.copy()
    solar_to_earth_radius = 109.1

    # 1. Planet-to-Star Radius Ratio (R_p / R_star)
    d["radius_ratio"] = d["koi_prad"] / (d["koi_srad"] * solar_to_earth_radius + 1e-8)

    # 2. Geometric Transit Depth Consistency
    theoretical_depth_ppm = (d["radius_ratio"] ** 2) * 1e6
    d["depth_consistency_ratio"] = d["koi_depth"] / (theoretical_depth_ppm + 1e-5)

    # 3. Transit Duty Cycle (duration in days / orbital period in days)
    d["duty_cycle"] = (d["koi_duration"] / 24.0) / (d["koi_period"] + 1e-8)

    # 4. Stellar Density Proxy via Kepler's 3rd Law (proportional to P / T^3)
    d["kepler_density_proxy"] = d["koi_period"] / (d["koi_duration"] ** 3 + 1e-5)

    # 5. Signal-to-Noise Ratio per Hour of Transit
    d["snr_per_hour"] = d["koi_model_snr"] / (d["koi_duration"] + 1e-5)

    # 6. Linear Stellar Surface Gravity (converting from log10(g))
    d["stellar_surface_g"] = 10 ** np.clip(d["koi_slogg"], 0, 8)

    return d


def classify_planet_size(prad: float) -> str:
    """Categorizes planet radius (in Earth radii) into astrophysical regimes."""
    if prad <= 1.75:
        return "Rocky / Earth-size"
    if prad <= 3.5:
        return "Super-Earth / Mini-Neptune"
    if prad <= 12.0:
        return "Gas Giant"
    return "Giant Outlier (Possible Eclipsing Binary)"


def add_web_metadata_tags(data: pd.DataFrame) -> pd.DataFrame:
    """Adds human-readable size classes and habitable-zone flags for Person 3's UI."""
    d = data.copy()
    d["size_class"] = d["koi_prad"].apply(classify_planet_size)
    d["is_habitable_zone"] = (d["koi_prad"] <= 2.0) & (d["koi_teq"].between(200, 320))
    return d


# ==============================================================================
# STEP 3: Single-Row Serving Helper (Imported Directly by Person 3's app.py)
# ==============================================================================
def compute_single_signal(
    payload: dict,
    medians_path: str = "data/feature_medians.json",
    expected_feature_count: int = 19,
) -> np.ndarray:
    """
    Converts a JSON payload from the web simulator into a clean 1-row NumPy array
    matching the exact training feature order and training-set medians.
    """
    if os.path.exists(medians_path):
        with open(medians_path, "r", encoding="utf-8") as f:
            medians = json.load(f)
    else:
        medians = {
            "koi_period": 12.5, "koi_time0bk": 150.0, "koi_impact": 0.25,
            "koi_duration": 3.5, "koi_depth": 450.0, "koi_prad": 1.8,
            "koi_teq": 265.0, "koi_insol": 1.1, "koi_model_snr": 42.0,
            "koi_steff": 5750.0, "koi_slogg": 4.44, "koi_srad": 1.0,
            "koi_kepmag": 14.2,
        }

    row = {col: float(payload.get(col, medians[col])) for col in BASE_FEATURES}
    row_df = pd.DataFrame([row])

    if expected_feature_count == len(ALL_FEATURES):
        row_df = add_astrophysical_features(row_df)
        for col in DERIVED_FEATURES:
            row_df[col] = row_df[col].replace([np.inf, -np.inf], np.nan).fillna(medians.get(col, 0.0))
        return row_df[ALL_FEATURES].to_numpy()

    return row_df[BASE_FEATURES].to_numpy()


# ==============================================================================
# STEP 4: Cleaning, Leakage Audit, & Imputation
# ==============================================================================
def clean_and_validate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Splits known signals vs candidates, cleans inf/NaN values, and audits leakage."""
    df = df.dropna(subset=["koi_disposition"]).copy()

    known = df[df["koi_disposition"].isin(["CONFIRMED", "FALSE POSITIVE"])].copy()
    cand = df[df["koi_disposition"] == "CANDIDATE"].copy()

    # Compute medians strictly on 'known' to prevent data leakage
    base_medians = known[BASE_FEATURES].median()
    known[BASE_FEATURES] = known[BASE_FEATURES].fillna(base_medians)
    cand[BASE_FEATURES] = cand[BASE_FEATURES].fillna(base_medians)

    # Engineer astrophysical features
    known = add_astrophysical_features(known)
    cand = add_astrophysical_features(cand)

    all_medians = base_medians.to_dict()
    for col in DERIVED_FEATURES:
        known[col] = known[col].replace([np.inf, -np.inf], np.nan)
        cand[col] = cand[col].replace([np.inf, -np.inf], np.nan)
        col_med = float(known[col].median())
        all_medians[col] = col_med
        known[col] = known[col].fillna(col_med)
        cand[col] = cand[col].fillna(col_med)

    # Add UI metadata tags
    known = add_web_metadata_tags(known)
    cand = add_web_metadata_tags(cand)

    # Binary target for Person 2 (1 = CONFIRMED, 0 = FALSE POSITIVE)
    known["target"] = (known["koi_disposition"] == "CONFIRMED").astype(int)

    # Strict validation assertions
    assert not set(ALL_FEATURES).intersection(LEAKAGE_COLUMNS), "CRITICAL: Data leakage detected!"
    assert known[ALL_FEATURES].isnull().sum().sum() == 0, "NaNs remain in known features!"
    assert cand[ALL_FEATURES].isnull().sum().sum() == 0, "NaNs remain in candidate features!"

    return known, cand, all_medians


# ==============================================================================
# STEP 5: Export Web Assets (Presets, Medians, & Overview Plots) for Person 3
# ==============================================================================
def export_web_assets(known: pd.DataFrame, cand: pd.DataFrame, medians: dict, out_dir: str = "data") -> None:
    """Generates JSON files consumed directly by Person 3's Flask app and frontend JS."""
    os.makedirs(out_dir, exist_ok=True)

    # 1. Save feature medians for single-row web predictions
    medians_path = os.path.join(out_dir, "feature_medians.json")
    with open(medians_path, "w", encoding="utf-8") as f:
        json.dump({k: round(float(v), 6) for k, v in medians.items()}, f, indent=2)

    # 2. Extract authentic NASA KOI presets for the simulator buttons
    slider_cols = ["koi_prad", "koi_period", "koi_teq", "koi_model_snr", "koi_impact", "koi_depth", "koi_duration", "koi_srad"]

    earth_like = known[
        (known["koi_disposition"] == "CONFIRMED")
        & (known["koi_prad"].between(0.9, 1.6))
        & (known["koi_teq"].between(220, 310))
    ].sort_values(by="koi_model_snr", ascending=False).iloc[0]

    hot_jupiter = known[
        (known["koi_disposition"] == "CONFIRMED")
        & (known["koi_prad"].between(11.0, 15.0))
        & (known["koi_period"] < 5.0)
    ].sort_values(by="koi_model_snr", ascending=False).iloc[0]

    eclipsing_binary = known[
        (known["koi_disposition"] == "FALSE POSITIVE")
        & (known["koi_prad"] > 18.0)
        & (known["koi_impact"] > 0.75)
    ].sort_values(by="koi_model_snr", ascending=False).iloc[0]

    presets = {
        "earth": {
            "label": f"Earth-Like ({earth_like['kepoi_name']})",
            **{c: round(float(earth_like[c]), 3) for c in slider_cols},
        },
        "jupiter": {
            "label": f"Hot Jupiter ({hot_jupiter['kepoi_name']})",
            **{c: round(float(hot_jupiter[c]), 3) for c in slider_cols},
        },
        "binary": {
            "label": f"Eclipsing Binary ({eclipsing_binary['kepoi_name']})",
            **{c: round(float(eclipsing_binary[c]), 3) for c in slider_cols},
        },
    }
    presets_path = os.path.join(out_dir, "presets.json")
    with open(presets_path, "w", encoding="utf-8") as f:
        json.dump(presets, f, indent=2)

    # 3. Export pre-aggregated overview coordinates & slider percentile bounds
    confirmed_sample = known[known["koi_disposition"] == "CONFIRMED"].sample(
        n=min(500, (known["koi_disposition"] == "CONFIRMED").sum()), random_state=42
    )
    fp_sample = known[known["koi_disposition"] == "FALSE POSITIVE"].sample(
        n=min(500, (known["koi_disposition"] == "FALSE POSITIVE").sum()), random_state=42
    )

    slider_bounds = {}
    for col in ["koi_prad", "koi_period", "koi_teq", "koi_model_snr", "koi_impact", "koi_depth"]:
        slider_bounds[col] = {
            "p05": round(float(known[col].quantile(0.05)), 3),
            "median": round(float(known[col].median()), 3),
            "p95": round(float(known[col].quantile(0.95)), 3),
        }

    overview = {
        "confirmed_scatter": {
            "periods": confirmed_sample["koi_period"].round(3).tolist(),
            "radii": confirmed_sample["koi_prad"].round(3).tolist(),
            "names": confirmed_sample["kepoi_name"].tolist(),
        },
        "false_positive_scatter": {
            "periods": fp_sample["koi_period"].round(3).tolist(),
            "radii": fp_sample["koi_prad"].round(3).tolist(),
            "names": fp_sample["kepoi_name"].tolist(),
        },
        "slider_bounds": slider_bounds,
        "total_known": int(len(known)),
        "total_candidates": int(len(cand)),
        "habitable_candidates_count": int(cand["is_habitable_zone"].sum()),
    }
    overview_path = os.path.join(out_dir, "web_overview.json")
    with open(overview_path, "w", encoding="utf-8") as f:
        json.dump(overview, f, indent=2)

    print(f"[Saved] Web JSON assets exported to '{medians_path}', '{presets_path}', and '{overview_path}'.")


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
def main():
    raw_df = load_nasa_koi_data(cache_dir="data", max_age_hours=24)
    known_df, cand_df, all_medians = clean_and_validate(raw_df)

    # Preserve human-readable identifiers + UI tags + all 19 ML features
    meta_cols = ["kepoi_name", "kepid", "koi_disposition", "size_class", "is_habitable_zone"]
    if "kepler_name" in known_df.columns:
        meta_cols.insert(1, "kepler_name")
        known_df["kepler_name"] = known_df["kepler_name"].fillna("")
        cand_df["kepler_name"] = cand_df["kepler_name"].fillna("")

    known_export_cols = meta_cols + ["target"] + ALL_FEATURES
    cand_export_cols = meta_cols + ALL_FEATURES

    known_path = os.path.join("data", "processed_known.csv")
    cand_path = os.path.join("data", "processed_candidates.csv")

    known_df[known_export_cols].to_csv(known_path, index=False)
    cand_df[cand_export_cols].to_csv(cand_path, index=False)

    # Export JSON configurations for Person 3's interactive web dashboard
    export_web_assets(known_df, cand_df, all_medians, out_dir="data")

    print("\n=== PERSON 1 DATA PIPELINE SUMMARY ===")
    print(f"Labeled training/test dataset: {len(known_df):,} rows -> '{known_path}'")
    print(f"  - Confirmed planets (target=1): {(known_df['target'] == 1).sum():,}")
    print(f"  - False positives   (target=0): {(known_df['target'] == 0).sum():,}")
    print(f"Unconfirmed candidates:        {len(cand_df):,} rows -> '{cand_path}'")
    print(f"  - Habitable-zone candidates:   {int(cand_df['is_habitable_zone'].sum())} (R <= 2.0 R_Earth, 200-320K)")
    print(f"Total clean features ready:    {len(ALL_FEATURES)} ({len(BASE_FEATURES)} base + {len(DERIVED_FEATURES)} astrophysical)")


if __name__ == "__main__":
    main()