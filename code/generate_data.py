"""
Data Loader — Complaint-Driven Recall Analyzer
NHTSA Recall Predictor  |  Chaitanya Naru  |  MIT License
======================================
Loads real complaint and recall data from the two Kaggle datasets:

  data/nhtsa-complaints/complaints.csv   — 258K consumer complaints (2016–2025)
  data/nhtsa-complaints/recalls.csv      — 32K recall records
  data/Safety-recalls/database.csv       — 124K recall records (separate source)

Returns (complaints_df, recalls_df) in a unified internal schema used by
feature_engineering.py.

Column mapping
──────────────
Kaggle complaints              →  internal name
odiNumber                      →  CMPLID
make / model / modelYear       →  MAKETXT / MODELTXT / YEARTXT
components (normalised)        →  COMPDESC
crash  (bool)                  →  CRASH  (1 / 0)
fire   (bool)                  →  FIRE   (1 / 0)
numberOfInjuries               →  INJURED
numberOfDeaths                 →  DEATHS
summary                        →  CDESCR
[not in dataset]               →  MILES  (set to 0)
dateOfIncident                 →  FAILDATE
dateComplaintFiled             →  DATEA

Kaggle Safety-recalls          →  internal name
Vehicle Make/Model/Year        →  MAKETXT / MODELTXT / YEARTXT
Recall Component (normalised)  →  COMPNAME
"""

import os
import pandas as pd
from config import DATA_DIR

# ── File paths ────────────────────────────────────────────────────────────────
KAGGLE_COMPLAINTS = os.path.join(DATA_DIR, "nhtsa-complaints", "complaints.csv")
KAGGLE_RECALLS_1  = os.path.join(DATA_DIR, "nhtsa-complaints", "recalls.csv")
KAGGLE_RECALLS_2  = os.path.join(DATA_DIR, "Safety-recalls",   "database.csv")

# ── Component normalisation ───────────────────────────────────────────────────
# Maps the diverse Kaggle component strings to our 10-category list.
# Rule: strip hierarchy ("ENGINE AND ENGINE COOLING:EXHAUST" → "ENGINE AND ENGINE COOLING"),
# then match against keyword list in priority order.
_COMP_MAP = [
    ("AIRBAGS",           ["AIR BAG", "AIRBAG", "SRS"]),
    ("ENGINE",            ["ENGINE"]),
    ("BRAKES",            ["BRAKE"]),
    ("FUEL SYSTEM",       ["FUEL", "PROPULSION"]),
    ("ELECTRICAL SYSTEM", ["ELECTRIC", "WIRING", "BATTERY", "SOFTWARE",
                           "INSTRUMENT CLUSTER"]),
    ("STEERING",          ["STEER"]),
    ("TRANSMISSION",      ["POWER TRAIN", "POWERTRAIN", "TRANSMISSION",
                           "DRIVE LINE", "DRIVELINE"]),
    ("SUSPENSION",        ["SUSPENSION"]),
    ("TIRES",             ["TIRE"]),
    ("STRUCTURE",         ["STRUCTURE", "BODY", "LATCH", "SEAT BELT",
                           "SEATS", "HOOD", "DOOR"]),
]


def _norm_component(raw: str):
    """
    Normalise one raw component string to our 10-category list.
    Returns None if no match — that row will be dropped.

    Examples
    --------
    "ENGINE AND ENGINE COOLING:EXHAUST SYSTEM"  →  "ENGINE"
    "SERVICE BRAKES, HYDRAULIC:HOSES"           →  "BRAKES"
    "AIR BAGS:FRONTAL"                          →  "AIRBAGS"
    "EQUIPMENT:RECREATIONAL VEHICLE"            →  None  (dropped)
    """
    if not isinstance(raw, str):
        return None
    # take first entry if comma-separated  e.g. "POWER TRAIN,ENGINE" → "POWER TRAIN"
    root = raw.split(",")[0].strip()
    # strip hierarchy  e.g. "ENGINE AND ENGINE COOLING:EXHAUST" → "ENGINE AND ENGINE COOLING"
    root = root.split(":")[0].strip().upper()
    for category, keywords in _COMP_MAP:
        if any(kw in root for kw in keywords):
            return category
    return None


# ── Main loader ───────────────────────────────────────────────────────────────

def get_data():
    """
    Entry point — returns (complaints_df, recalls_df).
    Raises FileNotFoundError with clear instructions if data folders are missing.
    """
    _check_files()

    print("Loading Kaggle NHTSA data …")

    complaints_df = _load_complaints()
    recalls_df    = _load_recalls()

    return complaints_df, recalls_df


def _check_files():
    missing = []
    if not os.path.exists(KAGGLE_COMPLAINTS):
        missing.append(f"  • {KAGGLE_COMPLAINTS}")
    if not os.path.exists(KAGGLE_RECALLS_2):
        missing.append(f"  • {KAGGLE_RECALLS_2}")
    if missing:
        raise FileNotFoundError(
            "Required data files not found:\n" + "\n".join(missing) +
            "\n\nDownload from:"
            "\n  Complaints : https://www.kaggle.com/datasets/alshival/nhtsa-complaints"
            "\n  Recalls    : https://www.kaggle.com/datasets/nhtsa/safety-recalls"
            f"\n\nAfter downloading, unzip and place the folders here:"
            f"\n  {os.path.join(os.path.dirname(DATA_DIR), 'data', 'nhtsa-complaints')}/"
            f"\n  {os.path.join(os.path.dirname(DATA_DIR), 'data', 'Safety-recalls')}/"
            "\n\nNOTE: Run main.py from the project folder that contains both"
            "\n  code/  and  data/  as sibling directories."
        )


def _load_complaints() -> pd.DataFrame:
    raw = pd.read_csv(KAGGLE_COMPLAINTS, low_memory=False)
    print(f"  Raw complaints : {len(raw):,} rows")

    raw["COMPDESC"] = raw["components"].apply(_norm_component)
    raw = raw.dropna(subset=["COMPDESC"])

    df = pd.DataFrame({
        "CMPLID":   raw["odiNumber"].astype(str),
        "MAKETXT":  raw["make"].str.upper().str.strip(),
        "MODELTXT": raw["model"].str.upper().str.strip(),
        "YEARTXT":  pd.to_numeric(raw["modelYear"], errors="coerce"),
        "COMPDESC": raw["COMPDESC"],
        # Kaggle delivers crash/fire as Python booleans → cast straight to int
        "CRASH":    raw["crash"].astype(bool).astype(int),
        "FIRE":     raw["fire"].astype(bool).astype(int),
        "INJURED":  pd.to_numeric(raw["numberOfInjuries"], errors="coerce").fillna(0),
        "DEATHS":   pd.to_numeric(raw["numberOfDeaths"],   errors="coerce").fillna(0),
        "MILES":    0,          # not available in this Kaggle dataset
        "FAILDATE": raw["dateOfIncident"].fillna(""),
        "DATEA":    raw["dateComplaintFiled"].fillna(""),
        "CDESCR":   raw["summary"].fillna(""),
    })

    df = df.dropna(subset=["YEARTXT"])
    df["YEARTXT"] = df["YEARTXT"].astype(int)

    print(f"  Complaints kept: {len(df):,} rows")
    print(f"  Component breakdown:\n{df['COMPDESC'].value_counts().to_string()}")
    return df


def _load_recalls() -> pd.DataFrame:
    frames = []

    # Source 1: nhtsa-complaints/recalls.csv  (32K rows)
    if os.path.exists(KAGGLE_RECALLS_1):
        r = pd.read_csv(KAGGLE_RECALLS_1, low_memory=False)
        r["COMPNAME"] = r["Component"].apply(_norm_component)
        r = r.dropna(subset=["COMPNAME"])
        frames.append(pd.DataFrame({
            "CAMPNO":   r.get("NHTSACampaignNumber", pd.Series("", index=r.index)).astype(str),
            "MAKETXT":  r["Make"].str.upper().str.strip(),
            "MODELTXT": r["Model"].str.upper().str.strip(),
            "YEARTXT":  pd.to_numeric(r["ModelYear"], errors="coerce"),
            "COMPNAME": r["COMPNAME"],
            "MFGNAME":  r["Manufacturer"].str.upper().str.strip(),
            "ODATE":    "",
            "POTAFF":   0,
        }))
        print(f"  Recalls source 1 (nhtsa-complaints/recalls.csv): {len(frames[-1]):,} rows")

    # Source 2: Safety-recalls/database.csv  (124K rows)
    r = pd.read_csv(KAGGLE_RECALLS_2, low_memory=False)
    r["COMPNAME"] = r["Recall Component"].apply(_norm_component)
    r = r.dropna(subset=["COMPNAME"])
    frames.append(pd.DataFrame({
        "CAMPNO":   r["NHTSA Campaign"].astype(str),
        "MAKETXT":  r["Vehicle Make"].str.upper().str.strip(),
        "MODELTXT": r["Vehicle Model"].str.upper().str.strip(),
        "YEARTXT":  pd.to_numeric(r["Model Year"], errors="coerce"),
        "COMPNAME": r["COMPNAME"],
        "MFGNAME":  r["Vehicle Manufacturer"].str.upper().str.strip(),
        "ODATE":    r["Recall Notification Date"].astype(str),
        "POTAFF":   pd.to_numeric(r["Estimated Units"], errors="coerce").fillna(0),
    }))
    print(f"  Recalls source 2 (Safety-recalls/database.csv)     : {len(frames[-1]):,} rows")

    combined = pd.concat(frames, ignore_index=True)
    combined  = combined.dropna(subset=["YEARTXT"])
    combined["YEARTXT"] = combined["YEARTXT"].astype(int)

    # Deduplicate — same (make, model, year, component) across both sources
    combined = combined.drop_duplicates(subset=["MAKETXT", "MODELTXT", "YEARTXT", "COMPNAME"])
    print(f"  Recalls combined (deduped)                         : {len(combined):,} rows")

    return combined
