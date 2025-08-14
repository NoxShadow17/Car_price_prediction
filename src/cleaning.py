import json
import re
from typing import Dict, Tuple

import pandas as pd


_PRICE_COL = "Price"


def _to_int_from_text(text: str) -> int:
    if text is None:
        return None
    # Remove everything except digits
    digits = re.sub(r"[^0-9]", "", str(text))
    if digits == "":
        return None
    try:
        return int(digits)
    except Exception:
        return None


def _parse_year(value) -> int:
    try:
        y = int(str(value).strip())
        if 1990 <= y <= 2025:
            return y
        return None
    except Exception:
        return None


def clean_quikr_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Standardize columns
    expected_cols = ["name", "company", "year", _PRICE_COL, "kms_driven", "fuel_type"]
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing columns: {missing}")

    # Basic strip
    for c in ["name", "company", "fuel_type"]:
        df[c] = df[c].astype(str).str.strip()

    # Price cleaning
    df[_PRICE_COL] = df[_PRICE_COL].astype(str).str.strip()
    df = df[~df[_PRICE_COL].str.contains("ask for price", case=False, na=False)]
    df[_PRICE_COL] = df[_PRICE_COL].apply(_to_int_from_text)

    # kms_driven cleaning
    df["kms_driven"] = df["kms_driven"].apply(_to_int_from_text)

    # year cleaning
    df["year"] = df["year"].apply(_parse_year)

    # fuel_type normalization
    df["fuel_type"] = df["fuel_type"].replace({
        "": None,
        "nan": None,
        "None": None,
    })

    # Drop obvious non-car rows: names that look like ads or missing essentials
    # Heuristic: require company, fuel_type, year, kms_driven, price present
    df = df.dropna(subset=["company", "fuel_type", "year", "kms_driven", _PRICE_COL])

    # Remove non-sensible ranges
    df = df[(df["year"] >= 1995) & (df["year"] <= 2025)]
    df = df[(df["kms_driven"] >= 0) & (df["kms_driven"] <= 500_000)]
    df = df[(df[_PRICE_COL] >= 20_000) & (df[_PRICE_COL] <= 50_000_000)]

    # Deduplicate
    df = df.drop_duplicates()

    # Some brand noise cleanup (optional minimal)
    df["company"] = df["company"].str.title()
    df["fuel_type"] = df["fuel_type"].str.title()

    # Final column order
    return df[["name", "company", "year", "kms_driven", "fuel_type", _PRICE_COL]].reset_index(drop=True)


def load_and_clean(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path, encoding="utf-8")
    return clean_quikr_data(df)


def build_metadata(df: pd.DataFrame) -> Dict:
    companies = sorted([c for c in df["company"].dropna().unique().tolist()])
    fuels = sorted([f for f in df["fuel_type"].dropna().unique().tolist()])
    year_min, year_max = int(df["year"].min()), int(df["year"].max())
    kms_max = int(df["kms_driven"].max())
    meta = {
        "companies": companies,
        "fuel_types": fuels,
        "year_min": year_min,
        "year_max": year_max,
        "kms_max": kms_max,
        "feature_columns": ["name", "company", "year", "kms_driven", "fuel_type"],
        "target_column": _PRICE_COL,
    }
    return meta


def save_metadata(meta: Dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
