import sqlite3
import pandas as pd

FIPS_TO_STATE = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE",
    11: "DC", 12: "FL", 13: "GA", 15: "HI", 16: "ID", 17: "IL", 18: "IN",
    19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA",
    26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE", 32: "NV",
    33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND", 39: "OH",
    40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD", 47: "TN",
    48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV", 55: "WI",
    56: "WY", 72: "PR",
}

US_50_DC = {k: v for k, v in FIPS_TO_STATE.items() if k != 72}

REGION_MAP = {
    1: "Northeast",
    2: "Midwest",
    3: "South",
    4: "West",
    0: "Territories / Other",
    -9: "Unknown",
}

SEX_MAP = {1: "Male", 2: "Female", -9: "Unknown"}

AGE_MAP = {
    1: "0-11", 2: "12-14", 3: "15-17", 4: "18-20", 5: "21-24",
    6: "25-29", 7: "30-34", 8: "35-39", 9: "40-44", 10: "45-49",
    11: "50-54", 12: "55-59", 13: "60-64", 14: "65+", -9: "Unknown",
}

DISORDER_COLS = {
    "depress": "Depressive Disorders",
    "anxiety": "Anxiety Disorders",
    "trauma": "Trauma & Stressor",
    "bipolar": "Bipolar Disorders",
    "schizo": "Schizophrenia & Psychotic",
    "adhd": "ADHD",
    "alcsub": "Substance-Related",
    "person": "Personality Disorders",
    "otherdis": "Other Mental Disorders",
}

SERVICE_COLS = {
    "svc_cmp": "Community MH Programs",
    "svc_sph": "State Psychiatric Hospitals",
    "svc_opi": "Other Psychiatric Inpatient",
    "svc_rtc": "Residential Treatment Centers",
    "svc_ijs": "Justice System Institutions",
}

def enrich_mh_state(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["state_code"] = out["statefip"].map(FIPS_TO_STATE).fillna("OTHER")
    out["region_name"] = out["region"].map(REGION_MAP).fillna("Unknown")
    return out

def enrich_mh_demo(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["sex_label"] = out["sex"].map(SEX_MAP).fillna("Unknown")
    out["age_group"] = out["age"].map(AGE_MAP).fillna("Unknown")
    return out

def run_sql_query(query: str, tables: dict) -> pd.DataFrame:
    stripped = query.strip().lstrip("(").upper()
    if not (stripped.startswith("SELECT") or stripped.startswith("WITH")):
        raise ValueError("Only read-only SELECT / WITH queries are permitted.")
    conn = sqlite3.connect(":memory:")
    try:
        for name, df in tables.items():
            df.to_sql(name, conn, index=False, if_exists="replace")
        return pd.read_sql_query(query, conn)
    finally:
        conn.close()
