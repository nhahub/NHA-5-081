import py_compile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest
from utils import enrich_mh_demo, enrich_mh_state, run_sql_query

def test_scripts_compile():
    py_compile.compile("utils.py", doraise=True)
    py_compile.compile("app.py", doraise=True)

def test_enrich_mappings():
    df_state = pd.DataFrame({"statefip": [6, 36, -9], "region": [4, 1, -9], "clients": [100, 200, 5]})
    enriched = enrich_mh_state(df_state)
    assert list(enriched["state_code"]) == ["CA", "NY", "OTHER"]
    assert list(enriched["region_name"]) == ["West", "Northeast", "Unknown"]

    df_demo = pd.DataFrame({"sex": [1, 2], "age": [1, 14], "clients": [10, 20]})
    ed = enrich_mh_demo(df_demo)
    assert list(ed["sex_label"]) == ["Male", "Female"]
    assert list(ed["age_group"]) == ["0-11", "65+"]

def test_sql_runner_allows_select_and_blocks_mutations():
    sample = {"drug_state_quarter": pd.DataFrame({"state": ["CA", "NY"], "prescriptions": [50, 30]})}
    res = run_sql_query("SELECT state, prescriptions FROM drug_state_quarter ORDER BY prescriptions DESC", sample)
    assert len(res) == 2
    assert res.iloc[0]["state"] == "CA"

    with pytest.raises(ValueError):
        run_sql_query("DROP TABLE drug_state_quarter", sample)
