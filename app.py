import html
import io
import sqlite3
import pandas as pd
import plotly.express as px
import streamlit as st
from azure.storage.blob import BlobServiceClient

from utils import (
    AGE_MAP,
    DISORDER_COLS,
    SERVICE_COLS,
    US_50_DC,
    enrich_mh_demo,
    enrich_mh_state,
)

st.set_page_config(
    page_title="REHABIX | Mental Health & Treatment Guide",
    layout="wide",
    initial_sidebar_state="expanded",
)

fragment = getattr(st, "fragment", lambda f: f)

# Soft, low-saturation pastel palette
PASTELS = [
    "#8FB8ED",  # pastel blue
    "#95D5B2",  # pastel mint
    "#C3B1E1",  # pastel lavender
    "#F6BD92",  # pastel peach
    "#F4A6B8",  # pastel rose
    "#9AD1D4",  # pastel aqua
    "#D6CDEA",  # soft lilac
    "#B8C4D0",  # soft slate
    "#C7DFB8",  # pastel sage
]

MAP_PASTEL_BLUE = [[0.0, "#F5F9FF"], [0.5, "#BDD5F4"], [1.0, "#6E9ECF"]]
MAP_PASTEL_MINT = [[0.0, "#F4FBF7"], [0.5, "#B7E4C7"], [1.0, "#64A983"]]

st.markdown(
    """
    <style>
    html, body, [class*="css"] {
        color: #0F172A;
    }
    .stApp {
        background-color: #FFFFFF;
    }
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC;
        border-right: 1px solid #E2E8F0;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1180px;
    }

    @keyframes subtleFade {
        from { opacity: 0; }
        to { opacity: 1; }
    }

    .page-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0 0 0.25rem 0;
    }
    .page-sub {
        font-size: 0.95rem;
        color: #64748B;
        margin-bottom: 1.25rem;
    }

    /* Single-color semi-glass material for all info & metric blocks */
    .glass-window {
        background: rgba(244, 247, 251, 0.72);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(226, 232, 240, 0.95);
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 1rem;
        animation: subtleFade 0.18s ease-out;
    }
    .glass-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.3rem;
    }
    .glass-text {
        font-size: 0.9rem;
        line-height: 1.55;
        color: #475569;
        margin: 0;
    }

    .glass-metric {
        background: rgba(244, 247, 251, 0.72);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(226, 232, 240, 0.95);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        height: 100%;
        animation: subtleFade 0.18s ease-out;
    }
    .metric-label {
        font-size: 0.8rem;
        font-weight: 500;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .metric-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin-top: 0.35rem;
    }

    /* Clean tabs without clutter */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        background: rgba(244, 247, 251, 0.72);
        padding: 0.3rem;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        margin-top: 0.75rem;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.35rem;
        border-radius: 8px;
        padding: 0 1rem;
        font-size: 0.86rem;
        font-weight: 500;
        color: #475569;
        border: none;
        background: transparent;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        font-weight: 600;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.05);
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PLOTLY_CONFIG = {"displayModeBar": False}


def info_window(title: str, body: str):
    st.markdown(
        f"""
        <div class="glass-window">
            <div class="glass-title">{html.escape(title)}</div>
            <p class="glass-text">{html.escape(body)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_window(label: str, value: str, helper: str):
    st.markdown(
        f"""
        <div class="glass-metric">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-val">{html.escape(value)}</div>
            <div class="metric-sub">{html.escape(helper)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def clean_chart(fig, height: int = 410):
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#334155", size=12),
        title=dict(font=dict(size=15, color="#0F172A"), x=0, xanchor="left"),
        margin=dict(l=10, r=10, t=46, b=16),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color="#0F172A", size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title_text=""),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#E2E8F0")
    return fig


def clean_map(fig, height: int = 420):
    fig.update_layout(
        height=height,
        paper_bgcolor="#FFFFFF",
        geo=dict(bgcolor="#FFFFFF", lakecolor="#FFFFFF", landcolor="#F8FAFC"),
        font=dict(color="#334155", size=12),
        title=dict(font=dict(size=15, color="#0F172A"), x=0, xanchor="left"),
        margin=dict(l=0, r=0, t=46, b=0),
        coloraxis_colorbar=dict(thickness=10, len=0.6),
    )
    return fig


@st.cache_data(ttl=3600, show_spinner="Loading summary data...")
def load_gold_data():
    account_name = st.secrets["azure"]["account_name"]
    account_key = st.secrets["azure"]["account_key"]
    service = BlobServiceClient(
        account_url=f"https://{account_name}.blob.core.windows.net",
        credential=account_key,
    )
    gold = service.get_container_client("gold")

    def read_pq(blob_name: str) -> pd.DataFrame:
        raw = gold.download_blob(blob_name).readall()
        return pd.read_parquet(io.BytesIO(raw))

    de = read_pq("drug_explorer.parquet").sort_values("prescriptions", ascending=False).reset_index(drop=True)
    de["_search"] = de["product_name"].astype(str).str.upper()

    return {
        "mh_state": enrich_mh_state(read_pq("mh_yearly_state.parquet")),
        "mh_demo": enrich_mh_demo(read_pq("mh_demographics.parquet")),
        "drug_state": read_pq("drug_state_quarter.parquet"),
        "drug_explorer": de,
        "healthcare": read_pq("healthcare_patients.parquet"),
        "dq_tables": read_pq("dq_tables.parquet"),
        "dq_columns": read_pq("dq_columns.parquet"),
    }


@st.cache_resource(show_spinner=False)
def get_cached_sqlite():
    d = load_gold_data()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    d["mh_state"].to_sql("mh_yearly_state", conn, index=False, if_exists="replace")
    d["mh_demo"].to_sql("mh_demographics", conn, index=False, if_exists="replace")
    d["drug_state"].to_sql("drug_state_quarter", conn, index=False, if_exists="replace")
    d["drug_explorer"].drop(columns=["_search"]).to_sql("drug_explorer", conn, index=False, if_exists="replace")
    d["healthcare"].to_sql("healthcare_patients", conn, index=False, if_exists="replace")
    conn.execute("PRAGMA query_only = ON;")
    return conn


try:
    data = load_gold_data()
except Exception as exc:
    st.error(f"Unable to connect to Azure Storage: {exc}")
    st.stop()

mh_state = data["mh_state"]
mh_demo = data["mh_demo"]
drug_state = data["drug_state"]
drug_explorer = data["drug_explorer"]
hc_df = data["healthcare"]
dq_tables = data["dq_tables"]
dq_columns = data["dq_columns"]

valid_years = sorted([int(y) for y in mh_state["year"].unique() if int(y) > 0])
min_yr, max_yr = (valid_years[0], valid_years[-1]) if valid_years else (2013, 2023)

# =====================================================================
# LEVEL 1 NAVIGATION (SIDEBAR PROGRAM MENU)
# =====================================================================
st.sidebar.markdown("### REHABIX")
st.sidebar.caption("Interactive Guide to U.S. Mental Health & Treatment Data")

section = st.sidebar.radio(
    "Program Modules",
    [
        "1. Mental Health Overview",
        "2. Care & Medication Access",
        "3. Medication & SQL Lab",
        "4. Data Quality & Privacy",
    ],
)

st.sidebar.divider()

# =====================================================================
# MODULE 1: MENTAL HEALTH OVERVIEW
# =====================================================================
if section == "1. Mental Health Overview":
    st.sidebar.caption("Section Controls")
    yr_range = st.sidebar.slider("Years Included", min_yr, max_yr, (min_yr, max_yr))
    regions = sorted([r for r in mh_state["region_name"].unique() if r != "Unknown"])
    sel_regions = st.sidebar.multiselect("U.S. Regions", regions, default=regions)
    sel_disorder = st.sidebar.selectbox(
        "Condition to Highlight",
        options=list(DISORDER_COLS.keys()),
        format_func=lambda k: DISORDER_COLS[k],
    )

    st.markdown('<h1 class="page-title">1. Mental Health Overview</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Understanding who seeks mental health support and how diagnoses shift over time.</div>',
        unsafe_allow_html=True,
    )

    info_window(
        "What this module covers",
        "Every year, public mental health clinics across the United States report de-identified client records "
        "(68.7 million episodes between 2013 and 2023). Use the tabs below to explore one question at a time: "
        "how conditions changed year by year, how states compare, which age groups are affected most, and how often "
        "multiple conditions appear together.",
    )

    f_mh = mh_state[
        (mh_state["year"] >= yr_range[0])
        & (mh_state["year"] <= yr_range[1])
        & (mh_state["region_name"].isin(sel_regions if sel_regions else regions))
    ]

    if f_mh.empty:
        st.info("Choose at least one region in the sidebar to view results.")
    else:
        total_clients = int(f_mh["clients"].sum())
        total_sap = int(f_mh["sap_yes"].sum())
        total_smi = int(f_mh["smi"].sum())
        focus_cases = int(f_mh[sel_disorder].sum())

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_window("Reported Client Episodes", f"{total_clients:,}", f"From {yr_range[0]} to {yr_range[1]}")
        with c2:
            pct_sap = (total_sap / total_clients * 100) if total_clients else 0
            metric_window("With Substance-Use Issue", f"{total_sap:,}", f"{pct_sap:.1f}% of all episodes")
        with c3:
            pct_smi = (total_smi / total_clients * 100) if total_clients else 0
            metric_window("Serious Mental Illness", f"{total_smi:,}", f"{pct_smi:.1f}% of all episodes")
        with c4:
            pct_foc = (focus_cases / total_clients * 100) if total_clients else 0
            metric_window(DISORDER_COLS[sel_disorder], f"{focus_cases:,}", f"{pct_foc:.1f}% of all episodes")

        t1, t2, t3, t4 = st.tabs(
            ["Yearly Trends", "State Comparison Map", "Age & Sex Breakdown", "Overlapping Conditions"]
        )

        with t1:
            info_window(
                "How to read Yearly Trends",
                "Each line tracks how many clinic episodes recorded a given diagnosis in that calendar year. "
                "Click any condition name in the top-right legend to hide or isolate lines.",
            )
            yearly = f_mh.groupby("year", as_index=False)[list(DISORDER_COLS.keys())].sum()
            yearly_melt = yearly.melt(id_vars="year", var_name="Condition", value_name="Episodes")
            yearly_melt["Condition"] = yearly_melt["Condition"].map(DISORDER_COLS)
            fig_trend = px.line(
                yearly_melt,
                x="year",
                y="Episodes",
                color="Condition",
                markers=True,
                color_discrete_sequence=PASTELS,
                title="Reported Diagnoses per Year",
            )
            fig_trend.update_traces(line=dict(width=2.3))
            st.plotly_chart(clean_chart(fig_trend), width="stretch", config=PLOTLY_CONFIG)

        with t2:
            info_window(
                "How to read the State Map",
                f"This map shows the percentage of clinic episodes in each state that involved "
                f"{DISORDER_COLS[sel_disorder]}. Using percentages lets you compare small and large states fairly.",
            )
            valid_postal = set(US_50_DC.values())
            st_agg = f_mh[f_mh["state_code"].isin(valid_postal)].groupby("state_code", as_index=False).agg(
                clients=("clients", "sum"),
                cases=(sel_disorder, "sum"),
            )
            st_agg["share_pct"] = (st_agg["cases"] / st_agg["clients"] * 100).round(2)
            fig_map = px.choropleth(
                st_agg,
                locations="state_code",
                locationmode="USA-states",
                color="share_pct",
                scope="usa",
                color_continuous_scale=MAP_PASTEL_BLUE,
                hover_data={"clients": ":,", "cases": ":,"},
                labels={"share_pct": "Share (%)"},
                title=f"Share of Episodes with {DISORDER_COLS[sel_disorder]} (%)",
            )
            st.plotly_chart(clean_map(fig_map), width="stretch", config=PLOTLY_CONFIG)

        with t3:
            info_window(
                "How to read Age & Sex Breakdown",
                f"This chart groups people diagnosed with {DISORDER_COLS[sel_disorder]} by age bracket and sex "
                "so you can spot whether a condition clusters in youth, young adults, or older adults.",
            )
            f_demo = mh_demo[
                (mh_demo["year"] >= yr_range[0])
                & (mh_demo["year"] <= yr_range[1])
                & (mh_demo["age"] > 0)
                & (mh_demo["sex"].isin([1, 2]))
            ]
            age_order = [AGE_MAP[k] for k in sorted(k for k in AGE_MAP if k > 0)]
            demo_grp = f_demo.groupby(["age_group", "sex_label"], as_index=False)[sel_disorder].sum()
            fig_demo = px.bar(
                demo_grp,
                x="age_group",
                y=sel_disorder,
                color="sex_label",
                barmode="group",
                color_discrete_sequence=["#8FB8ED", "#F6BD92"],
                category_orders={"age_group": age_order},
                labels={"age_group": "Age Bracket", sel_disorder: "Episodes", "sex_label": "Sex"},
                title=f"{DISORDER_COLS[sel_disorder]} by Age Bracket and Sex",
            )
            st.plotly_chart(clean_chart(fig_demo), width="stretch", config=PLOTLY_CONFIG)

        with t4:
            info_window(
                "How to read Overlapping Conditions",
                "From our separate clinical cohort of 1,722 patients, this view counts how many individuals carry "
                "depression, schizophrenia, alcohol/drug conditions, or two or more of these together.",
            )
            hc_summary = pd.DataFrame({
                "Group": ["Depression", "Schizophrenia", "Alcohol or Drug Use", "2+ Conditions Together"],
                "Patients": [
                    int((hc_df["depression"] == 1).sum()),
                    int((hc_df["schizophrenia"] == 1).sum()),
                    int((hc_df["alcohol_drug"] == 1).sum()),
                    int(((hc_df["depression"] + hc_df["schizophrenia"] + hc_df["alcohol_drug"]) >= 2).sum()),
                ],
            })
            fig_hc = px.bar(
                hc_summary,
                x="Group",
                y="Patients",
                text_auto=True,
                color="Group",
                color_discrete_sequence=PASTELS,
                title=f"Patient Cohort Condition Counts (Total n = {len(hc_df):,})",
            )
            fig_hc.update_layout(showlegend=False)
            st.plotly_chart(clean_chart(fig_hc, 380), width="stretch", config=PLOTLY_CONFIG)

# =====================================================================
# MODULE 2: CARE & MEDICATION ACCESS
# =====================================================================
elif section == "2. Care & Medication Access":
    st.sidebar.caption("Section Controls")
    svc_yr = st.sidebar.slider("Facility Years", min_yr, max_yr, (max(min_yr, 2019), max_yr))
    util_types = sorted(drug_state["utilization_type"].unique())
    sel_util = st.sidebar.multiselect(
        "Medicaid Billing Type",
        util_types,
        default=util_types,
        help="FFSU = State pays pharmacies directly. MCOU = Managed care insurance plans.",
    )
    quarters = sorted([int(q) for q in drug_state["quarter"].unique()])
    sel_q = st.sidebar.multiselect("2025 Quarters", quarters, default=quarters)

    st.markdown('<h1 class="page-title">2. Care & Medication Access</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Comparing where patients receive care and how Medicaid funds prescriptions across states.</div>',
        unsafe_allow_html=True,
    )

    info_window(
        "What this module covers",
        "Mental health support reaches people in two main ways: care facilities (like local outpatient community "
        "programs or overnight hospital stays) and prescribed medications. Here we pair facility data with 2025 "
        "Medicaid prescription records to see how treatment is delivered.",
    )

    f_svc = mh_state[(mh_state["year"] >= svc_yr[0]) & (mh_state["year"] <= svc_yr[1])]
    f_drug = drug_state[
        drug_state["utilization_type"].isin(sel_util if sel_util else util_types)
        & drug_state["quarter"].isin(sel_q if sel_q else quarters)
    ]

    cmp_total = int(f_svc["svc_cmp"].sum())
    inp_total = int((f_svc["svc_sph"] + f_svc["svc_opi"] + f_svc["svc_rtc"]).sum())
    rx_total = int(f_drug["prescriptions"].sum())
    reimb_total = float(f_drug["total_reimbursed"].sum())

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_window("Community Program Visits", f"{cmp_total:,}", "Outpatient local clinic care")
    with c2:
        metric_window("Hospital & Residential Stays", f"{inp_total:,}", "Overnight inpatient & residential")
    with c3:
        metric_window("2025 Medicaid Prescriptions", f"{rx_total:,}", "Total prescriptions filled")
    with c4:
        metric_window("2025 Medicaid Reimbursed", f"${reimb_total:,.0f}", "Total medication funding")

    at1, at2, at3 = st.tabs(["Care Facility Types", "State Prescription Map", "Payment Program Split"])

    with at1:
        info_window(
            "How to read Care Facility Types",
            "Most people receive mental health care in local Community Programs while living at home, whereas "
            "State Hospitals and Residential Centers serve smaller numbers needing round-the-clock care.",
        )
        svc_totals = pd.DataFrame([
            {"Setting": label, "Clients": int(f_svc[col].sum())}
            for col, label in SERVICE_COLS.items()
        ]).sort_values("Clients", ascending=True)
        fig_svc = px.bar(
            svc_totals,
            x="Clients",
            y="Setting",
            orientation="h",
            text_auto=",.0f",
            color_discrete_sequence=["#8FB8ED"],
            title=f"Clients Served by Care Setting ({svc_yr[0]}-{svc_yr[1]})",
        )
        st.plotly_chart(clean_chart(fig_svc, 380), width="stretch", config=PLOTLY_CONFIG)

    with at2:
        info_window(
            "How to read the State Prescription Map",
            "Darker mint states filled more Medicaid-covered prescriptions in 2025. Hover over any state to see "
            "total dollar reimbursement and the number of distinct medications covered.",
        )
        valid_postal = set(US_50_DC.values())
        drug_map = f_drug[f_drug["state"].isin(valid_postal)].groupby("state", as_index=False).agg(
            prescriptions=("prescriptions", "sum"),
            total_reimbursed=("total_reimbursed", "sum"),
            unique_products=("unique_products", "max"),
        )
        fig_dmap = px.choropleth(
            drug_map,
            locations="state",
            locationmode="USA-states",
            color="prescriptions",
            scope="usa",
            color_continuous_scale=MAP_PASTEL_MINT,
            hover_data={"total_reimbursed": ":$,.0f", "unique_products": True},
            title="2025 Medicaid Prescription Volume by State",
        )
        st.plotly_chart(clean_map(fig_dmap), width="stretch", config=PLOTLY_CONFIG)

    with at3:
        info_window(
            "How to read Payment Program Split",
            "Medicaid pays for medications in two ways: Fee-for-Service (FFSU, where the state pays pharmacies directly) "
            "and Managed Care (MCOU, where private health plans manage benefits on the state's behalf).",
        )
        q_trend = f_drug.groupby(["quarter", "utilization_type"], as_index=False)["prescriptions"].sum()
        q_trend["Quarter"] = "Q" + q_trend["quarter"].astype(str) + " 2025"
        fig_q = px.bar(
            q_trend,
            x="Quarter",
            y="prescriptions",
            color="utilization_type",
            barmode="group",
            color_discrete_sequence=["#8FB8ED", "#95D5B2"],
            labels={"prescriptions": "Prescriptions", "utilization_type": "Program"},
            title="Quarterly Prescriptions: Fee-for-Service (FFSU) vs. Managed Care (MCOU)",
        )
        st.plotly_chart(clean_chart(fig_q, 370), width="stretch", config=PLOTLY_CONFIG)

# =====================================================================
# MODULE 3: MEDICATION & SQL LAB
# =====================================================================
elif section == "3. Medication & SQL Lab":
    st.sidebar.caption("Tip: Switch between the two tabs on the right to search drugs or run custom SQL.")

    st.markdown('<h1 class="page-title">3. Medication & SQL Lab</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Look up specific medications by state or run your own SQL queries on the summary tables.</div>',
        unsafe_allow_html=True,
    )

    info_window(
        "What this module covers",
        "Use Medication Finder to look up individual drugs without writing code, or switch to the SQL Sandbox "
        "to inspect the exact tables powering this application using standard SELECT queries.",
    )

    lt1, lt2 = st.tabs(["Medication Finder", "SQL Sandbox"])

    with lt1:
        @fragment
        def render_med_finder():
            info_window(
                "How to search medications",
                "Type part of a generic or brand drug name (for example, FLUOXETINE or SERTRALINE), narrow by state "
                "or quarter, and export the matching table as a CSV file.",
            )
            f1, f2, f3 = st.columns([2, 1, 1])
            term = f1.text_input("Medication Name", placeholder="e.g. FLUOXETINE, SERTRALINE, TRAZODONE")
            states_list = ["All States"] + sorted([s for s in drug_explorer["state"].unique() if s != "Unknown"])
            st_choice = f2.selectbox("State", states_list)
            q_choice = f3.selectbox("2025 Quarter", ["All Quarters", 1, 2, 3, 4])

            mask = pd.Series(True, index=drug_explorer.index)
            if term.strip():
                mask &= drug_explorer["_search"].str.contains(term.strip().upper(), regex=False, na=False)
            if st_choice != "All States":
                mask &= drug_explorer["state"] == st_choice
            if q_choice != "All Quarters":
                mask &= drug_explorer["quarter"] == int(q_choice)

            sub = drug_explorer.loc[mask].drop(columns=["_search"])

            top10 = (
                sub.groupby("product_name", as_index=False)["prescriptions"]
                .sum()
                .sort_values("prescriptions", ascending=False)
                .head(10)
            )
            if not top10.empty:
                fig_top = px.bar(
                    top10.sort_values("prescriptions", ascending=True),
                    x="prescriptions",
                    y="product_name",
                    orientation="h",
                    color_discrete_sequence=["#C3B1E1"],
                    labels={"product_name": "", "prescriptions": "Prescriptions"},
                    title="Top 10 Matching Medications",
                )
                st.plotly_chart(clean_chart(fig_top, 330), width="stretch", config=PLOTLY_CONFIG)

            st.caption(f"Showing top 200 of {len(sub):,} matching summary rows")
            st.dataframe(sub.head(200), width="stretch")

            st.download_button(
                "Download Matching Rows (CSV)",
                data=sub.head(2000).to_csv(index=False).encode("utf-8"),
                file_name="rehabix_medications.csv",
                mime="text/csv",
            )

        render_med_finder()

    with lt2:
        @fragment
        def render_sql_lab():
            info_window(
                "How the SQL Sandbox works",
                "Pick one of the starter examples below or write your own SELECT statement. Available tables: "
                "mh_yearly_state, mh_demographics, drug_state_quarter, drug_explorer, and healthcare_patients.",
            )
            presets = {
                "Top 10 states by 2025 Medicaid prescriptions": (
                    "SELECT state, SUM(prescriptions) AS total_prescriptions,\n"
                    "       ROUND(SUM(total_reimbursed), 2) AS total_usd\n"
                    "FROM drug_state_quarter\n"
                    "WHERE state != 'XX'\n"
                    "GROUP BY state\n"
                    "ORDER BY total_prescriptions DESC\n"
                    "LIMIT 10;"
                ),
                "Yearly depression vs. anxiety episodes (2013-2023)": (
                    "SELECT year, SUM(clients) AS total_episodes,\n"
                    "       SUM(depress) AS depression_cases,\n"
                    "       SUM(anxiety) AS anxiety_cases\n"
                    "FROM mh_yearly_state\n"
                    "WHERE year > 0\n"
                    "GROUP BY year\n"
                    "ORDER BY year;"
                ),
                "Clinical patient cohort overlap summary": (
                    "SELECT split, COUNT(*) AS patients,\n"
                    "       SUM(depression) AS depression,\n"
                    "       SUM(schizophrenia) AS schizophrenia,\n"
                    "       SUM(alcohol_drug) AS alcohol_or_drug\n"
                    "FROM healthcare_patients\n"
                    "GROUP BY split;"
                ),
            }
            chosen = st.selectbox("Starter Example", list(presets.keys()))
            query_text = st.text_area("SQL Query (read-only SELECT)", value=presets[chosen], height=135)

            if st.button("Run Query"):
                cleaned = query_text.strip().lstrip("(").upper()
                if not (cleaned.startswith("SELECT") or cleaned.startswith("WITH")):
                    st.error("Only read-only SELECT or WITH queries are allowed.")
                else:
                    try:
                        conn = get_cached_sqlite()
                        res = pd.read_sql_query(query_text, conn)
                        st.dataframe(res.head(500), width="stretch")
                    except Exception as err:
                        st.error(f"Query Error: {err}")

        render_sql_lab()

# =====================================================================
# MODULE 4: DATA QUALITY & PRIVACY
# =====================================================================
elif section == "4. Data Quality & Privacy":
    st.sidebar.caption("Section Controls")
    sel_tbl = st.sidebar.selectbox("Table to Inspect", dq_columns["table_name"].unique())

    st.markdown('<h1 class="page-title">4. Data Quality & Privacy</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Checking completeness, duplicates, and patient privacy rules across our Azure datasets.</div>',
        unsafe_allow_html=True,
    )

    info_window(
        "What this module covers",
        "Before trusting any healthcare chart, you need to know how clean the underlying data is and what was "
        "hidden to protect patient identities. This section audits all 69.2 million records stored in our Azure "
        "Silver layer.",
    )

    total_rows = int(dq_tables["row_count"].sum())
    total_mb = float(dq_tables["size_mb"].sum())
    total_dups = int(dq_tables["duplicate_rows"].sum())
    supp_pct = (
        drug_state["suppressed_records"].sum() / drug_state["records"].sum() * 100
        if drug_state["records"].sum()
        else 0.0
    )

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        metric_window("Verified Silver Rows", f"{total_rows:,}", "Across 4 cleaned Delta tables")
    with d2:
        metric_window("Azure Storage Size", f"{total_mb:,.2f} MB", "Compressed Delta Parquet")
    with d3:
        metric_window("Duplicate Keys Found", f"{total_dups:,}", "Checked on primary key columns")
    with d4:
        metric_window("Privacy-Masked Drug Rows", f"{supp_pct:.1f}%", "Low counts hidden for HIPAA privacy")

    dt1, dt2 = st.tabs(["Missing Values by Column", "Table Inventory & Privacy Rules"])

    with dt1:
        info_window(
            "Why some columns have missing (-9) values",
            f"In public health surveys, clinics record '-9' when a patient declines to answer or a field is not "
            f"collected. Below is the missing/unreported rate for every column in {sel_tbl}.",
        )
        tbl_cols = dq_columns[dq_columns["table_name"] == sel_tbl].sort_values("missing_pct", ascending=False)
        fig_dq = px.bar(
            tbl_cols,
            x="column_name",
            y="missing_pct",
            text_auto=".1f",
            color_discrete_sequence=["#F6BD92"],
            labels={"column_name": "Column Name", "missing_pct": "Missing or Coded -9 (%)"},
            title=f"Missing / Unreported Percentage per Column ({sel_tbl})",
        )
        st.plotly_chart(clean_chart(fig_dq, 370), width="stretch", config=PLOTLY_CONFIG)

    with dt2:
        info_window(
            "How patient privacy suppression works",
            "Federal Medicaid rules hide prescription counts whenever a drug was filled very few times in a state "
            "(suppression_used = True) so nobody can identify an individual patient in a small town. Rather than "
            "guessing fake numbers, our pipeline keeps those suppressed counts at zero and tracks the suppression rate.",
        )
        st.dataframe(dq_tables, width="stretch")
