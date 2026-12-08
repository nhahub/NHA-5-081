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
    page_title="REHABIX | Mental Health & Treatment Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

fragment = getattr(st, "fragment", lambda f: f)

PAGES = [
    "Overview",
    "Mental Health & Substance-Use",
    "Treatment Accessibility",
    "Resource Explorer",
    "Data-Quality Report",
]

DATASET_LABELS = {
    "mh_client/mhcld_puf_20132023": "Mental Health Client Records (2013-2023)",
    "drug_utilization/sdud2025_updatedjuly2026": "Medicaid Prescription Claims (2025)",
    "healthcare/train": "Clinical Patient Cohort (Primary)",
    "healthcare/test": "Clinical Patient Cohort (Validation)",
}

if "active_view" not in st.session_state:
    st.session_state["active_view"] = "Overview"


def navigate_to(target: str):
    st.session_state["active_view"] = target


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
        max-width: 1200px;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(4px); }
        to { opacity: 1; transform: translateY(0); }
    }

    .hero-wrap {
        padding: 0.25rem 0 1.35rem 0;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 1.5rem;
        animation: fadeIn 0.2s ease-out;
    }
    .eyebrow {
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: #64748B;
        margin-bottom: 0.35rem;
    }
    .hero-title {
        font-size: 2rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.025em;
        line-height: 1.15;
        margin: 0 0 0.45rem 0;
    }
    .hero-desc {
        font-size: 0.96rem;
        color: #475569;
        max-width: 760px;
        line-height: 1.55;
        margin: 0;
    }

    .page-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
        margin: 0 0 0.2rem 0;
    }
    .page-sub {
        font-size: 0.93rem;
        color: #64748B;
        margin-bottom: 1.15rem;
    }
    .section-heading {
        font-size: 1.05rem;
        font-weight: 600;
        color: #0F172A;
        margin: 1.5rem 0 0.75rem 0;
    }

    /* Chart header rendered cleanly outside Plotly so titles & legends never overlap */
    .chart-head {
        margin: 0.35rem 0 0.5rem 0;
    }
    .chart-title {
        font-size: 1.02rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.15rem;
    }
    .chart-caption {
        font-size: 0.86rem;
        color: #64748B;
        margin: 0;
    }

    /* Uniform single-color semi-glass blocks */
    .glass-window {
        background: rgba(244, 247, 251, 0.72);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(226, 232, 240, 0.95);
        border-radius: 12px;
        padding: 1.05rem 1.25rem;
        margin-bottom: 1rem;
        animation: fadeIn 0.18s ease-out;
    }
    .glass-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.25rem;
    }
    .glass-text {
        font-size: 0.89rem;
        line-height: 1.55;
        color: #475569;
        margin: 0;
    }

    .glass-card {
        background: rgba(244, 247, 251, 0.72);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(226, 232, 240, 0.95);
        border-radius: 12px;
        padding: 1.2rem 1.3rem;
        margin-bottom: 0.55rem;
        min-height: 128px;
        transition: transform 0.18s ease, box-shadow 0.18s ease;
        animation: fadeIn 0.2s ease-out;
    }
    .glass-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.04);
    }
    .card-title {
        font-size: 1.04rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.35rem;
    }
    .card-body {
        font-size: 0.88rem;
        line-height: 1.5;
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
        animation: fadeIn 0.18s ease-out;
    }
    .metric-label {
        font-size: 0.79rem;
        font-weight: 500;
        color: #64748B;
        margin-bottom: 0.3rem;
    }
    .metric-val {
        font-size: 1.48rem;
        font-weight: 700;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
    }
    .metric-sub {
        font-size: 0.77rem;
        color: #64748B;
        margin-top: 0.32rem;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 0.35rem;
        background: rgba(244, 247, 251, 0.72);
        padding: 0.3rem;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        margin-top: 0.85rem;
        margin-bottom: 1rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 2.3rem;
        border-radius: 8px;
        padding: 0 1rem;
        font-size: 0.85rem;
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

    .stButton > button, .stDownloadButton > button {
        border-radius: 9px;
        border: 1px solid #CBD5E1;
        background-color: #FFFFFF;
        color: #0F172A;
        font-size: 0.84rem;
        font-weight: 600;
        padding: 0.42rem 0.95rem;
        transition: background-color 0.15s ease, border-color 0.15s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background-color: #F8FAFC;
        border-color: #94A3B8;
        color: #0F172A;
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


def nav_card(title: str, desc: str):
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="card-title">{html.escape(title)}</div>
            <p class="card-body">{html.escape(desc)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def chart_header(title: str, subtitle: str):
    st.markdown(
        f"""
        <div class="chart-head">
            <div class="chart-title">{html.escape(title)}</div>
            <p class="chart-caption">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def clean_chart(fig, height: int = 400, show_legend: bool = True):
    fig.update_layout(
        title=None,
        height=height,
        showlegend=show_legend,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#334155", size=12),
        margin=dict(l=12, r=16, t=16, b=16),
        hoverlabel=dict(bgcolor="#FFFFFF", bordercolor="#CBD5E1", font=dict(color="#0F172A", size=12)),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="left",
            x=1.02,
            title_text="",
            bgcolor="rgba(255,255,255,0)",
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F5F9", zerolinecolor="#E2E8F0")
    return fig


def clean_map(fig, height: int = 420):
    fig.update_layout(
        title=None,
        height=height,
        paper_bgcolor="#FFFFFF",
        geo=dict(bgcolor="#FFFFFF", lakecolor="#FFFFFF", landcolor="#F8FAFC"),
        font=dict(color="#334155", size=12),
        margin=dict(l=0, r=0, t=10, b=0),
        coloraxis_colorbar=dict(thickness=10, len=0.62),
    )
    return fig


@st.cache_data(ttl=3600, show_spinner="Loading healthcare analytics...")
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

    return {
        "mh_state": enrich_mh_state(read_pq("mh_yearly_state.parquet")),
        "mh_demo": enrich_mh_demo(read_pq("mh_demographics.parquet")),
        "drug_state": read_pq("drug_state_quarter.parquet"),
        "drug_explorer": read_pq("drug_explorer.parquet"),
        "healthcare": read_pq("healthcare_patients.parquet"),
        "dq_tables": read_pq("dq_tables.parquet"),
        "dq_columns": read_pq("dq_columns.parquet"),
    }


@st.cache_resource(show_spinner=False)
def get_cached_sqlite():
    d = load_gold_data()
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    d["drug_explorer"].to_sql("drug_explorer", conn, index=False, if_exists="replace")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_de_state_q ON drug_explorer(state, quarter);")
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
# SIDEBAR NAVIGATION
# =====================================================================
st.sidebar.markdown("### REHABIX")
st.sidebar.caption("Mental Health & Treatment Analytics")

section = st.sidebar.radio("Navigation", PAGES, key="active_view")
st.sidebar.divider()

# =====================================================================
# LANDING PAGE: OVERVIEW (DEFAULT FIRST VIEW)
# =====================================================================
if section == "Overview":
    st.sidebar.caption("About REHABIX")
    st.sidebar.markdown(
        "Public health analytics bringing together U.S. mental health clinic trends, "
        "care facility access, and 2025 Medicaid medication coverage."
    )

    st.markdown(
        """
        <div class="hero-wrap">
            <div class="eyebrow">Public Health &amp; Treatment Analytics</div>
            <h1 class="hero-title">REHABIX</h1>
            <p class="hero-desc">
                Explore U.S. mental health and substance-use trends across 68.7 million clinic episodes,
                compare access to community and inpatient care settings, and look up 2025 Medicaid medication coverage by state.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    all_episodes = int(mh_state["clients"].sum())
    all_rx = int(drug_state["prescriptions"].sum())
    all_spend = float(drug_state["total_reimbursed"].sum())
    states_covered = int(mh_state[mh_state["state_code"] != "OTHER"]["state_code"].nunique())

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        metric_window("Clinic Episodes Tracked", f"{all_episodes:,}", f"National reporting ({min_yr}-{max_yr})")
    with m2:
        metric_window("2025 Medicaid Prescriptions", f"{all_rx:,}", "Dispensed medication claims")
    with m3:
        metric_window("2025 Medication Funding", f"${all_spend / 1e9:.2f}B", "Total Medicaid reimbursement")
    with m4:
        metric_window("Geographic Coverage", f"{states_covered} Regions", "U.S. states, DC & territories")

    st.markdown('<div class="section-heading">Explore the Platform</div>', unsafe_allow_html=True)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        nav_card(
            "Mental Health & Substance-Use",
            "Track multi-year diagnosis trends, compare prevalence across states on an interactive map, "
            "and view breakdowns by age, sex, and co-occurring conditions.",
        )
        st.button("Open Mental Health Insights ->", on_click=navigate_to, args=("Mental Health & Substance-Use",))

    with r1c2:
        nav_card(
            "Treatment Accessibility",
            "Compare how many people receive outpatient community support versus overnight hospital or residential care, "
            "alongside 2025 state Medicaid prescription access.",
        )
        st.button("Open Treatment Accessibility ->", on_click=navigate_to, args=("Treatment Accessibility",))

    st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        nav_card(
            "Resource Explorer",
            "Search covered medications by name, filter prescription volumes and Medicaid funding by state "
            "or quarter, and export clean CSV tables.",
        )
        st.button("Open Resource Explorer ->", on_click=navigate_to, args=("Resource Explorer",))

    with r2c2:
        nav_card(
            "Data-Quality Report",
            "Review dataset coverage, field completeness rates, and how federal patient privacy rules "
            "mask small prescription counts.",
        )
        st.button("Open Data-Quality Report ->", on_click=navigate_to, args=("Data-Quality Report",))

# =====================================================================
# PAGE 1: MENTAL HEALTH & SUBSTANCE-USE INSIGHTS
# =====================================================================
elif section == "Mental Health & Substance-Use":
    st.sidebar.caption("Filters")
    yr_range = st.sidebar.slider("Years Included", min_yr, max_yr, (min_yr, max_yr))
    regions = sorted([r for r in mh_state["region_name"].unique() if r != "Unknown"])
    sel_regions = st.sidebar.multiselect("U.S. Regions", regions, default=regions)
    sel_disorder = st.sidebar.selectbox(
        "Condition Focus",
        options=list(DISORDER_COLS.keys()),
        format_func=lambda k: DISORDER_COLS[k],
    )

    st.markdown('<h1 class="page-title">Mental Health & Substance-Use Insights</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Population-level diagnostic trends, state differences, and demographic patterns (2013-2023).</div>',
        unsafe_allow_html=True,
    )

    info_window(
        "Overview",
        "Use the sidebar filters to focus on specific years, U.S. regions, or a single condition. "
        "Each tab below highlights one view at a time so trends, state maps, and age breakdowns stay clear and easy to compare.",
    )

    f_mh = mh_state[
        (mh_state["year"] >= yr_range[0])
        & (mh_state["year"] <= yr_range[1])
        & (mh_state["region_name"].isin(sel_regions if sel_regions else regions))
    ]

    if f_mh.empty:
        st.info("Select at least one U.S. region in the sidebar to display charts.")
    else:
        total_clients = int(f_mh["clients"].sum())
        total_sap = int(f_mh["sap_yes"].sum())
        total_smi = int(f_mh["smi"].sum())
        focus_cases = int(f_mh[sel_disorder].sum())

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_window("Client Episodes", f"{total_clients:,}", f"Years {yr_range[0]}-{yr_range[1]}")
        with c2:
            pct_sap = (total_sap / total_clients * 100) if total_clients else 0
            metric_window("Substance-Use Involved", f"{total_sap:,}", f"{pct_sap:.1f}% of episodes")
        with c3:
            pct_smi = (total_smi / total_clients * 100) if total_clients else 0
            metric_window("Serious Mental Illness", f"{total_smi:,}", f"{pct_smi:.1f}% of episodes")
        with c4:
            pct_foc = (focus_cases / total_clients * 100) if total_clients else 0
            metric_window(DISORDER_COLS[sel_disorder], f"{focus_cases:,}", f"{pct_foc:.1f}% of episodes")

        t1, t2, t3, t4 = st.tabs(
            ["Trends Over Time", "Geographic Differences", "Age & Sex Patterns", "Co-occurring Conditions"]
        )

        with t1:
            chart_header(
                "Annual Diagnostic Volume Across Reporting Facilities",
                "Click any condition in the right-hand legend to hide or isolate individual trend lines.",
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
                labels={"year": "Year", "Episodes": "Reported Episodes", "Condition": ""},
            )
            fig_trend.update_traces(line=dict(width=2.3))
            st.plotly_chart(clean_chart(fig_trend, 410, show_legend=True), width="stretch", config=PLOTLY_CONFIG)

        with t2:
            chart_header(
                f"{DISORDER_COLS[sel_disorder]} Share by State (%)",
                "Showing percentage share of state clinic episodes so large and small states can be compared fairly.",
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
            )
            st.plotly_chart(clean_map(fig_map), width="stretch", config=PLOTLY_CONFIG)

        with t3:
            chart_header(
                f"{DISORDER_COLS[sel_disorder]} by Age Group and Sex",
                "Comparing how reported diagnoses are distributed across youth, working-age adults, and older adults.",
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
                labels={"age_group": "Age Group", sel_disorder: "Reported Episodes", "sex_label": ""},
            )
            st.plotly_chart(clean_chart(fig_demo, 390, show_legend=True), width="stretch", config=PLOTLY_CONFIG)

        with t4:
            chart_header(
                f"Clinical Patient Cohort Breakdown (n = {len(hc_df):,} patients)",
                "Counts of patients diagnosed with depression, schizophrenia, alcohol/drug conditions, or two or more together.",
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
                labels={"Group": "", "Patients": "Patients"},
            )
            st.plotly_chart(clean_chart(fig_hc, 380, show_legend=False), width="stretch", config=PLOTLY_CONFIG)

# =====================================================================
# PAGE 2: TREATMENT ACCESSIBILITY
# =====================================================================
elif section == "Treatment Accessibility":
    st.sidebar.caption("Filters")
    svc_yr = st.sidebar.slider("Facility Years", min_yr, max_yr, (max(min_yr, 2019), max_yr))
    util_types = sorted(drug_state["utilization_type"].unique())
    sel_util = st.sidebar.multiselect(
        "Medicaid Program",
        util_types,
        default=util_types,
        help="FFSU: Fee-for-Service (state pays pharmacies directly). MCOU: Managed Care health plans.",
    )
    quarters = sorted([int(q) for q in drug_state["quarter"].unique()])
    sel_q = st.sidebar.multiselect("2025 Quarters", quarters, default=quarters)

    st.markdown('<h1 class="page-title">Treatment Accessibility</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Care facility availability, psychiatric service settings, and 2025 Medicaid medication coverage.</div>',
        unsafe_allow_html=True,
    )

    info_window(
        "Overview",
        "Compare where patients receive behavioral health support?from local community outpatient clinics to "
        "inpatient psychiatric hospitals?alongside 2025 Medicaid prescription volume across states.",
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
        metric_window("Community Clinic Clients", f"{cmp_total:,}", "Outpatient local care")
    with c2:
        metric_window("Inpatient & Residential", f"{inp_total:,}", "Hospital & residential stays")
    with c3:
        metric_window("2025 Prescriptions Filled", f"{rx_total:,}", "Medicaid covered claims")
    with c4:
        metric_window("Total Medication Funding", f"${reimb_total:,.0f}", "2025 Medicaid reimbursement")

    at1, at2, at3 = st.tabs(["Care Settings & Service Types", "State Medication Coverage", "Medicaid Program Split"])

    with at1:
        chart_header(
            f"Clients Served by Care Setting ({svc_yr[0]}-{svc_yr[1]})",
            "Outpatient community programs handle the vast majority of care, while hospitals serve acute inpatient needs.",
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
            labels={"Clients": "Clients Served", "Setting": ""},
        )
        st.plotly_chart(clean_chart(fig_svc, 380, show_legend=False), width="stretch", config=PLOTLY_CONFIG)

    with at2:
        chart_header(
            "2025 Medicaid Prescription Volume by State",
            "Hover over any state to inspect total reimbursement funding and the number of distinct medications covered.",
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
            labels={"prescriptions": "Prescriptions"},
        )
        st.plotly_chart(clean_map(fig_dmap), width="stretch", config=PLOTLY_CONFIG)

    with at3:
        chart_header(
            "Quarterly Prescriptions by Medicaid Program (2025)",
            "Comparing direct state Fee-for-Service (FFSU) claims against Managed Care Organization (MCOU) plans.",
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
            labels={"Quarter": "Quarter", "prescriptions": "Prescriptions Filled", "utilization_type": ""},
        )
        st.plotly_chart(clean_chart(fig_q, 370, show_legend=True), width="stretch", config=PLOTLY_CONFIG)

# =====================================================================
# PAGE 3: RESOURCE EXPLORER (POWERED BY SQL IN THE BACKGROUND)
# =====================================================================
elif section == "Resource Explorer":
    st.sidebar.caption("Explorer Tip")
    st.sidebar.markdown("Search by generic or brand name, filter by state or quarter, and download custom CSV tables.")

    st.markdown('<h1 class="page-title">Resource Explorer</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Search and compare 2025 Medicaid covered medications, prescription volumes, and state funding.</div>',
        unsafe_allow_html=True,
    )

    info_window(
        "How to use Resource Explorer",
        "Type part of a medication name (such as FLUOXETINE, SERTRALINE, or TRAZODONE) or pick a state to filter "
        "dispensed prescriptions and Medicaid reimbursement totals.",
    )

    @fragment
    def render_resource_explorer():
        f1, f2, f3 = st.columns([2, 1, 1])
        term = f1.text_input("Medication Name", placeholder="e.g. FLUOXETINE, SERTRALINE, QUETIAPINE")
        states_list = ["All States"] + sorted([s for s in drug_explorer["state"].unique() if s != "Unknown"])
        st_choice = f2.selectbox("State", states_list)
        q_choice = f3.selectbox("2025 Quarter", ["All Quarters", 1, 2, 3, 4])

        clauses = ["1=1"]
        params = []
        if term.strip():
            clauses.append("UPPER(product_name) LIKE ?")
            params.append(f"%{term.strip().upper()}%")
        if st_choice != "All States":
            clauses.append("state = ?")
            params.append(st_choice)
        if q_choice != "All Quarters":
            clauses.append("quarter = ?")
            params.append(int(q_choice))

        where_sql = " AND ".join(clauses)
        conn = get_cached_sqlite()

        top10 = pd.read_sql_query(
            f"""
            SELECT product_name, SUM(prescriptions) AS prescriptions
            FROM drug_explorer
            WHERE {where_sql}
            GROUP BY product_name
            ORDER BY prescriptions DESC
            LIMIT 10
            """,
            conn,
            params=params,
        )

        rows_df = pd.read_sql_query(
            f"""
            SELECT state AS State,
                   quarter AS Quarter,
                   product_name AS Medication,
                   utilization_type AS Program,
                   prescriptions AS Prescriptions,
                   ROUND(total_reimbursed, 2) AS Total_Reimbursed_USD
            FROM drug_explorer
            WHERE {where_sql}
            ORDER BY prescriptions DESC
            LIMIT 1000
            """,
            conn,
            params=params,
        )

        if not top10.empty:
            chart_header(
                "Top 10 Matching Medications by Prescription Volume",
                "Ranked across your currently selected state and quarter filters.",
            )
            fig_top = px.bar(
                top10.sort_values("prescriptions", ascending=True),
                x="prescriptions",
                y="product_name",
                orientation="h",
                color_discrete_sequence=["#C3B1E1"],
                labels={"product_name": "", "prescriptions": "Prescriptions Filled"},
            )
            st.plotly_chart(clean_chart(fig_top, 330, show_legend=False), width="stretch", config=PLOTLY_CONFIG)

        st.caption(f"Showing top {min(len(rows_df), 200):,} matching records")
        st.dataframe(rows_df.head(200), width="stretch")

        st.download_button(
            "Download Filtered Results (CSV)",
            data=rows_df.to_csv(index=False).encode("utf-8"),
            file_name="rehabix_medications.csv",
            mime="text/csv",
        )

    render_resource_explorer()

# =====================================================================
# PAGE 4: DATA-QUALITY REPORT (REQUIRED DELIVERABLE, PLAIN-ENGLISH)
# =====================================================================
elif section == "Data-Quality Report":
    friendly_map = {DATASET_LABELS.get(k, k): k for k in dq_columns["table_name"].unique()}
    st.sidebar.caption("Dataset Selection")
    chosen_label = st.sidebar.selectbox("Dataset to Inspect", list(friendly_map.keys()))
    sel_tbl = friendly_map[chosen_label]

    st.markdown('<h1 class="page-title">Data-Quality & Reliability Report</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-sub">Transparency on dataset completeness, duplicate checks, and patient privacy protections.</div>',
        unsafe_allow_html=True,
    )

    info_window(
        "Why this page matters",
        "Responsible healthcare reporting means showing both what the data covers and where gaps exist. "
        "This page summarizes completeness across all 69.2 million records and explains how small prescription "
        "counts are masked to protect patient privacy.",
    )

    total_rows = int(dq_tables["row_count"].sum())
    total_dups = int(dq_tables["duplicate_rows"].sum())
    supp_pct = (
        drug_state["suppressed_records"].sum() / drug_state["records"].sum() * 100
        if drug_state["records"].sum()
        else 0.0
    )

    d1, d2, d3, d4 = st.columns(4)
    with d1:
        metric_window("Total Verified Records", f"{total_rows:,}", "Combined across all datasets")
    with d2:
        metric_window("Datasets Audited", f"{len(dq_tables)}", "Mental health, Medicaid & clinical")
    with d3:
        metric_window("Duplicate Records", f"{total_dups:,}", "Checked across unique record keys")
    with d4:
        metric_window("Privacy-Masked Claims", f"{supp_pct:.1f}%", "Low-count cells hidden for HIPAA")

    dt1, dt2 = st.tabs(["Field Completeness", "Dataset Summary & Privacy Notes"])

    with dt1:
        chart_header(
            f"Unreported or Missing Values by Field: {chosen_label}",
            "In public health records, unreported survey items (coded -9) occur when a clinic or patient omits an optional question.",
        )
        tbl_cols = dq_columns[dq_columns["table_name"] == sel_tbl].sort_values("missing_pct", ascending=False)
        fig_dq = px.bar(
            tbl_cols,
            x="column_name",
            y="missing_pct",
            text_auto=".1f",
            color_discrete_sequence=["#F6BD92"],
            labels={"column_name": "Field Name", "missing_pct": "Unreported / Missing (%)"},
        )
        st.plotly_chart(clean_chart(fig_dq, 370, show_legend=False), width="stretch", config=PLOTLY_CONFIG)

    with dt2:
        info_window(
            "Patient Privacy & Responsible Data Note",
            "Federal Medicaid rules suppress prescription counts whenever a medication is filled only a handful of times "
            "in a state so individual patients cannot be identified. Rather than filling those cells with guessed numbers, "
            "REHABIX preserves suppressed entries at zero and reports the exact masking rate above.",
        )
        clean_inventory = dq_tables.copy()
        clean_inventory["Dataset"] = clean_inventory["table_name"].map(lambda x: DATASET_LABELS.get(x, x))
        clean_inventory = clean_inventory[["Dataset", "row_count", "column_count", "duplicate_rows"]].rename(
            columns={
                "row_count": "Total Records",
                "column_count": "Fields",
                "duplicate_rows": "Duplicates Found",
            }
        )
        st.dataframe(clean_inventory, width="stretch")
