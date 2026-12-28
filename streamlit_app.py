import io
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Occupant Safety Analysis",
    page_icon="🚗",
    layout="wide",
)

st.title("Occupant Safety Analysis")
st.write(
    "An analysis of occupant survival, injury levels, "
    "protection systems and vehicle power."
)

# ==========================================
# 2. LOAD & CLEAN DATASET (OPTION 1)
# ==========================================

DATA_PATH = Path(__file__).resolve().parent / "Car_Accident_Data_Cleaned.csv"

NUMERIC_COLS = [
    "Head Injury Level",
    "Year",
    "Chest",
    "Left Leg",
    "Right Leg",
    "Power/Watt",
]

CATEGORICAL_COLS = [
    "Dead / Alive",
    "Made By",
    "Model",
    "Driver or Passenger",
    "Protection",
    "Size of Car",
]


@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    # Read with utf-8-sig to strip BOM, then remove outer row-wrapping quotes
    with open(path, "r", encoding="utf-8-sig") as f:
        cleaned_lines = []
        for line in f:
            s = line.strip()
            if not s:
                continue
            if len(s) >= 2 and s.startswith('"') and s.endswith('"'):
                s = s[1:-1]
            cleaned_lines.append(s)

    df = pd.read_csv(io.StringIO("\n".join(cleaned_lines)))
    df.columns = df.columns.str.strip()

    # Guard numeric conversion so missing columns warn instead of raising KeyError
    missing_numeric = [col for col in NUMERIC_COLS if col not in df.columns]
    if missing_numeric:
        st.warning(f"Missing numeric columns skipped: {', '.join(missing_numeric)}")

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    return df


try:
    df = load_data(DATA_PATH)
except FileNotFoundError:
    st.error(
        "Dataset not found. Please check that "
        "Car_Accident_Data_Cleaned.csv is in the same "
        "folder as streamlit_app.py."
    )
    st.stop()
except Exception as exc:
    st.error(f"Failed to load dataset: {exc}")
    st.stop()

# ==========================================
# 3. SIDEBAR FILTERS
# ==========================================

st.sidebar.header("Filters")

filtered_df = df.copy()

if "Dead / Alive" in filtered_df.columns:
    outcomes = sorted(filtered_df["Dead / Alive"].dropna().unique().tolist())
    selected_outcomes = st.sidebar.multiselect("Survival Status", outcomes, default=outcomes)
    if selected_outcomes:
        filtered_df = filtered_df[filtered_df["Dead / Alive"].isin(selected_outcomes)]

if "Protection" in filtered_df.columns:
    protections = sorted(filtered_df["Protection"].dropna().unique().tolist())
    selected_protections = st.sidebar.multiselect(
        "Protection System", protections, default=protections
    )
    if selected_protections:
        filtered_df = filtered_df[filtered_df["Protection"].isin(selected_protections)]

if "Driver or Passenger" in filtered_df.columns:
    roles = sorted(filtered_df["Driver or Passenger"].dropna().unique().tolist())
    selected_roles = st.sidebar.multiselect("Occupant Role", roles, default=roles)
    if selected_roles:
        filtered_df = filtered_df[filtered_df["Driver or Passenger"].isin(selected_roles)]

if "Year" in filtered_df.columns and filtered_df["Year"].notna().any():
    min_year = int(filtered_df["Year"].min())
    max_year = int(filtered_df["Year"].max())
    if min_year < max_year:
        year_range = st.sidebar.slider("Model Year", min_year, max_year, (min_year, max_year))
        filtered_df = filtered_df[filtered_df["Year"].between(year_range[0], year_range[1])]

# ==========================================
# 4. KPI SUMMARY
# ==========================================

col1, col2, col3, col4 = st.columns(4)
col1.metric("Records", f"{len(filtered_df):,}")

if "Dead / Alive" in filtered_df.columns and len(filtered_df) > 0:
    alive_pct = (filtered_df["Dead / Alive"] == "Alive").mean() * 100
    col2.metric("Alive Rate", f"{alive_pct:.1f}%")
else:
    col2.metric("Alive Rate", "N/A")

if "Head Injury Level" in filtered_df.columns:
    col3.metric("Avg Head Injury", f"{filtered_df['Head Injury Level'].mean():.1f}")
else:
    col3.metric("Avg Head Injury", "N/A")

if "Power/Watt" in filtered_df.columns:
    col4.metric("Avg Power (Watt)", f"{filtered_df['Power/Watt'].mean():.0f}")
else:
    col4.metric("Avg Power (Watt)", "N/A")

st.divider()

# ==========================================
# 5. VISUALIZATIONS
# ==========================================

left_chart, right_chart = st.columns(2)

with left_chart:
    if {"Protection", "Dead / Alive"}.issubset(filtered_df.columns):
        fig_prot = px.histogram(
            filtered_df,
            x="Protection",
            color="Dead / Alive",
            barmode="group",
            title="Survival Status by Protection System",
        )
        st.plotly_chart(fig_prot, use_container_width=True)

with right_chart:
    if {"Size of Car", "Head Injury Level"}.issubset(filtered_df.columns):
        fig_box = px.box(
            filtered_df,
            x="Size of Car",
            y="Head Injury Level",
            color="Dead / Alive" if "Dead / Alive" in filtered_df.columns else None,
            title="Head Injury Level by Vehicle Size",
        )
        st.plotly_chart(fig_box, use_container_width=True)

if {"Power/Watt", "Chest"}.issubset(filtered_df.columns):
    fig_scatter = px.scatter(
        filtered_df,
        x="Power/Watt",
        y="Chest",
        color="Dead / Alive" if "Dead / Alive" in filtered_df.columns else None,
        hover_data=[c for c in ["Made By", "Model", "Year"] if c in filtered_df.columns],
        title="Chest Injury vs. Vehicle Power (Watt)",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

# ==========================================
# 6. DATA PREVIEW
# ==========================================

with st.expander("View Cleaned Dataset"):
    st.dataframe(filtered_df, use_container_width=True)
