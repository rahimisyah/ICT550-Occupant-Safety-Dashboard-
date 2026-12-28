
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import re

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Occupant Safety Analysis",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Occupant Safety Analysis Dashboard")
st.markdown(
    "Analysis of occupant survival, injury levels, "
    "vehicle protection systems and vehicle power."
)

# ==========================================
# 2. LOAD CLEANED DATASET
# ==========================================

FILE_PATH = Path("Car_Accident_Data_Cleaned.csv")

if not FILE_PATH.exists():
    st.error(
        "CSV file not found. Please check that "
        "Car_Accident_Data_Cleaned.csv is in your GitHub repository "
        "at the same level as streamlit_app.py."
    )
    st.stop()

@st.cache_data
def load_data():
    return pd.read_csv(FILE_PATH)

df = load_data()

# ==========================================
# 3. IDENTIFY DATASET COLUMNS
# ==========================================

def normalize_column(name):
    return re.sub(r"[^a-z0-9]", "", str(name).lower())

def find_column(possible_names):
    column_lookup = {
        normalize_column(col): col for col in df.columns
    }

    for name in possible_names:
        key = normalize_column(name)
        if key in column_lookup:
            return column_lookup[key]

    return None

alive_col = find_column(["Dead/Alive", "Dead Alive"])
head_col = find_column(["Head Injury Level", "Head"])
chest_col = find_column(["Chest"])
left_leg_col = find_column(["Left Leg"])
right_leg_col = find_column(["Right Leg"])
protection_col = find_column(["Protection"])
power_col = find_column(["Power/Watt", "Power Watt"])
maker_col = find_column(["Made By", "Manufacturer"])
model_col = find_column(["Model"])

required_columns = {
    "Dead/Alive": alive_col,
    "Head Injury Level": head_col,
    "Chest": chest_col,
    "Left Leg": left_leg_col,
    "Right Leg": right_leg_col,
    "Protection": protection_col,
    "Power/Watt": power_col
}

missing_columns = [
    name for name, column in required_columns.items()
    if column is None
]

if missing_columns:
    st.error(
        "Some expected columns were not found: "
        + ", ".join(missing_columns)
    )
    st.write("Actual CSV columns:", list(df.columns))
    st.stop()

# ==========================================
# 4. PREPARE DATA
# ==========================================

data = df.copy()

injury_columns = {
    "Head Injury": head_col,
    "Chest Injury": chest_col,
    "Left Leg Injury": left_leg_col,
    "Right Leg Injury": right_leg_col
}

for column in injury_columns.values():
    data[column] = pd.to_numeric(data[column], errors="coerce")

data[protection_col] = (
    data[protection_col]
    .fillna("Unknown")
    .astype(str)
    .str.strip()
)

data[alive_col] = (
    data[alive_col]
    .fillna("Unknown")
    .astype(str)
    .str.strip()
)

# Create a Power/Watt group.
power_numeric = pd.to_numeric(data[power_col], errors="coerce")

if power_numeric.notna().sum() > 0:
    median_power = power_numeric.median()

    data["Power Group"] = power_numeric.apply(
        lambda x: (
            "Low Power" if x <= median_power
            else "High Power"
        ) if pd.notna(x) else "Unknown"
    )
else:
    data["Power Group"] = (
        data[power_col]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
    )

# ==========================================
# 5. SIDEBAR FILTERS
# ==========================================

st.sidebar.header("Dashboard Filters")

protection_options = sorted(
    data[protection_col].dropna().unique().tolist()
)

selected_protection = st.sidebar.multiselect(
    "Protection System",
    options=protection_options,
    default=protection_options
)

power_options = sorted(
    data["Power Group"].dropna().unique().tolist()
)

selected_power = st.sidebar.multiselect(
    "Power Group",
    options=power_options,
    default=power_options
)

filtered_data = data[
    data[protection_col].isin(selected_protection)
    & data["Power Group"].isin(selected_power)
].copy()

# ==========================================
# 6. KEY PERFORMANCE INDICATORS
# ==========================================

st.subheader("Occupant Overview")

status = (
    filtered_data[alive_col]
    .str.lower()
    .str.strip()
)

alive_count = status.isin(["alive", "living"]).sum()
deceased_count = status.isin(
    ["dead", "deceased", "died"]
).sum()

total_records = len(filtered_data)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", total_records)
col2.metric("Alive", int(alive_count))
col3.metric("Deceased", int(deceased_count))
col4.metric(
    "Unknown Status",
    int(total_records - alive_count - deceased_count)
)

st.divider()

# ==========================================
# 7. OCCUPANT SURVIVAL ANALYSIS
# ==========================================

st.subheader("1. Occupant Survival Analysis")

survival_data = (
    filtered_data[alive_col]
    .replace("", "Unknown")
    .fillna("Unknown")
    .value_counts()
    .reset_index()
)

survival_data.columns = ["Occupant Status", "Records"]

if not survival_data.empty:
    fig = px.pie(
        survival_data,
        names="Occupant Status",
        values="Records",
        hole=0.4,
        title="Distribution of Occupant Status"
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ==========================================
# 8. INJURY ANALYSIS
# ==========================================

st.subheader("2. Occupant Injury Analysis")

injury_data = filtered_data[
    list(injury_columns.values())
].copy()

injury_data.columns = list(injury_columns.keys())

injury_summary = injury_data.agg(
    ["count", "mean", "median", "min", "max"]
).T.reset_index()

injury_summary.columns = [
    "Body Area",
    "Available Records",
    "Average",
    "Median",
    "Minimum",
    "Maximum"
]

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Average Injury Measurement by Body Area**")

    average_data = injury_summary[
        ["Body Area", "Average"]
    ]

    fig = px.bar(
        average_data,
        x="Body Area",
        y="Average",
        title="Average Injury Measurement",
        labels={"Average": "Average Measurement"}
    )
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.markdown("**Injury Measurement Distribution**")

    long_injury = injury_data.melt(
        var_name="Body Area",
        value_name="Injury Measurement"
    ).dropna()

    fig = px.box(
        long_injury,
        x="Body Area",
        y="Injury Measurement",
        title="Injury Distribution by Body Area"
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown("**Injury Summary**")
st.dataframe(
    injury_summary.round(2),
    use_container_width=True,
    hide_index=True
)

st.divider()

# ==========================================
# 9. PROTECTION SYSTEM ANALYSIS
# ==========================================

st.subheader("3. Vehicle Protection System Analysis")

protection_summary = (
    filtered_data.groupby(protection_col)
    .agg(
        Records=(alive_col, "size"),
        Average_Head_Injury=(head_col, "mean"),
        Median_Head_Injury=(head_col, "median")
    )
    .reset_index()
)

col1, col2 = st.columns(2)

with col1:
    fig = px.bar(
        protection_summary,
        x=protection_col,
        y="Records",
        title="Records by Protection System",
        labels={protection_col: "Protection System"}
    )
    fig.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.bar(
        protection_summary,
        x=protection_col,
        y="Median_Head_Injury",
        title="Median Head Injury by Protection System",
        labels={
            protection_col: "Protection System",
            "Median_Head_Injury": "Median Head Injury"
        }
    )
    fig.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

st.dataframe(
    protection_summary.round(2),
    use_container_width=True,
    hide_index=True
)

st.divider()

# ==========================================
# 10. POWER GROUP ANALYSIS
# ==========================================

st.subheader("4. Power/Watt and Injury Analysis")

power_summary = (
    filtered_data.groupby("Power Group")
    .agg(
        Records=(alive_col, "size"),
        Median_Head_Injury=(head_col, "median"),
        Median_Chest_Injury=(chest_col, "median"),
        Median_Left_Leg_Injury=(left_leg_col, "median"),
        Median_Right_Leg_Injury=(right_leg_col, "median")
    )
    .reset_index()
)

power_long = power_summary.melt(
    id_vars=["Power Group"],
    value_vars=[
        "Median_Head_Injury",
        "Median_Chest_Injury",
        "Median_Left_Leg_Injury",
        "Median_Right_Leg_Injury"
    ],
    var_name="Body Area",
    value_name="Median Injury"
)

power_long["Body Area"] = (
    power_long["Body Area"]
    .str.replace("Median_", "", regex=False)
    .str.replace("_Injury", "", regex=False)
)

fig = px.bar(
    power_long,
    x="Body Area",
    y="Median Injury",
    color="Power Group",
    barmode="group",
    title="Median Injury Measurement by Power Group"
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("**Power/Watt Summary**")
st.dataframe(
    power_summary.round(2),
    use_container_width=True,
    hide_index=True
)

st.divider()

# ==========================================
# 11. KEY FINDINGS
# ==========================================

st.subheader("5. Key Findings")

st.markdown(
    """
    This section summarises the results based on the selected filters.
    """
)

if not protection_summary.empty:
    valid_protection = protection_summary.dropna(
        subset=["Median_Head_Injury"]
    )

    if not valid_protection.empty:
        lowest = valid_protection.loc[
            valid_protection["Median_Head_Injury"].idxmin()
        ]

        highest = valid_protection.loc[
            valid_protection["Median_Head_Injury"].idxmax()
        ]

        st.write(
            f"- **Lowest median head injury:** "
            f"{lowest[protection_col]} "
            f"({lowest['Median_Head_Injury']:.2f})."
        )

        st.write(
            f"- **Highest median head injury:** "
            f"{highest[protection_col]} "
            f"({highest['Median_Head_Injury']:.2f})."
        )

if not power_summary.empty:
    st.write(
        "- The Power/Watt comparison shows how median injury "
        "measurements differ between the available power groups."
    )

st.info(
    "Note: These findings describe the available dataset. "
    "They do not establish that a particular protection system "
    "or vehicle power level causes a specific injury outcome."
)

# ==========================================
# 12. DATASET PREVIEW
# ==========================================

with st.expander("View Filtered Dataset"):
    st.dataframe(
        filtered_data,
        use_container_width=True
    )

st.caption(
    "ICT550 Group Project | Occupant Safety Analysis"
)
