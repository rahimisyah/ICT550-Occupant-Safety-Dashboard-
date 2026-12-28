
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Occupant Safety Analysis",
    page_icon="🚗",
    layout="wide"
)

st.title("Occupant Safety Analysis")
st.write(
    "An analysis of occupant survival, injury levels, "
    "protection systems and vehicle power."
)

# ==========================================
# 2. LOAD CLEANED DATASET
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv("Car_Accident_Data_Cleaned.csv")

try:
    df = load_data()
except FileNotFoundError:
    st.error(
        "Dataset not found. Please check that "
        "Car_Accident_Data_Cleaned.csv is in the same "
        "GitHub folder as streamlit_app.py."
    )
    st.stop()

# ==========================================
# 3. PREPARE DATA
# ==========================================

# Convert injury columns into numeric values
injury_columns = [
    "Head Injury Level",
    "Chest",
    "Left Leg",
    "Right Leg"
]

for col in injury_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["Protection"] = (
    df["Protection"].fillna("Unknown").astype(str).str.strip()
)

df["Dead/Alive"] = (
    df["Dead/Alive"].fillna("Unknown").astype(str).str.strip()
)

# Convert Power/Watt into numeric values
df["Power/Watt"] = pd.to_numeric(
    df["Power/Watt"], errors="coerce"
)

# ==========================================
# 4. OCCUPANT OVERVIEW
# ==========================================

st.header("1. Occupant Overview")

total_records = len(df)

status = df["Dead/Alive"].str.lower()

alive = status.isin(["alive", "living"]).sum()
deceased = status.isin(["dead", "deceased", "died"]).sum()
unknown = total_records - alive - deceased

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", total_records)
col2.metric("Alive", int(alive))
col3.metric("Deceased", int(deceased))
col4.metric("Unknown", int(unknown))

# Survival chart
survival = df["Dead/Alive"].value_counts().reset_index()
survival.columns = ["Status", "Records"]

fig = px.pie(
    survival,
    names="Status",
    values="Records",
    hole=0.4,
    title="Occupant Survival Distribution"
)

st.plotly_chart(fig, use_container_width=True)

st.divider()

# ==========================================
# 5. INJURY ANALYSIS
# ==========================================

st.header("2. Occupant Injury Analysis")

injury_summary = df[injury_columns].agg(
    ["count", "mean", "median", "min", "max"]
).T.reset_index()

injury_summary.columns = [
    "Body Area",
    "Records",
    "Average",
    "Median",
    "Minimum",
    "Maximum"
]

# Average injury comparison
average_data = injury_summary[["Body Area", "Average"]]

fig = px.bar(
    average_data,
    x="Body Area",
    y="Average",
    title="Average Injury Measurement by Body Area"
)

st.plotly_chart(fig, use_container_width=True)

# Injury distribution
injury_long = df[injury_columns].melt(
    var_name="Body Area",
    value_name="Injury Measurement"
).dropna()

fig = px.box(
    injury_long,
    x="Body Area",
    y="Injury Measurement",
    title="Injury Measurement Distribution"
)

st.plotly_chart(fig, use_container_width=True)

st.subheader("Injury Summary")
st.dataframe(
    injury_summary.round(2),
    use_container_width=True,
    hide_index=True
)

st.divider()

# ==========================================
# 6. PROTECTION SYSTEM ANALYSIS
# ==========================================

st.header("3. Protection System Analysis")

protection_summary = df.groupby("Protection").agg(
    Records=("Dead/Alive", "count"),
    Average_Head_Injury=("Head Injury Level", "mean"),
    Median_Head_Injury=("Head Injury Level", "median")
).reset_index()

col1, col2 = st.columns(2)

with col1:
    fig = px.bar(
        protection_summary,
        x="Protection",
        y="Records",
        title="Occupant Records by Protection System"
    )
    fig.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    fig = px.bar(
        protection_summary,
        x="Protection",
        y="Median_Head_Injury",
        title="Median Head Injury by Protection System"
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
# 7. POWER/WATT ANALYSIS
# ==========================================

st.header("4. Power/Watt and Head Injury Analysis")

valid_power = df.dropna(
    subset=["Power/Watt", "Head Injury Level"]
).copy()

if not valid_power.empty:

    median_power = valid_power["Power/Watt"].median()

    valid_power["Power Group"] = valid_power["Power/Watt"].apply(
        lambda x: "Low Power" if x <= median_power else "High Power"
    )

    power_summary = valid_power.groupby(
        ["Power Group", "Protection"]
    ).agg(
        Records=("Head Injury Level", "count"),
        Median_Head_Injury=("Head Injury Level", "median")
    ).reset_index()

    fig = px.bar(
        power_summary,
        x="Protection",
        y="Median_Head_Injury",
        color="Power Group",
        barmode="group",
        title="Median Head Injury by Power Group and Protection System"
    )

    fig.update_layout(xaxis_tickangle=-30)

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        power_summary.round(2),
        use_container_width=True,
        hide_index=True
    )

else:
    st.warning("No valid Power/Watt and Head Injury records available.")

st.divider()

# ==========================================
# 8. KEY FINDINGS
# ==========================================

st.header("5. Key Findings")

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
            f"**Lowest median head injury:** "
            f"{lowest['Protection']} "
            f"({lowest['Median_Head_Injury']:.2f})"
        )

        st.write(
            f"**Highest median head injury:** "
            f"{highest['Protection']} "
            f"({highest['Median_Head_Injury']:.2f})"
        )

st.info(
    "These findings describe patterns in the available dataset. "
    "They do not establish a direct causal relationship between "
    "protection systems, vehicle power and occupant injuries."
)

# ==========================================
# 9. FOOTER
# ==========================================

st.caption("ICT550 Group Project | Occupant Safety Analysis")
