
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Road Accident & Vehicle Safety Analytics",
    page_icon="🚗",
    layout="wide"
)

st.title("🚗 Road Accident & Vehicle Safety Analytics")
st.markdown(
    "An interactive dashboard analysing accident severity, "
    "vehicle characteristics and occupant safety."
)

st.markdown("---")

# =====================================================
# 2. LOAD DATASETS
# =====================================================

DATA_FOLDER = Path("data")

@st.cache_data
def load_data():
    accidents = pd.read_csv(DATA_FOLDER / "accidents.csv")
    vehicles = pd.read_csv(DATA_FOLDER / "vehicles.csv")
    occupant = pd.read_csv(DATA_FOLDER / "Car_Accident_Data.csv")

    return accidents, vehicles, occupant


try:
    accidents, vehicles, occupant = load_data()

except FileNotFoundError:
    st.error(
        "Dataset files are missing. Please upload all three CSV files "
        "inside a folder named 'data' in your GitHub repository."
    )
    st.stop()

# =====================================================
# 3. DATA PREPARATION
# =====================================================

# Standardise column names by removing extra spaces
accidents.columns = accidents.columns.str.strip()
vehicles.columns = vehicles.columns.str.strip()
occupant.columns = occupant.columns.str.strip()

# Convert dates
accidents["Date"] = pd.to_datetime(
    accidents["Date"], errors="coerce", dayfirst=True
)

vehicles["Registration_Date"] = pd.to_datetime(
    vehicles["Registration_Date"], errors="coerce", dayfirst=True
)

# Merge accident and vehicle datasets using Vehicle_ID
merged = accidents.merge(
    vehicles,
    on="Vehicle_ID",
    how="left",
    indicator=True
)

matched_count = (merged["_merge"] == "both").sum()
unmatched_count = (merged["_merge"] == "left_only").sum()

# =====================================================
# 4. SIDEBAR
# =====================================================

st.sidebar.title("Dashboard Navigation")

section = st.sidebar.radio(
    "Choose Analysis Section",
    [
        "Overview",
        "Accident Analysis",
        "Vehicle Analysis",
        "Occupant Safety Analysis",
        "Key Findings"
    ]
)

st.sidebar.markdown("---")
st.sidebar.caption("ICT550 Group Project")
st.sidebar.caption("Road Accident & Vehicle Safety Analytics")

# =====================================================
# 5. OVERVIEW
# =====================================================

if section == "Overview":

    st.header("Project Overview")

    st.write(
        "This dashboard combines three datasets to explore "
        "road accident severity, vehicle characteristics and "
        "occupant safety outcomes."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Accidents", f"{len(accidents):,}")
    col2.metric("Total Vehicles", f"{len(vehicles):,}")
    col3.metric("Matched Accidents", f"{matched_count:,}")
    col4.metric("Occupant Records", f"{len(occupant):,}")

    st.markdown("---")

    st.subheader("Dataset Summary")

    summary = pd.DataFrame({
        "Dataset": [
            "D1 - Accidents",
            "D2 - Vehicles",
            "D3 - Car Accident Data"
        ],
        "Records": [
            len(accidents),
            len(vehicles),
            len(occupant)
        ],
        "Purpose": [
            "Accident severity, crash types and timing",
            "Vehicle models and owner demographics",
            "Occupant injuries and protection systems"
        ]
    })

    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.subheader("Accident and Vehicle Relationship")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Matched Accident Records",
            f"{matched_count:,}"
        )

    with col2:
        st.metric(
            "Unmatched Accident Records",
            f"{unmatched_count:,}"
        )

    st.info(
        "D1 and D2 are connected using Vehicle_ID. "
        "D3 has no shared identifier, so occupant safety "
        "is analysed separately."
    )

    st.markdown("---")
    st.subheader("Dashboard Structure")

    st.write("""
    - **Accident Analysis:** Severity, crash types and accident trends.
    - **Vehicle Analysis:** Vehicle models, owner age and gender.
    - **Occupant Safety:** Survival, injuries and protection systems.
    """)

# =====================================================
# 6. ACCIDENT ANALYSIS
# =====================================================

elif section == "Accident Analysis":

    st.header("Accident Analysis")

    st.write(
        "Explore accident severity, crash descriptions "
        "and accident occurrence patterns."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Accidents by Severity")

        severity_data = accidents["Severity"].value_counts().reset_index()
        severity_data.columns = ["Severity", "Count"]

        fig = px.pie(
            severity_data,
            names="Severity",
            values="Count",
            hole=0.4,
            title="Accident Severity Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Accidents by Crash Type")

        crash_data = accidents["Description"].fillna("Unknown")
        crash_data = crash_data.value_counts().reset_index()
        crash_data.columns = ["Crash Type", "Count"]

        fig = px.bar(
            crash_data,
            x="Crash Type",
            y="Count",
            title="Crash Type Distribution",
            color="Crash Type"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Accidents Over Time")

    monthly = (
        accidents.dropna(subset=["Date"])
        .set_index("Date")
        .resample("ME")
        .size()
        .reset_index(name="Accidents")
    )

    if not monthly.empty:
        fig = px.line(
            monthly,
            x="Date",
            y="Accidents",
            markers=True,
            title="Monthly Accident Records"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No valid accident dates are available.")

    st.subheader("Accidents by Hour")

    accident_hours = pd.to_datetime(
        accidents["Time"], errors="coerce"
    ).dt.hour

    hourly = accident_hours.value_counts().sort_index().reset_index()
    hourly.columns = ["Hour", "Accidents"]

    fig = px.bar(
        hourly,
        x="Hour",
        y="Accidents",
        title="Accident Distribution by Hour"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "The report found no statistically significant difference "
        "in accident occurrence by hour, weekday or month."
    )

# =====================================================
# 7. VEHICLE ANALYSIS
# =====================================================

elif section == "Vehicle Analysis":

    st.header("Vehicle Analysis")

    st.write(
        "Explore vehicle models, owner demographics "
        "and vehicle registration patterns."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Vehicle Models")

        model_data = vehicles["Vehicle_Model"].value_counts().reset_index()
        model_data.columns = ["Vehicle Model", "Count"]

        fig = px.bar(
            model_data,
            x="Vehicle Model",
            y="Count",
            color="Vehicle Model",
            title="Vehicle Model Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Owner Age Groups")

        age_data = vehicles["Owner_Age"].value_counts().reset_index()
        age_data.columns = ["Age Group", "Count"]

        fig = px.pie(
            age_data,
            names="Age Group",
            values="Count",
            hole=0.4,
            title="Vehicle Owners by Age Group"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Owner Gender")

        gender_data = (
            vehicles["Owner_Gender"]
            .fillna("UNREPORTED")
            .replace("", "UNREPORTED")
            .value_counts()
            .reset_index()
        )

        gender_data.columns = ["Gender", "Count"]

        fig = px.bar(
            gender_data,
            x="Gender",
            y="Count",
            color="Gender",
            title="Vehicle Owners by Gender"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Vehicle Registration Trend")

        registration = vehicles.dropna(
            subset=["Registration_Date"]
        ).copy()

        # Exclude the known placeholder date in the report
        registration = registration[
            registration["Registration_Date"] != "2015-12-14"
        ]

        registration["Month"] = (
            registration["Registration_Date"].dt.to_period("M").astype(str)
        )

        registration_data = (
            registration.groupby("Month")
            .size()
            .reset_index(name="Registrations")
        )

        if not registration_data.empty:
            fig = px.line(
                registration_data,
                x="Month",
                y="Registrations",
                markers=True,
                title="Monthly Vehicle Registrations"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No valid registration dates are available.")

    st.caption(
        "The report found no meaningful relationship between "
        "vehicle model, owner age and owner gender."
    )

# =====================================================
# 8. OCCUPANT SAFETY ANALYSIS
# =====================================================

elif section == "Occupant Safety Analysis":

    st.header("Occupant Safety Analysis")

    st.write(
        "Explore occupant survival outcomes, injury measurements "
        "and vehicle protection systems."
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Survival Outcomes")

        survival = occupant["Dead/Alive"].value_counts().reset_index()
        survival.columns = ["Outcome", "Count"]

        fig = px.pie(
            survival,
            names="Outcome",
            values="Count",
            hole=0.4,
            title="Occupant Survival Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Protection Systems")

        protection = occupant["Protection"].value_counts().reset_index()
        protection.columns = ["Protection", "Count"]

        fig = px.bar(
            protection,
            x="Protection",
            y="Count",
            color="Protection",
            title="Occupant Protection Types"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.subheader("Head Injury by Protection Type")

    if "Head Injury Level" in occupant.columns:

        head_data = occupant.dropna(
            subset=["Head Injury Level", "Protection"]
        )

        fig = px.box(
            head_data,
            x="Protection",
            y="Head Injury Level",
            color="Protection",
            title="Head Injury Measurement Across Protection Types"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Power/Watt and Head Injury")

    if "Power/Watt" in occupant.columns:

        power_data = occupant.copy()

        power_data["Power/Watt"] = pd.to_numeric(
            power_data["Power/Watt"], errors="coerce"
        )

        power_data = power_data.dropna(
            subset=["Power/Watt", "Head Injury Level"]
        )

        if not power_data.empty:
            median_power = power_data["Power/Watt"].median()

            power_data["Power Group"] = power_data[
                "Power/Watt"
            ].apply(
                lambda x: "High" if x > median_power else "Low"
            )

            fig = px.box(
                power_data,
                x="Power Group",
                y="Head Injury Level",
                color="Power Group",
                title="Head Injury by Power/Watt Group"
            )

            st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning(
            "The Power/Watt column was not found. "
            "Please check the exact column name in your CSV."
        )

    st.info(
        "The report observed higher median head injury measurements "
        "for the high Power/Watt manual-belt group than the low group. "
        "It recommended further investigation."
    )

# =====================================================
# 9. KEY FINDINGS
# =====================================================

elif section == "Key Findings":

    st.header("Key Findings from the Report")

    st.subheader("1. Accident Analysis")

    st.write("""
    - No significant difference was found in accident severity
      by hour, weekday or month.
    - Weekend and weekday severity showed a statistically
      significant but very small difference.
    - No significant relationship was found between severity
      and vehicle model or owner age.
    """)

    st.markdown("---")

    st.subheader("2. Vehicle Analysis")

    st.write("""
    - Monthly vehicle registrations remained steady at
      approximately 316 vehicles.
    - No significant registration trend or seasonality was found.
    - Vehicle model, owner age and gender showed no meaningful
      relationships in the report.
    """)

    st.markdown("---")

    st.subheader("3. Occupant Safety Analysis")

    st.write("""
    - Manual-belt records showed a higher median head injury
      measurement in the high Power/Watt group (1,026)
      compared with the low group (884).
    - In the high Power/Watt group, 47.95% of manual-belt records
      exceeded the report's high head-injury threshold, compared
      with 8% for driver airbags.
    - Further investigation of high Power/Watt vehicles with
      manual belts was recommended.
    """)

    st.markdown("---")

    st.subheader("Project Limitations")

    st.warning("""
    - D1 and D2 are synthetic datasets; their findings are not
      evidence of actual road accident patterns.
    - 3,018 accident records (20.1%) do not match a vehicle record.
    - D3 has no shared ID and is analysed separately.
    - D3 covers older vehicle model years (1987–1991).
    - The datasets do not include important factors such as
      driver behaviour, weather and road conditions.
    """)

# =====================================================
# 10. FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "ICT550 Group Project | Road Accident Severity and Vehicle Safety Analytics"
)

