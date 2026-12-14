import pandas as pd
import plotly.express as px
import streamlit as st

DATA_PATH = "hypertension_cleaned.csv"

# Natural order for categories, so charts read Low -> High instead of A -> Z
ORDERS = {
    "Age_Band": ["Under 30", "30-44", "45-59", "60+"],
    "BMI_Group": ["Underweight", "Normal", "Overweight", "Obese"],
    "Salt_Intake": ["Low", "Normal", "High", "Very High"],
    "Physical_Activity": ["Sedentary", "Light", "Moderate", "Active"],
    "Alcohol_Consumption": ["Not recorded", "Occasional", "Moderate", "Heavy"],
    "Stress_Level": ["Low", "Moderate", "High", "Very High"],
    "Smoking_Status": ["Never", "Former", "Current"],
    "Glucose_Band": ["Normal", "Prediabetes", "Diabetes range"],
    "Family_History_HTN": ["No", "Yes"],
    "Gender": ["Female", "Male"],
    "Risk_Count_Group": ["0", "1", "2", "3", "4+"],
}

# Plain-English names for the dropdowns (clinical staff are not data scientists)
FACTOR_LABELS = {
    "Age_Band": "Age band",
    "Gender": "Sex",
    "BMI_Group": "BMI group",
    "Salt_Intake": "Salt intake",
    "Physical_Activity": "Physical activity",
    "Alcohol_Consumption": "Alcohol consumption",
    "Smoking_Status": "Smoking status",
    "Stress_Level": "Stress level",
    "Family_History_HTN": "Family history of hypertension",
    "Glucose_Band": "Fasting glucose band",
    "Risk_Count_Group": "Number of unhealthy habits",
}

MEASURE_LABELS = {
    "Age": "Age (years)",
    "BMI": "BMI (kg/m²)",
    "Waist_Circumference_cm": "Waist circumference (cm)",
    "Fasting_Glucose_mg_dL": "Fasting glucose (mg/dL)",
    "Cholesterol_mg_dL": "Total cholesterol (mg/dL)",
    "Creatinine_mg_dL": "Creatinine (mg/dL)",
    "Sleep_Hours": "Sleep (hours/night)",
}

MIN_GROUP_SIZE = 30  # groups smaller than this are flagged as unreliable


# ---------------------------------------------------------------- data ----
@st.cache_data
def load_data(path):
    """Load the cleaned dataset produced by the notebook and add display columns."""
    data = pd.read_csv(path)
    data["Risk_Count_Group"] = (
        data["Lifestyle_Risk_Count"].clip(upper=4).astype(str).replace("4", "4+")
    )
    return data


def apply_filters(data, sexes, age_bands, family_history):
    """Return only the patients matching the sidebar filters."""
    mask = (
        data["Gender"].isin(sexes)
        & data["Age_Band"].isin(age_bands)
        & data["Family_History_HTN"].isin(family_history)
    )
    return data[mask]


def htn_rate_table(data, col):
    """Hypertension rate (%) and patient count for each group of a column."""
    table = data.groupby(col, observed=True)["HTN_Flag"].agg(["mean", "count"])
    table["HTN rate (%)"] = (table["mean"] * 100).round(1)
    table = table.drop(columns="mean").rename(columns={"count": "Patients"})
    if col in ORDERS:
        table = table.reindex([g for g in ORDERS[col] if g in table.index])
    return table.reset_index()


# ---------------------------------------------------------- page setup ----
st.set_page_config(page_title="Hypertension Analysis", layout="wide")

st.title("Hypertension Analysis")
st.caption(
    "An educational tool for practice staff to explore hypertension patterns "
    "in our patient population (5,000 anonymised records)."
)
st.warning(
    "**Not a diagnostic tool.** It shows patterns across groups of patients and "
    "must not be used to diagnose or predict hypertension in an individual patient.",
    icon="⚠️",
)

df = load_data(DATA_PATH)

# Sidebar filters apply to every chart
st.sidebar.header("Filter patients")
sexes = st.sidebar.multiselect("Sex", ORDERS["Gender"], default=ORDERS["Gender"])
age_bands = st.sidebar.multiselect("Age band", ORDERS["Age_Band"], default=ORDERS["Age_Band"])
family_history = st.sidebar.multiselect(
    "Family history of hypertension", ["No", "Yes"], default=["No", "Yes"]
)
filtered = apply_filters(df, sexes, age_bands, family_history)

st.sidebar.markdown(f"**{len(filtered):,}** of {len(df):,} patients selected")
st.sidebar.info(
    "Hypertension in this dataset means systolic ≥130 or diastolic ≥80 mmHg "
    "(US ACC/AHA 2017). UK NICE uses ≥140/90."
)

if filtered.empty:
    st.error("No patients match these filters. Please widen your selection in the sidebar.")
    st.stop()

overview_tab, explore_tab, findings_tab = st.tabs(
    ["📋 Data Overview", "🔍 Explore Risk Factors", "💡 Key Findings"]
)

# ------------------------------------------------- section 1: overview ----
with overview_tab:
    st.header("What is our patient population like?")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Patients", f"{len(filtered):,}")
    c2.metric("Hypertension (130/80)", f"{filtered['HTN_Flag'].mean():.1%}")
    c3.metric("Hypertension (UK 140/90)", f"{filtered['HTN_UK_140_90'].mean():.1%}")
    c4.metric("Female / Male", f"{(filtered['Gender'] == 'Female').mean():.0%} / {(filtered['Gender'] == 'Male').mean():.0%}")
    

    #c5, c6, c7, c8 = st.columns(4)
    #c5.metric("Median age", f"{filtered['Age'].median():.0f} years")
    #c6.metric("Obese (BMI ≥30)", f"{(filtered['BMI'] >= 30).mean():.0%}")
    #c7.metric("Current smokers", f"{(filtered['Smoking_Status'] == 'Current').mean():.0%}")
    #c8.metric("Family history", f"{(filtered['Family_History_HTN'] == 'Yes').mean():.0%}")

    left, right = st.columns(2)
    with left:
        age_sex = (
            filtered.groupby(["Age_Band", "Gender"], observed=True)["HTN_Flag"].mean().mul(100).round(1).reset_index()
        )
        fig = px.line(
            age_sex, x="Age_Band", y="HTN_Flag", color="Gender", markers=True,
            category_orders={"Age_Band": ORDERS["Age_Band"]},
            labels={"Age_Band": "Age band", "HTN_Flag": "Hypertension rate (%)", "Gender": "Sex"},
            title="Hypertension rate by age and sex",
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.histogram(
            filtered, x="Age", color="Hypertension", nbins=30, barmode="overlay",
            category_orders={"Hypertension": ["No", "Yes"]},
            labels={"Age": "Age (years)"},
            title="Age distribution of patients",
        )
        st.plotly_chart(fig, width="stretch")

    with st.expander("ℹ️ How the data was prepared (and why it matters)"):
        st.markdown(
            """
- **No duplicates or spelling errors** were found, so no patients were removed.
- **Missing blood tests** (2.7–3.6%) were filled with the median for the patient's
  age group and sex, because young patients were missing tests twice as often.
- **Missing alcohol answers** (27%) were kept as *"Not recorded"* rather than guessed,
  so no drinking habits were invented for 1,368 patients.
- **Extreme values were kept**: they are clinically real, high-risk patients.
- **Blood pressure defines the outcome**: the hypertension label was created from
  the BP readings, so BP is shown as the result, not as a risk factor.
            """
        )

    with st.expander("⚠️ Limitations clinicians should know"):
        st.markdown(
            """
- One BP reading per patient; a diagnosis normally needs repeated readings.
- No medication data, so patients with treated, controlled BP appear as "No".
- Lifestyle answers are self-reported and categories (e.g. "High" salt) are undefined.
- Lab values are in US units (mg/dL), not mmol/L.
- A single snapshot in time: patterns show **associations, not causes**.
            """
        )

# ------------------------------------------------- section 2: explore ----
with explore_tab:
    st.header("Which factors are linked to hypertension?")

    st.subheader("1. Compare hypertension rates across groups")
    factor = st.selectbox(
        "Choose a factor", list(FACTOR_LABELS), format_func=FACTOR_LABELS.get, index=4
    )
    table = htn_rate_table(filtered, factor)
    table["Reliability"] = table["Patients"].apply(
        lambda n: "Too few patients, interpret with care" if n < MIN_GROUP_SIZE else "OK"
    )
    overall = filtered["HTN_Flag"].mean() * 100
    fig = px.bar(
        table, x=factor, y="HTN rate (%)", text="HTN rate (%)",
        hover_data={"Patients": True},
        labels={factor: FACTOR_LABELS[factor]},
        title=f"Hypertension rate by {FACTOR_LABELS[factor].lower()}",
    )
    fig.add_hline(y=overall, line_dash="dash", line_color="grey",
                  annotation_text=f"Average {overall:.1f}%")
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_yaxes(range=[0, max(75, table["HTN rate (%)"].max() + 10)])
    st.plotly_chart(fig, width="stretch")
    st.dataframe(table, hide_index=True, width="stretch")

    st.divider()
    st.subheader("2. See how two factors combine")
    col_a, col_b = st.columns(2)
    row_factor = col_a.selectbox("Rows", list(FACTOR_LABELS), format_func=FACTOR_LABELS.get, index=6)
    col_factor = col_b.selectbox("Columns", list(FACTOR_LABELS), format_func=FACTOR_LABELS.get, index=0)
    if row_factor == col_factor:
        st.info("Choose two different factors to compare.")
    else:
        pivot = filtered.pivot_table(
            values="HTN_Flag", index=row_factor, columns=col_factor, aggfunc="mean", observed=True
        ).mul(100).round(1)
        pivot = pivot.reindex(
            index=[g for g in ORDERS.get(row_factor, pivot.index) if g in pivot.index],
            columns=[g for g in ORDERS.get(col_factor, pivot.columns) if g in pivot.columns],
        )
        fig = px.imshow(
            pivot, text_auto=True, color_continuous_scale="Reds", aspect="auto",
            labels={"x": FACTOR_LABELS[col_factor], "y": FACTOR_LABELS[row_factor],
                    "color": "HTN rate (%)"},
            title=f"Hypertension rate (%) by {FACTOR_LABELS[row_factor].lower()} "
                  f"and {FACTOR_LABELS[col_factor].lower()}",
        )
        st.plotly_chart(fig, width="stretch")
        st.caption("Darker cells = higher hypertension rate. Try Smoking status × Age band.")

    st.divider()
    st.subheader("3. Compare measurements between patients with and without hypertension")
    measure = st.selectbox("Choose a measurement", list(MEASURE_LABELS), format_func=MEASURE_LABELS.get, index=3)
    split_by_age = st.checkbox("Compare within age bands (removes the effect of age)")
    fig = px.box(
        filtered, x="Age_Band" if split_by_age else "Hypertension", y=measure,
        color="Hypertension",
        category_orders={"Age_Band": ORDERS["Age_Band"], "Hypertension": ["No", "Yes"]},
        labels={measure: MEASURE_LABELS[measure], "Age_Band": "Age band"},
        title=f"{MEASURE_LABELS[measure]} by hypertension status",
    )
    st.plotly_chart(fig, width="stretch")
    medians = filtered.groupby("Hypertension")[measure].median()
    if {"No", "Yes"} <= set(medians.index):
        st.caption(f"Median without hypertension: {medians['No']:.2f} · with hypertension: {medians['Yes']:.2f}")

# ------------------------------------------------ section 3: findings ----
with findings_tab:
    st.header("Key findings from the analysis")
    st.caption("These figures use all 5,000 patients and ignore the sidebar filters.")

    st.markdown("#### 1. Unhealthy habits add up")
    habits = htn_rate_table(df, "Risk_Count_Group")
    fig = px.bar(habits, x="Risk_Count_Group", y="HTN rate (%)", text="HTN rate (%)",
                 labels={"Risk_Count_Group": "Number of unhealthy habits"},
                 color_discrete_sequence=["indianred"])
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "Habits counted: sedentary, high salt, heavy alcohol, current smoking, high stress. "
        "Patients with **4+ habits** have about **4×** the hypertension rate of those with none "
        "(63% vs 17%). Salt and activity are the strongest single habits, and both can be "
        "addressed with lifestyle advice."
    )

    st.markdown("#### 2. Family history is not destiny")
    fam = (df.groupby(["Risk_Count_Group", "Family_History_HTN"])["HTN_Flag"].mean()
             .mul(100).round(1).reset_index())
    fig = px.line(fam, x="Risk_Count_Group", y="HTN_Flag", color="Family_History_HTN", markers=True,
                  category_orders={"Risk_Count_Group": ORDERS["Risk_Count_Group"]},
                  labels={"Risk_Count_Group": "Number of unhealthy habits",
                          "HTN_Flag": "Hypertension rate (%)",
                          "Family_History_HTN": "Family history"})
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "Patients with a family history but **no** unhealthy habits (22%) have a lower rate "
        "than patients **without** a family history who have two habits (37%)."
    )

    st.markdown("#### 3. Check for age before drawing conclusions")
    smoke = (df.groupby(["Age_Band", "Smoking_Status"], observed=True)["HTN_Flag"].mean()
               .mul(100).round(1).reset_index())
    fig = px.bar(smoke, x="Age_Band", y="HTN_Flag", color="Smoking_Status", barmode="group",
                 category_orders={"Age_Band": ORDERS["Age_Band"], "Smoking_Status": ORDERS["Smoking_Status"]},
                 labels={"Age_Band": "Age band", "HTN_Flag": "Hypertension rate (%)",
                         "Smoking_Status": "Smoking"})
    st.plotly_chart(fig, width="stretch")
    st.markdown(
        "Overall, former smokers look most at risk, but they are 11 years older on average. "
        "Within the same age band, **current smokers have the highest rate under 60**."
    )

    st.markdown("#### 4. The threshold changes the picture")
    st.markdown(
        "Using the US 130/80 cut-off, **35%** of patients have hypertension; using the UK NICE "
        "140/90 cut-off, only **12%** do. Rates in this app use 130/80, so they are higher than "
        "a UK GP would expect."
    )

st.divider()
st.caption(
    "CMP7005 PRAC1 · Data: 5,000 anonymised patient records · "
    "For education and service planning only, not for individual clinical decisions."
)
