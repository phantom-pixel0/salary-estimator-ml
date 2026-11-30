
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px

# ================= CONFIG =================
st.set_page_config(
    page_title="Salary Estimator",
    page_icon="💼",
    layout="wide"
)

ERR_LOW = -12955
ERR_HIGH = 11294

# ================= CUSTOM STYLE =================
st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1150px;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #F5F8FF 0%, #EEF4FF 100%);
    border-right: 1px solid #D6E4F7;
}

[data-testid="stSidebar"] h2 {
    color: #12274D;
    font-weight: 700;
}

/* Sidebar labels and hint text (fix: pale text on light sidebar) */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
    color: #475569 !important;
}

/* Hero Header */
.hero {
    background: linear-gradient(135deg, #12274D, #1F6FEB);
    padding: 32px 35px;
    border-radius: 22px;
    margin-bottom: 25px;
    color: white;
    border: 1px solid #2D5EAD;
    box-shadow: 0 8px 24px rgba(18,39,77,0.12);
}

.hero-tag {
    color: #C9DCFF;
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    color: white !important;
    font-size: 42px !important;
    margin: 8px 0;
}

.hero p {
    color: #E1EAFF;
    font-size: 16px;
    margin-bottom: 0;
}

/* Prediction Card */
.result-card {
    background: linear-gradient(135deg, #F5F8FF, #E7F0FF);
    border: 1px solid #C9DCF9;
    border-radius: 22px;
    padding: 32px;
    box-shadow: 0 6px 20px rgba(31,111,235,0.08);
}

.result-label {
    color: #64748B;
    font-size: 0.85rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

.result-value {
    font-size: 3.2rem;
    font-weight: 800;
    color: #12274D !important;
    margin-top: 8px;
    margin-bottom: 4px;
}

.result-sub {
    color: #64748B;
    font-size: 0.95rem;
    line-height: 1.8;
}

/* Metric Cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #DCE6FA;
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 4px 14px rgba(18,39,77,0.04);
}

/* Metric text colors (fix: pale numbers on white cards) */
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #64748B !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #12274D !important;
}

/* Buttons */
.stButton button,
.stFormSubmitButton button {
    background: linear-gradient(135deg, #1F6FEB, #1554C0);
    color: white;
    border: 1px solid #1F6FEB;
    border-radius: 12px;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton button:hover,
.stFormSubmitButton button:hover {
    background: #12274D;
    border-color: #12274D;
    color: white;
}

/* Inputs */
div[data-baseweb="select"] > div {
    border-radius: 12px;
    border-color: #C9D6EA;
}

/* Containers */
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 18px;
}

/* Divider */
hr {
    border-color: #DCE6FA;
}

/* Expander */
details {
    border-radius: 14px;
    border: 1px solid #DCE6FA;
}

/* Footer */
.footer {
    text-align: center;
    color: #94A3B8;
    font-size: 13px;
    padding-top: 12px;
}
</style>
""", unsafe_allow_html=True)


# ================= LOAD MODEL & DATA =================
@st.cache_resource
def load_model():
    return joblib.load("salary_model.joblib")


@st.cache_data
def load_data():
    data = pd.read_csv("Employee_Salaries_Cleaned.csv")

    data = data.drop(columns=["Department"], errors="ignore")

    data["Grade"] = data["Grade"].fillna("Unknown")

    return data


try:
    model = load_model()
    df = load_data()

except Exception as e:
    st.error(f"Unable to load model or dataset: {e}")
    st.stop()


# ================= HELPERS =================
def money(value):
    return f"${value:,.0f}"


def create_salary_chart(values, prediction, title):

    chart_df = pd.DataFrame({
        "Base Salary": values
    })

    fig = px.histogram(
        chart_df,
        x="Base Salary",
        nbins=25,
        title=title
    )

    fig.add_vline(
        x=prediction,
        line_dash="dash",
        line_width=3,
        annotation_text="Your prediction",
        annotation_position="top"
    )

    fig.update_layout(
        template="plotly_white",
        height=380,
        bargap=0.08,
        showlegend=False,
        margin=dict(l=20, r=20, t=60, b=20)
    )

    fig.update_xaxes(
        tickprefix="$",
        tickformat=",.0f"
    )

    return fig


# ================= HEADER =================
st.markdown("""
<div class="hero">
    <div class="hero-tag">Machine Learning · Regression</div>
    <h1>💼 Salary Estimator</h1>
    <p>
        Discover an estimated annual base salary
        based on your position details.
    </p>
</div>
""", unsafe_allow_html=True)

st.markdown(
    "Select your department, division and grade "
    "to generate an intelligent salary estimate."
)

st.caption(
    "Powered by a Random Forest model trained on "
    "2023 Montgomery County employee data."
)

st.divider()


# ================= USER INPUT =================
with st.sidebar:

    st.header("Position details")

    department_options = sorted(
        df["Department_Name"].dropna().unique()
    )

    department = st.selectbox(
        "Department",
        department_options
    )

    division_options = sorted(
        df.loc[
            df["Department_Name"] == department,
            "Division"
        ].dropna().unique()
    )

    division = st.selectbox(
        "Division",
        division_options
    )

    grade_options = sorted(
        df.loc[
            df["Division"] == division,
            "Grade"
        ].dropna().unique(),
        key=str
    )

    grade = st.selectbox(
        "Grade",
        grade_options
    )

    st.divider()

    st.caption(
        "Choose the position details and click "
        "Predict Salary."
    )


# ================= PREDICTION FORM =================
with st.form("salary_prediction_form"):

    st.subheader("Position selected")

    col1, col2, col3 = st.columns(3)

    col1.write(f"**Department:** {department}")
    col2.write(f"**Division:** {division}")
    col3.write(f"**Grade:** {grade}")

    predict_button = st.form_submit_button(
        "💰 Predict Salary",
        use_container_width=True
    )


# ================= PREDICTION =================
if predict_button:

    row = pd.DataFrame([{
        "Department_Name": department,
        "Division": division,
        "Grade": grade
    }])

    try:

        prediction = float(model.predict(row)[0])

    except Exception as e:

        st.error(f"Prediction failed: {e}")
        st.stop()


    low = max(prediction + ERR_LOW, 0)
    high = max(prediction + ERR_HIGH, low)

    grade_df = df[df["Grade"] == grade]

    grade_median = grade_df["Base_Salary"].median()

    position_df = df[
        (df["Division"] == division) &
        (df["Grade"] == grade)
    ]

    n_position = len(position_df)

    diff = (
        prediction / grade_median - 1
        if grade_median > 0
        else 0
    )


    # ================= MAIN RESULT =================
    st.markdown(
        f'<div class="result-card">'
        f'<div class="result-label">Estimated Annual Base Salary</div>'
        f'<div class="result-value">{money(prediction)}</div>'
        f'<div class="result-sub">Department: {department}<br>'
        f'Division: {division}<br>Grade: {grade}</div>'
        f'</div>',
        unsafe_allow_html=True
    )

    
    # ================= RANGE =================
    st.subheader("Prediction range")

    c1, c2 = st.columns(2)

    c1.metric(
        "Lower estimate",
        money(low)
    )

    c2.metric(
        "Upper estimate",
        money(high)
    )

    st.caption(
        "Approximate range based on the model's "
        "held-out test errors. Actual salaries may vary."
    )


    # ================= COMPARISON =================
    st.divider()

    st.subheader("Salary comparison")

    if abs(diff) < 0.02:

        st.info(
            f"The prediction is approximately equal to the "
            f"grade median of {money(grade_median)}."
        )

    elif diff > 0:

        st.success(
            f"The prediction is {diff:.1%} above the "
            f"grade median of {money(grade_median)}."
        )

    else:

        st.warning(
            f"The prediction is {abs(diff):.1%} below the "
            f"grade median of {money(grade_median)}."
        )

    st.caption(
        f"{n_position} employee records share "
        "this division and grade."
    )

    if n_position < 5:

        st.warning(
            "Few employee records share this division and grade. "
            "The comparison may be less reliable."
        )


    # ================= SUPPORTING VISUALIZATION =================
    st.divider()

    st.subheader("Salary context")

    if len(grade_df) >= 15:

        chart_values = grade_df["Base_Salary"]

        chart_title = (
            f"Salary distribution for Grade {grade}"
        )

    else:

        chart_values = df["Base_Salary"]

        chart_title = (
            "Salary distribution across county employees"
        )

        st.caption(
            "This grade has limited records. "
            "The county-wide distribution is displayed instead."
        )

    fig = create_salary_chart(
        chart_values,
        prediction,
        chart_title
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "The dashed line marks the salary predicted "
        "by the trained model."
    )


    # ================= DISCLAIMER =================
    st.divider()

    st.info(
        "This prediction is an estimate based on historical "
        "employee data. It is not an official salary offer "
        "or a guarantee of actual compensation."
    )


# ================= MODEL INFORMATION =================
with st.expander("🧠 About this Machine Learning model"):

    st.markdown("### Model")

    st.write(
        "Random Forest Regressor"
    )

    st.markdown("### Input features")

    st.write(
        "- Department_Name"
        "\n- Division"
        "\n- Grade"
    )

    st.markdown("### Model performance")

    c1, c2 = st.columns(2)

    c1.metric(
        "R² Score",
        "0.86"
    )

    c2.metric(
        "Mean Absolute Error",
        "$7,673"
    )

    st.markdown("### How it works")

    st.write(
        """
        The model uses department, division and grade to
        estimate the base salary.

        The Random Forest algorithm combines predictions
        from multiple decision trees to generate an estimate.
        """
    )

    st.markdown("### Limitations")

    st.markdown(
        """
        - Trained on historical data from one county.
        - Does not account for years of service.
        - Does not account for individual employee circumstances.
        - The estimated range is not personalized to every position.
        - Predictions may not reflect current compensation.
        """
    )


# ================= FOOTER =================
st.divider()

st.caption(
    "Salary Estimator | Machine Learning Prediction Application"
)
