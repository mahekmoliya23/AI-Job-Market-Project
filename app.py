import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import df
st.markdown("""
<style>

/* ========== Background ========== */
.stApp{
    background: #0D1117;
}

/* ========== Main Container ========== */
.block-container{
    padding-top:2rem;
    padding-bottom:2rem;
}

/* ========== Sidebar ========== */
section[data-testid="stSidebar"]{
    background:#161B22;
    border-right:1px solid #30363D;
}

section[data-testid="stSidebar"] *{
    color:#F0F6FC;
}

/* ========== Titles ========== */
h1{
    color:#58A6FF;
    text-align:center;
    font-size:42px;
    font-weight:800;
}

h2,h3{
    color:#F0F6FC;
}

/* ========== Text ========== */
p,label{
    color:#C9D1D9;
}

/* ========== Metric Cards ========== */
div[data-testid="metric-container"]{

    background:#161B22;

    border:1px solid #30363D;

    border-radius:18px;

    padding:18px;

    box-shadow:0px 8px 25px rgba(0,0,0,.35);

}

/* Hover Effect */
div[data-testid="metric-container"]:hover{

    border:1px solid #58A6FF;

    transform:translateY(-4px);

    transition:.3s;

}

/* ========== Button ========== */

.stButton>button{

    width:100%;

    background:#238636;

    color:white;

    border:none;

    border-radius:12px;

    height:55px;

    font-size:18px;

    font-weight:bold;

}

.stButton>button:hover{

    background:#2EA043;

}

/* ========== Select Box ========== */

.stSelectbox div[data-baseweb="select"]{

    background:#161B22;

    border-radius:10px;

}

/* ========== DataFrame ========== */

[data-testid="stDataFrame"]{

    border-radius:15px;

    border:1px solid #30363D;

}

/* ========== Success ========== */

.stSuccess{

    background:#161B22;

    border-left:5px solid #2EA043;

}

/* ========== Info ========== */

.stInfo{

    background:#161B22;

    border-left:5px solid #58A6FF;

}

/* ========== Divider ========== */

hr{

    border:1px solid #30363D;

}

</style>
""", unsafe_allow_html=True)

# Page Configuration
st.set_page_config(
    page_title="AI Job Market Analytics Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load Model
model = pickle.load(
    open("salary_prediction_model.pkl", "rb")
)


# ===========================
# Sidebar
# ===========================

st.sidebar.title("📊 AI Job Dashboard")

st.sidebar.markdown("---")

st.sidebar.header("Project Information")

st.sidebar.write("👩‍💻 Project : AI Job Market Analysis")

st.sidebar.write("🤖 Model : Random Forest Regressor")

st.sidebar.write("📂 Dataset : ds_salaries.csv")

st.sidebar.write("📈 Framework : Streamlit")

st.sidebar.markdown("---")
# ===========================
# Sidebar Filters
# ===========================

st.sidebar.header("🔍 Filters")

selected_year = st.sidebar.selectbox(
    "Select Work Year",
    sorted(df["work_year"].unique())
)

filtered_df = df[df["work_year"] == selected_year]
selected_experience = st.sidebar.selectbox(
    "Experience Level",
    ["All"] + sorted(df["experience_level"].unique().tolist())
)

if selected_experience != "All":
    filtered_df = filtered_df[
        filtered_df["experience_level"] == selected_experience
    ]
    

# Company Size Filter

selected_company_size = st.sidebar.selectbox(
    "Company Size",
    ["All"] + sorted(df["company_size"].unique().tolist())
)

if selected_company_size != "All":
    filtered_df = filtered_df[
        filtered_df["company_size"] == selected_company_size
    ]
    # ===========================
# Current Selected Filters
# ===========================

st.sidebar.markdown("---")

st.sidebar.subheader("📋 Current Filters")

st.sidebar.write(f"📅 Year: {selected_year}")

st.sidebar.write(f"👨‍💻 Experience: {selected_experience}")

st.sidebar.write(f"🏢 Company Size: {selected_company_size}")
# ===========================
# Sidebar Footer
# ===========================

st.sidebar.markdown("---")

st.sidebar.success("✅ Dashboard Ready")

st.sidebar.caption("👩‍💻 Developed by Mahek Moliya")
# ===========================
# Title
# ===========================

st.title("🤖 AI Job Market Analytics Dashboard")

st.markdown("""
### 📊 Machine Learning | Data Analysis | Streamlit

Analyze AI & Data Science salaries, explore market trends,
and predict salaries using a Machine Learning model.
""")

st.divider()
#
st.info(
    "📌 This dashboard provides interactive insights into AI & Data Science job salaries worldwide."
)

st.divider()
col1, col2 = st.columns(2)

st.subheader("📈 Salary Distribution")

fig, ax = plt.subplots(figsize=(8, 4))

sns.histplot(
    filtered_df["salary_in_usd"],
    bins=30,
    kde=True,
    ax=ax
)

ax.set_xlabel("Salary (USD)")
ax.set_ylabel("Count")
ax.set_title("Salary Distribution")

st.pyplot(fig)

# Dashboard KPIs
total_jobs = len(filtered_df)

average_salary = round(filtered_df["salary_in_usd"].mean(), 2)

highest_salary = filtered_df["salary_in_usd"].max()

top_job = filtered_df["job_title"].value_counts().idxmax()

col1, col2 = st.columns(2)

with col1:
    st.metric("📌 Total Jobs", total_jobs)
    st.metric("💰 Average Salary", f"${average_salary:,.0f}")

with col2:
    st.metric("🚀 Highest Salary", f"${highest_salary:,.0f}")
    st.metric("🏆 Top Job", top_job)

st.divider()
st.subheader("📌 Dashboard Statistics")

col3, col4 = st.columns(2)

with col3:
    st.metric("🌍 Total Countries", filtered_df["company_location"].nunique())
    st.metric("💼 Total Job Roles", filtered_df["job_title"].nunique())

with col4:
    st.metric("🏢 Total Company Sizes", filtered_df["company_size"].nunique())
    st.metric("👨‍💻 Experience Levels", filtered_df["experience_level"].nunique())

st.divider()
# Experience Level Distribution

st.subheader("👨‍💻 Experience Level Distribution")

experience_counts = filtered_df["experience_level"].value_counts()

fig3, ax3 = plt.subplots(figsize=(6, 4))

experience_counts.plot(
    kind="bar",
    ax=ax3,
    color="orange"
)

ax3.set_xlabel("Experience Level")
ax3.set_ylabel("Number of Jobs")
ax3.set_title("Experience Level Distribution")

st.pyplot(fig3)

st.divider()
# Salary Trend by Year

st.subheader("📈 Average Salary Trend by Year")

salary_trend = (
    filtered_df.groupby("work_year")["salary_in_usd"]
    .mean()
    .reset_index()
)

fig6, ax6 = plt.subplots(figsize=(8,4))

ax6.plot(
    salary_trend["work_year"],
    salary_trend["salary_in_usd"],
    marker="o",
    linewidth=2
)

ax6.set_xlabel("Work Year")
ax6.set_ylabel("Average Salary (USD)")
ax6.set_title("Average Salary Trend")

st.pyplot(fig6)

st.divider()
st.subheader("🏢 Company Size Distribution")

company_counts = filtered_df["company_size"].value_counts()

fig5, ax5 = plt.subplots(figsize=(6,4))

company_counts.plot(
    kind="bar",
    ax=ax5,
    color="green"
)

ax5.set_xlabel("Company Size")
ax5.set_ylabel("Number of Companies")
ax5.set_title("Company Size Distribution")

st.pyplot(fig5)

st.divider()
# Top 10 Highest Paying Jobs

st.subheader("💰 Top 10 Highest Paying Job Roles")

highest_salary_jobs = (
    filtered_df.groupby("job_title")["salary_in_usd"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

fig7, ax7 = plt.subplots(figsize=(10,5))

highest_salary_jobs.plot(
    kind="barh",
    ax=ax7,
    color="purple"
)

ax7.set_xlabel("Average Salary (USD)")
ax7.set_ylabel("Job Title")
ax7.set_title("Top 10 Highest Paying Job Roles")

st.pyplot(fig7)

st.divider()
# Country-wise Salary Analysis

st.subheader("🌍 Top 10 Countries by Average Salary")

country_salary = (
    filtered_df.groupby("company_location")["salary_in_usd"]
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

fig8, ax8 = plt.subplots(figsize=(10,5))

country_salary.plot(
    kind="bar",
    ax=ax8,
    color="teal"
)

ax8.set_xlabel("Country")
ax8.set_ylabel("Average Salary (USD)")
ax8.set_title("Top 10 Countries by Average Salary")

plt.xticks(rotation=45)

st.pyplot(fig8)

st.divider()
st.subheader("🏆 Top 5 Highest Paying Company Locations")

top_companies = (
    filtered_df.groupby("company_location")["salary_in_usd"]
    .mean()
    .sort_values(ascending=False)
    .head(5)
)

fig9, ax9 = plt.subplots(figsize=(8,4))

top_companies.plot(
    kind="bar",
    ax=ax9,
    color="gold"
)

ax9.set_xlabel("Company Location")
ax9.set_ylabel("Average Salary (USD)")
ax9.set_title("Top 5 Highest Paying Company Locations")

plt.xticks(rotation=45)

st.pyplot(fig9)

st.divider()
# Salary Distribution by Company Size

st.subheader("📦 Salary Distribution by Company Size")

fig10, ax10 = plt.subplots(figsize=(8,5))

sns.boxplot(
    data=filtered_df,
    x="company_size",
    y="salary_in_usd",
    ax=ax10
)

ax10.set_xlabel("Company Size")
ax10.set_ylabel("Salary (USD)")
ax10.set_title("Salary Distribution by Company Size")

st.pyplot(fig10)

st.divider()
# Remote Work Analysis

st.subheader("🌍 Remote Work Analysis")

remote_counts = filtered_df["remote_ratio"].value_counts().sort_index()

labels = []

for value in remote_counts.index:
    if value == 0:
        labels.append("On-site")
    elif value == 50:
        labels.append("Hybrid")
    elif value == 100:
        labels.append("Remote")
    else:
        labels.append(str(value))

fig4, ax4 = plt.subplots(figsize=(6,6))

ax4.pie(
    remote_counts,
    labels=labels,
    autopct="%1.1f%%",
    startangle=90
)

ax4.set_title("Remote Work Distribution")

st.pyplot(fig4)

st.divider()

# Top 10 Job Roles Chart

st.subheader("📊 Top 10 Job Roles")

top_jobs = filtered_df["job_title"].value_counts().head(10)

fig2, ax2 = plt.subplots(figsize=(10, 5))

top_jobs.plot(
    kind="bar",
    ax=ax2,
    color="skyblue"
)

ax2.set_xlabel("Job Title")
ax2.set_ylabel("Number of Jobs")
ax2.set_title("Top 10 Job Roles")

plt.xticks(rotation=45)

st.pyplot(fig2)

st.divider()

# Encoding Maps

experience_map = {
    "EN": 0,
    "EX": 1,
    "MI": 2,
    "SE": 3
}


employment_map = {
    "CT": 0,
    "FL": 1,
    "FT": 2,
    "PT": 3
}


company_size_map = {
    "L": 0,
    "M": 1,
    "S": 2
}



# User Input Section

st.subheader("Enter Job Details")


work_year = st.selectbox(
    "Work Year",
    [2020, 2021, 2022, 2023, 2024]
)


experience_level = st.selectbox(
    "Experience Level",
    [
        "EN",
        "MI",
        "SE",
        "EX"
    ]
)


employment_type = st.selectbox(
    "Employment Type",
    [
        "FT",
        "PT",
        "CT",
        "FL"
    ]
)


job_title = st.selectbox(
    "Job Title",
    [
        "Data Scientist",
        "Data Analyst",
        "Machine Learning Engineer",
        "Data Engineer",
        "Research Scientist",
        "AI Engineer"
    ]
)


remote_ratio = st.selectbox(
    "Remote Work Ratio",
    [
        0,
        50,
        100
    ]
)


company_size = st.selectbox(
    "Company Size",
    [
        "S",
        "M",
        "L"
    ]
)



# Prediction

if st.button("🚀 Predict Salary"):


    input_data = pd.DataFrame({

        "Unnamed: 0": [0],

        "work_year": [
            work_year
        ],

        "experience_level": [
            experience_map[experience_level]
        ],

        "employment_type": [
            employment_map[employment_type]
        ],

        "job_title": [0],

        "salary": [0],

        "salary_currency": [0],

        "employee_residence": [0],

        "remote_ratio": [
            remote_ratio
        ],

        "company_location": [0],

        "company_size": [
            company_size_map[company_size]
        ],

        "salary_category": [1]

    })


    prediction = model.predict(input_data)


    st.success(
        f"💰 Estimated Salary: ${prediction[0]:,.2f}"
    )


    st.info(
        "Prediction generated using Random Forest Machine Learning Model"
    )



st.divider()

st.divider()
# ===========================
# Correlation Heatmap
# ===========================

st.subheader("🔥 Correlation Heatmap")

numeric_df = filtered_df.select_dtypes(include=["number"])

fig11, ax11 = plt.subplots(figsize=(8,6))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    ax=ax11
)

st.pyplot(fig11)

st.divider()

st.subheader("ℹ️ About This Project")

st.write("""
This AI Job Market Analysis Dashboard is built using Python, Pandas,
Scikit-learn and Streamlit.

### Features
- 📊 Interactive Dashboard
- 📈 Salary Distribution Analysis
- 📋 Top 10 Job Roles
- 👨‍💻 Experience Level Analysis
- 🌍 Remote Work Analysis
- 🤖 Machine Learning Salary Prediction
- 📥 Download Filtered Dataset

This project demonstrates Data Analysis, Data Visualization,
Machine Learning and Dashboard Development skills.
""")

st.divider()

st.markdown("""
## 👩‍💻 Developed By

**Mahek Moliya**

🎓 MCA (Data Science)

🛠️ Technologies Used:
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit

📊 AI Job Market Analytics Dashboard

© 2026 All Rights Reserved
""")
st.divider()

st.subheader("📄 Filtered Dataset Preview")


search_job = st.text_input("🔍 Search Job Title")

if search_job:
    filtered_df = filtered_df[
        filtered_df["job_title"].str.contains(
            search_job,
            case=False,
            na=False
        )
    ]

st.dataframe(filtered_df.head(10))

# Download Button

csv = filtered_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Filtered Data (CSV)",
    data=csv,
    file_name="filtered_ai_job_data.csv",
    mime="text/csv"
)