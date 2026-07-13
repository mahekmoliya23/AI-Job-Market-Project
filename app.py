import streamlit as st
import pickle
import pandas as pd


# Page Configuration
st.set_page_config(
    page_title="AI Job Salary Prediction",
    page_icon="📊",
    layout="centered"
)


# Load Model
model = pickle.load(
    open("salary_prediction_model.pkl", "rb")
)


# Title

st.title("📊 AI Job Market Salary Prediction")

st.write(
    "Machine Learning based salary prediction for Data Science jobs"
)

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


st.caption(
    "Built using Python | Pandas | Scikit-learn | Streamlit"
)