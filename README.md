# AI Job Market Salary Analysis 📊

## Project Overview
This project analyzes Data Science job market data to understand salary trends, job demand, experience level impact, remote work trends, and country-wise salary differences.

## Dataset
Dataset contains 607 Data Science job records with information about:
- Job Title
- Experience Level
- Employment Type
- Salary
- Company Location
- Remote Work Ratio

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Jupyter Notebook

## Analysis Performed
✔ Salary Distribution Analysis  
✔ Top Data Science Job Roles  
✔ Experience Level vs Salary  
✔ Remote Work Analysis  
✔ Country-wise Salary Comparison  

## Key Insights
- Data Scientist is the most common job role.
- Average Data Science salary is around $112K.
- Senior-level roles have higher salary ranges.
- Remote work opportunities are present across the industry.

## Conclusion
This project provides insights into the Data Science job market and helps understand salary trends and career opportunities.

## Machine Learning Model

A Random Forest Regression model was developed to predict Data Science job salaries.

### Model Used
- Random Forest Regressor

### Model Performance

- Mean Absolute Error: 3371.20
- R2 Score: 0.9902 (99% Accuracy)

### Model File
Saved trained model:
- salary_prediction_model.pkl   

## Streamlit Web Application

A user-friendly web application was created using Streamlit to predict Data Science job salaries.

### Features
- User input based salary prediction
- Machine Learning model integration
- Interactive web interface
- Real-time salary estimation

### How to Run Application

Install Streamlit:

pip install streamlit

Run app:

streamlit run app.py
