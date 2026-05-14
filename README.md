# **Loan Default Prediction System**  
*Exploratory Data Analysis (EDA), Linear Regression & Interactive Dashboard using Kaggle Dataset*

---

## **Overview**

Manual analysis of loan data is complex, time-consuming, and prone to human error. Financial institutions such as banks and lending companies continuously collect large volumes of borrower data — including income, credit scores, employment status, and loan details — making it difficult to identify high-risk borrowers without automated analytics.

This project focuses on building a **Loan Default Prediction System** that performs **Exploratory Data Analysis (EDA)**, applies **Linear Regression**, and delivers an **Interactive Dashboard** on a real-world Kaggle dataset to understand borrower behavior and identify factors influencing loan default.

By analyzing historical lending data, the system detects risk patterns, compares borrower groups, and visualizes relationships between financial metrics, helping banks and lending organizations make data-driven loan approval decisions.

The workflow includes:

- Data Collection: Loading Kaggle Lending Club dataset
- Data Cleaning: Handling missing values and type conversions
- Statistical Analysis: Understanding loan and income distribution
- Default Behavior Analysis: Identifying high-risk borrower patterns
- Group-Based Analysis: Comparing default rates across categories
- Visualization: Interactive charts, box plots, and heatmaps
- Predictive Modeling: Linear Regression to estimate loan amounts
- Model Evaluation: R² score and residual analysis
- Dashboard: Interactive Plotly Dash application
- Business Insights: Supporting smarter loan approval decisions

---

## **Dataset**

**Source:** Kaggle  
**Dataset Link:** https://www.kaggle.com/datasets/wordsforthewise/lending-club  
**Dataset Name:** Lending Club Loan Data  

**Description:**  
The dataset contains real-world loan records from Lending Club, including borrower financial profiles, loan details, and repayment status. It covers accepted loan applications from 2007 to 2018 Q4.

### **Selected Columns**

| Column Name | Description |
|---|---|
| `loan_amnt` | Loan amount requested |
| `term` | Loan duration (36 or 60 months) |
| `int_rate` | Interest rate assigned |
| `annual_inc` | Borrower's annual income |
| `emp_length` | Employment length in years |
| `home_ownership` | Ownership status (Own / Rent / Mortgage) |
| `purpose` | Reason for loan application |
| `grade` | Loan grade assigned by Lending Club (A–G) |
| `loan_status` | Target column (Fully Paid / Charged Off) |

### **Removed Columns**

- Address / ZIP code  
- Detailed text descriptions  
- Application IDs not used in analysis  
- Highly sparse or redundant columns  

Removed to simplify EDA and focus only on meaningful borrower features.

---

## **Objectives**

1. **Data Collection**
   - Load Lending Club loan dataset from Kaggle
   - Select only required columns for analysis

2. **Data Cleaning & Preprocessing**
   - Check and handle missing values
   - Convert `term` and `int_rate` columns to numeric types
   - Create binary `default` target column from `loan_status`
   - Remove duplicate records

3. **Descriptive Statistics**
   - Average loan amount
   - Average annual income
   - Average interest rate
   - Total defaulted vs fully paid loans

4. **Default Behavior Analysis**
   - Compare Fully Paid vs Default loan counts
   - Analyze interest rate differences across default status

5. **Group-Based Analysis**
   - Default rate by loan purpose
   - Default rate by home ownership
   - Default rate by loan grade

6. **Relationship Analysis**
   - Annual income vs loan amount
   - Interest rate distribution by default status
   - Correlation between all numeric features

7. **Data Visualization**
   - Bar charts → Default distribution and group comparisons
   <img width="1363" height="556" alt="image" src="https://github.com/user-attachments/assets/46fc32e0-18aa-4b5d-97c4-05808d97d9fa" />
   
   - Histograms → Income, loan amount, and interest rate
     <img width="1363" height="560" alt="image" src="https://github.com/user-attachments/assets/ba786991-3eef-41d9-bd02-5b4554d448a5" />

   - Scatter plots → Income vs loan amount by status
     <img width="1362" height="559" alt="image" src="https://github.com/user-attachments/assets/a626492d-791a-40e9-a7ac-612e0c0a644c" />

   - Box plots → Loan amount outlier detection
     <img width="1363" height="557" alt="image" src="https://github.com/user-attachments/assets/184d45fe-645c-4129-beb2-dbaeafd9c9cd" />

   - Heatmaps → Feature correlation matrix
     <img width="1364" height="555" alt="image" src="https://github.com/user-attachments/assets/040a2007-1b2c-4a42-8e00-e0c9c1cea224" />


8. **Risk Analysis**
   - Classify borrowers into Low, Medium, and High Risk based on interest rate
   - Identify potential defaulters by risk band

9. **Predictive Modeling (Linear Regression)**
   - Independent variables: `annual_inc`, `int_rate`, `term`
   - Dependent variable: `loan_amnt`
   - Train/test split and model training
   - Predict loan amounts

10. **Model Evaluation**
    - Calculate R² Score
    - Calculate MSE and RMSE
    - Analyze residuals via scatter plot

11. **Dashboard Creation (Main Focus)**
    <img width="1369" height="793" alt="image" src="https://github.com/user-attachments/assets/45e386c2-9226-4ae9-8221-20151c1bf409" />

    - Build interactive dashboard using Plotly Dash
    - Add user controls: Loan Term dropdown, Loan Purpose dropdown
    - Display dynamic charts that update based on filters

13. **Insights & Conclusion**
    - Identify key default-driving factors
    - Understand borrower financial behavior
    - Support better loan approval strategies

---

## **Project Highlights**

### **1. Data Collection & Cleaning**

- Dataset loaded from Kaggle (accepted loans 2007–2018 Q4)
- `term` column cleaned and converted to integer (months)
- `int_rate` column stripped of `%` and converted to float
- Missing values filled with column means; duplicates removed
- Binary `default` flag created from `loan_status`

This step ensures data reliability and accuracy for all downstream analysis.

---

### **2. Exploratory Data Analysis (EDA)**

- Average loan amount, income, and interest rate calculated
- Total defaults vs fully paid loans compared
- Default rates analyzed across grade, purpose, and home ownership
- Income vs loan amount scatter analyzed by status
- Correlations between all numeric features explored

EDA helps uncover which borrower attributes most strongly predict loan default.

---

### **3. Visualization**

The project includes:

- **Bar Charts** – Default rate by loan purpose, grade, and home ownership  
- **Histograms** – Loan amount and interest rate distributions by loan status  
- **Scatter Plots** – Annual income vs loan amount colored by default status  
- **Box Plots** – Loan amount spread and outlier detection by loan status  
- **Heatmaps** – Correlation matrix across all numeric features  

Visualizations make complex borrower data easy to interpret and communicate.

---

### **4. Risk Classification**

Borrowers are classified into three risk bands based on interest rate:

| Risk Level | Interest Rate |
|---|---|
| 🟢 Low Risk | Below 10% |
| 🟡 Medium Risk | 10% – 18% |
| 🔴 High Risk | Above 18% |

Default rate is then calculated per risk band to validate the classification.

---

### **5. Predictive Modeling (Linear Regression)**

A simple **Linear Regression** model is built to predict loan amount based on:

- Annual Income
- Interest Rate
- Loan Term

The model is trained on 80% of the data and evaluated on the remaining 20% using R², MSE, and RMSE. A residual scatter plot is generated to assess prediction quality.

---

### **6. Interactive Dashboard**

Built using **Plotly Dash**, the dashboard provides:

- Loan Term dropdown for duration-based filtering
- Loan Purpose dropdown for category-specific filtering
- **Scatter Chart** – Income vs Loan Amount (filtered view)
- **Bar Chart** – Defaults by loan grade
- **Pie Chart** – Default vs Fully Paid distribution
- **Histogram** – Interest rate distribution by loan status

The dashboard transforms static analysis into an interactive loan exploration tool.

---

## **Tools and Technologies**

- Python  
- Pandas  
- NumPy  
- Matplotlib  
- Seaborn  
- Plotly  
- Plotly Dash  
- Scikit-learn  
- Jupyter Notebook  
- Google Colab  
- Kaggle Dataset  
- CSV / GZ File Storage

---

## **Results**

### **Key Findings**

- **Default Rates:** Higher loan grades (E, F, G) show significantly higher default rates than grades A and B.  
- **Interest Rate Impact:** Defaulted loans consistently have higher average interest rates than fully paid loans.  
- **Purpose Patterns:** Loans taken for small businesses and debt consolidation show higher default tendencies.  
- **Income vs Loan:** Borrowers with lower incomes tend to request loans disproportionately large relative to their earnings.  
- **Risk Bands:** High-risk borrowers (interest rate > 18%) default at nearly twice the rate of low-risk borrowers.  
- **Correlation:** Interest rate and loan grade show the strongest correlation with default status.

---

### **Interpretation**

- **Credit Risk Management:** Lenders can use grade and interest rate thresholds to set stricter approval criteria.  
- **Borrower Profiling:** Purpose-based and income-based filters help identify structurally risky applicant profiles.  
- **Policy Support:** Risk band classification supports tiered lending policies and interest rate adjustments.  
- **Decision Making:** Automated EDA reduces manual review overhead and improves analytical consistency.  
- **Predictive Value:** Even a simple linear regression highlights which financial features most influence loan size.

The structured EDA and dashboard approach improves loan risk visibility and supports faster, fairer credit decisions.

---

## **Conclusion**

The **Loan Default Prediction System** successfully analyzes real-world Lending Club data and provides actionable insights into borrower default behavior.

Through structured **EDA, risk classification, predictive modeling, and interactive visualization**, the system identifies high-risk borrower groups, key default-driving factors, and financial relationships — enabling banks and lending institutions to make informed, data-driven loan approval decisions.

This project demonstrates how **data analytics and interactive dashboards can transform raw financial data into practical credit risk intelligence**.

---

## **Author**

**Shree Pranava Ganesh**  
Student at Kamaraj College  
Thoothukudi, Tamil Nadu
