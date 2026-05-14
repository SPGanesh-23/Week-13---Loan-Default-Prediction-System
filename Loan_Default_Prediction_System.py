# %% [markdown]
# **Loan Default Prediction System**

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# %% [markdown]
# **1. Data Collection**

# %% [markdown]
# *Load Loan dataset from Kaggle*

# %%
df = pd.read_csv('accepted_2007_to_2018Q4.csv')

# %%
print('Shape:', df.shape)
print('\nColumn Names:')
print(df.columns)
df.head()

# %% [markdown]
# *Select only required columns for analysis*

# %%
cols_to_keep = [
    'loan_amnt',
    'term',
    'int_rate',
    'annual_inc',
    'emp_length',
    'home_ownership',
    'purpose',
    'grade',
    'loan_status'
]

df = df[cols_to_keep]

print('Updated Columns:', df.columns)
df.head()

# %% [markdown]
# **2. Data Cleaning & Preprocessing**

# %% [markdown]
# *Check and handle missing values*

# %%
print(df.isnull().sum())
df.fillna(df.mean(numeric_only=True), inplace=True)
df.dropna(inplace=True)
df = df.drop_duplicates()

# %% [markdown]
# *Clean and convert term and int_rate columns*

# %%
# Convert term to numeric (remove ' months')
df['term'] = df['term'].str.strip().str.replace(' months', '').astype(int)

# Convert int_rate to float (remove '%' if present)
if df['int_rate'].dtype == object:
    df['int_rate'] = df['int_rate'].str.replace('%', '').astype(float)

# Create binary target: 1 = Default, 0 = Fully Paid
df['default'] = df['loan_status'].apply(lambda x: 1 if 'Default' in str(x) or 'Charged Off' in str(x) else 0)

print(df.dtypes)
df.head()

# %% [markdown]
# **3. Descriptive Statistics**

# %% [markdown]
# *Average Loan Amount*

# %%
print('Average Loan Amount\n')
print(round(df['loan_amnt'].mean(), 2))

# %% [markdown]
# *Average Annual Income*

# %%
print('Average Annual Income\n')
print(round(df['annual_inc'].mean(), 2))

# %% [markdown]
# *Average Interest Rate*

# %%
print('Average Interest Rate (%)\n')
print(round(df['int_rate'].mean(), 2))

# %% [markdown]
# *Total Default vs Fully Paid*

# %%
print('Total Defaulted Loans\n')
print(df['default'].sum())

print('\nTotal Fully Paid Loans\n')
print((df['default'] == 0).sum())

# %% [markdown]
# **4. Default Behavior Analysis**

# %%
status_counts = df['default'].value_counts().reset_index()
status_counts.columns = ['Default', 'Count']
status_counts['Default'] = status_counts['Default'].map({0: 'Fully Paid', 1: 'Default'})

fig = px.bar(status_counts, x='Default', y='Count',
             title='Fully Paid vs Default Loans',
             text='Count', color='Default',
             color_discrete_map={'Fully Paid': 'green', 'Default': 'red'})
fig.show()

# %% [markdown]
# *Compare interest rate between defaulted and non-defaulted loans*

# %%
int_rate_comparison = df.groupby('default')['int_rate'].mean().reset_index()
int_rate_comparison['default'] = int_rate_comparison['default'].map({0: 'Fully Paid', 1: 'Default'})

fig = px.bar(int_rate_comparison, x='default', y='int_rate',
             title='Average Interest Rate: Fully Paid vs Default',
             text='int_rate', color='default',
             labels={'int_rate': 'Avg Interest Rate (%)', 'default': 'Loan Status'},
             color_discrete_map={'Fully Paid': 'blue', 'Default': 'red'})
fig.show()

# %% [markdown]
# **5. Group-Based Analysis**

# %% [markdown]
# *Default Rate by Loan Purpose*

# %%
purpose_default = df.groupby('purpose')['default'].mean().reset_index()
purpose_default.columns = ['Purpose', 'Default Rate']
purpose_default = purpose_default.sort_values('Default Rate', ascending=False)

fig = px.bar(purpose_default, x='Purpose', y='Default Rate',
             title='Default Rate by Loan Purpose',
             text='Default Rate', color='Default Rate',
             color_continuous_scale='Reds')
fig.show()

# %% [markdown]
# *Default Rate by Home Ownership*

# %%
home_default = df.groupby('home_ownership')['default'].mean().reset_index()
home_default.columns = ['Home Ownership', 'Default Rate']
home_default = home_default.sort_values('Default Rate', ascending=False)

fig = px.bar(home_default, x='Home Ownership', y='Default Rate',
             title='Default Rate by Home Ownership',
             text='Default Rate', color='Default Rate',
             color_continuous_scale='Blues')
fig.show()

# %% [markdown]
# *Default Rate by Loan Grade*

# %%
grade_default = df.groupby('grade')['default'].mean().reset_index()
grade_default.columns = ['Grade', 'Default Rate']
grade_default = grade_default.sort_values('Grade')

fig = px.bar(grade_default, x='Grade', y='Default Rate',
             title='Default Rate by Loan Grade',
             text='Default Rate', color='Default Rate',
             color_continuous_scale='Oranges')
fig.show()

# %% [markdown]
# **6. Relationship Analysis**

# %% [markdown]
# *Income vs Loan Amount (scatter)*

# %%
sample_df = df.sample(n=3000, random_state=42)  # Sample for faster rendering

fig = px.scatter(sample_df, x='annual_inc', y='loan_amnt',
                 color=sample_df['default'].map({0: 'Fully Paid', 1: 'Default'}),
                 title='Annual Income vs Loan Amount',
                 labels={'annual_inc': 'Annual Income', 'loan_amnt': 'Loan Amount',
                         'color': 'Loan Status'},
                 template='plotly_white')
fig.show()

# %% [markdown]
# *Interest Rate distribution by default status*

# %%
fig = px.histogram(df, x='int_rate',
                   color=df['default'].map({0: 'Fully Paid', 1: 'Default'}),
                   title='Interest Rate Distribution by Loan Status',
                   labels={'int_rate': 'Interest Rate (%)', 'color': 'Loan Status'},
                   barmode='overlay', template='plotly_white')
fig.show()

# %% [markdown]
# *Correlation Heatmap*

# %%
corr = df[['loan_amnt', 'int_rate', 'annual_inc', 'term', 'default']].corr()

fig = px.imshow(corr, text_auto=True,
                title='Correlation Heatmap',
                color_continuous_scale='RdBu_r')
fig.show()

# %% [markdown]
# **7. Data Visualization**

# %% [markdown]
# *Loan Amount Distribution*

# %%
fig = px.histogram(df, x='loan_amnt',
                   title='Loan Amount Distribution',
                   labels={'loan_amnt': 'Loan Amount'},
                   nbins=40, template='plotly_white')
fig.show()

# %% [markdown]
# *Box Plot - Loan Amount by Default Status*

# %%
fig = px.box(df, x=df['default'].map({0: 'Fully Paid', 1: 'Default'}),
             y='loan_amnt',
             title='Loan Amount by Default Status (Box Plot)',
             labels={'x': 'Loan Status', 'loan_amnt': 'Loan Amount'},
             color=df['default'].map({0: 'Fully Paid', 1: 'Default'}))
fig.show()

# %% [markdown]
# **8. Risk Analysis**

# %% [markdown]
# *Classify borrowers into Low, Medium, High Risk based on interest rate*

# %%
def classify_risk(rate):
    if rate < 10:
        return 'Low Risk'
    elif rate < 18:
        return 'Medium Risk'
    else:
        return 'High Risk'

df['risk_level'] = df['int_rate'].apply(classify_risk)

risk_counts = df['risk_level'].value_counts().reset_index()
risk_counts.columns = ['Risk Level', 'Count']

fig = px.bar(risk_counts, x='Risk Level', y='Count',
             title='Borrower Risk Classification',
             text='Count', color='Risk Level',
             color_discrete_map={'Low Risk': 'green', 'Medium Risk': 'orange', 'High Risk': 'red'})
fig.show()

# %% [markdown]
# *Default Rate per Risk Level*

# %%
risk_default = df.groupby('risk_level')['default'].mean().reset_index()
risk_default.columns = ['Risk Level', 'Default Rate']

fig = px.bar(risk_default, x='Risk Level', y='Default Rate',
             title='Default Rate by Risk Level',
             text='Default Rate', color='Risk Level',
             color_discrete_map={'Low Risk': 'green', 'Medium Risk': 'orange', 'High Risk': 'red'})
fig.show()

# %% [markdown]
# **9. Predictive Modeling (Linear Regression)**

# %% [markdown]
# *Define features and target, split data*

# %%
# Independent variables: annual_inc, int_rate, term
# Dependent variable: loan_amnt

X = df[['annual_inc', 'int_rate', 'term']]
y = df['loan_amnt']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print('Training set size:', X_train.shape)
print('Testing set size:', X_test.shape)

# %% [markdown]
# *Build and train Linear Regression model*

# %%
model = LinearRegression()
model.fit(X_train, y_train)

print('Model trained successfully.')
print('Coefficients:', model.coef_)
print('Intercept:', model.intercept_)

# %% [markdown]
# *Predict loan amounts*

# %%
y_pred = model.predict(X_test)

print('Sample Predictions:', y_pred[:5])
print('Actual Values:     ', y_test.values[:5])

# %% [markdown]
# **10. Model Evaluation**

# %%
r2 = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print('R² Score:', round(r2, 4))
print('MSE     :', round(mse, 2))
print('RMSE    :', round(rmse, 2))

# %% [markdown]
# *Residual Plot*

# %%
residuals = y_test - y_pred

fig = px.scatter(x=y_pred, y=residuals,
                 title='Residual Plot (Predicted vs Residuals)',
                 labels={'x': 'Predicted Loan Amount', 'y': 'Residuals'},
                 template='plotly_white')
fig.add_hline(y=0, line_dash='dash', line_color='red')
fig.show()

# %% [markdown]
# **11. Dashboard Creation**

# %%
from dash import Dash, dcc, html, Input, Output

# Initialize app
app = Dash(__name__)

app.layout = html.Div([

    html.H1('Loan Default Prediction Dashboard', style={'textAlign': 'center'}),

    html.Br(),

    # Loan Term Dropdown
    html.Div([
        html.Label('Select Loan Term (months)'),
        dcc.Dropdown(
            id='term-dropdown',
            options=[{'label': str(t), 'value': t} for t in sorted(df['term'].unique())],
            value=sorted(df['term'].unique())[0],
            clearable=False
        )
    ], style={'width': '40%', 'margin': 'auto'}),

    html.Br(),

    # Loan Purpose Dropdown
    html.Div([
        html.Label('Select Loan Purpose'),
        dcc.Dropdown(
            id='purpose-dropdown',
            options=[{'label': p, 'value': p} for p in sorted(df['purpose'].unique())],
            value=sorted(df['purpose'].unique())[0],
            clearable=False
        )
    ], style={'width': '40%', 'margin': 'auto'}),

    html.Br(),

    # Charts
    dcc.Graph(id='scatter-chart'),
    dcc.Graph(id='bar-chart'),
    dcc.Graph(id='pie-chart'),
    dcc.Graph(id='hist-chart')

])

# %%
@app.callback(
    [Output('scatter-chart', 'figure'),
     Output('bar-chart', 'figure'),
     Output('pie-chart', 'figure'),
     Output('hist-chart', 'figure')],

    [Input('term-dropdown', 'value'),
     Input('purpose-dropdown', 'value')]
)
def update_dashboard(selected_term, selected_purpose):

    filtered_df = df[
        (df['term'] == selected_term) &
        (df['purpose'] == selected_purpose)
    ].copy()

    filtered_df['Loan Status'] = filtered_df['default'].map({0: 'Fully Paid', 1: 'Default'})

    # 1. Scatter Chart: Income vs Loan Amount
    scatter_fig = px.scatter(
        filtered_df.sample(min(500, len(filtered_df))),
        x='annual_inc', y='loan_amnt',
        color='Loan Status',
        title='Income vs Loan Amount',
        template='plotly_dark'
    )

    # 2. Bar Chart: Default count by grade
    grade_group = filtered_df.groupby('grade')['default'].sum().reset_index()
    grade_group.columns = ['Grade', 'Defaults']

    bar_fig = px.bar(
        grade_group,
        x='Grade', y='Defaults',
        color='Defaults',
        title='Defaults by Loan Grade',
        template='plotly_dark'
    )

    # 3. Pie Chart: Default distribution
    pie_data = filtered_df['Loan Status'].value_counts().reset_index()
    pie_data.columns = ['Loan Status', 'Count']

    pie_fig = px.pie(
        pie_data,
        names='Loan Status', values='Count',
        title='Default vs Fully Paid Distribution',
        template='plotly_dark'
    )

    # 4. Histogram: Interest Rate distribution
    hist_fig = px.histogram(
        filtered_df, x='int_rate',
        color='Loan Status',
        title='Interest Rate Distribution',
        labels={'int_rate': 'Interest Rate (%)'},
        barmode='overlay',
        template='plotly_dark'
    )

    return scatter_fig, bar_fig, pie_fig, hist_fig


if __name__ == '__main__':
    app.run(debug=True)

# %% [markdown]
# **12. Insights & Conclusion**

# %%
print('=== Key Insights ===')
print()
print('1. Default Rate Overall:')
print('  ', round(df['default'].mean() * 100, 2), '%')
print()
print('2. Avg Interest Rate - Defaults vs Fully Paid:')
print(df.groupby('default')['int_rate'].mean().rename({0: 'Fully Paid', 1: 'Default'}))
print()
print('3. Top 3 High-Default Loan Purposes:')
print(df.groupby('purpose')['default'].mean().sort_values(ascending=False).head(3))
print()
print('4. Default Rate by Grade:')
print(df.groupby('grade')['default'].mean().sort_index())
print()
print('5. Linear Regression R² Score:', round(r2, 4))
print()
print('Conclusion:')
print('Higher interest rates and lower loan grades are strongly associated with default.')
print('Income has a moderate positive effect on loan amount but limited impact on default.')
print('Purpose-based filtering in the dashboard helps identify high-risk loan categories.')


