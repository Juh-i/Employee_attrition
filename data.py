# =========================
# Step 1 - Import Libraries
# =========================
import os
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# Step 1b - Graph Saving Setup
# =========================
# Create graphs folder automatically
os.makedirs("graphs", exist_ok=True)


def save_graph(name):
    plt.savefig(
        f"graphs/{name}.png",
        dpi=300,
        bbox_inches="tight"
    )


# =========================
# Step 2 - Load Dataset
# =========================
df = pd.read_csv("employee_attrition.csv")

# =========================
# Step 3 - Data Overview
# =========================

print(df.head())
print("\nShape of the dataset:")
print(df.shape)
print("\nDataset Information:")
df.info()
print("\nColumn Names:")
print(df.columns)
print("\nStatistical Summary:")
print(df.describe())
print("\nDuplicate Rows:")
print(df.duplicated().sum())
print("\nData Types:")
print(df.dtypes)

# Check unique values in each column
print(df.nunique())
# Check the target variable (Attrition)
print(df["Attrition"].value_counts())
# View categorical columns
print(df.select_dtypes(include="object").columns)

# =========================
# Step 4 - Exploratory Data Analysis
# =========================

# ---- Attrition Count ----
plt.figure(figsize=(6, 4))

ax = sns.countplot(x="Attrition", data=df)

plt.title("Employee Attrition Count")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")

# Add values on bars
for container in ax.containers:
    ax.bar_label(container)

save_graph("01_attrition_count")
plt.show()

attrition_rate = (df["Attrition"] == "Yes").mean() * 100
print(f"Attrition Rate: {attrition_rate:.2f}%")

# ---- Age Distribution ----
plt.figure(figsize=(8, 5))

sns.histplot(df["Age"], bins=15, kde=True)

plt.title("Distribution of Employee Age")
plt.xlabel("Age")
plt.ylabel("Number of Employees")

save_graph("02_age_distribution")
plt.show()

print(df["Age"].describe())
print("Youngest Employee:", df["Age"].min())
print("Oldest Employee:", df["Age"].max())
print("Average Age:", round(df["Age"].mean(), 2))

# ---- Age vs Attrition (Boxplot) ----
plt.figure(figsize=(8, 5))

sns.boxplot(x="Attrition", y="Age", data=df)

plt.title("Age vs Attrition")
plt.xlabel("Attrition")
plt.ylabel("Age")

save_graph("03_age_vs_attrition_boxplot")
plt.show()

# ---- Age Distribution by Attrition (Violin) ----
plt.figure(figsize=(8, 5))

sns.violinplot(x="Attrition", y="Age", data=df)

plt.title("Age Distribution by Attrition")

save_graph("04_age_vs_attrition_violin")
plt.show()

print(df.groupby("Attrition")["Age"].mean())

# ---- Employees by Department ----
plt.figure(figsize=(7, 5))

ax = sns.countplot(x="Department", data=df)

plt.title("Employees by Department")

for container in ax.containers:
    ax.bar_label(container)

save_graph("05_employees_by_department")
plt.show()

# ---- Department vs Attrition ----
plt.figure(figsize=(7, 5))

ax = sns.countplot(
    x="Department",
    hue="Attrition",
    data=df
)

plt.title("Department vs Attrition")

for container in ax.containers:
    ax.bar_label(container)

save_graph("06_department_vs_attrition")
plt.show()

dept_attrition = (
    df.groupby("Department")["Attrition"]
      .value_counts(normalize=True)
      .mul(100)
      .rename("Percentage")
)

print(dept_attrition)

# ---- Employees Working Overtime ----
plt.figure(figsize=(6, 4))

ax = sns.countplot(x="OverTime", data=df)

plt.title("Employees Working Overtime")

for container in ax.containers:
    ax.bar_label(container)

save_graph("07_overtime_count")
plt.show()

# ---- OverTime vs Attrition ----
plt.figure(figsize=(6, 4))

ax = sns.countplot(
    x="OverTime",
    hue="Attrition",
    data=df
)

plt.title("OverTime vs Attrition")

for container in ax.containers:
    ax.bar_label(container)

save_graph("08_overtime_vs_attrition")
plt.show()

overtime_attrition = (
    df.groupby("OverTime")["Attrition"]
      .value_counts(normalize=True)
      .mul(100)
      .rename("Percentage")
)

print(overtime_attrition)

print(pd.crosstab(df["OverTime"], df["Attrition"]))

# ---- Monthly Income Distribution ----
plt.figure(figsize=(8, 5))

sns.histplot(df["MonthlyIncome"], bins=30, kde=True)

plt.title("Distribution of Monthly Income")
plt.xlabel("Monthly Income")
plt.ylabel("Number of Employees")

save_graph("09_monthly_income_distribution")
plt.show()

# ---- Monthly Income vs Attrition ----
plt.figure(figsize=(8, 5))

sns.boxplot(
    x="Attrition",
    y="MonthlyIncome",
    data=df
)

plt.title("Monthly Income vs Attrition")

save_graph("10_monthly_income_vs_attrition")
plt.show()

print(df.groupby("Attrition")["MonthlyIncome"].mean())
print(df["MonthlyIncome"].describe())

# ---- Job Satisfaction vs Attrition ----
plt.figure(figsize=(7, 5))

ax = sns.countplot(
    x="JobSatisfaction",
    hue="Attrition",
    data=df
)

plt.title("Job Satisfaction vs Attrition")

for container in ax.containers:
    ax.bar_label(container)

save_graph("11_job_satisfaction_vs_attrition")
plt.show()

print(
    df.groupby("JobSatisfaction")["Attrition"]
      .value_counts(normalize=True)
      .mul(100)
)

# ---- Work-Life Balance vs Attrition ----
plt.figure(figsize=(7, 5))

ax = sns.countplot(
    x="WorkLifeBalance",
    hue="Attrition",
    data=df
)

plt.title("Work-Life Balance vs Attrition")

for container in ax.containers:
    ax.bar_label(container)

save_graph("12_worklife_balance_vs_attrition")
plt.show()

print(
    df.groupby("WorkLifeBalance")["Attrition"]
      .value_counts(normalize=True)
      .mul(100)
)

print(
    df.groupby("JobSatisfaction")["Attrition"]
      .value_counts(normalize=True)
      .mul(100)
)

# ============================
# Step 10 - Years at Company
# ============================

# ---- Years at Company Distribution ----
plt.figure(figsize=(8, 5))

sns.histplot(df["YearsAtCompany"], bins=20, kde=True)

plt.title("Distribution of Years at Company")
plt.xlabel("Years at Company")
plt.ylabel("Number of Employees")

save_graph("13_years_at_company_distribution")
plt.show()

# ---- Years at Company vs Attrition ----
plt.figure(figsize=(8, 5))

sns.boxplot(
    x="Attrition",
    y="YearsAtCompany",
    data=df
)

plt.title("Years at Company vs Attrition")

save_graph("14_years_company_vs_attrition")
plt.show()

print(df.groupby("Attrition")["YearsAtCompany"].mean())

years_attrition = (
    df.groupby("YearsAtCompany")["Attrition"]
      .value_counts()
      .unstack()
      .fillna(0)
)

print(years_attrition.head(15))

# ============================
# Step 11 - Business Travel
# ============================

plt.figure(figsize=(7,5))

ax = sns.countplot(
    x="BusinessTravel",
    hue="Attrition",
    data=df
)

plt.title("Business Travel vs Attrition")

for container in ax.containers:
    ax.bar_label(container)

save_graph("business_travel_attrition")

plt.show()

print(
    df.groupby("BusinessTravel")["Attrition"]
      .value_counts(normalize=True)
      .mul(100)
)

# ============================
# Step 12 - Job Role
# ============================

plt.figure(figsize=(12,6))

ax = sns.countplot(
    y="JobRole",
    hue="Attrition",
    data=df
)

plt.title("Job Role vs Attrition")

for container in ax.containers:
    ax.bar_label(container)

save_graph("jobrole_attrition")

plt.show()

print(
    df.groupby("JobRole")["Attrition"]
      .value_counts(normalize=True)
      .mul(100)
)

# ============================
# Step 13 - Correlation Heatmap
# ============================

df_corr = df.copy()

from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

for col in df_corr.select_dtypes(include="object").columns:
    df_corr[col] = encoder.fit_transform(df_corr[col])

plt.figure(figsize=(18,14))

corr = df_corr.corr()

sns.heatmap(
    corr,
    cmap="coolwarm",
    linewidths=0.5
)

plt.title("Correlation Heatmap")

save_graph("correlation_heatmap")

plt.show()
# ============================
# Step 14 - Remove Unnecessary Columns
# ============================

df_model = df_corr.drop(
    columns=[
        "EmployeeNumber",
        "EmployeeCount",
        "Over18",
        "StandardHours"
    ]
)

# ============================
# Step 15 - Feature Importance
# ============================

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

X = df_model.drop("Attrition", axis=1)

y = df_model["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)
importance = pd.Series(
    model.feature_importances_,
    index=X.columns
)

importance = importance.sort_values(ascending=False)

print(importance.head(10))
plt.figure(figsize=(10,6))

importance.head(10).sort_values().plot(kind="barh")

plt.title("Top 10 Important Features")

plt.xlabel("Importance")

save_graph("feature_importance")

# plt.show()

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))

print("\nConfusion Matrix\n")

print(confusion_matrix(y_test, pred))

print("\nClassification Report\n")

print(classification_report(y_test, pred))

# ============================
# Step 17 - Dashboard KPIs
# ============================

total_employees = len(df)

employees_left = len(df[df["Attrition"] == "Yes"])

employees_stayed = len(df[df["Attrition"] == "No"])

attrition_rate = (
    employees_left / total_employees
) * 100

average_income = df["MonthlyIncome"].mean()

average_age = df["Age"].mean()

average_years = df["YearsAtCompany"].mean()

print("\n========== KPIs ==========\n")

print("Total Employees :", total_employees)

print("Employees Left :", employees_left)

print("Employees Stayed :", employees_stayed)

print("Attrition Rate : {:.2f}%".format(attrition_rate))

print("Average Age :", round(average_age,2))

print("Average Monthly Income :", round(average_income,2))

print("Average Years At Company :", round(average_years,2))