# ==========================================
# OASIS INFOBYTE INTERNSHIP
# TASK 2 - UNEMPLOYMENT ANALYSIS WITH PYTHON
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import os

os.makedirs("output", exist_ok=True)

warnings.filterwarnings('ignore')

# ---------------------------
# Load Dataset
# ---------------------------

file_path = "Unemployment Analysis\\Unemployment in India.csv"

df = pd.read_csv(file_path)

# ---------------------------
# Data Cleaning
# ---------------------------

df.columns = df.columns.str.strip()

print("\nColumns:")
print(df.columns)

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

# Rename columns

df.rename(columns={
    'Region': 'State',
    'Estimated Unemployment Rate (%)': 'Unemployment_Rate',
    'Estimated Employed': 'Employed',
    'Estimated Labour Participation Rate (%)': 'Labour_Participation_Rate'
}, inplace=True)

# Convert Date

df['Date'] = pd.to_datetime(df['Date'])

# ---------------------------
# Basic Statistics
# ---------------------------

print("\nStatistical Summary")
print(df.describe())

# ==================================================
# 1. Distribution of Unemployment Rate
# ==================================================

plt.figure(figsize=(10,6))

sns.histplot(
    df['Unemployment_Rate'],
    kde=True,
    color='blue'
)

plt.title('Distribution of Unemployment Rate')
plt.xlabel('Unemployment Rate (%)')
plt.ylabel('Frequency')

plt.savefig("output/unemployment_distribution.png")
plt.show()
plt.close()

# ==================================================
# 2. State-wise Average Unemployment Rate
# ==================================================

state_unemployment = (
    df.groupby('State')['Unemployment_Rate']
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12,8))

sns.barplot(
    x=state_unemployment.values,
    y=state_unemployment.index,
    palette='viridis'
)

plt.title('Average Unemployment Rate by State')
plt.xlabel('Unemployment Rate (%)')
plt.ylabel('State')

plt.savefig("output/statewise_unemployment.png")
plt.show()

# ==================================================
# 3. State-wise Employment
# ==================================================

state_employment = (
    df.groupby('State')['Employed']
    .mean()
    .sort_values(ascending=False)
)

plt.figure(figsize=(12,8))

sns.barplot(
    x=state_employment.values,
    y=state_employment.index,
    palette='magma'
)

plt.title('Average Employment by State')
plt.xlabel('Employment')
plt.ylabel('State')

plt.savefig("output/employment_by_state.png")
plt.show()
plt.close()

# ==================================================
# 4. Correlation Heatmap
# ==================================================

plt.figure(figsize=(8,6))

sns.heatmap(
    df[
        [
            'Unemployment_Rate',
            'Employed',
            'Labour_Participation_Rate'
        ]
    ].corr(),
    annot=True,
    cmap='coolwarm'
)

plt.title('Correlation Heatmap')

plt.savefig("output/correlation_heatmap.png")
plt.show()
plt.close()

# ==================================================
# 5. Monthly Trend
# ==================================================

monthly_rate = (
    df.groupby(df['Date'].dt.strftime('%Y-%m'))
    ['Unemployment_Rate']
    .mean()
)

plt.figure(figsize=(14,6))

monthly_rate.plot(
    marker='o',
    linewidth=3
)

plt.title('Monthly Unemployment Trend')
plt.xlabel('Month')
plt.ylabel('Average Unemployment Rate (%)')

plt.xticks(rotation=45)

plt.savefig("output/monthly_trend.png")
plt.show()
plt.close()

# ==================================================
# 6. Covid-19 Impact Analysis
# ==================================================

covid_data = df[df['Date'] >= '2020-03-01']

plt.figure(figsize=(12,6))

sns.lineplot(
    data=covid_data,
    x='Date',
    y='Unemployment_Rate',
    estimator='mean'
)

plt.title('Covid-19 Impact on Unemployment')
plt.xlabel('Date')
plt.ylabel('Unemployment Rate (%)')

plt.savefig("output/covid_impact.png")
plt.show()
plt.close()

# ==================================================
# 7. Top 10 States
# ==================================================

top10 = (
    df.groupby('State')['Unemployment_Rate']
    .mean()
    .sort_values(ascending=False)
    .head(10)
)

plt.figure(figsize=(10,6))

sns.barplot(
    x=top10.values,
    y=top10.index,
    palette='rocket'
)

plt.title('Top 10 States with Highest Unemployment')
plt.xlabel('Unemployment Rate (%)')
plt.ylabel('State')

plt.savefig("output/top10_states.png")
plt.show()
plt.close()

# ==================================================
# Final Insights
# ==================================================

print("\n========== PROJECT INSIGHTS ==========")

print("""
1. Unemployment increased sharply during Covid-19.
2. Some states recorded significantly higher unemployment rates.
3. Employment and labour participation rate influence unemployment.
4. Covid-19 had a visible impact on the labour market.
5. State-wise analysis reveals regional differences.
""")

print("\nAnalysis Completed Successfully!")