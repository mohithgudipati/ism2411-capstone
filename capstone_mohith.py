"""
ISM2411 Capstone — IT Help Desk Tickets Analysis
Author: Mohith Gudipati
Date: December 6th 2026

Business Questions:
  1.
  2. 
  3.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_it_helpdesk.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe()) 

for col in ["Category", "Priority", "Channel", "Client Size"]:
    print(f"\n{col}:")
    print(df[col].value_counts(dropna=False))

print("\nExact duplicate rows:", df.duplicated().sum())

# ── DATA QUALITY ISSUES OBSERVED (fill in after running) ──────
# Observation 1: column titles have spaces and capitlized
# Observation 2: Opened date is stored as string in the code and 27 of the values are missing
# Observation 3: Billed amount is a string with $ and has negative values
# Observation 4:Channel has 120 blanks and Satisfaction has 702 blanks
# Observation 5: There are duplicate rows in the dataset
# Observation 6:Resolution Hours max is 9999 and is a placeholder
# Observation 7: Some categories have typos, "Netwrok" and "hard ware", plus inconsistent capitals and spaces.

# ── 2. CLEAN ──────────────────────────────────────────────────
# Exercise 3: standardize column names and fix dates

# Standardize column names (lowercase and underscores)
# Reason: spaces and capitals make columns harder to call in the code
df.columns = df.columns.str.lower().str.replace(" ", "_")

#Parse opened_date; format="mixed" handles values typed another way
#Reason: a plain parse would turn valid dates in a second format into blanks
df["opened_date"] = pd.to_datetime(df["opened_date"], errors="coerce", format="mixed")
print("\nUnparseable or missing opened_date:", df["opened_date"].isna().sum())

# Drop rows without actual date
# Reason: a ticket with no date can't be placed in a chart
df = df.dropna(subset=["opened_date"])
print("Shape after dropping bad dates:", df.shape)

# Exercise 4: convert billed_amount from text to numbers

# Take out $ and , then convert to float, for example -$45.00 becomes -45.0
#Reason: Charts use numbers not text.
df["billed_amount"] = df["billed_amount"].str.replace("$", "", regex=False)
df["billed_amount"] = df["billed_amount"].str.replace(",", "", regex=False).astype(float)

# Negatives are credits for missed deadlines (High: 8 hrs, Critical: 4 hrs), so we keep them
# Reason: they are real business events, not errors; we only inspect them here
negatives = df[df["billed_amount"] < 0]
print("\nNegative billed_amount rows:", len(negatives))
print("Total of negatives:", negatives["billed_amount"].sum())
print(df["billed_amount"].describe())