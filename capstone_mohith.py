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