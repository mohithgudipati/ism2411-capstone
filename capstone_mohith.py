"""
ISM2411 Capstone — IT Help Desk Tickets Analysis
Author: Mohith Gudipati
Date: December 6th 2026

Business Questions:
  1. Which of the support channels has the highest satisfaction among clients and works the fastest?
  2. Is the IT company billing everything correctly?
  3. How did the monthly ticket amounts change as the year progressed and what happened in the fall?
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


# Exercise 5: fix individual category typos and blanks

# Clean case and spaces first, then map the two misspellings value_counts() revealed
#Reason:.str.title() alone leaves "Netwrok" and "Hard Ware" as their own separate categories
df["category"] = df["category"].str.strip().str.title()
df["category"] = df["category"].replace({"Netwrok": "Network", "Hard Ware": "Hardware"})
print("\nCategory after cleaning:")
print(df["category"].value_counts())

#Fill blank channel with "Unknown"
# Reason: 120 tickets are still real tickets; dropping them would decrease every total
df["channel"] = df["channel"].fillna("Unknown")

#Leave blank satisfaction as is
# Reason: a blank here just means the survey was skipped so changing it would be falsfying data and pandas averages ignore blanks automatically
print("\nTickets with no satisfaction score:", df["satisfaction"].isna().sum())

#Exercise 6: remove impossible values and duplicates

#Inspect extremes before removing anything
print("\nLargest resolution_hours:")
print(df["resolution_hours"].sort_values(ascending=False).head(10))
print("Rows with 0 resolution_hours:", (df["resolution_hours"] == 0).sum())

#Remove the 9999 placeholder
# Reason: no ticket takes 9,999 hours (about 14 months); it is a typed placeholder
df = df[df["resolution_hours"] != 9999]

# Keep the 20 tickets with 0 resolution_hours
# Reason: a ticket can be closed within minutes so 0 is possiblew while 9999 is not.

# Remove exact duplicate rows
# Reason: the same ticket entered would be billed twice as well
rows_before = len(df)
df = df.drop_duplicates()
print("\nDuplicate rows removed:", rows_before - len(df))
print("Ticket IDs still repeated:", df["ticket_id"].duplicated().sum())
print("Clean shape:", df.shape)
print(df["resolution_hours"].describe())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["month"] = df["opened_date"].dt.month
df["quarter"] = df["opened_date"].dt.quarter
df["day_of_week"] = df["opened_date"].dt.day_name()

# Flag tickets that got a deadline credit (negative billed_amount)
df["got_credit"] = df["billed_amount"] < 0

# Flag tickets that missed their deadline, using the card's rule
# Reason: High tickets must be fixed in 8 hours and Critical in 4; Low and Medium have no deadline
df["missed_deadline"] = ((df["priority"] == "High") & (df["resolution_hours"] > 8)) | (
    (df["priority"] == "Critical") & (df["resolution_hours"] > 4)
)

# Check that credits follow the card's rule
print("\nTickets that missed the deadline:", df["missed_deadline"].sum())
print("Tickets that got a credit:", df["got_credit"].sum())
print("Missed the deadline but no credit:", (df["missed_deadline"] & (df["got_credit"] == False)).sum())
print("Got a credit but met the deadline:", (df["got_credit"] & (df["missed_deadline"] == False)).sum())

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nTickets by category:")
print(df["category"].value_counts())
print("\nTotal billed by category:")
print(df.groupby("category")["billed_amount"].sum().sort_values(ascending=False))
print("\nTickets by day of week:")
print(df["day_of_week"].value_counts())
print("\nTickets by month:")
print(df["month"].value_counts().sort_index())
