"""
ISM2411 Capstone — IT Help Desk Tickets Analysis
Author: Mohith Gudipati
Date: December 6th 2026

Business Questions:
  1. Which of the support channels has the highest satisfaction among clients and works the fastest?
  2. Do the deadline credits actually follow the rule, and which of the individual categories cost the most in credits?
  3. How did the monthly ticket amounts change as the year progressed and what happened in the fall?

  AI Disclosure: I used AI to help me in corectly wording my findings for each of the business questions and to help me setup for the lab.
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

# ── DATA QUALITY ISSUES OBSERVED
# Observation 1: column titles have spaces and capitalized
# Observation 2: Opened date is stored as string in the code and 27 of the values are missing
# Observation 3: Billed amount is a string with $ and has negative values
# Observation 4:Channel has 120 blanks and Satisfaction has 702 blanks
# Observation 5: There are duplicate rows in the dataset
# Observation 6:Resolution Hours max is 9999 and is a placeholder
# Observation 7: Some categories have typos, "Netwrok" and "hard ware", plus inconsistent capitals and spaces.

# ── 2. CLEAN ──────────────────────────────────────────────────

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
# Reason: a blank here just means the survey was skipped so changing it would be falsifying data and pandas averages ignore blanks automatically
print("\nTickets with no satisfaction score:", df["satisfaction"].isna().sum())


#Inspect extremes before removing anything
print("\nLargest resolution_hours:")
print(df["resolution_hours"].sort_values(ascending=False).head(10))
print("Rows with 0 resolution_hours:", (df["resolution_hours"] == 0).sum())

#Remove the 9999 placeholder
# Reason: no ticket takes 9,999 hours (about 14 months); it is a typed placeholder
df = df[df["resolution_hours"] != 9999]

# Keep the 20 tickets with 0 resolution_hours
# Reason: a ticket can be closed within minutes so 0 is possible while 9999 is not.

# Remove exact duplicate rows
# Reason: the same ticket entered twicewould be billed twice as well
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


# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question: Which support channel has the highest client satisfaction, and is it also the fastest?

#Leave out tickets that are unknown.
# Reason: the company can't act on a channel that is unidentifiable.
known_channels = df[df["channel"] != "Unknown"]

channel_satisfaction = known_channels.groupby("channel")["satisfaction"].mean().sort_values(ascending=False)
channel_speed = known_channels.groupby("channel")["resolution_hours"].median().sort_values()

print("\nQ1 - Average satisfaction by channel:")
print(channel_satisfaction)
print("\nQ1 - Median resolution hours by channel:")
print(channel_speed)
print("\nQ1 - Tickets by channel:")
print(known_channels["channel"].value_counts())

plt.figure(figsize=(8, 5))
bars = plt.bar(channel_satisfaction.index, channel_satisfaction.values,
               color=["darkorange", "steelblue", "steelblue", "steelblue"])
plt.bar_label(bars, fmt="%.2f")
plt.title("Chat Has the Happiest Clients and the Fastest Fixes")
plt.xlabel("Support Channel")
plt.ylabel("Average Satisfaction Score (1-5)")
plt.ylim(0, 5)
plt.tight_layout()
plt.savefig("charts/q1_satisfaction_by_channel.png", dpi=150, bbox_inches="tight")
plt.show()

#My Finding: Chat has the highest satisfaction of 4.51 compared to 4.12 and 4.17 for the other channels. It also has the fastest median fix time of 3.6 hours compared to 5.0 hours for the Phone. Despite this Phone has the most tickets of 1463 so getting clients to Chat would raise satisfaction rates. 


# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: Do the deadline credits follow the stated rule, and which of the categories cost the most in credits?

correct_credits = (df["missed_deadline"] & df["got_credit"]).sum()
missing_credits = (df["missed_deadline"] & (df["got_credit"] == False)).sum()
wrong_credits = (df["got_credit"] & (df["missed_deadline"] == False)).sum()
print("\nQ2 - Correct credits:", correct_credits)
print("Q2 - Late tickets with no credit:", missing_credits)
print("Q2 - Credits on tickets that met the deadline:", wrong_credits)

# look at the incorrect credit to see why it happened
print("\nQ2 - Incorrect credit details:")
print(df[df["got_credit"] & (df["missed_deadline"] == False)][["ticket_id", "priority", "resolution_hours", "billed_amount"]])

#where the credit money goes
credits = df[df["got_credit"]]
credit_by_category = credits.groupby("category")["billed_amount"].sum().abs().sort_values(ascending=False)
print("\nQ2 - Total credits issued:", round(abs(credits["billed_amount"].sum()), 2))
print("Q2 - Credit dollars by category:")
print(credit_by_category)

# How often High and Critical tickets miss their deadline
deadline_tickets = df[(df["priority"] == "High") | (df["priority"] == "Critical")]
print("\nQ2 - Share of tickets that missed the deadline, by priority:")
print(deadline_tickets.groupby("priority")["missed_deadline"].mean())

plt.figure(figsize=(9, 5))
bars = plt.bar(credit_by_category.index, credit_by_category.values,
               color=["darkorange"] + ["steelblue"] * (len(credit_by_category) - 1))
plt.bar_label(bars, fmt="$%.0f")
plt.title("Network and Security Tickets Cause Two-Thirds of Deadline Credits")
plt.xlabel("Ticket Category")
plt.ylabel("Total Credits Issued ($)")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("charts/q2_credits_by_category.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: The billing follows the deadline rule cleanly, 722 out of 723 of the credits were actually correct. The one error was a 127.47$ credit on the High ticket was logged at 0 hours. There is a problem with the cost percentages though. Total credits were 111,066$ and Network was a large contributor at 37,527$ as well as security at 37,330. Both of these categories caused 67% of the cost, even though Security had the fewest tickets of all categories. Critical tickets missed the 4-hour deadline a staggering 84% of the time.


# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
#Question: How did monthly ticket volume change over the year, and what drove the spike in the fall?

monthly_tickets = df["month"].value_counts().sort_index()
monthly_average = monthly_tickets.mean()
print("\nQ3 - Average tickets per month:", round(monthly_average, 1))
print("Q3 - Busiest month:", monthly_tickets.idxmax(), "with", monthly_tickets.max(), "tickets")

# Compare Sep-Oct with the rest of the year, per month, by category
# Reason: Sep-Oct is 2 months and the rest is 10, so divide to compare fairly
fall = df[(df["month"] == 9) | (df["month"] == 10)]
rest = df[(df["month"] != 9) & (df["month"] != 10)]
fall_per_month = fall["category"].value_counts() / 2
rest_per_month = rest["category"].value_counts() / 10
category_change = (fall_per_month - rest_per_month).sort_values(ascending=False)
print("\nQ3 - Extra tickets per month in Sep-Oct vs the rest of the year:")
print(category_change.round(1))

print("\nQ3 - Median resolution hours by month:")
print(df.groupby("month")["resolution_hours"].median())

plt.figure(figsize=(10, 5))
plt.plot(monthly_tickets.index, monthly_tickets.values, marker="o", color="steelblue")
plt.axhline(monthly_average, color="gray", linestyle="--", label="Monthly average")
plt.axvspan(8.5, 10.5, color="darkorange", alpha=0.2, label="Sep-Oct spike")
plt.xticks(range(1, 13), ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
plt.title("Network and Hardware Problems Drove a Sep-Oct Ticket Spike")
plt.xlabel("Month (2025)")
plt.ylabel("Number of Tickets")
plt.legend()
plt.tight_layout()
plt.savefig("charts/q3_monthly_tickets.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: The monthly ticket volume averaged about 408 per month. In September though this went up to 568 which is 39% above the average and in October was 509 which is 25% above the average. We can see that Network went up +92 per month and Hardware went up +57 per month which accounted for a dominating 95% of the extra volume. The median fix time during the fall went on between 6.2 and 6.4 hours vs the 3.5 to 4.5 hours the rest of the year. If the company were to add Network and Hardware staff before the fall it would prevent the slowdown.


# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")