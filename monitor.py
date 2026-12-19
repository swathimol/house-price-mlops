import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp

train = pd.read_csv("data/houses.csv")      # what the model learned from
new = pd.read_csv("data/new_data.csv")      # new incoming data (in the app: the request log)

print("Checking each column. p-value below 0.05 means DRIFT.\n")
drifted = []

for col in ["sqft", "bedrooms", "age"]:                       # number columns: KS test
    p = ks_2samp(train[col], new[col]).pvalue
    print(f"{col:10s} p = {p:.4f}  mean {train[col].mean():7.1f} -> {new[col].mean():7.1f}")
    if p < 0.05:
        drifted.append(col)

table = pd.crosstab(                                           # category column: chi-square test
    pd.concat([train["location"], new["location"]]),
    ["train"] * len(train) + ["new"] * len(new),
)
p = chi2_contingency(table)[1]
print(f"{'location':10s} p = {p:.4f}")
if p < 0.05:
    drifted.append("location")

print()
if drifted:
    print("DRIFT DETECTED in:", drifted, "-> add new labeled data to data/houses.csv and push to GitHub")
else:
    print("No drift. Model is fine.")
