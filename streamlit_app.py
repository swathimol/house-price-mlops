import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from scipy.stats import chi2_contingency, ks_2samp

st.title("House Price App")

model = joblib.load("model/model.joblib")
train = pd.read_csv("data/houses.csv")
LOG = "logs/requests.csv"
COLS = ["sqft", "bedrooms", "age", "location"]

st.caption(f"Model trained on {len(train)} houses. Largest in training data: {train['sqft'].max():,.0f} sq ft.")
tab1, tab2 = st.tabs(["Predict", "Drift check"])

# ---------- Tab 1: predict, and save every request ----------
with tab1:
    sqft = st.number_input("Square feet", 300, 20000, 1500)
    bedrooms = st.number_input("Bedrooms", 1, 10, 3)
    age = st.number_input("Age (years)", 0, 200, 10)
    location = st.selectbox("Location", ["Downtown", "Suburb", "Village"])

    if st.button("Predict"):
        row = pd.DataFrame([[sqft, bedrooms, age, location]], columns=COLS)
        price = model.predict(row)[0]
        st.success(f"Predicted price: {price:,.0f}")

        os.makedirs("logs", exist_ok=True)               # the request log
        row.to_csv(LOG, mode="a", header=not os.path.exists(LOG), index=False)

# ---------- Tab 2: compare saved requests with training data ----------
with tab2:
    st.write("Compares the houses people asked about with the training data.")
    use_sample = st.checkbox("Use sample new data (data/new_data.csv) for a demo")

    if use_sample:
        new = pd.read_csv("data/new_data.csv")[COLS]
    elif os.path.exists(LOG):
        new = pd.read_csv(LOG)
    else:
        new = pd.DataFrame(columns=COLS)

    st.write(f"Requests available: **{len(new)}**")

    if len(new) < 30:
        st.info("Need at least 30 requests. Make predictions in the first tab, or tick the sample box.")
    else:
        rows = []
        for col in ["sqft", "bedrooms", "age"]:
            p = ks_2samp(train[col], new[col]).pvalue
            rows.append([col, round(train[col].mean(), 1), round(new[col].mean(), 1), round(p, 4), p < 0.05])
        table = pd.crosstab(pd.concat([train["location"], new["location"]]),
                            ["train"] * len(train) + ["new"] * len(new))
        p = chi2_contingency(table)[1]
        rows.append(["location", np.nan, np.nan, round(p, 4), p < 0.05])

        result = pd.DataFrame(rows, columns=["column", "train mean", "new mean", "p-value", "drift?"])
        st.dataframe(result, hide_index=True)

        drifted = result.loc[result["drift?"], "column"].tolist()
        if drifted:
            st.error(f"DRIFT DETECTED in: {drifted}. Add new labeled data to data/houses.csv and push to GitHub.")
        else:
            st.success("No drift. The model is fine.")

        bins = np.histogram_bin_edges(pd.concat([train["sqft"], new["sqft"]]), bins=25)
        chart = pd.DataFrame({
            "training": np.histogram(train["sqft"], bins, density=True)[0],
            "new": np.histogram(new["sqft"], bins, density=True)[0],
        }, index=bins[:-1].round(0))
        st.write("sqft: training vs new (two separate humps means drift)")
        st.line_chart(chart)
