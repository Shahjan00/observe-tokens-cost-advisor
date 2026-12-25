import streamlit as st
import pandas as pd
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="CloudLens", layout="wide")

st.title("CloudLens")
st.caption("Cloud & AI Cost Optimization System")

st.sidebar.header("Upload Datasets")

cur_file = st.sidebar.file_uploader("AWS CUR", type="csv")
telemetry_file = st.sidebar.file_uploader("Telemetry", type="csv")
ai_file = st.sidebar.file_uploader("AI Usage", type="csv")

cur = pd.read_csv(cur_file or "data/cur.csv")
telemetry = pd.read_csv(telemetry_file or "data/telemetry.csv")
ai = pd.read_csv(ai_file or "data/ai_usage.csv")

st.sidebar.info("Demo data is used for files not uploaded.")

pricing = {
    "large-model": (3, 15),
    "small-model": (0.25, 1.25)
}

def calculate_cost(row):
    input_price, output_price = pricing[row["model"]]

    return (
        row["input_tokens"] * input_price +
        row["output_tokens"] * output_price
    ) / 1_000_000

ai["cost"] = ai.apply(calculate_cost, axis=1)
ai["total_cost"] = ai["cost"] * (1 + ai["retries"])

infra_cost = cur["monthly_cost"].sum()
ai_cost = ai["total_cost"].sum()

recommendations = []

def recommend(target, action, saving, confidence, impact, reason):
    recommendations.append({
        "Target": target,
        "Action": action,
        "Monthly Saving": round(saving, 2),
        "Confidence": confidence,
        "Impact": impact,
        "Rationale": reason
    })

for _, resource in cur.iterrows():

    metrics = telemetry[telemetry["resource_id"] == resource["resource_id"]]

    cpu = metrics["cpu"].quantile(0.95)
    memory = metrics["memory"].quantile(0.95)

    if cpu < 30 and memory < 40:

        recommend(
            resource["resource_id"],
            "Rightsize instance",
            resource["monthly_cost"] * 0.40,
            0.90,
            "Low estimated risk; load test required",
            f"P95 CPU: {cpu:.1f}%, Memory: {memory:.1f}%"
        )

for app, group in ai.groupby("application"):

    expensive = group[
        (group["task"] == "simple") &
        (group["model"] == "large-model")
    ]

    if not expensive.empty:

        alternative = expensive.copy()
        alternative["model"] = "small-model"

        saving = (
            expensive["cost"].sum() -
            alternative.apply(calculate_cost, axis=1).sum()
        )

        recommend(
            app,
            "Switch to cheaper model",
            saving,
            0.85,
            "Quality validation required",
            f"{len(expensive)} simple tasks use expensive models"
        )

    repeated = group[
        group.duplicated(["prompt_id", "model"], keep="first")
    ]

    if not repeated.empty:

        recommend(
            app,
            "Enable response caching",
            repeated["cost"].sum() * 0.50,
            0.75,
            "Lower latency; validate response freshness",
            f"{len(repeated)} repeated prompts detected"
        )

    retry_cost = (group["cost"] * group["retries"]).sum()

    if retry_cost > 0:

        recommend(
            app,
            "Reduce unnecessary retries",
            retry_cost * 0.50,
            0.80,
            "Lower latency; preserve necessary retries",
            f"{group['retries'].sum()} retry attempts detected"
        )

features = ai[[
    "input_tokens", "output_tokens",
    "latency", "retries", "total_cost"
]]

model = IsolationForest(contamination=0.05, random_state=42)

ai["anomaly"] = model.fit_predict(features)

anomalies = ai[ai["anomaly"] == -1]

results = pd.DataFrame(recommendations)

saving = 0

if not results.empty:

    results["Score"] = results["Monthly Saving"] * results["Confidence"]

    results = results.sort_values("Score", ascending=False)

    saving = results.drop_duplicates("Target")["Monthly Saving"].sum()

a, b, c = st.columns(3)

a.metric("Monthly Spend", f"${infra_cost + ai_cost:.2f}")
b.metric("Potential Savings", f"${saving:.2f}")
c.metric("AI Anomalies", len(anomalies))

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Cost Breakdown")

    st.bar_chart(pd.Series({
        "Infrastructure": infra_cost,
        "AI Workloads": ai_cost
    }))

with right:
    st.subheader("AI Cost by Application")
    st.bar_chart(ai.groupby("application")["total_cost"].sum())

st.subheader("Optimization Recommendations")

if results.empty:
    st.info("No optimization opportunities detected.")

else:
    for _, row in results.iterrows():

        key = row["Target"] + row["Action"]

        with st.expander(
            f"{row['Action']} | {row['Target']} | "
            f"${row['Monthly Saving']:.2f}/month"
        ):

            st.write("**Confidence:**", f"{row['Confidence']:.0%}")
            st.write("**Expected Impact:**", row["Impact"])
            st.write("**Rationale:**", row["Rationale"])

            st.radio(
                "Owner Decision",
                ["Pending", "Accept", "Reject"],
                key=key,
                horizontal=True
            )

st.subheader("ML Detected Anomalies")

st.caption(
    "Isolation Forest identifies unusual AI usage patterns."
)

st.dataframe(
    anomalies.drop(columns=["anomaly"]),
    hide_index=True
)

st.caption(
    "Prototype: synthetic data, illustrative pricing, "
    "heuristic confidence and estimated savings."
)