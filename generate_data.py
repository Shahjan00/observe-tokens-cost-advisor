import pandas as pd
import numpy as np
import os

os.makedirs("data", exist_ok=True)
np.random.seed(42)

# AWS Cost and Usage Report
cur = pd.DataFrame({
    "resource_id": ["EC2-01", "EC2-02", "EC2-03", "EC2-04"],
    "service": ["EC2", "EC2", "EC2", "EC2"],
    "monthly_cost": [200, 150, 300, 100]
})

cur.to_csv("data/cur.csv", index=False)


# Infrastructure telemetry
telemetry = []

for resource, cpu, memory in [
    ("EC2-01", 15, 20),
    ("EC2-02", 70, 75),
    ("EC2-03", 10, 15),
    ("EC2-04", 60, 65)
]:
    for day in range(30):
        telemetry.append({
            "resource_id": resource,
            "cpu": np.random.normal(cpu, 3),
            "memory": np.random.normal(memory, 3),
            "latency": np.random.randint(50, 200),
            "error_rate": np.random.uniform(0, 1)
        })

pd.DataFrame(telemetry).to_csv(
    "data/telemetry.csv", index=False
)


# AI usage records
ai = pd.DataFrame({
    "application": np.random.choice(
        ["Chatbot", "Document AI", "Support Bot"], 1000
    ),
    "model": np.random.choice(
        ["large-model", "small-model"], 1000
    ),
    "task": np.random.choice(
        ["simple", "complex"], 1000
    ),
    "input_tokens": np.random.randint(500, 5000, 1000),
    "output_tokens": np.random.randint(100, 1000, 1000),
    "latency": np.random.randint(200, 3000, 1000),
    "prompt_id": np.random.randint(1, 300, 1000),
    "retries": np.random.randint(0, 4, 1000)
})

ai.to_csv("data/ai_usage.csv", index=False)

print("Datasets generated successfully!")