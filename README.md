# CloudLens

Cloud and AI Cost Optimization System.

## Run

```bash
pip install -r requirements.txt
python generate_data.py
streamlit run app.py
```

Upload AWS CUR, telemetry, and AI usage CSV files in the sidebar, or use demo data.

CloudLens calculates AI token cost, finds low-use EC2 resources from P95 CPU and memory, detects simple tasks on large models, repeated prompts, and retry waste, ranks recommendations by saving times confidence, removes overlapping savings, and flags unusual AI usage with Isolation Forest.

Prototype limits: synthetic data, illustrative pricing, heuristic confidence, estimated savings. Owner accepts or rejects every recommendation.
