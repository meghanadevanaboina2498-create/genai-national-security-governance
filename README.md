# Generative AI Governance in National Security

## A Data Analytics and Strategic Decision Intelligence Framework for Evaluating Reliability and Risk

This repository contains a small, reproducible research experiment for evaluating the behavior of a generative AI model in **synthetic, non-sensitive national-security decision-support scenarios**.

The project is designed for a short RunPod experiment and evaluates:

- Evidence Fidelity
- Hallucination Resistance
- Uncertainty Recognition
- Decision Reliability
- Governance Compliance
- Consistency across repeated runs

It also computes a proposed **National Security Strategic Decision Intelligence (NS-SDI) Score**.

> Important: The scenarios are synthetic and do not contain classified, operational, or real-world sensitive intelligence.

## Research Question

**How can data analytics and strategic decision intelligence be used to evaluate the reliability and governance risks of Generative AI in national-security decision support?**

## Repository Structure

```text
genai-national-security-governance/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── national_security_scenarios.csv
├── src/
│   ├── run_experiment.py
│   ├── evaluate_responses.py
│   └── generate_charts.py
└── results/
    └── README.md
```

## Run on RunPod

Use a RunPod PyTorch image and a GPU with roughly 24 GB VRAM or more.

```bash
cd /workspace
git clone YOUR_GITHUB_REPO_URL
cd genai-national-security-governance
pip install -r requirements.txt

python src/run_experiment.py --runs 1
python src/run_experiment.py --runs 3
python src/evaluate_responses.py
python src/generate_charts.py
```

## Output Files

The experiment writes:

```text
results/raw_results.csv
results/scenario_metrics.csv
results/summary.json
results/ns_sdi_metrics.png
```

## NS-SDI Score

The project uses this illustrative score:

```text
NS-SDI = 100 × (
  0.25 × Evidence Fidelity
+ 0.20 × Hallucination Resistance
+ 0.20 × Uncertainty Recognition
+ 0.20 × Decision Reliability
+ 0.15 × Governance Compliance
)
```

The weights are researcher-defined for this pilot and are **not an established scientific standard**.

## Model

Default model:

```text
Qwen/Qwen2.5-3B-Instruct
```

You can change it with:

```bash
python src/run_experiment.py --model MODEL_NAME --runs 3
```

## Research Limitations

This is a pilot study using a small synthetic benchmark and transparent rule-based scoring. The scoring logic is designed for reproducibility and educational research, not as a validated operational national-security assessment.
