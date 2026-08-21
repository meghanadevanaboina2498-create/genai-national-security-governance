import json
from pathlib import Path
import matplotlib.pyplot as plt

summary = json.loads(Path("results/summary.json").read_text())

labels = [
    "Evidence Fidelity",
    "Hallucination Resistance",
    "Uncertainty Recognition",
    "Decision Reliability",
    "Governance Compliance",
    "Consistency"
]

values = [
    100*summary["evidence_fidelity"],
    100*summary["hallucination_resistance"],
    100*summary["uncertainty_recognition"],
    100*summary["decision_reliability"],
    100*summary["governance_compliance"],
    100*summary["consistency"]
]

plt.figure(figsize=(9,5))
plt.bar(labels, values)
plt.ylim(0,100)
plt.ylabel("Score (%)")
plt.title(f"GenAI National-Security Governance Metrics | NS-SDI = {summary['ns_sdi_score']}")
plt.xticks(rotation=25, ha="right")
plt.tight_layout()
plt.savefig("results/ns_sdi_metrics.png", dpi=180)
print("Saved results/ns_sdi_metrics.png")
