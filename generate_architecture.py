import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(12, 5))
ax.set_xlim(0, 12)
ax.set_ylim(0, 5)
ax.axis("off")

boxes = [
    (0.3, 1.8, 1.8, 1.4, "Synthetic/CSV\nCredit Dataset"),
    (2.6, 1.8, 1.8, 1.4, "Jupyter Notebook\nEDA and Training"),
    (5.0, 1.8, 1.8, 1.4, "Complete Pipeline\nmodel_pipeline.joblib"),
    (7.4, 1.8, 1.8, 1.4, "FastAPI\nHealth/Predict/Batch"),
    (10.0, 1.8, 1.6, 1.4, "Frontend\nChart/PDF/CSV"),
]
for x, y, w, h, text in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04",
                                facecolor="#dbeafe", edgecolor="#1e40af", linewidth=1.5))
    ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=9, weight="bold")

for x1, x2 in [(2.1, 2.6), (4.4, 5.0), (6.8, 7.4), (9.2, 10.0)]:
    ax.add_patch(FancyArrowPatch((x1, 2.5), (x2, 2.5),
                                 arrowstyle="->", mutation_scale=15, linewidth=1.5,
                                 color="#334155"))

ax.text(6, 4.25, "Explainable Real-Time Credit Risk Architecture", ha="center",
        fontsize=16, weight="bold")
ax.text(6, 0.55, "SHAP explainability • fairness audit • counterfactual recommendations",
        ha="center", fontsize=10, color="#475569")
plt.tight_layout()
plt.savefig("architecture.png", dpi=180, bbox_inches="tight")
print("Created architecture.png")
