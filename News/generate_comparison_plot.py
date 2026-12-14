"""
Standalone script to generate news_model_comparison.png from hardcoded results.
Normal price type only, accuracy by horizon.
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_PATH = Path(__file__).resolve().parent / "Results" / "figures" / "news_model_comparison.png"

# Results: normal price type only, extracted from results table
data = {
    # model_name: {horizon: accuracy}
    'GradientBoosting':  {1: 0.5346, 3: 0.5252, 7: 0.6006},
    'LogisticRegression':{1: 0.5629, 3: 0.5472, 7: 0.5220},
    'LinearRegression':  {1: 0.5597, 3: 0.5409, 7: 0.5220},
    'RandomForest':      {1: 0.5409, 3: 0.5094, 7: 0.5189},
}

horizons    = [1, 3, 7]
model_names = list(data.keys())
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']

fig, ax = plt.subplots(figsize=(10, 6))
x = np.arange(len(horizons))
width = 0.18

for i, model_name in enumerate(model_names):
    accs = [data[model_name][h] for h in horizons]
    offset = (i - (len(model_names) - 1) / 2) * width
    ax.bar(x + offset, accs, width, label=model_name,
           color=colors[i], alpha=0.8)

ax.axhline(y=0.5, color='black', linestyle='--', linewidth=1, label='Random baseline (50%)')
ax.set_xlabel('Forecast Horizon (days)')
ax.set_ylabel('Accuracy')
ax.set_title('News Sentiment Model Accuracy by Forecast Horizon\n(Normal Price Type)', fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels([f'{h}-day' for h in horizons])
ax.legend(loc='upper left')
ax.set_ylim([0.45, 0.70])
ax.yaxis.grid(True, alpha=0.3)
plt.tight_layout()

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches='tight')
plt.close()
print(f"Saved: {OUTPUT_PATH}")
