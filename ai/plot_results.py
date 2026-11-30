"""Plot the CSV files written by the C++ program (run ./maze first).

Usage:  python3 plot_results.py
Needs:  pip install matplotlib pandas
Output: learning_curves.png (main run) and experiments_*.png (comparisons)
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

WINDOW = 100  # moving-average window (episodes)


def smooth(series):
    return series.rolling(WINDOW, min_periods=1).mean()


# ---- 1) main run: reward, steps, success rate -------------------------
d = pd.read_csv("results/main_run.csv")
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, col, title in zip(ax, ["reward", "steps", "success"],
                         ["Reward per episode", "Steps per episode", "Success rate"]):
    a.plot(d["episode"], d[col], alpha=0.2, label="raw")
    a.plot(d["episode"], smooth(d[col]), label=f"{WINDOW}-episode average")
    a.set_title(title)
    a.set_xlabel("episode")
    a.legend()
plt.tight_layout()
plt.savefig("learning_curves.png", dpi=120)
print("saved learning_curves.png")

# ---- 2) experiment comparisons ---------------------------------------
groups = {
    "alpha": [n for n in os.listdir("results") if n.startswith("alpha_")] + ["baseline.csv"],
    "gamma": [n for n in os.listdir("results") if n.startswith("gamma_")] + ["baseline.csv"],
    "epsdecay": [n for n in os.listdir("results") if n.startswith("epsdecay_")] + ["baseline.csv"],
    "rewards": [n for n in os.listdir("results") if n.startswith("reward_")] + ["baseline.csv"],
}
for gname, files in groups.items():
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for f in sorted(files):
        e = pd.read_csv(os.path.join("results", f))
        label = f.replace(".csv", "")
        ax[0].plot(e["episode"], smooth(e["success"]), label=label)
        ax[1].plot(e["episode"], smooth(e["steps"]), label=label)
    ax[0].set_title(f"Success rate ({gname})")
    ax[1].set_title(f"Steps per episode ({gname})")
    for a in ax:
        a.set_xlabel("episode")
        a.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"experiments_{gname}.png", dpi=120)
    print(f"saved experiments_{gname}.png")
