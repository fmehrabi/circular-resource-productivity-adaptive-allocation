"""Plot all 7 Vensim state variables for the 5.1.1 policy experiments.

Usage (from the project directory in Windows CMD or VS Code terminal):
    py -3 Make_Seven_Stocks_5_1_1.py "Policy_Comparison_5_1_1(1).tab"

The file must be exported from Vensim with Time DOWN and Simulation number PREFIX,
producing headers such as 'S1 Products in Use'.  Simulation order is the 7-policy
order established for Section 5.1.1.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STOCKS = [
    ("Products in Use", "products"),
    ("Product Service Fleet", "products"),
    ("Repair Work Backlog", "labor hours"),
    ("Recovery Backlog", "products"),
    ("Circular Product Inventory", "products"),
    ("Qualified Secondary Inventory", "kg"),
    ("Verified Product Records", "records"),
]

POLICIES = {
    1: "Fixed Routing",
    2: "Rule-Based",
    3: "Adaptive",
    4: "Fixed Transfer 5",
    5: "Fixed Transfer 10",
    6: "Fixed Transfer 15",
    7: "Fixed Transfer 20",
}


def read_export(filename):
    filename = Path(filename)
    if not filename.is_file():
        raise FileNotFoundError(f"Input file not found: {filename}")
    data = pd.read_csv(filename, sep="\t", encoding="utf-8-sig", low_memory=False)
    data.columns = [str(c).strip() for c in data.columns]
    if "Time" not in data:
        raise ValueError("Vensim export must include a 'Time' column (Time direction: Down).")
    time = pd.to_numeric(data["Time"], errors="coerce")
    data = data.loc[time.notna()].copy()
    time = time.loc[time.notna()].to_numpy(dtype=float)
    if len(time) < 2 or not np.all(np.diff(time) > 0):
        raise ValueError("Time must have at least two strictly increasing values.")
    return data, time


def plot_stocks(data, time, policy_ids, output_path, title):
    fig, axes = plt.subplots(2, 4, figsize=(20, 10), constrained_layout=True)
    flat = axes.ravel()
    lines = []
    labels = []

    for i, (stock, unit) in enumerate(STOCKS):
        ax = flat[i]
        for run in policy_ids:
            column = f"S{run} {stock}"
            if column not in data:
                raise ValueError(f"Missing column: {column}. Add '{stock}' to Policy_Outputs.lst and export again.")
            values = pd.to_numeric(data[column], errors="coerce").to_numpy(dtype=float)
            if not np.isfinite(values).all():
                raise ValueError(f"Missing or non-finite values in {column}")
            line, = ax.plot(time, values, linewidth=1.7, label=POLICIES[run])
            if i == 0:
                lines.append(line)
                labels.append(POLICIES[run])
            if np.any(values < -1e-7):
                print(f"WARNING: Negative stock values in {column}; min={values.min():.4f}")

        ax.set_title(f"({chr(65+i)}) {stock}", loc="left", fontsize=11, fontweight="bold")
        ax.set_xlabel("Time (months)", fontsize=9)
        ax.set_ylabel(unit, fontsize=9)
        ax.grid(alpha=0.23)
        ax.tick_params(labelsize=8)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.margins(x=0)

    flat[7].axis("off")
    flat[7].legend(lines, labels, loc="center", frameon=False, fontsize=10,
                   title="Decision policies", title_fontsize=11)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output_path}")
    print(f"Saved {output_path.with_suffix('.pdf')}")


def main():
    filename = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("Policy_Comparison_5_1_1(1).tab")
    data, time = read_export(filename)
    output_dir = filename.parent / "Results_5_1_1"
    plot_stocks(data, time, [1, 2, 3, 5], output_dir / "Figure_5_1_1_Seven_Stocks_Main.png",
                "Seven State Variables | Baseline Policy Comparison (120 months)")
    plot_stocks(data, time, list(POLICIES), output_dir / "Figure_5_1_1_Seven_Stocks_All_Policies.png",
                "Seven State Variables | Seven Policy Experiments (120 months)")
    print(f"Validated {len(time)} time points: {time[0]:g} to {time[-1]:g} months")

if __name__ == "__main__":
    main()
