#!/usr/bin/env python3
"""Section 5.1.2: Vensim File-method ablation analysis, without fabricated data.\nSupports Time-down and Time-across sensitivity exports.

Default input file: Ablation_5_1_2.tab
Run order: 1 Full Adaptive, 2 No Information Weight, 3 No Forecast,
           4 No Decision Updating.
Output directory: Results_5_1_2
"""
from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DEFAULT_INPUT = "Ablation_5_1_2.tab"
RESULT_DIR = "Results_5_1_2"
RUN_LABELS = {
    1: "Full Adaptive",
    2: "No Information Weight",
    3: "No Forecast",
    4: "No Decision Updating",
}
STOCKS = [
    ("Products in Use", "products"),
    ("Product Service Fleet", "products"),
    ("Repair Work Backlog", "labor hours"),
    ("Recovery Backlog", "products"),
    ("Circular Product Inventory", "products"),
    ("Qualified Secondary Inventory", "kg"),
    ("Verified Product Records", "records"),
]
MECHANISM = [
    ("Agent Decision Score", "dimensionless"),
    ("Adaptive Effective Decision Score", "dimensionless"),
    ("Adaptive Information Weight", "dimensionless"),
    ("Agent Labor Transfer Rate", "labor hours/month"),
    ("Recovery Processing Capacity", "products/month"),
    ("Effective Reactive Maintenance Capacity", "labor hours/month"),
    ("Agent Predicted Recovery Backlog", "products"),
    ("Agent Predicted Repair Backlog", "labor hours"),
]
FLOWS = [
    ("Total Useful Service Delivery Rate", "service units/month"),
    ("Actual Virgin Material Use Rate", "kg/month"),
    ("Recycling Processing Rate", "products/month"),
    ("Total Qualified Secondary Material Receipt Rate", "kg/month"),
]
SWITCHES = [
    "Decision Policy Mode",
    "Adaptive Information Dependence Switch",
    "Adaptive Forecast Dependence Switch",
    "Adaptive Decision Updating Switch",
    "Second Use Demand Share",
    "Agent Planning Horizon",
    "Agent Maximum Labor Transfer Rate",
]
EXPECTED = {
    1: [2, 1, 1, 1, .15, 6, 20],
    2: [2, 0, 1, 1, .15, 6, 20],
    3: [2, 1, 0, 1, .15, 6, 20],
    4: [2, 1, 1, 0, .15, 6, 20],
}


def read_vensim_export(path: Path) -> tuple[np.ndarray, dict[int, dict[str, np.ndarray]], pd.DataFrame]:
    """Read either Vensim Time-down or Sensitivity Time-across exports.

    Time-down: 961 rows, columns Time, S1 Products in Use, ..., S4 ...
    Time-across: 4 rows, columns Simulation, <constants>, Products in Use[T1] ... [T961]
    The time-across format doesn't export numeric timestamps; we reconstruct
    the VERIFIED experiment grid INITIAL TIME=0, TIME STEP=.125, FINAL TIME=120.
    """
    data = pd.read_csv(path, sep="\t", encoding="utf-8-sig", low_memory=False)
    data.columns = [str(c).strip() for c in data.columns]
    data = data.loc[:, [not c.startswith("Unnamed:") for c in data.columns]]
    runs: dict[int, dict[str, np.ndarray]] = {n: {} for n in RUN_LABELS}

    if "Time" in data.columns:
        time = pd.to_numeric(data["Time"], errors="coerce").to_numpy(dtype=float)
        for column in data.columns:
            match = re.match(r"^S(\d+)\s+(.+)$", column)
            if match:
                n = int(match.group(1))
                variable = match.group(2).strip()
                if n in runs:
                    runs[n][variable] = pd.to_numeric(data[column], errors="coerce").to_numpy(dtype=float)
        export_format = "Time down"
    elif "Simulation" in data.columns and any(re.search(r"\[T1\]$", c) for c in data.columns):
        # Official Vensim wide/time-across sensitivity format.
        time = np.arange(961, dtype=float) * 0.125
        time_columns: dict[str, dict[int, str]] = {}
        for col in data.columns:
            match = re.fullmatch(r"(.+)\[T(\d+)\]", col)
            if match:
                time_columns.setdefault(match.group(1).strip(), {})[int(match.group(2))] = col
        for variable, columns in time_columns.items():
            if set(columns) != set(range(1, 962)):
                raise ValueError(f"{variable} has {len(columns)} time columns; expected every T1..T961.")
        const_columns = [c for c in data.columns if c != "Simulation" and not re.search(r"\[T\d+\]$", c)]
        seen = set()
        for _, row in data.iterrows():
            n = int(row["Simulation"])
            if n not in runs or n in seen:
                raise ValueError(f"Invalid or duplicate simulation number: {n}; expected 1,2,3,4.")
            seen.add(n)
            for variable, columns in time_columns.items():
                # T1 is month 0; T961 is month 120 at step 0.125.
                runs[n][variable] = pd.to_numeric(
                    row[[columns[k] for k in range(1, 962)]], errors="coerce"
                ).to_numpy(dtype=float)
            for name in const_columns:
                if pd.notna(row[name]):
                    runs[n][name] = np.full(len(time), float(row[name]), dtype=float)
        if seen != set(RUN_LABELS):
            raise ValueError(f"Missing simulation rows: {sorted(set(RUN_LABELS)-seen)}")
        export_format = "Time across (converted automatically; reconstructed 0..120 months)"
    else:
        raise ValueError(
            "Unsupported Vensim file. Export sensitivity data with Time down "
            "or with Simulation rows and variables [T1]..[T961]."
        )

    if not np.isfinite(time).all() or len(time) < 3:
        raise ValueError("Time data has missing/non-numeric values.")
    if not np.all(np.diff(time) > 0):
        raise ValueError("Time must increase monotonically.")
    if not (abs(time[0]) < 1e-6 and abs(time[-1] - 120) < 1e-5):
        raise ValueError(f"Unexpected simulation horizon: {time[0]} to {time[-1]} (expected 0 to 120).")
    if len(time) != 961 or not np.allclose(np.diff(time), .125, atol=1e-6):
        raise ValueError(f"Unexpected time grid: {len(time)} rows / step {np.median(np.diff(time))}; expected 961 / 0.125.")

    print(f"Detected Vensim export format: {export_format}")
    for n in RUN_LABELS:
        if not runs[n]:
            raise ValueError(f"Run S{n} is missing. Export four simulations in the specified order.")
        missing = [name for name, _ in STOCKS if name not in runs[n]]
        if missing:
            raise ValueError(f"Run S{n}: missing main stock variables: {missing}. Check Ablation_Outputs_5_1_2.lst.")
        for name, _ in STOCKS:
            arr = runs[n][name]
            if not np.isfinite(arr).all():
                raise ValueError(f"S{n} {name}: non-finite or blank dynamic observations.")
            if np.nanmin(arr) < -1e-6:
                warnings.warn(f"S{n} {name} has negative values. Verify physical feasibility.")
        for name in SWITCHES:
            if name in runs[n]:
                nonmissing = runs[n][name][np.isfinite(runs[n][name])]
                if not len(nonmissing):
                    warnings.warn(f"S{n} {name}: no constant value stored.")
                else:
                    actual = nonmissing[0]
                    expected = EXPECTED[n][SWITCHES.index(name)]
                    if not np.isclose(actual, expected, atol=1e-6):
                        raise ValueError(f"S{n} {name}={actual}, expected {expected}. Check scenario ordering and Vensim export.")
            else:
                warnings.warn(f"Cannot check S{n} constant '{name}' (not exported).")

    noinfo = runs[2].get("Adaptive Information Weight")
    if noinfo is not None and np.isfinite(noinfo).all() and not np.allclose(noinfo, 1, atol=2e-4):
        warnings.warn("S2 Information Weight is not 1. Verify the No Information Weight experiment.")
    held = runs[4].get("Adaptive Effective Decision Score")
    if held is not None and np.isfinite(held).all() and np.ptp(held) > 0.002:
        warnings.warn("S4 Effective Decision Score varies. No Updating should hold initial score.")
    held_transfer = runs[4].get("Agent Labor Transfer Rate")
    if held_transfer is not None and np.isfinite(held_transfer).all() and np.ptp(held_transfer) > .03:
        warnings.warn("S4 labor transfer varies; check update switch and model equations.")
    return time, runs, data


def series(run: dict[str, np.ndarray], name: str, expected_len: int) -> np.ndarray | None:
    x = run.get(name)
    if x is None or len(x) != expected_len or not np.isfinite(x).all():
        return None
    return x


def draw_panel_figure(time: np.ndarray, runs: dict[int, dict[str, np.ndarray]],
                      items: list[tuple[str, str]], title: str, target_base: Path,
                      ncols: int = 4, legend_panel: bool = False) -> None:
    count = len(items)
    nrows = int(np.ceil((count + (1 if legend_panel else 0)) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(19.2, 4.0 * nrows), squeeze=False, layout="constrained")
    axes_flat = axes.ravel()
    for idx, (name, unit) in enumerate(items):
        ax = axes_flat[idx]
        any_data = False
        for j, (n, label) in enumerate(RUN_LABELS.items()):
            x = series(runs[n], name, len(time))
            if x is None:
                continue
            ax.plot(time, x, label=label, linewidth=1.9, linestyle=["-", "--", "-.", ":"][j])
            any_data = True
        ax.set_title(f"({chr(65 + idx)}) {name}", fontsize=10, loc="left", weight="semibold")
        ax.set_xlabel("Time (months)", fontsize=9)
        ax.set_ylabel(unit, fontsize=9)
        ax.set_xlim(time[0], time[-1])
        ax.tick_params(labelsize=8)
        ax.grid(True, alpha=.18)
        if not any_data:
            ax.text(.5, .5, "Variable absent from export", ha="center", va="center", transform=ax.transAxes, fontsize=9)
    for i in range(count, len(axes_flat)):
        axes_flat[i].axis("off")
    if legend_panel and len(axes_flat) > count:
        handles, labels = axes_flat[0].get_legend_handles_labels()
        axes_flat[count].legend(handles, labels, loc="center", frameon=False, title="Ablation scenarios", fontsize=10)
    else:
        handles, labels = axes_flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside upper center", ncol=4, frameon=False)
    fig.suptitle(title, fontsize=15, weight="bold")
    fig.savefig(target_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(target_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def integrate(y: np.ndarray | None, t: np.ndarray) -> float:
    if y is None:
        return float("nan")
    return float(np.sum(np.diff(t) * (y[:-1] + y[1:]) / 2.0))


def finite_final(v: np.ndarray | None) -> float:
    return float(v[-1]) if v is not None else float("nan")


def summary(time: np.ndarray, runs: dict[int, dict[str, np.ndarray]], dest: Path) -> None:
    rows = []
    for n, name in RUN_LABELS.items():
        r = runs[n]
        service = integrate(series(r, "Total Useful Service Delivery Rate", len(time)), time)
        virgin = integrate(series(r, "Actual Virgin Material Use Rate", len(time)), time)
        recycler = integrate(series(r, "Recycling Processing Rate", len(time)), time)
        second = integrate(series(r, "Second Use Reentry Rate", len(time)), time)
        secondary = integrate(series(r, "Total Qualified Secondary Material Receipt Rate", len(time)), time)
        labor = series(r, "Agent Labor Transfer Rate", len(time))
        repair = series(r, "Repair Work Backlog", len(time))
        recovery = series(r, "Recovery Backlog", len(time))
        records = series(r, "Verified Product Records", len(time))
        rows.append({
            "Run": n,
            "Scenario": name,
            "Cumulative Useful Service (service units)": service,
            "Cumulative Virgin Material (kg)": virgin,
            "Circular Resource Productivity (service units/kg)": service / virgin if virgin > 0 else float("nan"),
            "Cumulative Recycling (products)": recycler,
            "Cumulative Second Use Reentry (products)": second,
            "Cumulative Secondary Material Receipt (kg)": secondary,
            "Repair Backlog Final (labor hours)": finite_final(repair),
            "Recovery Backlog Final (products)": finite_final(recovery),
            "Verified Records Final (records)": finite_final(records),
            "Mean Labor Transfer (labor hours/month)": integrate(labor, time)/(time[-1]-time[0]) if labor is not None else float("nan"),
            "Labor Transfer Initial (labor hours/month)": float(labor[0]) if labor is not None else float("nan"),
            "Labor Transfer Final (labor hours/month)": finite_final(labor),
            "Peak Repair Backlog (labor hours)": float(np.max(repair)) if repair is not None else float("nan"),
            "Peak Recovery Backlog (products)": float(np.max(recovery)) if recovery is not None else float("nan"),
            "Cumulative Repair Backlog (labor-hour months)": integrate(repair, time),
            "Cumulative Recovery Backlog (product months)": integrate(recovery, time),
        })
    out = pd.DataFrame(rows)
    out.to_csv(dest / "Table_5_1_2_Ablation_Summary.csv", index=False, encoding="utf-8-sig", float_format="%.7g")
    base = out.iloc[0]
    deltas = []
    keys = [c for c in out.columns if c not in ("Run", "Scenario")]
    for _, rr in out.iloc[1:].iterrows():
        record = {"Scenario": rr["Scenario"], "Reference": base["Scenario"]}
        for key in keys:
            bv = base[key]; rv = rr[key]
            record[f"{key}: difference from Full Adaptive"] = rv - bv
            record[f"{key}: percent difference from Full Adaptive"] = (rv - bv)/abs(bv)*100 if pd.notna(bv) and bv != 0 else float("nan")
        deltas.append(record)
    pd.DataFrame(deltas).to_csv(dest / "Table_5_1_2_Ablation_Differences.csv", index=False, encoding="utf-8-sig", float_format="%.7g")


def main() -> int:
    source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_INPUT)
    if not source.is_file():
        print(f"ERROR: Can't find {source}. Export the four Vensim sensitivity runs as '{DEFAULT_INPUT}'.")
        return 2
    out = source.resolve().parent / RESULT_DIR
    out.mkdir(exist_ok=True)
    try:
        with warnings.catch_warnings(record=True) as warnings_seen:
            warnings.simplefilter("always")
            time, runs, raw = read_vensim_export(source)
            draw_panel_figure(time, runs, STOCKS,
                              "Decision-Making Mechanism Ablation | Seven System Stocks (120 months)",
                              out / "Figure_5_1_2_Seven_Stocks", legend_panel=True)
            draw_panel_figure(time, runs, MECHANISM,
                              "Supplementary | Decision Mechanism Diagnostics",
                              out / "Figure_S3_Decision_Mechanism", ncols=4)
            draw_panel_figure(time, runs, FLOWS,
                              "Supplementary | Operational Flow Responses",
                              out / "Figure_S4_Operational_Flows", ncols=2)
            summary(time, runs, out)
            lines = [
                "Section 5.1.2 – DATA QUALITY CHECK",
                f"Input: {source.name}",
                f"Rows: {len(time)}; Start: {time[0]:g}; End: {time[-1]:g}; Step: {time[1]-time[0]:g}",
                "Expected order: S1 Full Adaptive; S2 No Information Weight; S3 No Forecast; S4 No Decision Updating",
                "S4 raw Agent Decision Score may change: the Effective Decision Score is the frozen variable.",
                "All seven stocks must be present; supplementary series may be absent but are then marked as missing.",
                "Table circular resource productivity = time-integral useful service / time-integral virgin material.",
                "Model validity, mass conservation and integration-error tests are not proven by these plots.",
                "",
                "WARNINGS:",
                *([str(w.message) for w in warnings_seen] if warnings_seen else ["None"]),
            ]
            (out / "Validation_5_1_2.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            for warning in warnings_seen:
                print("WARNING:", warning.message)
    except (ValueError, OSError, KeyError) as exc:
        print("ERROR:", exc)
        return 1
    print("OK: Generated all figures, PDF copies, two CSV tables, and validation log in:")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
