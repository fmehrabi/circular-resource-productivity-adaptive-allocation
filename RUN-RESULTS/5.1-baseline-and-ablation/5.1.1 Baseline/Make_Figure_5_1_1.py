"""Section 5.1.1: analyze genuine Vensim sensitivity results. No synthetic study results.

Usage:
  python Make_Figure_5_1_1.py Policy_Comparison_5_1_1.tab

Expected Vensim export: Sensitivity results, all times, 'Modify variable names
by Simulation number', 'Prefix', time DOWN, tab-delimited, decimal dot.
Also supports the transposed variable-rows/time-columns export format.
"""
from __future__ import annotations
import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

POLICIES = {
    1: "Fixed Routing",
    2: "Rule-Based",
    3: "Adaptive",
    4: "Fixed Transfer 5",
    5: "Fixed Transfer 10",
    6: "Fixed Transfer 15",
    7: "Fixed Transfer 20",
}
MAIN_RUNS = [1, 2, 3, 5]
MAIN_METRICS = [
    ("Total Useful Service Delivery Rate", "Useful service", "service units / month"),
    ("Actual Virgin Material Use Rate", "Virgin material use", "kg / month"),
    ("Recovery Backlog", "Recovery backlog", "products"),
    ("Repair Work Backlog", "Repair backlog", "labor hours"),
    ("Recycling Processing Rate", "Recycling processing", "products / month"),
    ("Agent Labor Transfer Rate", "Labor transfer", "labor hours / month"),
]
RATE_METRICS = [
    "Total Useful Service Delivery Rate", "Actual Virgin Material Use Rate",
    "Recycling Processing Rate", "Second Use Reentry Rate",
    "Total Qualified Secondary Material Receipt Rate",
]
STOCK_METRICS = ["Recovery Backlog", "Repair Work Backlog", "Products in Use",
                 "Product Service Fleet", "Circular Product Inventory",
                 "Qualified Secondary Inventory", "Verified Product Records"]


def split_variable(col: str):
    col = str(col).strip()
    m = re.fullmatch(r"S\s*(\d+)\s+(.+)", col, re.I)
    if m:
        return int(m.group(1)), m.group(2).strip()
    m = re.fullmatch(r"(.+)\[S(\d+)\]", col, re.I)
    if m:
        return int(m.group(2)), m.group(1).strip()
    return None


def load_sensitivity(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Export file not found: {path}. Export the Vensim sensitivity dataset first.")
    raw = pd.read_csv(path, sep='\t', encoding='utf-8-sig', dtype=str, keep_default_na=False)
    raw = raw.loc[:, [str(c).strip() != "" for c in raw.columns]]
    if raw.shape[1] < 2:
        raise ValueError("Expected TAB-delimited export with multiple columns (not CSV).")
    first_col = raw.columns[0]
    first_name = str(first_col).strip().lower()
    time_down = 'time' in first_name or first_name in ('', 'time (month)')
    if time_down:
        data = raw.copy()
        data.columns = [str(c).strip() for c in data.columns]
        t = pd.to_numeric(data.iloc[:,0], errors='coerce')
        if t.notna().sum() < 2:
            time_down = False
    if not time_down:
        # Vensim orientation with variable labels down, numeric TIME across columns.
        potential_times = pd.to_numeric(pd.Index(raw.columns[1:]), errors='coerce')
        if pd.isna(potential_times).any():
            raise ValueError("Could not locate a numeric Time axis. Export with Simulation number PREFIX and Time DOWN.")
        data = raw.set_index(raw.columns[0]).T
        data.index.name = 'Time'
        data.reset_index(inplace=True)
        data.columns = [str(c).strip() for c in data.columns]
    numeric_time = pd.to_numeric(data.iloc[:,0], errors='coerce')
    valid = numeric_time.notna()
    data = data.loc[valid].copy()
    t = numeric_time.loc[valid].to_numpy(dtype=float)
    if not len(t) or not np.all(np.isfinite(t)):
        raise ValueError("Time series is empty or invalid.")
    if not np.all(np.diff(t) > 0):
        raise ValueError("Time must be strictly increasing.")
    series = {}
    for col in data.columns[1:]:
        k = split_variable(col)
        if k is not None:
            numeric_vals = pd.to_numeric(data[col], errors='coerce')
            # Vensim Export Dataset writes time-invariant Constant values
            # only in the first row and leaves later cells blank. Expand ONLY
            # these verified single-value columns to all simulation times.
            if (numeric_vals.notna().sum() == 1 and
                pd.notna(numeric_vals.iloc[0]) and
                numeric_vals.iloc[1:].isna().all()):
                vals = np.full(len(t), float(numeric_vals.iloc[0]))
            else:
                vals = numeric_vals.to_numpy(dtype=float)
            if np.isnan(vals).any() or not np.isfinite(vals).all():
                raise ValueError(f"Invalid or missing values in: {col}")
            series[k] = vals
    if not series:
        raise ValueError("No S1..., S2... variables found. Use 'Modify variable names by: Simulation number; Prefix'.")
    expected = [(rid, m) for rid in POLICIES for m,_,_ in MAIN_METRICS]
    expected += [(rid, m) for rid in POLICIES for m in RATE_METRICS + STOCK_METRICS]
    missing = sorted({(rid,m) for rid,m in expected if (rid,m) not in series})
    if missing:
        preview = ", ".join(f"S{rid} {m}" for rid,m in missing[:8])
        raise ValueError(f"Missing required series ({len(missing)}): {preview} ... Check Policy_Outputs.lst and model variable names.")
    expected_modes = [0, 1, 2, 3, 3, 3, 3]
    expected_fixed = [0, 0, 0, 5, 10, 15, 20]
    for run_id, (policy_mode, transfer_rate) in enumerate(zip(expected_modes, expected_fixed), start=1):
        mode = series.get((run_id, 'Decision Policy Mode'))
        fixed = series.get((run_id, 'Fixed Labor Transfer Rate'))
        if mode is None or fixed is None:
            raise ValueError(f'Missing scenario settings for S{run_id}.')
        if not np.allclose(mode, policy_mode, atol=1e-9) or not np.allclose(fixed, transfer_rate, atol=1e-9):
            raise ValueError(f'S{run_id} scenario values do not match the expected Policy_Values.tab. Review labels.')
    if len(t) != 961 or abs(t[0]) > 1e-8 or abs(t[-1]-120) > 1e-8:
        print(f"WARNING: Expected 961 points (0..120 by 0.125); received {len(t)}, {t[0]}..{t[-1]}.")
    if np.max(np.abs(np.diff(t) - np.median(np.diff(t)))) > 1e-9:
        print("WARNING: Time spacing is not uniform. Numerical integration uses actual time values.")
    return t, series


def integral(y, t):
    if hasattr(np, 'trapezoid'):
        return float(np.trapezoid(y,t))
    return float(np.trapz(y,t))


def generate_summary(t, series):
    rows=[]
    for rid,name in POLICIES.items():
        g=lambda m: series[(rid,m)]
        service=integral(g('Total Useful Service Delivery Rate'),t)
        virgin=integral(g('Actual Virgin Material Use Rate'),t)
        if virgin <= 0:
            raise ValueError(f"Nonpositive cumulative virgin material for policy {name}; cannot compute CRP.")
        rec=g('Recovery Backlog'); repair=g('Repair Work Backlog')
        rows.append({
            'Run': rid, 'Policy':name,
            'Cumulative Useful Service (service units)':service,
            'Cumulative Virgin Material (kg)':virgin,
            'Circular Resource Productivity (service units/kg)':service/virgin,
            'Final Recovery Backlog (products)':float(rec[-1]),
            'Peak Recovery Backlog (products)':float(rec.max()),
            'Time Integrated Recovery Backlog (product-months)':integral(rec,t),
            'Final Repair Work Backlog (labor hours)':float(repair[-1]),
            'Peak Repair Work Backlog (labor hours)':float(repair.max()),
            'Time Integrated Repair Backlog (labor-hour-months)':integral(repair,t),
            'Cumulative Recycling Processing (products)':integral(g('Recycling Processing Rate'),t),
            'Cumulative Second-Use Reentry (products)':integral(g('Second Use Reentry Rate'),t),
            'Cumulative Qualified Secondary Material Receipt (kg)':integral(g('Total Qualified Secondary Material Receipt Rate'),t),
            'Initial Labor Transfer Rate (labor hours/month)':float(g('Agent Labor Transfer Rate')[0]),
            'Final Labor Transfer Rate (labor hours/month)':float(g('Agent Labor Transfer Rate')[-1]),
        })
        for stock in STOCK_METRICS:
            if np.min(g(stock)) < -1e-7:
                print(f"WARNING: Negative {stock} for {name}: {np.min(g(stock))}")
    summary=pd.DataFrame(rows)
    ref=float(summary.loc[summary['Run']==2,'Circular Resource Productivity (service units/kg)'].iloc[0])
    summary['CRP Change vs Rule-Based (%)']=100*(summary['Circular Resource Productivity (service units/kg)']/ref-1)
    return summary


def plot_main(t,series,out):
    fig, axes = plt.subplots(2,3,figsize=(15.5,9.0),sharex=True)
    for i,(metric, title,unit) in enumerate(MAIN_METRICS):
        ax=axes.flat[i]
        for rid in MAIN_RUNS:
            ax.plot(t,series[(rid,metric)],label=POLICIES[rid],linewidth=1.6)
        ax.set_title(f"({chr(65+i)}) {title}",loc='left',fontsize=11,fontweight='bold')
        ax.set_ylabel(unit,fontsize=9)
        ax.grid(alpha=.22)
        ax.ticklabel_format(axis='y',style='plain',useOffset=False)
        if i>=3: ax.set_xlabel('Time (months)',fontsize=9)
    handles, labels=axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(0.5,0.952),ncol=4,frameon=False,fontsize=10)
    fig.suptitle('Baseline Policy Comparison | 120-month simulation', y=0.995, fontsize=14,fontweight='bold')
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.075, top=0.875, wspace=0.27, hspace=0.32)
    for suffix in ('.png','.pdf'):
        fig.savefig(out/f'Figure_5_1_1_Baseline_Policy_Dynamics{suffix}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def plot_benchmark(summary,out):
    fig,ax=plt.subplots(figsize=(11.5,5.7),constrained_layout=True)
    x=np.arange(len(summary))
    y=summary['Circular Resource Productivity (service units/kg)'].to_numpy()
    ax.plot(x,y,marker='o',linewidth=1.5,markersize=7)
    ax.set_xticks(x,summary['Policy'],rotation=22,ha='right')
    ax.set_ylabel('Service units per kg virgin material')
    ax.set_title('Exploratory fixed-transfer benchmark grid (baseline only)')
    ax.grid(axis='y',alpha=.2)
    spread=max(y)-min(y)
    ax.set_ylim(min(y)-max(.03,.2*spread),max(y)+max(.03,.25*spread))
    for xi,val in zip(x,y):
        ax.annotate(f'{val:.4f}',(xi,val),xytext=(0,9),textcoords='offset points',ha='center',fontsize=9)
    for suffix in ('.png','.pdf'):
        fig.savefig(out/f'Figure_5_1_1_Fixed_Transfer_Benchmarks{suffix}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tab',nargs='?',default='Policy_Comparison_5_1_1.tab')
    args=p.parse_args()
    path=Path(args.tab)
    out=path.parent/'Results_5_1_1'
    out.mkdir(exist_ok=True)
    t,series=load_sensitivity(path)
    summary=generate_summary(t,series)
    summary.to_csv(out/'Table_5_1_1_Policy_Summary.csv',index=False,encoding='utf-8-sig',float_format='%.8g')
    plot_main(t,series,out)
    plot_benchmark(summary,out)
    with open(out/'Run_Metadata.txt','w',encoding='utf-8') as f:
        f.write(f"Source file: {path.name}\nNumber of runs: 7\nTime points: {len(t)}\nTime: {t[0]} to {t[-1]} months\n")
        for rid,name in POLICIES.items(): f.write(f"Run S{rid}: {name}\n")
        f.write('Numerical integrals use trapezoidal rule. No empirical data are assumed.\n')
        if np.array_equal(series[(1,'Total Useful Service Delivery Rate')], series[(2,'Total Useful Service Delivery Rate')]):
            f.write('NOTE: S1 and S2 baseline service delivery are IDENTICAL. Check whether demand is high enough that routing share saturates.\n')
    print(summary[['Run','Policy','Circular Resource Productivity (service units/kg)','CRP Change vs Rule-Based (%)']].to_string(index=False))
    print(f"\nSaved figures and numeric summary in: {out.resolve()}")

if __name__=='__main__':
    main()
