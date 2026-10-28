#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Section 5.5: reproduce results from ACTUAL Vensim exports only.

Usage:
  py -3 Analyze_5_5.py existing
  py -3 Analyze_5_5.py pilot
  py -3 Analyze_5_5.py final

Existing reads:
 * Baseline_Seven_Policies_5_5.tab (provided)
 * Uncertainty_5_2_Main.tab (copy from Section 5.2 or auto-discovered in sibling folder)
 * Reference_5_2_Run_Map.csv (provided, to independently validate matches)
Final additionally reads:
 * Benchmark_5_5_Main.tab (new Vensim export)
 * Run_Map_5_5_Main.csv (provided)
Outputs: figures in PNG+PDF, CSV tables and audit TXT.
"""
import argparse, csv, re, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
TIME=np.linspace(0.,120.,961)
HORIZONS=(60,90,120)
POLICY_ORDER=['Fixed Routing','Rule-Based','Adaptive','Fixed Transfer 5','Fixed Transfer 10','Fixed Transfer 15','Fixed Transfer 20']
UNCS=['Second Use Demand Share','Return Capture Fraction','Virgin Material Availability Rate','Reactive Repair Workload Intensity','Verified Records per Resolved Product']
SETTINGS=['Decision Policy Mode','Fixed Labor Transfer Rate','Adaptive Information Dependence Switch','Adaptive Forecast Dependence Switch','Adaptive Decision Updating Switch','Agent Planning Horizon','Agent Maximum Labor Transfer Rate']
STOCKS=['Products in Use','Product Service Fleet','Repair Work Backlog','Recovery Backlog','Circular Product Inventory','Qualified Secondary Inventory','Verified Product Records']
RATES=['Total Useful Service Delivery Rate','Actual Virgin Material Use Rate','Recycling Processing Rate','Second Use Reentry Rate']
CHECK_MATERIAL=['Total Tracked Physical Material','Net Physical Material Boundary Rate']

def integ(x,n):
    x=np.asarray(x[:n+1],dtype=float)
    if len(x)!=n+1 or not np.isfinite(x).all(): raise ValueError('Missing/nonfinite flow data for requested horizon')
    return float(np.trapezoid(x, TIME[:n+1]) if hasattr(np,'trapezoid') else np.trapz(x,TIME[:n+1]))

def finite(x,location):
    try: a=np.asarray(x,dtype=float)
    except ValueError as e:raise ValueError(f'Non-numeric value in {location}') from e
    if len(a)!=961 or not np.isfinite(a).all():raise ValueError(f'{location}: expected 961 finite monthly-grid data points')
    return a

def save(fig,path):
    fig.savefig(str(path)+'.png',dpi=300,bbox_inches='tight')
    fig.savefig(str(path)+'.pdf',bbox_inches='tight')
    plt.close(fig)

def locate_52():
    candidates=[ROOT/'Uncertainty_5_2_Main.tab',ROOT.parent/'5.2. Robustness Across Uncertain Conditions'/'Uncertainty_5_2_Main.tab']
    for path in candidates:
        if path.exists():return path
    raise FileNotFoundError('Place Uncertainty_5_2_Main.tab in the 5.5 folder (or keep it in the adjacent 5.2 folder).')

def get_time_across(path, needed, meta, expected_n):
    """Read large Vensim tab row-wise to limit memory; audit simulation IDs and parameters."""
    csv.field_size_limit(200000000)
    with open(path,encoding='utf-8-sig',newline='') as f:
        reader=csv.reader(f,delimiter='\t'); hd=[s.strip() for s in next(reader)]
        if 'Simulation' not in hd:raise ValueError(f'{path.name}: expected Simulation column (Time-across export)')
        indexes={v:{} for v in needed}
        for j,h in enumerate(hd):
            m=re.fullmatch(r'(.+)\[T(\d+)\]',h)
            if m and m.group(1).strip() in indexes:indexes[m.group(1).strip()][int(m.group(2))]=j
        missing={v:len(x) for v,x in indexes.items() if set(x)!=set(range(1,962))}
        if missing:raise ValueError(f'{path.name}: not all T1..T961 columns present: {missing}. Check Save List / Export Dataset.')
        ix={v:[indexes[v][i] for i in range(1,962)] for v in needed}
        settings={v:hd.index(v) for v in meta if v in hd}
        if len(settings)!=len(meta):raise ValueError(f'{path.name}: missing run identifiers/parameter columns {set(meta)-set(settings)}')
        n_ix=hd.index('Simulation')
        for ordinal,row in enumerate(reader,start=1):
            if not row or not any(row):continue
            if len(row)!=len(hd):raise ValueError(f'{path.name} run {ordinal}: incomplete export row')
            sim=int(row[n_ix]);
            if sim!=ordinal:raise ValueError(f'{path.name}: nonsequential Simulation at row {ordinal}: {sim}')
            arr={v:finite([row[j] for j in cols],f'{path.name} run {sim} {v}') for v,cols in ix.items()}
            constants={v:float(row[j]) for v,j in settings.items()}
            yield sim,arr,constants
        if ordinal!=expected_n:raise ValueError(f'{path.name}: expected {expected_n} simulations, read {ordinal}')

def close_to_export(obs, expected, key):
    strict=SETTINGS
    return bool(np.isclose(obs,expected,atol=1e-8,rtol=0 if key in strict else 1e-5))

def check_meta(sim, observed, record, keys):
    for key in keys:
        val=float(record[key])
        if not close_to_export(observed[key],val,key):raise ValueError(f'Run {sim}: {key}: exported={observed[key]}, expected={val}')

def horizon_row(sim, arrays, context, policy, horizon, source):
    n=int(round(horizon/.125))
    service=integ(arrays[RATES[0]],n)
    virgin=integ(arrays[RATES[1]],n)
    if virgin<=0:raise ValueError(f'Non-positive cumulative virgin material, run {sim}, horizon {horizon}')
    return {'Simulation':sim,'Context_ID':context,'Policy_Name':policy,'Horizon_Months':horizon,'CRP':service/virgin,
         'Cumulative_Useful_Service':service,'Cumulative_Virgin_Material':virgin,
         'Cumulative_Recycling':integ(arrays[RATES[2]],n),
         'Cumulative_Second_Use':integ(arrays[RATES[3]],n),
         'Final_Repair_Backlog':float(arrays['Repair Work Backlog'][n]),
         'Final_Recovery_Backlog':float(arrays['Recovery Backlog'][n]),
         'Mean_Repair_Backlog':integ(arrays['Repair Work Backlog'],n)/horizon,
         'Mean_Recovery_Backlog':integ(arrays['Recovery Backlog'],n)/horizon,
         'Source':source}

def read_uncertain_52(out):
    source=locate_52()
    mp=pd.read_csv(ROOT/'Reference_5_2_Run_Map.csv').sort_values('Simulation').reset_index(drop=True)
    if len(mp)!=572:raise ValueError('5.2 map should contain 572 runs')
    rows=[]
    keys=UNCS+SETTINGS
    need=RATES+['Repair Work Backlog','Recovery Backlog']
    for sim,arrays,const in get_time_across(source,need,keys,572):
        rec=mp.iloc[sim-1]
        check_meta(sim,const,rec,keys)
        if str(rec['Scenario_Type'])!='Latin Hypercube':continue
        for horizon in HORIZONS:rows.append(horizon_row(sim,arrays,rec['Scenario_ID'],rec['Policy_Name'],horizon,'5.2 sampled scenarios'))
    df=pd.DataFrame(rows)
    if len(df)!=128*4*3:raise ValueError(f'5.2: expected 1536 horizon-scenario-policy records; got {len(df)}')
    expected={'Fixed Routing','Rule-Based','Adaptive','Fixed Transfer 10'}
    for (c,h),sub in df.groupby(['Context_ID','Horizon_Months']):
        if set(sub.Policy_Name)!=expected:raise ValueError(f'Missing matched policies for {c}, horizon {h}')
    df.to_csv(out/'Table_5_5_Alternative_Horizons_128_Scenarios.csv',index=False,float_format='%.9g')
    summary=df.groupby(['Horizon_Months','Policy_Name']).agg(
        Median_CRP=('CRP','median'),Lower_10pct_CRP=('CRP',lambda x:x.quantile(.10)),Upper_90pct_CRP=('CRP',lambda x:x.quantile(.90)),
        Median_Cumulative_Service=('Cumulative_Useful_Service','median'),
        Median_Final_Repair_Backlog=('Final_Repair_Backlog','median'),
        Median_Final_Recovery_Backlog=('Final_Recovery_Backlog','median'),
        Number_Designed_Scenarios=('Context_ID','nunique')).reset_index()
    summary.to_csv(out/'Table_5_5_Time_Horizon_Summary.csv',index=False,float_format='%.9g')
    base=df[df.Policy_Name=='Rule-Based'][['Context_ID','Horizon_Months','CRP','Cumulative_Useful_Service']].rename(columns={'CRP':'RuleBased_CRP','Cumulative_Useful_Service':'RuleBased_Service'})
    paired=df.merge(base,on=['Context_ID','Horizon_Months'],validate='many_to_one')
    paired['Delta_CRP_vs_RuleBased']=paired.CRP-paired.RuleBased_CRP
    paired['Delta_Service_pct_vs_RuleBased']=100*(paired.Cumulative_Useful_Service/paired.RuleBased_Service-1)
    paired[['Context_ID','Horizon_Months','Policy_Name','Delta_CRP_vs_RuleBased','Delta_Service_pct_vs_RuleBased']].to_csv(out/'Table_5_5_Paired_Time_Horizon_Differences.csv',index=False,float_format='%.9g')
    return df

def read_baseline(out):
    p=ROOT/'Baseline_Seven_Policies_5_5.tab'
    csv.field_size_limit(200000000)
    with p.open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f,delimiter='\t')
        hd=list(r.fieldnames or []);
        needed=RATES+['Repair Work Backlog','Recovery Backlog']
        for policy_idx in range(1,8):
            for n in needed:
                if f'S{policy_idx} {n}' not in hd:raise ValueError(f'Baseline export missing S{policy_idx} {n}')
        all_rows=[]
        for row in r:
            if not row.get('Time'):continue
            all_rows.append(row)
        if len(all_rows)!=961:raise ValueError(f'Baseline requires 961 time rows, got {len(all_rows)}')
        times=np.array([float(r['Time']) for r in all_rows]);
        if not np.allclose(times,TIME,atol=1e-7):raise ValueError('Baseline time grid is not 0..120 by 0.125')
        results=[]
        for i,pname in enumerate(POLICY_ORDER,start=1):
            rec={v:finite([r[f'S{i} {v}'] for r in all_rows],f'baseline {pname}, {v}') for v in needed}
            mode=float(all_rows[0][f'S{i} Decision Policy Mode']);fixed=float(all_rows[0][f'S{i} Fixed Labor Transfer Rate'])
            expm=0 if i==1 else 1 if i==2 else 2 if i==3 else 3
            expfixed=0 if i<4 else [5,10,15,20][i-4]
            if mode!=expm or fixed!=expfixed:raise ValueError(f'Baseline policy {pname}: Mode={mode}, FixedRate={fixed}; expected {expm} / {expfixed}')
            for h in HORIZONS:results.append(horizon_row(i,rec,'Baseline',pname,h,'5.1.1 same-model baseline'))
    df=pd.DataFrame(results)
    df.to_csv(out/'Table_5_5_Baseline_Seven_Policies_Horizons.csv',index=False,float_format='%.9g')
    return df

def existing_plot(d52,baseline,out):
    # CDF or distribution not probabilities; represent equal-design scenario set.
    policies=['Fixed Routing','Adaptive','Fixed Transfer 10']
    colors=['tab:gray','tab:blue','tab:orange']
    fig,axs=plt.subplots(1,2,figsize=(12.2,4.9),layout='constrained')
    for pol,col in zip(policies,colors):
        dat=d52[d52.Policy_Name==pol].groupby('Horizon_Months')['CRP'].median().reindex(HORIZONS)
        axs[0].plot(HORIZONS,dat.values,marker='o',label=pol,color=col)
    axs[0].set(title='A  Median circular resource productivity',xlabel='Analysis horizon (months)',ylabel='service units / kg')
    for pol,col in zip(policies,colors):
        d=d52[d52.Policy_Name==pol].copy()
        ref=d52[d52.Policy_Name=='Rule-Based'][['Context_ID','Horizon_Months','Cumulative_Useful_Service']].rename(columns={'Cumulative_Useful_Service':'base'})
        m=d.merge(ref,on=['Context_ID','Horizon_Months'],validate='one_to_one')
        m['service_pct']=100*(m.Cumulative_Useful_Service/m.base-1)
        z=m.groupby('Horizon_Months')['service_pct'].median().reindex(HORIZONS)
        axs[1].plot(HORIZONS,z.values,marker='o',label=pol,color=col)
    axs[1].set(title='B  Median service difference vs Rule-Based',xlabel='Analysis horizon (months)',ylabel='Cumulative service difference (%)')
    for ax in axs:ax.grid(alpha=.2)
    axs[1].legend(frameon=False,fontsize=8)
    fig.suptitle('Time-horizon sensitivity across 128 matched uncertainty scenarios',fontweight='semibold')
    save(fig,out/'Figure_S14_Alternative_Time_Horizons')
    # baseline policies in a separate benchmark chart, explicitly baseline only
    b=baseline[baseline.Horizon_Months==120].copy().set_index('Policy_Name').loc[POLICY_ORDER]
    fig,ax=plt.subplots(figsize=(9.4,4.5),layout='constrained')
    xs=np.arange(len(b));ax.bar(xs,b.CRP,color=plt.cm.tab10(np.arange(7)))
    ax.set_xticks(xs,b.index,rotation=24,ha='right');ax.set_ylabel('Cumulative circular resource productivity (service units / kg)')
    ax.set_title('Seven baseline benchmarks: descriptive only')
    ax.grid(axis='y',alpha=.18)
    save(fig,out/'Figure_S15_Seven_Baseline_Benchmarks')

def pilot_analysis(bline,out):
    path=ROOT/'Benchmark_5_5_Pilot.tab'
    maps=pd.read_csv(ROOT/'Run_Map_5_5_Pilot.csv').sort_values('Simulation').reset_index(drop=True)
    need=RATES+STOCKS+CHECK_MATERIAL
    keys=SETTINGS+UNCS
    rows=[]; balances=[]
    for sim,series,const in get_time_across(path,need,keys,7):
        rec=maps.iloc[sim-1];check_meta(sim,const,rec,keys)
        for st in STOCKS:
            if np.min(series[st])<-1e-5:raise ValueError(f'Pilot run {sim}: negative stock {st}')
        bal=(series[CHECK_MATERIAL[0]][-1]-series[CHECK_MATERIAL[0]][0])-integ(series[CHECK_MATERIAL[1]],960)
        balances.append(abs(bal))
        rows.append(horizon_row(sim,series,rec.Context_ID,rec.Policy_Name,120,'5.5 new Vensim pilot'))
    pilot=pd.DataFrame(rows)
    # The model/settings must match the earlier accepted baseline; compare to numeric exports, not assumed values.
    old=bline[bline.Horizon_Months==120].set_index('Policy_Name')
    for _,r in pilot.iterrows():
        ref=old.loc[r.Policy_Name]
        if abs(r.CRP-ref.CRP)>0.003:
            raise ValueError(f'Pilot differs from Section 5.1.1 for {r.Policy_Name}: pilot CRP={r.CRP:.6f}, old={ref.CRP:.6f}. Ensure same frozen .mdl and settings.')
    pilot.to_csv(out/'Table_5_5_Pilot_Baseline_Comparison.csv',index=False)
    lines=['[OK] Pilot validated: 7 policy runs, same baseline settings, all physical stocks nonnegative.',
           'Pilot benchmark CRP agrees with prior baseline within 0.003 service units/kg (export rounding allowance).',
           f'Max absolute physical-material integration/export discrepancy: {max(balances):.5f} kg.']
    (out/'Validation_5_5_Pilot.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))

def final_analysis(d52,bline,out):
    path=ROOT/'Benchmark_5_5_Main.tab'
    maps=pd.read_csv(ROOT/'Run_Map_5_5_Main.csv').sort_values('Simulation').reset_index(drop=True)
    if len(maps)!=112:raise ValueError('Expected 112 new Vensim runs')
    need=RATES+STOCKS+CHECK_MATERIAL
    keys=SETTINGS+UNCS
    rows=[];audit=[]
    for sim,series,const in get_time_across(path,need,keys,112):
        rec=maps.iloc[sim-1];check_meta(sim,const,rec,keys)
        for stock in STOCKS:
            if np.min(series[stock]) < -1e-5:raise ValueError(f'Negative physical/record stock in run {sim}: {stock}')
        balance=float((series[CHECK_MATERIAL[0]][-1]-series[CHECK_MATERIAL[0]][0])-integ(series[CHECK_MATERIAL[1]],960))
        audit.append({'Simulation':sim,'Context_ID':rec['Context_ID'],'Policy_Name':rec['Policy_Name'],'Physical_Material_Balance_Discrepancy_kg':balance})
        for h in HORIZONS:
            row=horizon_row(sim,series,rec['Context_ID'],rec['Policy_Name'],h,'5.5 matched benchmark Vensim')
            row['Context_Group']=rec['Context_Group'];rows.append(row)
    df=pd.DataFrame(rows)
    for (context,h),g in df.groupby(['Context_ID','Horizon_Months']):
        if set(g.Policy_Name)!=set(POLICY_ORDER):raise ValueError(f'Unmatched policies: {context}, {h}')
    df.to_csv(out/'Table_5_5_Matched_Fixed_Benchmark_Outcomes.csv',index=False,float_format='%.9g')
    pd.DataFrame(audit).to_csv(out/'Table_5_5_Material_Balance_Audit.csv',index=False,float_format='%.9g')
    # Report matched comparisons: one fixed rate per policy cannot be cherry-picked after looking at scenario
    comparison=[]
    for (context,h),g in df.groupby(['Context_ID','Horizon_Months']):
        g=g.set_index('Policy_Name'); a=g.loc['Adaptive'];r=g.loc['Rule-Based']
        for name in ['Fixed Transfer 5','Fixed Transfer 10','Fixed Transfer 15','Fixed Transfer 20']:
            f=g.loc[name]
            comparison.append({'Context_ID':context,'Context_Group':a.Context_Group,'Horizon_Months':h,'Fixed_Benchmark':name,
              'Delta_CRP_Adaptive_Minus_Fixed':a.CRP-f.CRP,
              'Delta_Service_pct_Adaptive_vs_Fixed':100*(a.Cumulative_Useful_Service/f.Cumulative_Useful_Service-1),
              'Delta_Final_Repair_Backlog_Adaptive_Minus_Fixed':a.Final_Repair_Backlog-f.Final_Repair_Backlog,
              'Delta_Final_Recovery_Backlog_Adaptive_Minus_Fixed':a.Final_Recovery_Backlog-f.Final_Recovery_Backlog,
              'Delta_CRP_Adaptive_Minus_RuleBased':a.CRP-r.CRP})
    paired=pd.DataFrame(comparison);paired.to_csv(out/'Table_5_5_Matched_Adaptive_vs_Fixed_Comparisons.csv',index=False,float_format='%.9g')
    # two-panel main plot: 16 intentionally stratified contexts only, all fixed rates, 120-month outcome
    p=paired[paired.Horizon_Months==120].copy()
    order=['Fixed Transfer 5','Fixed Transfer 10','Fixed Transfer 15','Fixed Transfer 20']
    vals=[p.loc[p.Fixed_Benchmark==name,'Delta_CRP_Adaptive_Minus_Fixed'].to_numpy() for name in order]
    svals=[p.loc[p.Fixed_Benchmark==name,'Delta_Service_pct_Adaptive_vs_Fixed'].to_numpy() for name in order]
    fig,ax=plt.subplots(1,2,figsize=(12.6,5.2),layout='constrained')
    for a,arr,title,units in [(ax[0],vals,'A  CRP advantage: Adaptive minus fixed','service units / kg'),(ax[1],svals,'B  Useful service advantage: Adaptive vs fixed','%')]:
        a.boxplot(arr,positions=np.arange(len(order)),widths=.58,showmeans=True,showfliers=False)
        a.axhline(0,color='gray',lw=1,ls='--')
        a.set_xticks(np.arange(len(order)),[x.replace('Fixed Transfer ','Fixed ') for x in order]);a.set_ylabel(units);a.set_title(title)
        a.grid(axis='y',alpha=.2)
    fig.suptitle('Alternative fixed-policy benchmarks across 16 matched designed contexts (120 months)',fontweight='semibold')
    save(fig,out/'Figure_5_9_Alternative_Fixed_Benchmark_Fairness')
    # diagnostic horizon: a 2D compact panel for each fixed comparator
    fig,axes=plt.subplots(1,2,figsize=(12.6,5.2),layout='constrained')
    for name in order:
        z=paired[paired.Fixed_Benchmark==name].groupby('Horizon_Months').agg({'Delta_CRP_Adaptive_Minus_Fixed':'median','Delta_Service_pct_Adaptive_vs_Fixed':'median'}).reindex(HORIZONS)
        axes[0].plot(HORIZONS,z.Delta_CRP_Adaptive_Minus_Fixed,marker='o',label=name)
        axes[1].plot(HORIZONS,z.Delta_Service_pct_Adaptive_vs_Fixed,marker='o',label=name)
    for a,t,y in zip(axes,['A  Median adaptive CRP advantage','B  Median adaptive service advantage'],['service units / kg','%']):
        a.set_title(t);a.set_xlabel('Horizon (months)');a.set_ylabel(y);a.axhline(0,color='gray',ls='--',lw=1);a.grid(alpha=.2)
    axes[1].legend(frameon=False,fontsize=8)
    fig.suptitle('Benchmark sensitivity to analysis horizon: 16 matched contexts',fontweight='semibold')
    save(fig,out/'Figure_S16_Benchmark_Horizon_Interactions')
    return df,paired,pd.DataFrame(audit)

def report_main(out,df,paired,audit):
    p=paired[paired.Horizon_Months==120]
    lines=['Section 5.5 final run audit','Matched Vensim design: 16 contexts x 7 policies = 112 runs',
           'Only 16 intentionally selected conditions for fixed-rate robustness; do not interpret frequencies as probabilities.',
           'CRP = trapezoidal integral of useful service / trapezoidal integral of virgin material.',
           'Fixed benchmark grid specified ex ante (5,10,15,20), no ex-post best-fixed claim.',
           f'Max absolute physical-material balance discrepancy (kg): {audit.Physical_Material_Balance_Discrepancy_kg.abs().max():.6f}',
           'A nonzero integration/export discrepancy does not certify the physical balance; review if unexpectedly large.']
    for pol,sub in p.groupby('Fixed_Benchmark'):
        lines.append(f'{pol}: median CRP advantage (Adaptive - fixed) = {sub.Delta_CRP_Adaptive_Minus_Fixed.median():.6f}; median service % = {sub.Delta_Service_pct_Adaptive_vs_Fixed.median():.3f}; '+
                     f'positive CRP scenarios = {(sub.Delta_CRP_Adaptive_Minus_Fixed>0).sum()}/16')
    (out/'Validation_5_5_Final.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage',choices=['existing','pilot','final'])
    args=ap.parse_args()
    out=ROOT/({'existing':'Results_5_5_Existing','pilot':'Results_5_5_Pilot','final':'Results_5_5_Final'}[args.stage])
    out.mkdir(exist_ok=True)
    b=read_baseline(out)
    if args.stage=='pilot':
        pilot_analysis(b,out)
        print(f'[OK] Pilot completed: {out.resolve()}')
        return
    u=read_uncertain_52(out)
    existing_plot(u,b,out)
    # Describe the existing evidence precisely, including the data provenance.
    d=u[(u.Horizon_Months==120)&(u.Policy_Name.isin(['Adaptive','Fixed Transfer 10']))]
    wide=d.pivot(index='Context_ID',columns='Policy_Name',values='CRP')
    lines=['Existing-data stage verified: 7 baseline policy runs and 572 uncertainty runs; 128 Latin Hypercube matched contexts analysed at 60/90/120 months.',
           f'At 120 months, Adaptive beats Fixed Transfer 10 in {(wide.Adaptive>wide["Fixed Transfer 10"]).sum()}/128 designed sampled contexts.',
           'Current existing stage does NOT establish alternative fixed-rate benchmark robustness under uncertainty.',
           'For alternative fixed rates in matched environments, export Benchmark_5_5_Main.tab from Vensim and run final stage.',
           'Scenario counts reflect a designed experiment, not real-world probabilities.']
    (out/'Validation_5_5_Existing.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines))
    if args.stage=='final':
        df,paired,audit=final_analysis(u,b,out)
        report_main(out,df,paired,audit)
    print(f'\n[OK] 5.5 analysis completed. Outputs saved: {out.resolve()}')

if __name__=='__main__':
    try:main()
    except Exception as exc:
        print(f'\n[ERROR] {type(exc).__name__}: {exc}',file=sys.stderr)
        sys.exit(2)
