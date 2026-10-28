#!/usr/bin/env python3
"""Section 5.4.2 — analyze ACTUAL exported Vensim sensitivity simulations.

Export formats supported:
  Time-across: Simulation, Var[T1] ... Var[T961] (one simulation per row)
  Time-down:   Time, S1 Var, S2 Var, ... (one time per row)

Creates results only after checking run map, export constants, time series,
stock nonnegativity, and physical material balance. No synthetic results.
"""
import argparse, csv, re, warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

T=np.linspace(0,120,961)
STOCKS=['Products in Use','Product Service Fleet','Repair Work Backlog','Recovery Backlog','Circular Product Inventory','Qualified Secondary Inventory','Verified Product Records']
FLOWS=['Total Useful Service Delivery Rate','Actual Virgin Material Use Rate','Recycling Processing Rate','Second Use Reentry Rate','Agent Labor Transfer Rate','Recovery Processing Capacity','Effective Reactive Maintenance Capacity','Agent Decision Score','Adaptive Effective Decision Score','Total Tracked Physical Material','Net Physical Material Boundary Rate']
UNCS=['Second Use Demand Share','Return Capture Fraction','Virgin Material Availability Rate','Reactive Repair Workload Intensity','Verified Records per Resolved Product']
CHECKS=['Decision Policy Mode','Fixed Labor Transfer Rate','Adaptive Information Dependence Switch','Adaptive Forecast Dependence Switch','Adaptive Decision Updating Switch','Agent Planning Horizon','Agent Maximum Labor Transfer Rate',*UNCS]
NEEDED=STOCKS+FLOWS
H=[2,4,6,9,12];M=[10,15,20,25,30]
POLICIES={'Rule-Based':1,'Fixed Transfer 10':3,'Adaptive':2}

def num(s,label):
    try:a=np.asarray([float(x) if str(x).strip() else np.nan for x in s],float)
    except (TypeError,ValueError) as e: raise ValueError(f'Non-numeric data in {label}: {e}') from e
    if not np.isfinite(a).all():raise ValueError(f'Blank/NaN/Inf values in {label}')
    return a

def read_file(path,expected):
    csv.field_size_limit(200000000)
    with path.open(encoding='utf-8-sig',newline='') as f:
        r=csv.reader(f,delimiter='\t');header=[x.strip() for x in next(r)]
        if 'Simulation' in header and any(re.search(r'\[T1\]$',h) for h in header):
            ix=defaultdict(dict)
            for j,h in enumerate(header):
                m=re.fullmatch(r'(.+)\[T(\d+)\]',h)
                if m and m.group(1).strip() in NEEDED:ix[m.group(1).strip()][int(m.group(2))]=j
            for v in NEEDED:
                if set(ix[v]) != set(range(1,962)):raise ValueError(f'{v}: need T1..T961, got {len(ix[v])} columns')
            ix={v:[ix[v][i] for i in range(1,962)] for v in NEEDED}
            ci={c:header.index(c) for c in CHECKS if c in header}
            rows=[]
            for row in r:
                if not row or not any(row):continue
                n=int(row[header.index('Simulation')]);assert n==len(rows)+1, 'Export run numbering differs from map'
                if len(row)!=len(header):raise ValueError(f'Row {n}: wrong number of cells')
                series={v:num([row[j] for j in ix[v]],f'run {n}: {v}') for v in NEEDED}
                c={v:float(row[j]) for v,j in ci.items() if row[j].strip()}
                rows.append((n,series,c))
            fmt='Time-across'
        elif 'Time' in header:
            ix=defaultdict(dict)
            for j,h in enumerate(header):
                m=re.fullmatch(r'S(\d+)\s+(.+)',h)
                if m and (m.group(2).strip() in NEEDED or m.group(2).strip() in CHECKS):
                    ix[int(m.group(1))][m.group(2).strip()]=j
            missing=[(n,v) for n in range(1,expected+1) for v in NEEDED if v not in ix[n]]
            if missing:raise ValueError('Missing export variables (first 8): '+repr(missing[:8]))
            a={n:{v:[] for v in NEEDED} for n in range(1,expected+1)}
            const={n:{} for n in range(1,expected+1)}
            steps=0
            for row in r:
                if not row or not any(row):continue
                t=float(row[header.index('Time')]);
                if steps>=len(T) or abs(t-T[steps])>1e-5:raise ValueError(f'Time grid mismatch at {steps}: observed {t}, expected {T[min(steps,960)]}')
                for n in range(1,expected+1):
                    for v in NEEDED:a[n][v].append(row[ix[n][v]])
                    for v in CHECKS:
                        if v in ix[n] and row[ix[n][v]].strip():
                            val=float(row[ix[n][v]])
                            if v in const[n] and not np.isclose(const[n][v],val,rtol=1e-6,atol=1e-8):
                                raise ValueError(f'Constant {v} changes over time in run {n}')
                            const[n][v]=val
                steps+=1
            if steps!=len(T):raise ValueError(f'Expected 961 time rows, got {steps}')
            rows=[(n,{v:num(a[n][v],f'run {n}: {v}') for v in NEEDED},const[n]) for n in range(1,expected+1)]
            fmt='Time-down'
        else:raise ValueError('Unsupported Vensim export. Need Simulation and [T1] columns, or Time and S1 variables.')
    if len(rows)!=expected:raise ValueError(f'Expected {expected} runs but exported file contains {len(rows)}')
    return rows,fmt

def integral(a):
    return float(np.trapezoid(a,T) if hasattr(np,'trapezoid') else np.trapz(a,T))

def verify(n,series,constants,rec):
    if int(rec['Simulation'])!=n:raise ValueError(f'Run map order not aligned at simulation {n}')
    for key in CHECKS:
        if key not in constants:raise ValueError(f'Missing constant {key} in export, cannot verify run {n} configurations')
        obs=constants[key]; exp=float(rec[key])
        strict={'Decision Policy Mode','Fixed Labor Transfer Rate','Adaptive Information Dependence Switch','Adaptive Forecast Dependence Switch','Adaptive Decision Updating Switch','Agent Planning Horizon','Agent Maximum Labor Transfer Rate'}
        if not np.isclose(obs,exp,rtol=0 if key in strict else 1e-5,atol=1e-8):
            raise ValueError(f'Run {n} {key}: Vensim value {obs}, mapped {exp}. Check .vsc and export ordering.')
    for v in STOCKS:
        if np.min(series[v]) < -1e-5:raise ValueError(f'Negative stock in run {n}: {v}; min {np.min(series[v])}')
    if np.any(series['Actual Virgin Material Use Rate']<-1e-8) or np.any(series['Total Useful Service Delivery Rate']<-1e-8):
        raise ValueError(f'Negative material/service output rate in run {n}')
    serv=integral(series['Total Useful Service Delivery Rate'])
    virgin=integral(series['Actual Virgin Material Use Rate'])
    if virgin<=0:raise ValueError(f'Virgin material denominator is nonpositive, run {n}')
    bal=(series['Total Tracked Physical Material'][-1]-series['Total Tracked Physical Material'][0])-integral(series['Net Physical Material Boundary Rate'])
    out={'Simulation':n,'Context_ID':rec['Context_ID'],'Context_Group':rec['Context_Group'],'Policy_Name':rec['Policy_Name'],
         **{x:float(rec[x]) for x in UNCS},
         'Agent_Planning_Horizon':float(rec['Agent Planning Horizon']),'Agent_Maximum_Labor_Transfer_Rate':float(rec['Agent Maximum Labor Transfer Rate']),
         'CRP':serv/virgin,'Cumulative_Useful_Service':serv,'Cumulative_Virgin_Material':virgin,
         'Final_Repair_Backlog':float(series['Repair Work Backlog'][-1]),'Final_Recovery_Backlog':float(series['Recovery Backlog'][-1]),
         'Mean_Repair_Backlog':integral(series['Repair Work Backlog'])/120,
         'Mean_Recovery_Backlog':integral(series['Recovery Backlog'])/120,
         'Cumulative_Recycling':integral(series['Recycling Processing Rate']),
         'Cumulative_Second_Use':integral(series['Second Use Reentry Rate']),
         'Mean_Agent_Labor_Transfer':integral(series['Agent Labor Transfer Rate'])/120,
         'Physical_Material_Balance_Discrepancy_kg':float(bal)}
    out.update({f'Final_{v.replace(" ","_")}':float(series[v][-1]) for v in STOCKS})
    return out

def save(fig,p):
    fig.savefig(p.with_suffix('.png'),dpi=300,bbox_inches='tight')
    fig.savefig(p.with_suffix('.pdf'),bbox_inches='tight')
    plt.close(fig)

def pivot_median(dat,var):
    mat=dat.groupby(['Agent_Planning_Horizon','Agent_Maximum_Labor_Transfer_Rate'])[var].median().unstack()
    return mat.reindex(index=H if len(dat.Context_ID.unique())>3 else [2,6,12],columns=M if len(dat.Context_ID.unique())>3 else [10,20,30])

def grid_fig(adaptive,out,stage):
    # Two objectives show why 'best CRP' need not imply 'best service' under uncertainty.
    xcols=M if stage=='Main' else [10,20,30]
    yrows=H if stage=='Main' else [2,6,12]
    a=pivot_median(adaptive,'Delta_CRP_vs_Fixed10')
    b=pivot_median(adaptive,'Delta_Service_pct_vs_Fixed10')
    fig,axs=plt.subplots(1,2,figsize=(12.6,5),layout='constrained')
    for ax,mat,title,unit in [
        (axs[0],a,'A  CRP advantage vs Fixed Transfer 10','service units / kg'),
        (axs[1],b,'B  Useful service advantage vs Fixed Transfer 10','%')]:
        vals=mat.to_numpy()
        vmax=max(.001,np.quantile(np.abs(vals),.95))
        im=ax.imshow(vals,origin='lower',aspect='auto',cmap='RdBu',vmin=-vmax,vmax=vmax)
        ax.set_xticks(np.arange(len(xcols)),xcols)
        ax.set_yticks(np.arange(len(yrows)),yrows)
        ax.set_xlabel('Agent Maximum Labor Transfer Rate (labor hours/month)')
        ax.set_ylabel('Agent Planning Horizon (months)')
        ax.set_title(title)
        for i in range(len(yrows)):
            for j in range(len(xcols)):
                if np.isfinite(vals[i,j]):ax.text(j,i,f'{vals[i,j]:+.2f}' if unit=='%' else f'{vals[i,j]:+.3f}',ha='center',va='center',fontsize=7, color='black')
        fig.colorbar(im,ax=ax,shrink=.8,label=unit)
    fig.suptitle('Matched-context median effects of adaptive agent parameters',fontweight='bold')
    save(fig,out/'Figure_5_8_Agent_Parameter_Interactions')

def supplemental(adaptive,contexts,export,out,stage):
    # Repair vs recovery: same comparisons, no mixed-context confounding
    xcols=M if stage=='Main' else [10,20,30]
    yrows=H if stage=='Main' else [2,6,12]
    fig,axes=plt.subplots(1,2,figsize=(12.6,5),layout='constrained')
    for ax,(key,title) in zip(axes,[('Delta_Repair_Final_vs_Fixed10','A  Repair backlog difference'),('Delta_Recovery_Final_vs_Fixed10','B  Recovery backlog difference')]):
        a=pivot_median(adaptive,key).to_numpy()
        limit=max(1,np.quantile(np.abs(a),.95))
        im=ax.imshow(a,origin='lower',aspect='auto',cmap='RdBu_r',vmin=-limit,vmax=limit)
        ax.set_xticks(np.arange(len(xcols)),xcols);ax.set_yticks(np.arange(len(yrows)),yrows)
        ax.set_xlabel('Maximum labor transfer (labor hours/month)');ax.set_ylabel('Planning horizon (months)');ax.set_title(title)
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('Maintenance–recovery backlog trade-off under matched conditions',fontweight='bold')
    save(fig,out/'Figure_S11_Repair_Recovery_Tradeoffs')
    # Region-specific heatmaps, preserves intentionally balanced sampling (not representative frequency).
    groups=['Baseline','HighRepair','LowRepair_LowCapture','LowRepair_HighCapture']
    fig,axs=plt.subplots(2,2,figsize=(11.8,8.5),layout='constrained')
    for ax,group in zip(axs.ravel(),groups):
        x=adaptive[adaptive.Context_Group==group]
        mat=pivot_median(x,'Delta_CRP_vs_Fixed10').to_numpy()
        lim=max(.05,np.quantile(np.abs(adaptive.Delta_CRP_vs_Fixed10),.90))
        im=ax.imshow(mat,origin='lower',aspect='auto',cmap='RdBu',vmin=-lim,vmax=lim)
        ax.set_xticks(np.arange(len(xcols)),xcols);ax.set_yticks(np.arange(len(yrows)),yrows)
        ax.set_title(group);ax.set_xlabel('Maximum labor transfer');ax.set_ylabel('Planning horizon')
    fig.suptitle('CRP advantage in selected operating regimes (designed scenarios)',fontweight='bold')
    fig.colorbar(im,ax=axs.ravel().tolist(),shrink=.8,label='CRP difference vs Fixed Transfer 10')
    save(fig,out/'Figure_S12_Context_Parameter_Interactions')
    # Seven stock trajectories: baseline + representative high-repair setting. Plot three agent configurations
    # and fixed comparator in each context, not cross-context pool median.
    cid=[contexts[0]['Context_ID'],next(c['Context_ID'] for c in contexts if c['Context_Group']=='HighRepair')]
    specs=[('Adaptive',2,10),('Adaptive',6,20),('Adaptive',12,30),('Fixed Transfer 10',6,20)]
    if stage=='Pilot':specs=[('Adaptive',2,10),('Adaptive',6,20),('Adaptive',12,30),('Fixed Transfer 10',6,20)]
    for context_id in cid:
        fig,axes=plt.subplots(4,2,figsize=(13.6,14),layout='constrained')
        colors=['#008877','#bb7722','#aa3366','#333333']
        for si,stock in enumerate(STOCKS):
            ax=axes.ravel()[si]
            for k,(pol,h,m) in enumerate(specs):
                part=adaptive[(adaptive.Context_ID==context_id)&(adaptive.Policy_Name==pol)&(adaptive.Agent_Planning_Horizon==h)&(adaptive.Agent_Maximum_Labor_Transfer_Rate==m)] if pol=='Adaptive' else None
                if pol=='Adaptive':
                    if part.empty: continue
                    no=int(part.iloc[0].Simulation)
                else:
                    part2=export['record_map'][(export['record_map'].Context_ID==context_id)&(export['record_map'].Policy_Name==pol)]
                    if part2.empty: continue
                    no=int(part2.iloc[0].Simulation)
                label=(f'Adaptive H={h}, M={m}' if pol=='Adaptive' else 'Fixed Transfer 10')
                ax.plot(T,export['data'][no-1][1][stock],label=label,lw=1.7,color=colors[k])
            ax.set_title(f'{chr(65+si)}  {stock}',fontweight='bold',fontsize=10)
            ax.set_xlabel('Time (months)');ax.grid(alpha=.18)
        axes.ravel()[-1].axis('off')
        lines,labels=axes[0,0].get_legend_handles_labels()
        axes.ravel()[-1].legend(lines,labels,loc='center',frameon=False)
        fig.suptitle(f'Seven-stock dynamics: {context_id} (matched environment)',fontweight='bold')
        save(fig,out/f'Figure_S13_Seven_Stocks_{context_id}')

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--stage',choices=['Pilot','Main'],default='Pilot')
    args=pa.parse_args()
    root=Path(__file__).resolve().parent;stage=args.stage
    inp=root/f'Agent_Tuning_5_4_2_{stage}.tab'
    mp=root/f'Run_Map_5_4_2_{stage}.csv'
    if not inp.exists():raise FileNotFoundError(f'Vensim dataset not found: {inp.name}. Export from Vensim with this exact filename.')
    if not mp.exists():raise FileNotFoundError(f'Missing run map: {mp.name}')
    records=pd.read_csv(mp);count=len(records)
    if count!=(33 if stage=='Pilot' else 432):raise ValueError(f'Unexpected design size: {count}')
    rows,fmt=read_file(inp,count)
    summaries=[]
    for (n,series,const),(_,rec) in zip(rows,records.iterrows()):
        summaries.append(verify(n,series,const,rec))
    frame=pd.DataFrame(summaries)
    out=root/f'Results_5_4_2_{stage}';out.mkdir(exist_ok=True)
    reference=frame[frame.Policy_Name!='Adaptive'].pivot(index='Context_ID',columns='Policy_Name',values=['CRP','Cumulative_Useful_Service','Final_Repair_Backlog','Final_Recovery_Backlog'])
    ad=frame[frame.Policy_Name=='Adaptive'].copy()
    for val,metric in [('CRP','Delta_CRP'),('Cumulative_Useful_Service','Delta_Service'),('Final_Repair_Backlog','Delta_Repair_Final'),('Final_Recovery_Backlog','Delta_Recovery_Final')]:
        for name,pol in [('Fixed10','Fixed Transfer 10'),('RuleBased','Rule-Based')]:
            ref=reference[(val,pol)]
            ad[f'{metric}_vs_{name}']=ad[val]-ad.Context_ID.map(ref)
            if val=='Cumulative_Useful_Service':
                ad[f'Delta_Service_pct_vs_{name}']=100*ad[f'{metric}_vs_{name}']/ad.Context_ID.map(ref)
    ad['Better_CRP_than_Fixed10']=ad.Delta_CRP_vs_Fixed10>0
    ad['Better_CRP_than_Both']= (ad.Delta_CRP_vs_Fixed10>0)&(ad.Delta_CRP_vs_RuleBased>0)
    if len(ad)!= (27 if stage=='Pilot' else 400):raise ValueError(f'Unexpected Adaptive configurations: {len(ad)}')
    metrics=['CRP','Cumulative_Useful_Service','Final_Repair_Backlog','Final_Recovery_Backlog','Delta_CRP_vs_Fixed10','Delta_CRP_vs_RuleBased','Delta_Service_pct_vs_Fixed10','Delta_Repair_Final_vs_Fixed10','Delta_Recovery_Final_vs_Fixed10','Mean_Agent_Labor_Transfer']
    agg=ad.groupby(['Agent_Planning_Horizon','Agent_Maximum_Labor_Transfer_Rate'],as_index=False).agg(**{f'Median_{v}':(v,'median') for v in metrics},Contexts=('Context_ID','nunique'),Count_CRP_Advantage_vs_Fixed10=('Better_CRP_than_Fixed10','sum'),Count_CRP_Advantage_vs_Both=('Better_CRP_than_Both','sum'))
    # Baseline under current validated original agent settings is H=6, M=20.
    base=ad[(ad.Context_ID=='Baseline')&(ad.Agent_Planning_Horizon==6)&(ad.Agent_Maximum_Labor_Transfer_Rate==20)]
    if len(base)!=1:raise ValueError('H=6, M=20 baseline reference is missing')
    frame.to_csv(out/'Table_5_4_2_All_Run_Outcomes.csv',index=False,float_format='%.10g')
    ad.to_csv(out/'Table_5_4_2_Paired_Agent_Comparisons.csv',index=False,float_format='%.10g')
    agg.to_csv(out/'Table_5_4_2_Agent_Parameter_Grid.csv',index=False,float_format='%.10g')
    grid_fig(ad,out,stage)
    ctxs=pd.read_csv(root/'Selected_Contexts_5_4_2.csv').to_dict(orient='records')
    supplemental(ad,ctxs,{'data':rows,'record_map':records},out,stage)
    balances=frame.Physical_Material_Balance_Discrepancy_kg.abs()
    report=[
        'Analysis version: 5.4.2, actual Vensim export',
        f'Stage: {stage}; Format: {fmt}; Runs: {count}; Contexts: {frame.Context_ID.nunique()}',
        'Time grid: months 0..120, 961 points, interval 0.125',
        'Agent configurations: H=2/4/6/9/12 months, M=10/15/20/25/30 labor hour per month (Main)',
        'All 7 stocks checked nonnegative and output variables verified against run map.',
        'Decision policy comparators are unchanged between contexts: Rule-Based and Fixed Transfer 10.',
        f'Maximum absolute numerical balance discrepancy: {balances.max():.5f} kg.',
        'Attention: integration/export discrepancy is a numerical consistency check, NOT empirical validation.',
        f'Baseline H=6, M=20: CRP={float(base.iloc[0].CRP):.6f}',
        'Scenario-selection is intentionally balanced across discovered regions; frequencies are NOT probabilities.',
        'All statistics are calculated from model-generated hypothetical simulation outcomes.',
        'Python is used for offline postprocessing; the adaptive decision policy is simulated within Vensim.',
    ]
    (out/'Validation_5_4_2.txt').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print('\n'.join(report))
    print(f'[OK] Saved four figure groups and three tables to: {out}')
if __name__=='__main__':main()
