#!/usr/bin/env python3
"""Validate previously frozen scenario-discovery rules against independent Vensim runs.
Requires time-across Vensim sensitivity export and matching validation run map.
"""
import argparse,csv,re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

PARMS=['Second Use Demand Share','Return Capture Fraction', 'Virgin Material Availability Rate',
       'Reactive Repair Workload Intensity','Verified Records per Resolved Product']
POLICIES=['Fixed Routing','Rule-Based','Adaptive','Fixed Transfer 10']

def area(vals):
    try:return float(np.trapezoid(vals,dx=0.125))
    except AttributeError:return float(np.trapz(vals,dx=0.125))

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--export',default='Validation_5_3_Independent.tab')
    ap.add_argument('--map',default='Run_Map_5_3_Validation.csv')
    ap.add_argument('--output',default='Results_5_3_Validation')
    args=ap.parse_args();output=Path(args.output);output.mkdir(exist_ok=True,parents=True)
    ref=pd.read_csv(args.map);nexp=len(ref)
    records=[]
    with open(args.export,'r',encoding='utf-8-sig',newline='') as f:
        r=csv.reader(f,delimiter='\t');h=[s.strip() for s in next(r)]
        if 'Simulation' not in h or 'Total Useful Service Delivery Rate[T1]' not in h:
            raise ValueError('Export as sensitivity results with Simulation in rows and [T1]...[T961] columns (Time-across).')
        col={v: [h.index(f'{v}[T{t}]') for t in range(1,962)] for v in ['Total Useful Service Delivery Rate','Actual Virgin Material Use Rate']}
        cidx={p:h.index(p) for p in PARMS if p in h};policyidx=h.index('Decision Policy Mode') if 'Decision Policy Mode' in h else None
        i_sim=h.index('Simulation')
        for i,row in enumerate(r):
            if not row or not any(row):continue
            no=int(row[i_sim]);expected_no=i+1
            if no!=expected_no or no>nexp:raise ValueError(f'Unexpected simulation order: run {no}, expected {expected_no}')
            rec=ref.iloc[i]
            if policyidx is not None and int(float(row[policyidx]))!=int(rec['Decision Policy Mode']):
                raise ValueError(f'Policy mismatch at run {no}')
            for p,j in cidx.items():
                observed=float(row[j]);expected=float(rec[p])
                if not np.isclose(observed,expected,rtol=1e-5,atol=1e-8):
                    raise ValueError(f'Parameter mismatch run {no}: {p} observed={observed},expected={expected}')
            service=np.array([float(row[j]) for j in col['Total Useful Service Delivery Rate']])
            virgin=np.array([float(row[j]) for j in col['Actual Virgin Material Use Rate']])
            if not (np.isfinite(service).all() and np.isfinite(virgin).all()):raise ValueError(f'Nonfinite run {no}')
            sv=area(service);vv=area(virgin)
            if vv<=0:raise ValueError(f'Virgin use <=0 in run {no}')
            records.append({'Simulation':no,'Scenario_ID':rec['Scenario_ID'],'Scenario_Type':rec['Scenario_Type'],
                            'Policy_Name':rec['Policy_Name'],**{p:float(rec[p]) for p in PARMS},
                            'CRP':sv/vv,'Cumulative_Service':sv})
    if len(records)!=nexp:raise ValueError(f'{len(records)} run rows, expected {nexp}')
    data=pd.DataFrame(records);data.to_csv(output/'Table_5_3_Independent_Validation_Outcomes.csv',index=False)
    p=data.pivot(index='Scenario_ID',columns='Policy_Name',values='CRP')[POLICIES]
    X=data.drop_duplicates('Scenario_ID').set_index('Scenario_ID').loc[p.index]
    g=(p.Adaptive / p.drop(columns='Adaptive').max(axis=1)-1)
    o=pd.DataFrame({'Scenario_ID':p.index,'Scenario_Type':X['Scenario_Type'].values,
                    'Adaptive_Advantage_Percent':g.values*100,
                    'Adaptive_Best':(g>0).astype(int).values,
                    'Adaptive_Strong_Win':(g>.005).astype(int).values})
    x=X['Reactive Repair Workload Intensity'];y=X['Return Capture Fraction']
    # Rules fixed BEFORE reading independent validation results.
    region=np.select([x>0.005432954290881753, y<=0.5399285554885864],[1,2],default=3)
    o['Frozen_Region']=region
    scores=np.select([region==1,region==2],[22/24,23/36],default=8/68)
    o['Frozen_Predicted_Win_Score']=scores
    o.to_csv(output/'Table_5_3_Independent_Validation_Regions.csv',index=False)
    lines=[]
    for typ,z in o.groupby('Scenario_Type'):
        tr=(z.Adaptive_Best.astype(int)==(z.Frozen_Predicted_Win_Score>=.5)).mean()
        if z.Adaptive_Best.nunique()==2:
            auc=roc_auc_score(z.Adaptive_Best,z.Frozen_Predicted_Win_Score)
            ba=balanced_accuracy_score(z.Adaptive_Best,z.Frozen_Predicted_Win_Score>=.5)
        else:auc=ba=float('nan')
        lines.append(f'{typ}: n={len(z)} independent matched scenarios; win={z.Adaptive_Best.sum()}; >0.5% wins={z.Adaptive_Strong_Win.sum()}; AUC={auc:.3f}; balanced accuracy={ba:.3f}; accuracy={tr:.3f}')
        for rg,sub in z.groupby('Frozen_Region'):
            lines.append(f'  Region {rg}: {sub.Adaptive_Best.sum()}/{len(sub)} adaptive numerical wins; strong wins {sub.Adaptive_Strong_Win.sum()}/{len(sub)}')
    with open(output/'Independent_Validation_Report_FA.txt','w',encoding='utf-8') as f:
        f.write('Frozen thresholds: workload >0.0054329543; otherwise return capture <=0.53992856.\n')
        f.write('The thresholds are not re-fitted on this validation set.\n')
        f.write('Broad independent LHS and targeted boundary checks are reported SEPARATELY.\n')
        f.write('No sampled percentage is a real-world probability.\n\n')
        f.write('\n'.join(lines))
    print('[OK]',len(data),'runs,',o.Scenario_ID.nunique(),'matched scenarios validated.')
    print('\n'.join(lines))
    print('Outputs:',output)

if __name__=='__main__':main()
