#!/usr/bin/env python3
"""Section 5.4.1 -- rank-based sensitivity and out-of-fold nonlinear screening.

Read the *actual* scenario-policy results produced in Section 5.2.
The original Vensim .tab is not required when the checked 5.2 outcomes CSV is available.
This is a design-space screening analysis, NOT Sobol variance decomposition.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib import gridspec
from scipy.stats import rankdata, spearmanr, t as t_dist
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

PARAMS = [
    'Second Use Demand Share',
    'Return Capture Fraction',
    'Virgin Material Availability Rate',
    'Reactive Repair Workload Intensity',
    'Verified Records per Resolved Product'
]
POLICIES = ['Fixed Routing', 'Rule-Based', 'Adaptive', 'Fixed Transfer 10']
RESPONSES = ['Fixed Routing CRP', 'Rule-Based CRP', 'Adaptive CRP',
             'Fixed Transfer 10 CRP', 'Adaptive - Rule-Based CRP',
             'Adaptive - Fixed Transfer 10 CRP']
SHORT = ['Second-use demand', 'Return capture', 'Virgin availability',
         'Repair workload', 'Verified-record yield']


def input_matrix(csv_path: Path):
    df = pd.read_csv(csv_path, encoding='utf-8-sig')
    needed = ['Scenario_ID','Scenario_Type','Policy_Name','Circular_Resource_Productivity',
              'Cumulative_Useful_Service','Cumulative_Virgin_Material',*PARAMS]
    missing = [c for c in needed if c not in df.columns]
    if missing: raise ValueError('Input CSV missing required columns: '+str(missing))
    lhs = df.loc[df.Scenario_Type.eq('Latin Hypercube')].copy()
    if len(lhs)!=512 or lhs.Scenario_ID.nunique()!=128:
        raise ValueError(f'Expected 512 Latin Hypercube policy rows / 128 scenarios; got {len(lhs)} rows / {lhs.Scenario_ID.nunique()} scenarios.')
    if lhs.duplicated(['Scenario_ID','Policy_Name']).any():
        raise ValueError('Duplicate scenario-policy rows.')
    counts = lhs.groupby('Scenario_ID').Policy_Name.agg(lambda s: sorted(s.tolist()))
    if not all(s == sorted(POLICIES) for s in counts):
        raise ValueError('Every LHS scenario must contain exactly the four matched policies.')
    lhs[needed[3:]] = lhs[needed[3:]].apply(pd.to_numeric,errors='raise')
    if not np.isfinite(lhs[['Circular_Resource_Productivity',*PARAMS]].to_numpy()).all():
        raise ValueError('Missing or nonfinite CRP or uncertainty parameters')
    if (lhs[['Cumulative_Virgin_Material','Cumulative_Useful_Service']].to_numpy() <= 0).any():
        raise ValueError('Service/virgin material integrals must be positive')
    ratio = lhs.Cumulative_Useful_Service / lhs.Cumulative_Virgin_Material
    if not np.allclose(ratio, lhs.Circular_Resource_Productivity, rtol=2e-7, atol=1e-7):
        raise ValueError('CRP column inconsistent with cumulative service / virgin material')
    for v in PARAMS:
        if lhs.groupby('Scenario_ID')[v].agg(lambda x: x.max()-x.min()).max() > 1e-8:
            raise ValueError('Unmatched policies for parameter: '+v)
    sorted_ids = sorted(lhs.Scenario_ID.unique())
    adaptive = lhs.loc[lhs.Policy_Name.eq('Adaptive')].set_index('Scenario_ID').loc[sorted_ids]
    x = adaptive[PARAMS].to_numpy(dtype=float)
    wide = lhs.pivot(index='Scenario_ID',columns='Policy_Name',values='Circular_Resource_Productivity').loc[sorted_ids]
    ys = pd.DataFrame(index=sorted_ids)
    for p in POLICIES: ys[p+' CRP'] = wide[p]
    ys['Adaptive - Rule-Based CRP'] = wide['Adaptive'] - wide['Rule-Based']
    ys['Adaptive - Fixed Transfer 10 CRP'] = wide['Adaptive'] - wide['Fixed Transfer 10']
    ys.index.name='Scenario_ID'
    if len(set(tuple(np.round(row,9)) for row in x))!=128:
        raise ValueError('Duplicate uncertainty vectors detected.')
    return df,lhs,adaptive,x,ys


def prcc(x,y):
    """Partial rank correlation of each x_j with y, controlling other four ranked inputs."""
    n,p=x.shape
    rx=np.column_stack([rankdata(x[:,j]) for j in range(p)])
    ry=rankdata(y)
    r=[]; pvals=[]
    for j in range(p):
        others=[k for k in range(p) if k != j]
        design=np.column_stack([np.ones(n),rx[:,others]])
        residual_x=rx[:,j]-design@np.linalg.lstsq(design,rx[:,j],rcond=None)[0]
        residual_y=ry-design@np.linalg.lstsq(design,ry,rcond=None)[0]
        sx=np.linalg.norm(residual_x);sy=np.linalg.norm(residual_y)
        if sx<1e-9 or sy<1e-9:
            r.append(np.nan);pvals.append(np.nan);continue
        corr=float(np.clip(residual_x@residual_y/(sx*sy), -1.0,1.0))
        dfree=n-p-1
        tt=corr*np.sqrt(dfree/max(1e-12,1-corr*corr))
        pp=float(2*t_dist.sf(abs(tt),dfree))
        r.append(corr);pvals.append(pp)
    return np.array(r),np.array(pvals)


def rank_screen(x,ys,bootstrap=400,seed=541):
    rng=np.random.default_rng(seed)
    records=[]
    for target in RESPONSES:
        y=ys[target].to_numpy(float)
        est,pv=prcc(x,y)
        sp=np.array([spearmanr(x[:,j],y).statistic for j in range(x.shape[1])])
        draws=[]
        for _ in range(bootstrap):
            idx=rng.integers(0,len(y),len(y))
            b,_=prcc(x[idx],y[idx]);draws.append(b)
        b=np.array(draws)
        lo=np.nanquantile(b,.025,axis=0);hi=np.nanquantile(b,.975,axis=0)
        for j,feat in enumerate(PARAMS):
            records.append({'Target':target,'Parameter':feat,'PRCC':est[j],
                            'Bootstrap_2.5%':lo[j],'Bootstrap_97.5%':hi[j],
                            'PRCC_Approx_P':pv[j],'Spearman_Rho':sp[j],
                            'Absolute_PRCC':abs(est[j])})
    return pd.DataFrame(records)


def nonlinear_screen(x,ys,folds=5,repeats=4,trees=140,seed=541):
    """Held-out RF permutation: measured importance is reduction in TEST-set R²."""
    rng=np.random.default_rng(seed)
    imps=[];scores=[]
    cv=KFold(n_splits=folds,shuffle=True,random_state=seed)
    targets=['Adaptive CRP','Adaptive - Rule-Based CRP','Adaptive - Fixed Transfer 10 CRP']
    for target in targets:
        y=ys[target].to_numpy(float)
        for fold,(train,test) in enumerate(cv.split(x),start=1):
            rf=RandomForestRegressor(n_estimators=trees,min_samples_leaf=3,
                                     max_features=1.0, random_state=seed+fold,n_jobs=-1)
            rf.fit(x[train],y[train]);base=r2_score(y[test],rf.predict(x[test]))
            scores.append({'Target':target,'Fold':fold,'Test_R2':base,'Test_N':len(test)})
            for j,feat in enumerate(PARAMS):
                for rep in range(repeats):
                    xp=x[test].copy()
                    xp[:,j]=xp[rng.permutation(len(test)),j]
                    changed=r2_score(y[test],rf.predict(xp))
                    imps.append({'Target':target,'Fold':fold,'Repeat':rep,'Parameter':feat,
                                 'Out_of_Fold_R2_Drop':base-changed})
    return pd.DataFrame(imps),pd.DataFrame(scores)


def plot_main(ranks:pd.DataFrame,out:Path):
    def m_for(target):
        return ranks.query('Target == @target').set_index('Parameter').loc[PARAMS,'PRCC'].to_numpy()
    policies=[p+' CRP' for p in POLICIES]
    advantages=['Adaptive - Rule-Based CRP','Adaptive - Fixed Transfer 10 CRP']
    a=np.column_stack([m_for(t) for t in policies]);b=np.column_stack([m_for(t) for t in advantages])
    fig=plt.figure(figsize=(13.2,5.9),layout='constrained')
    grid=gridspec.GridSpec(1,2,figure=fig,width_ratios=[1.38,1])
    titles=['Fixed Routing','Rule-Based','Adaptive','Fixed Transfer 10']
    for k,(mat,xtick,head) in enumerate([(a,titles,'(A) Absolute circular resource productivity'),
                                         (b,['vs Rule-Based','vs Fixed Transfer 10'],'(B) Adaptive productivity advantage')]):
        ax=fig.add_subplot(grid[0,k]);im=ax.imshow(mat,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=1))
        ax.set_xticks(range(len(xtick)),xtick,rotation=23 if k==0 else 0,ha='right' if k==0 else 'center',fontsize=9)
        ax.set_yticks(range(len(PARAMS)),SHORT,fontsize=10)
        ax.set_title(head,loc='left',fontweight='bold',fontsize=11,pad=15)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                z=mat[i,j];ax.text(j,i,f'{z:+.2f}',ha='center',va='center',fontsize=9,
                                  color='white' if abs(z)>.6 else 'black')
        ax.set_xticks(np.arange(-.5,mat.shape[1],1),minor=True)
        ax.set_yticks(np.arange(-.5,mat.shape[0],1),minor=True)
        ax.grid(which='minor',color='white',linewidth=1.7)
        ax.tick_params(which='minor',bottom=False,left=False)
    cbar=fig.colorbar(im,ax=fig.axes,shrink=.74,pad=.02)
    cbar.set_label('Partial rank correlation coefficient (PRCC)')
    for ext in ('png','pdf'):fig.savefig(out/f'Figure_5_7_Global_Sensitivity_PRCC.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def plot_rf(perms:pd.DataFrame,score:pd.DataFrame,out:Path):
    targets=['Adaptive CRP','Adaptive - Rule-Based CRP','Adaptive - Fixed Transfer 10 CRP']
    panels=['Adaptive CRP','Adaptive - Rule-Based','Adaptive - Fixed Transfer 10']
    fig,axes=plt.subplots(1,3,figsize=(15.5,5.1),sharey=True,layout='constrained')
    for ax,target,name in zip(axes,targets,panels):
        tmp=perms.loc[perms.Target==target].groupby('Parameter')['Out_of_Fold_R2_Drop']
        means=np.array([tmp.mean().loc[p] for p in PARAMS])
        stds=np.array([tmp.std().loc[p] for p in PARAMS])
        order=np.argsort(means)
        y=np.arange(len(PARAMS));ax.barh(y,means[order],xerr=stds[order],
                                         error_kw={'elinewidth':.7,'capsize':2},alpha=.85)
        ax.set_yticks(y,[SHORT[z] for z in order]);ax.axvline(0,color='grey',lw=.8)
        rr=score.loc[score.Target==target,'Test_R2']
        ax.set_title(name+'\n5-fold median test R² = '+f'{rr.median():.2f}',fontsize=10,fontweight='bold')
        ax.set_xlabel('Held-out permutation importance\n(drop in test R²)')
    for ext in ('png','pdf'):fig.savefig(out/f'Figure_S9_Nonlinear_Sensitivity_RF.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def plot_driver_scatter(adaptive,x,ys,ranks,out):
    y=ys['Adaptive - Fixed Transfer 10 CRP'].to_numpy()
    repair=adaptive['Reactive Repair Workload Intensity'].to_numpy()
    capture=adaptive['Return Capture Fraction'].to_numpy()
    fig,axes=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
    for ax,xv,title,lab in [(axes[0],repair,'(A) Maintenance pressure','Reactive Repair Workload Intensity'),
                             (axes[1],capture,'(B) Reverse-flow capture','Return Capture Fraction')]:
        sc=ax.scatter(xv,y,s=30,alpha=.75,c=adaptive['Virgin Material Availability Rate'],cmap='viridis')
        ax.axhline(0,color='black',lw=.9,ls='--')
        ax.set_xlabel(lab);ax.set_ylabel('Adaptive − Fixed Transfer 10 CRP\n(service units per kg)')
        ax.set_title(title,loc='left',fontweight='bold',fontsize=11)
    cbar=fig.colorbar(sc,ax=axes,shrink=.9);cbar.set_label('Virgin Material Availability Rate')
    for ext in ('png','pdf'):fig.savefig(out/f'Figure_S10_Adaptive_Advantage_Parameter_Scatter.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)


def main():
    ap=argparse.ArgumentParser(description='5.4.1 global sensitivity screening from Vensim scenario-policy outcome CSV')
    ap.add_argument('--input',default='Table_5_2_Scenario_Policy_Outcomes.csv')
    ap.add_argument('--out',default='Results_5_4_1')
    ap.add_argument('--bootstrap',type=int,default=400)
    args=ap.parse_args();outfile=Path(args.out);outfile.mkdir(parents=True,exist_ok=True)
    raw,lhs,adaptive,x,ys=input_matrix(Path(args.input))
    rank=rank_screen(x,ys,bootstrap=args.bootstrap)
    perms,scores=nonlinear_screen(x,ys)
    rank.to_csv(outfile/'Table_S4_Rank_Based_Sensitivity.csv',index=False)
    perms.groupby(['Target','Parameter'])['Out_of_Fold_R2_Drop'].agg(['mean','std']).reset_index().to_csv(outfile/'Table_S5_RF_Permutation_Importance.csv',index=False)
    scores.to_csv(outfile/'Table_S6_RF_Cross_Validation.csv',index=False)
    ys.to_csv(outfile/'Table_5_4_1_Scenario_Policy_Targets.csv')
    plot_main(rank,outfile);plot_rf(perms,scores,outfile);plot_driver_scatter(adaptive,x,ys,rank,outfile)
    top=[]
    for target in ['Adaptive CRP','Adaptive - Rule-Based CRP','Adaptive - Fixed Transfer 10 CRP']:
        z=rank.loc[rank.Target==target].sort_values('Absolute_PRCC',ascending=False)
        main=z.iloc[0]
        top.append(f'{target}: strongest PRCC {main.Parameter}: {main.PRCC:+.3f} (bootstrap interval {main["Bootstrap_2.5%"]:+.3f} to {main["Bootstrap_97.5%"]:+.3f})')
    med=scores.groupby('Target').Test_R2.median()
    lines=[
        '[PASS] Section 5.4.1. Sensitivity screening. Version 1.0.',
        f'Input: {args.input}',
        f'LHS scenarios: {ys.shape[0]}; four policies paired: yes; complete trajectories simulated in Vensim during Section 5.2',
        'Other baseline, boundary, stress scenarios excluded from sampled sensitivity analysis.',
        'Five varying uncertainty inputs; agent tuning values were FIXED during these scenarios.',
        'PRCC: partial rank correlation; controls other 4 inputs; monotonic screening, not Sobol indices.',
        'Spearman rho included as marginal cross-check.',
        f'Bootstrap: {args.bootstrap} scenario-level resamples; intervals reflect sampled design, not empirical real-world confidence intervals.',
        'Random forest: 5-fold held-out validation, min_samples_leaf=3, 140 trees per fold.',
        'Permutation importance measured on held-out folds as test R2 deterioration; NOT causal.',
        'Matched advantage = CRP(Adaptive) minus CRP(comparator) in identical uncertainty vectors.',
        'Regime thresholds, interactions, agent tuning and genuine variance decomposition need separate validation/design.',
        '', 'Key screening results:',*top,
        'Random-forest median held-out R2:',
        *[f'  {k}: {v:.3f}' for k,v in med.items()]
    ]
    (outfile/'Validation_5_4_1.txt').write_text('\n'.join(lines),encoding='utf-8')
    print('\n'.join(lines));print('Figures and CSV tables saved in:',outfile.resolve())

if __name__=='__main__':main()
