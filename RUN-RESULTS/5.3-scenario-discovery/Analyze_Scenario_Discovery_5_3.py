#!/usr/bin/env python3
"""Section 5.3: reproducible, exploratory CART scenario discovery.
Works with the scenario-matched 5.2 outcomes CSV and representative Vensim trajectories.
Does not construct simulated data or assert statistical probabilities for sampled conditions.
"""
import argparse
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.metrics import roc_auc_score

PARAMS = ['Second Use Demand Share', 'Return Capture Fraction',
          'Virgin Material Availability Rate', 'Reactive Repair Workload Intensity',
          'Verified Records per Resolved Product']
POLICIES = ['Fixed Routing', 'Rule-Based', 'Adaptive', 'Fixed Transfer 10']
STOCKS = ['Products in Use', 'Product Service Fleet', 'Repair Work Backlog',
          'Recovery Backlog', 'Circular Product Inventory',
          'Qualified Secondary Inventory', 'Verified Product Records']
SHORT={'Fixed Routing':'Fixed Routing','Rule-Based':'Rule-Based',
       'Adaptive':'Adaptive','Fixed Transfer 10':'Fixed Transfer 10'}

def wilson(k,n,z=1.95996398454):
    p=k/n; den=1+z*z/n; ctr=(p+z*z/(2*n))/den
    gap=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return max(0,ctr-gap),min(1,ctr+gap)

def save_figure(fig,dest):
    fig.savefig(str(dest)+'.png',dpi=300,bbox_inches='tight')
    fig.savefig(str(dest)+'.pdf',bbox_inches='tight')
    plt.close(fig)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--outcomes',default='Table_5_2_Scenario_Policy_Outcomes.csv')
    parser.add_argument('--trajectories',default='Representative_Stock_Trajectories_5_3.csv')
    parser.add_argument('--output',default='Results_5_3')
    a=parser.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    data=pd.read_csv(a.outcomes)
    z=data.loc[data['Scenario_Type']=='Latin Hypercube'].copy()
    if len(z)!=512 or z.Scenario_ID.nunique()!=128:
        raise ValueError(f'Require 128 LHS scenarios * 4 policies; found {len(z)} rows/{z.Scenario_ID.nunique()} groups.')
    if z.duplicated(['Scenario_ID','Policy_Name']).any():raise ValueError('Duplicate policy-scenario pairs')
    if not z.groupby('Scenario_ID').Policy_Name.apply(lambda s:set(s)==set(POLICIES)).all():
        raise ValueError('Every scenario must have the same 4 policies')
    for col in PARAMS:
        if z.groupby('Scenario_ID')[col].agg(lambda s:s.max()-s.min()).max()>1e-6:
            raise ValueError(f'{col} not matched across policies')
    X=z.drop_duplicates('Scenario_ID').set_index('Scenario_ID')[PARAMS]
    crp=z.pivot(index='Scenario_ID', columns='Policy_Name',values='Circular_Resource_Productivity')[POLICIES]
    service=z.pivot(index='Scenario_ID', columns='Policy_Name',values='Cumulative_Useful_Service')[POLICIES]
    X=X.loc[crp.index]; alt=crp.drop(columns='Adaptive').max(axis=1)
    margin=(crp.Adaptive/alt-1)
    raw=(margin>0).astype(int)
    strong=(margin>0.005)
    clearly_worse=(margin<-0.005)
    margin_df=X.copy()
    margin_df['Adaptive_CR_Prod_Advantage_vs_Best_Alternative_Percent']=margin*100
    margin_df['Adaptive_Is_Strictly_Best_CR_Prod']=raw.values
    margin_df['Adaptive_Advantage_Exceeds_0_5_Percent']=strong.values
    margin_df['Adaptive_Disadvantage_Exceeds_0_5_Percent']=clearly_worse.values
    margin_df['Adaptive_Service_Difference_vs_Rule_Based_Percent']=(service.Adaptive/service['Rule-Based']-1).values*100
    margin_df['Best_Alternative_Policy']=crp.drop(columns='Adaptive').idxmax(axis=1).values
    margin_df.to_csv(out/'Table_S1_Scenario_Labels_and_Margins.csv',index_label='Scenario_ID')

    # Discovery on all 128 scenarios; cross-validation and bootstrap assess its instability.
    model=DecisionTreeClassifier(max_depth=2,min_samples_leaf=14,random_state=71)
    model.fit(X,raw)
    vals=model.tree_.feature
    if vals[0]<0:raise RuntimeError('No informative thresholds identified')
    tree_rows=[]
    def walk(node,path):
        feature=vals[node]
        if feature<0:
            tree_rows.append({'Leaf_Node':node,'Rule':' AND '.join(path) if path else 'all',
                              'Sample_Count':int(model.tree_.n_node_samples[node]),
                              'Fitted_Win_Fraction':float(model.tree_.value[node,0,1])})
        else:
            threshold=model.tree_.threshold[node];name=PARAMS[feature]
            walk(model.tree_.children_left[node],path+[f'{name} <= {threshold:.8g}'])
            walk(model.tree_.children_right[node],path+[f'{name} > {threshold:.8g}'])
    walk(0,[])
    leaf=model.apply(X)
    regimes=[]
    for rule in tree_rows:
        ix=(leaf==rule['Leaf_Node']); n=int(ix.sum());k=int(raw[ix].sum());k_strong=int(strong[ix].sum());k_fail=int(clearly_worse[ix].sum())
        low,high=wilson(k,n)
        regimes.append({**rule,'Win_Count':k,'Win_Fraction':k/n,'Wilson_Low_Descriptive':low,
                        'Wilson_High_Descriptive':high,'Strong_Wins_Above_0_5_Percent':k_strong,
                        'Strong_Losses_Below_Minus_0_5_Percent':k_fail,
                        'Median_Advantage_Percent':float(margin[ix].median()*100),
                        'Median_Service_Change_Percent':float(margin_df.loc[ix,'Adaptive_Service_Difference_vs_Rule_Based_Percent'].median())})
    reg=pd.DataFrame(regimes).sort_values('Win_Fraction',ascending=False).reset_index(drop=True)
    reg['Regime_Label']=['Region '+str(i+1) for i in range(len(reg))]
    reg.to_csv(out/'Table_5_3_Discovered_Conditions.csv',index=False)

    cv=RepeatedStratifiedKFold(n_splits=5,n_repeats=8,random_state=104)
    cv_auc=cross_val_score(DecisionTreeClassifier(max_depth=2,min_samples_leaf=14,random_state=71),X,raw,cv=cv,scoring='roc_auc')
    cv_bal=cross_val_score(DecisionTreeClassifier(max_depth=2,min_samples_leaf=14,random_state=71),X,raw,cv=cv,scoring='balanced_accuracy')
    rng=np.random.default_rng(103)
    roots=[];features=[];thresh_by_feature={k:[] for k in PARAMS}
    for _ in range(300):
        inds=rng.integers(0,len(X),len(X))
        m=DecisionTreeClassifier(max_depth=2,min_samples_leaf=14,random_state=71).fit(X.iloc[inds],raw.iloc[inds])
        roots.append(PARAMS[m.tree_.feature[0]] if m.tree_.feature[0]>=0 else 'none')
        feats=set()
        for idx,feature in enumerate(m.tree_.feature):
            if feature>=0:
                feats.add(PARAMS[feature]);thresh_by_feature[PARAMS[feature]].append(m.tree_.threshold[idx])
        features.append(feats)
    b=pd.DataFrame({'Parameter':PARAMS,
                    'Fraction_Selected_in_Bootstrap_Trees':[np.mean([p in f for f in features]) for p in PARAMS],
                    'Fraction_Root_in_Bootstrap_Trees':[np.mean([p==r for r in roots]) for p in PARAMS],
                    'Threshold_10th_Percentile':[np.quantile(thresh_by_feature[p],.1) if thresh_by_feature[p] else np.nan for p in PARAMS],
                    'Threshold_Median':[np.median(thresh_by_feature[p]) if thresh_by_feature[p] else np.nan for p in PARAMS],
                    'Threshold_90th_Percentile':[np.quantile(thresh_by_feature[p],.9) if thresh_by_feature[p] else np.nan for p in PARAMS]})
    b.to_csv(out/'Table_S2_Cross_Validation_and_Threshold_Stability.csv',index=False)

    # Scatter is measured against the best other policy, not just Fixed Transfer 10.
    xcol='Reactive Repair Workload Intensity';ycol='Return Capture Fraction'
    fig,axes=plt.subplots(1,2,figsize=(13.8,5.35))
    ax=axes[0]
    states=[(strong,'Adaptive leads by >0.5%', 'o'),
            ((margin.abs()<=0.005),'Within +/-0.5%','s'),
            (clearly_worse,'Adaptive trails by >0.5%','^')]
    for mask,label,marker in states:
        ax.scatter(X.loc[mask,xcol],X.loc[mask,ycol],s=48,alpha=.80,marker=marker,label=f'{label} (n={int(mask.sum())})')
    # Add reproducible thresholds from fitted tree, if relevant.
    for i,t in zip(model.tree_.feature,model.tree_.threshold):
        if i<0:continue
        if PARAMS[i]==xcol:ax.axvline(t,linestyle='--',alpha=.55)
        elif PARAMS[i]==ycol:ax.axhline(t,linestyle='--',alpha=.55)
    ax.set(xlabel='Reactive Repair Workload Intensity',ylabel='Return Capture Fraction',title='A. Conditional advantage and failure')
    ax.ticklabel_format(axis='x',style='plain',useOffset=False)
    ax.grid(alpha=.15)
    ax.legend(fontsize=8,loc='best')
    ax=axes[1]
    sort=reg.sort_values('Win_Fraction',ascending=False)
    pos=np.arange(len(sort));v=sort.Win_Fraction.values
    l=sort.Wilson_Low_Descriptive.values;h=sort.Wilson_High_Descriptive.values
    ax.bar(pos,v*100,alpha=.8)
    ax.errorbar(pos,v*100,yerr=[(v-l)*100,(h-v)*100],fmt='none',capsize=4,color='black',lw=1)
    for i,r in enumerate(sort.itertuples()):
        ax.text(i,min(98,100*r.Win_Fraction+5),f'{r.Win_Count}/{r.Sample_Count}',ha='center',fontsize=9)
    ax.set(xticks=pos,xticklabels=sort.Regime_Label.tolist(),ylim=(0,107),ylabel='Adaptive best (% of sampled cases)',title='B. Discovered regions (exploratory)')
    ax.grid(axis='y',alpha=.15)
    fig.suptitle('Figure 5.6. Scenario discovery: when adaptive allocation leads',fontsize=14,y=1.02)
    fig.text(.5,-.045,'Bars summarize sampled-design frequencies, not real-world event probabilities; intervals are descriptive Wilson bands.',ha='center',fontsize=9)
    fig.tight_layout()
    save_figure(fig,out/'Figure_5_3_Scenario_Discovery_Main')

    # Representative scenarios chosen deterministically within broad contrasting regions.
    # Select one material win with high workload, and one material failure in a high-capture/low-workload region.
    high_repair=(X[xcol] > 0.005432954290881753)
    failure=(X[xcol] <= 0.005432954290881753)&(X[ycol] > 0.5399285554885864)
    cand_win=margin[high_repair & strong];cand_fail=margin[failure & clearly_worse]
    if cand_win.empty or cand_fail.empty:raise ValueError('No representative positive/negative scenarios')
    success_id=(cand_win-cand_win.median()).abs().idxmin()
    fail_target=float(cand_fail.quantile(0.25))
    failure_id=(cand_fail-fail_target).abs().idxmin()
    examples=[]
    for label,sid in [('Adaptive advantage',success_id),('Adaptive vulnerability',failure_id)]:
        examples.append({'Case':label,'Scenario_ID':sid,
                         **{p:float(X.loc[sid,p]) for p in PARAMS},
                         'Adaptive_Advantage_vs_Best_Alternative_Percent':float(margin.loc[sid]*100),
                         'Best_Alternative':margin_df.loc[sid,'Best_Alternative_Policy'],
                         'Adaptive_CRP':float(crp.loc[sid,'Adaptive']),
                         'Rule_Based_CRP':float(crp.loc[sid,'Rule-Based']),
                         'Fixed_Transfer_10_CRP':float(crp.loc[sid,'Fixed Transfer 10']),
                         'Adaptive_Service_Change_vs_Rule_Based_Percent':float(margin_df.loc[sid,'Adaptive_Service_Difference_vs_Rule_Based_Percent'])})
    pd.DataFrame(examples).to_csv(out/'Table_S3_Representative_Scenarios.csv',index=False)
    trajectories=Path(a.trajectories)
    if trajectories.exists():
        t=pd.read_csv(trajectories)
        if set([success_id,failure_id])-set(t.Scenario_ID.unique()):
            warnings.warn('Trajectories do not include representatives selected by current rules; skipping stock chart')
        else:
            fig,axes=plt.subplots(7,2,figsize=(13.5,17.7),sharex=True)
            for j,(case,sid) in enumerate([('Adaptive advantage',success_id),('Adaptive vulnerability',failure_id)]):
                sub=t[t.Scenario_ID==sid]
                for k,stock in enumerate(STOCKS):
                    ax=axes[k,j]
                    for policy in POLICIES:
                        ss=sub[sub.Policy_Name==policy].sort_values('Time')
                        ax.plot(ss.Time,ss[stock],label=policy,lw=1.65)
                    ax.set_ylabel(stock,fontsize=8);ax.grid(alpha=.13)
                    if k==0:ax.set_title(f'{case}: {sid} (margin {margin.loc[sid]*100:+.2f}%)',fontsize=11)
                    if k==6:ax.set_xlabel('Time (months)')
            hh,ll=axes[0,0].get_legend_handles_labels();fig.legend(hh,ll,loc='lower center',bbox_to_anchor=(.5,-.003),ncol=4,fontsize=9)
            fig.suptitle('Figure S8. Representative stock dynamics: conditional adaptive success and failure',y=1.005)
            fig.tight_layout(rect=(0,.019,1,1))
            save_figure(fig,out/'Figure_S8_Representative_Seven_Stock_Dynamics')

    # Write a machine-readable and plain-language audit; no unjustified confidence claims.
    with (out/'Validation_and_Findings_5_3_FA.txt').open('w',encoding='utf-8') as f:
        f.write('Section 5.3 — Scenario Discovery — analysis of existing Vensim runs\n')
        f.write('Source: 128 Latin Hypercube matched conditions x 4 policies; other 15 scenario groups excluded from discovery.\n')
        f.write('No new simulation generated. No empirically calibrated probabilities are claimed.\n\n')
        f.write(f'Adaptive numerically best: {int(raw.sum())}/128\n')
        f.write(f'Adaptive ahead by >0.5 percent: {int(strong.sum())}/128\n')
        f.write(f'Adaptive behind best rival by >0.5 percent: {int(clearly_worse.sum())}/128\n')
        f.write(f'Within +/-0.5 percent: {int((margin.abs()<=0.005).sum())}/128\n')
        f.write(f'Repeated stratified 5-fold ROC-AUC mean +/- SD: {cv_auc.mean():.3f} +/- {cv_auc.std():.3f}\n')
        f.write(f'Balanced accuracy mean +/- SD: {cv_bal.mean():.3f} +/- {cv_bal.std():.3f}\n')
        f.write('Data-driven thresholds from fitted shallow CART (exploratory, not physical constants):\n')
        for r in reg.itertuples():
            f.write(f'  {r.Regime_Label}: {r.Rule}; numerical wins {r.Win_Count}/{r.Sample_Count}; >0.5% advantages {r.Strong_Wins_Above_0_5_Percent}/{r.Sample_Count}; median margin {r.Median_Advantage_Percent:+.3f}%\n')
        f.write('Bootstrap feature inclusion (300 resamples):\n')
        for r in b.itertuples():f.write(f'  {r.Parameter}: {r.Fraction_Selected_in_Bootstrap_Trees:.1%}; root: {r.Fraction_Root_in_Bootstrap_Trees:.1%}\n')
        f.write('CAVEAT: Thresholds derived and initially summarized using same scenarios. CV is internal validation, not truly external confirmation.\n')
        f.write('Cutoff +/-0.5% was selected as a practical interpretive threshold (not empirical materiality standard).\n')
        f.write('Suggested next step: confirm discovered boundaries using an independent scenario set before calling them stable thresholds.\n')
        f.write('If more runs are required: generate at least 128-256 new matched scenarios, preserving five input bounds and all four policies, to test frozen rules out of sample.\n')
        f.write(f'Representative cases: success {success_id}; failure {failure_id}.\n')
    print('[OK] 128 matched scenarios x four policies validated')
    print('[OK] Figure 5.6, Tables 5.3/S1/S2/S3'+(', Figure S8' if trajectories.exists() else '')+' generated')
    print('Adaptive best:',int(raw.sum()),'/128; >0.5% ahead:',int(strong.sum()),'/128')
    print(f'Cross-validation ROC-AUC mean={cv_auc.mean():.3f}; balanced accuracy={cv_bal.mean():.3f}')
    print('Output:',out.resolve())

if __name__=='__main__':main()
