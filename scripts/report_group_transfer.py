#!/usr/bin/env python3
"""Aggregate paired effects and draw standalone figures; no model execution."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from run_group_transfer import read
import numpy as np
import pandas as pd


def bootstrap_ci(values,repeats=2000):
    values=np.asarray(values,dtype=float)
    if not len(values):raise ValueError('Empty paired effects')
    rng=np.random.default_rng(2020)
    means=[]
    for start in range(0,repeats,100):
        sample=rng.integers(0,len(values),size=(min(100,repeats-start),len(values)))
        means.extend(values[sample].mean(axis=1))
    return np.quantile(means,[.025,.975]).tolist()


def report(output,spec,figures=True):
    frames=[pd.read_csv(output/'results'/f'transfer_seed{seed}.csv.gz') for seed in spec['training_seeds']]
    frame=pd.concat(frames,ignore_index=True)
    counts=frame.groupby(['seed','support_size','repeat','arm']).user_id.nunique()
    expected_users=frame.user_id.nunique()
    expected_groups=len(spec['training_seeds'])*len(spec['support_sizes'])*spec['inference_repeats']*4
    assert len(counts)==expected_groups and (counts==expected_users).all()
    assert not frame.duplicated(['seed','support_size','repeat','arm','user_id']).any()
    metrics=[c for c in frame if c not in ('seed','support_size','repeat','user_id','arm','query_size')]
    # First average inference/subset repetitions, then users, then seeds.
    user_seed=frame.groupby(['seed','support_size','user_id','arm'],as_index=False)[metrics].mean()
    user_seed.to_csv(output/'results/user_effect_inputs.csv.gz',index=False,compression='gzip')
    averages=user_seed.groupby(['seed','support_size','arm'],as_index=False)[metrics].mean()
    # RMSE is pooled over query interactions, not the mean of per-user RMSE.
    weighted=frame.assign(squared_error=frame.mse*frame.query_size)
    rmse=weighted.groupby(['seed','support_size','arm']).agg(error=('squared_error','sum'),n=('query_size','sum')).reset_index()
    rmse['rmse']=(rmse.error/rmse.n)**.5
    averages=averages.merge(rmse[['seed','support_size','arm','rmse']])
    averages.to_csv(output/'results/metrics_by_seed.csv',index=False)
    aggregate=averages.groupby(['support_size','arm']).agg(ndcg10_mean=('ndcg10','mean'),ndcg10_seed_std=('ndcg10','std'),
        standard_precision10_mean=('standard_precision10','mean'),standard_ap10_mean=('standard_ap10','mean'),rmse_mean=('rmse','mean')).reset_index()
    aggregate.to_csv(output/'results/mean_metrics.csv',index=False)
    paired=user_seed.pivot(index=['seed','support_size','user_id'],columns='arm',values='ndcg10').reset_index()
    paired['training_effect']=paired.group_full-paired.personal
    paired['intervention_effect']=paired.group_full-paired.group_off
    paired.to_csv(output/'results/paired_effects.csv',index=False)
    summaries=[]
    tolerance=spec['practical_delta']
    for effect in ('training_effect','intervention_effect'):
        for support,part in paired.groupby('support_size'):
            seed_means=part.groupby('seed')[effect].mean()
            user_means=part.groupby('user_id')[effect].mean()
            lo,hi=bootstrap_ci(user_means,spec['bootstrap_repeats'])
            # Strict comparison uses a tiny numerical tolerance; practical threshold is separate.
            positive=user_means>1e-8;negative=user_means< -1e-8
            summaries.append({'effect':effect,'support_size':int(support),'mean_delta':float(user_means.mean()),
                'ci_low':lo,'ci_high':hi,'seed_std':float(seed_means.std(ddof=1)) if len(seed_means)>1 else None,
                'users':len(user_means),'seeds':len(seed_means),
                'fraction_helped':float(positive.mean()),'fraction_harmed':float(negative.mean()),
                'fraction_practically_helped':float((user_means>tolerance).mean()),
                'fraction_practically_harmed':float((user_means< -tolerance).mean()),
                'conditional_mean_harm':float(user_means[negative].mean()) if negative.any() else None,
                'same_sign_harm_all_seeds':float((part.pivot(index='user_id',columns='seed',values=effect)< -tolerance).all(axis=1).mean()) if len(seed_means)>1 else None})
    effect_table=pd.DataFrame(summaries);effect_table.to_csv(output/'results/effect_summary.csv',index=False)
    summary={'primary_support':20,'primary_metric':'ndcg10','effects':summaries,
        'interpretation':{'training_effect':'Group retrained vs Personal retrained; includes removal of cluster regularizer.',
                          'intervention_effect':'Same frozen Group checkpoint alpha=1 vs alpha=0; potential out-of-distribution intervention.',
                          'ci':'Paired bootstrap over users after averaging inference and training seeds. Conditional on fixed split and these seeds.',
                          'seed_std':'Variation across independently initialized training pairs; not Monte Carlo inference standard deviation.',
                          'support_curve':'Inference stress test: all models trained with support 20.',
                          'selection':'Checkpoints selected separately by validation NDCG10; alpha .5 is diagnostic, not tuned on test.',
                          'single_seed':'If only one training seed is used, sign consistency is not evidence of cross-seed stability.'}}
    (output/'results/transfer_report.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print('\nСредние метрики:');print(aggregate.to_string(index=False))
    print('\nОсновной эффект, support=20:');print(effect_table[effect_table.support_size==20].to_string(index=False))
    if figures:draw(averages,paired,user_seed,output/'figures',tolerance)
    return summary


def draw(averages,paired,user_seed,destination,tolerance):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    destination.mkdir(parents=True,exist_ok=True)
    colors={'group_full':'#7C3AED','personal':'#0D9488','group_off':'#64748B','group_half':'#F97316'}
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(destination/(name+'.png'),dpi=180,bbox_inches='tight')
        fig.savefig(destination/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for arm,part in averages.groupby('arm'):
        t=part.groupby('support_size').ndcg10.agg(['mean','std']).fillna(0)
        x=t.index.to_numpy();mean=t['mean'].to_numpy()*100;sd=t['std'].to_numpy()*100
        ax.plot(x,mean,label=arm,color=colors[arm]);ax.fill_between(x,mean-sd,mean+sd,color=colors[arm],alpha=.12)
    ax.set(xlabel='Available support interactions',ylabel='NDCG@10, %',title='Mean quality; shading = SD across training seeds')
    ax.legend();ax.grid(alpha=.2);save(fig,'quality_vs_support')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,effect,title in zip(axes,('training_effect','intervention_effect'),('Retrained Group minus Personal','Frozen Group: alpha 1 minus 0')):
        values=paired[paired.support_size==20].groupby('user_id')[effect].mean().sort_values().to_numpy()
        ax.plot(values*100,np.arange(1,len(values)+1)/len(values),color='#7C3AED')
        ax.axvline(0,color='black',lw=1);ax.axvline(-100*tolerance,color='#EF4444',ls='--',lw=1)
        ax.set(xlabel='Per-user NDCG@10 difference, percentage points',ylabel='Cumulative share of users',title=title);ax.grid(alpha=.2)
    save(fig,'per_user_effect_cdf')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,effect in zip(axes,('training_effect','intervention_effect')):
        means=paired.groupby(['support_size','user_id'])[effect].mean().reset_index()
        harm=means.groupby('support_size')[effect].apply(lambda x:(x< -tolerance).mean())
        help_=means.groupby('support_size')[effect].apply(lambda x:(x>tolerance).mean())
        ax.plot(harm.index,harm*100,color='#EF4444',label='Harmed >1 pp')
        ax.plot(help_.index,help_*100,color='#0D9488',label='Helped >1 pp')
        ax.set(xlabel='Support interactions',ylabel='Users, %',title=effect);ax.legend();ax.grid(alpha=.2)
    save(fig,'help_and_harm_vs_support')
    profile=user_seed[(user_seed.arm=='group_full')&(user_seed.support_size==20)].groupby('user_id').entropy.mean()
    effects=paired[paired.support_size==20].groupby('user_id').training_effect.mean()
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    axes[0].hist(profile,bins=20,color='#7C3AED',alpha=.8);axes[0].set(xlabel='Normalized assignment entropy',ylabel='Users',title='Group assignment concentration')
    axes[1].scatter(profile.loc[effects.index],effects*100,s=10,alpha=.35,color='#0D9488')
    axes[1].axhline(0,color='black',lw=1)
    axes[1].set(xlabel='Normalized assignment entropy',ylabel='Group minus Personal NDCG@10, pp',title='Exploratory association; not causal')
    save(fig,'assignment_diagnostics')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--spec',type=Path,required=True);a=p.parse_args()
    report(a.output_root,read(a.spec))
if __name__=='__main__':main()
