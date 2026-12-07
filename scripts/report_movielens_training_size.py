#!/usr/bin/env python3
"""Report saved paired predictions. No training or model loading."""
import argparse,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
from report_group_transfer import bootstrap_ci

def report(root):
    out=root/'results';df=pd.read_csv(out/'paired_test.csv.gz')
    assert set(df.arm)=={'train30','train40'}
    assert not df.duplicated(['arm','repeat','user_id']).any()
    assert df.groupby(['arm','repeat']).user_id.nunique().nunique()==1
    counts=df.groupby(['arm','user_id']).size();assert counts.nunique()==1
    metrics=[k for k in df if k not in ('arm','repeat','user_id','query_size')]
    per_user=df.groupby(['arm','user_id'])[metrics].mean().reset_index()
    mean=per_user.groupby('arm')[metrics].mean()
    error=df.assign(total=df.mse*df.query_size).groupby('arm')[['total','query_size']].sum()
    mean['rmse']=np.sqrt(error.total/error.query_size)
    table=pd.DataFrame({'metric':['precision5','ndcg10','map10','standard_precision10','standard_ap10','rmse']})
    for arm in ('train40','train30'):table[arm]=[float(mean.loc[arm,m])*(1 if m=='rmse' else 100) for m in table.metric]
    table['difference']=table.train30-table.train40;table.to_csv(out/'comparison.csv',index=False)
    paired=per_user.pivot(index='user_id',columns='arm',values='ndcg10')
    paired['delta']=paired.train30-paired.train40;paired.to_csv(out/'per_user_effect.csv')
    lo,hi=bootstrap_ci(paired.delta.to_numpy())
    summary={'users':len(paired),'mean_ndcg10_delta_pp':100*paired.delta.mean(),
             'conditional_ci95_pp':[100*lo,100*hi],
             'fraction_helped_over_1pp':float((paired.delta>.01).mean()),
             'fraction_harmed_over_1pp':float((paired.delta<-.01).mean()),
             'caveat':'One training seed, fixed split, more updates at equal epochs; CI is conditional user bootstrap. Test already explored; diagnostic result.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('Ranking metrics in %, difference in pp; RMSE in rating units.\n',table.round(5).to_string(index=False))
    print(json.dumps(summary,indent=2))
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,3.7))
    data=table.set_index('metric').loc[['precision5','ndcg10','map10']]
    x=np.arange(3);axes[0].bar(x-.18,data.train40,.36,label='Train 40-200',color='#64748B');axes[0].bar(x+.18,data.train30,.36,label='Train 30-200',color='#7C3AED')
    axes[0].set_xticks(x,['P@5 (author)','NDCG@10','MAP@10 (author)']);axes[0].set_ylabel('%');axes[0].set_ylim(0,100);axes[0].legend()
    values=np.sort(paired.delta.to_numpy()*100);axes[1].plot(values,np.arange(1,len(values)+1)/len(values),color='#7C3AED')
    axes[1].axvline(0,color='gray');axes[1].set(xlabel='Per-user NDCG@10: train30 - train40, pp',ylabel='Cumulative share of users')
    fig.tight_layout();(root/'figures').mkdir(exist_ok=True)
    for suffix in ('png','pdf'):fig.savefig(root/'figures'/('training_size_comparison.'+suffix),dpi=180)
    plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',type=Path,required=True);report(p.parse_args().output_root)
