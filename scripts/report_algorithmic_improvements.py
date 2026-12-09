#!/usr/bin/env python3
"""Tables, direct paired comparisons and export; never select on test."""
import argparse,json,zipfile,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def read(p):return json.loads(Path(p).read_text())
def save(fig,path):
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(str(path)+'.'+ext,dpi=150,bbox_inches='tight')
    plt.close(fig)

def report(root):
    p=root/'results/summary.csv'
    if not p.exists():print('Only partial search results available.');return
    table=pd.read_csv(p);effects=pd.read_csv(root/'results/paired_effects.csv')
    view=table[table.support_size==20][['dataset','method','precision5_mean','ndcg10_mean','map10_mean','ndcg10_std']].copy()
    view[view.columns[2:]]*=100
    view.to_csv(root/'results/support20_percent.csv',index=False)
    figures=root/'figures';figures.mkdir(exist_ok=True)
    selected=read(root/'selected_specs.json')
    for ds in table.dataset.unique():
        for methods,name in [(['global','smoothed','group_v1','group_refined','knn_refined'],'components'),
                             (['group_refined','knn_refined','hybrid_fixed','hybrid_schedule','hybrid_per_support'],'mixtures')]:
            fig,ax=plt.subplots(figsize=(8,4.5))
            for method in methods:
                rows=table[(table.dataset==ds)&(table.method==method)].sort_values('support_size')
                y=rows.ndcg10_mean.to_numpy()*100;sd=rows.ndcg10_std.fillna(0).to_numpy()*100;x=rows.support_size.to_numpy()
                line,=ax.plot(x,y,label=method);ax.fill_between(x,y-sd,y+sd,color=line.get_color(),alpha=.12)
            ax.set(xlabel='Support interactions',ylabel='NDCG@10, %',title=ds+'; shading = clustering-seed SD')
            ax.set_xticks([1,3,5,10,20]);ax.grid(alpha=.2);ax.legend(fontsize=8)
            save(fig,figures/(ds+'_'+name))
        direct=effects[(effects.dataset==ds)&(effects.reference=='knn_refined')]
        fig,ax=plt.subplots(figsize=(8,4.5))
        for method in ['group_v1','group_refined','hybrid_fixed','hybrid_schedule','hybrid_per_support']:
            row=direct[direct.method==method].sort_values('support_size');x=row.support_size.to_numpy()
            line,=ax.plot(x,row.delta_pp,label=method)
            ax.fill_between(x,row.ci95_low_pp.to_numpy(),row.ci95_high_pp.to_numpy(),color=line.get_color(),alpha=.1)
        ax.axhline(0,color='black',lw=1);ax.set(xlabel='Support interactions',ylabel='Difference against Item-kNN, pp',title=ds+'; conditional pointwise user CI95%')
        ax.set_xticks([1,3,5,10,20]);ax.grid(alpha=.2);ax.legend(fontsize=8)
        save(fig,figures/(ds+'_direct_knn'))
        search=pd.read_csv(root/'results'/(ds+'_validation_search.csv'))
        structural=search[search.stage=='groups'].copy();structural['K']=structural.spec_json.map(lambda x:json.loads(x)['n_groups'])
        structural=structural.sort_values('K');fig,ax=plt.subplots(figsize=(7,4))
        ax.plot(structural.K,structural.validation_score*100)
        ax.set(xlabel='Number of groups',ylabel='Mean validation NDCG@10, %',title=ds+'; averaged across clustering seeds and supports')
        ax.grid(alpha=.2);save(fig,figures/(ds+'_validation_K'))
    # Recheck the V1 checkpoint-independent algorithm outputs, not a new baseline choice.
    old=root/'references/v1_test_summary.csv'
    if old.exists():
        old=pd.read_csv(old);records=[]
        for ds in table.dataset.unique():
            for new,previous in [('group_v1','group_soft'),('knn_v1','item_knn')]:
                a=table[(table.dataset==ds)&(table.method==new)&(table.support_size==20)]
                b=old[(old.dataset==ds)&(old.method==previous)&(old.support_size==20)]
                if len(a) and len(b):records.append({'dataset':ds,'method':new,'v1_ndcg10':b.iloc[0].ndcg10_mean,
                    'rerun_ndcg10':a.iloc[0].ndcg10_mean,'difference_pp':100*(a.iloc[0].ndcg10_mean-b.iloc[0].ndcg10_mean)})
        pd.DataFrame(records).to_csv(root/'results/v1_recheck.csv',index=False)
    rp=root/'results/robustness_summary.csv'
    if rp.exists():
        robust=pd.read_csv(rp)
        # Every split gets equal weight; SD is variability, not a CI for independent datasets.
        overview=robust.groupby(['dataset','method','support_size']).ndcg10_mean.agg(['mean','std']).reset_index()
        overview.to_csv(root/'results/robustness_overview.csv',index=False)
        for ds in table.dataset.unique():
            fig,ax=plt.subplots(figsize=(8,4))
            r=robust[(robust.dataset==ds)&(robust.support_size==20)]
            for method in ['global','group_refined','knn_refined','hybrid_fixed','hybrid_schedule']:
                x=r[r.method==method].sort_values('resplit_seed');ax.plot(x.resplit_seed,x.ndcg10_mean*100,label=method)
            ax.set(xlabel='Fixed-pool repartition seed',ylabel='NDCG@10, %',title=ds+'; robustness, not independent unseen data')
            ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,figures/(ds+'_robustness'))
    print(view.round(4).to_string(index=False))
    print('Fixed weights/schedules selected by validation:',{ds:s['hybrids'] for ds,s in selected.items()})

def export(root):
    protocol=read(root/'protocol.json');files=[]
    for folder in ('results','search','selection','references','figures','robustness'):
        if (root/folder).exists():files.extend(p for p in (root/folder).rglob('*') if p.is_file() and '.writing' not in p.name)
    files.extend((root/'evaluation/main').glob('*_predictions_support20.jsonl.gz'));files.extend(root.glob('*.json'));dest=root/'algorithmic_improvements_bundle.zip';manifest={}
    with zipfile.ZipFile(dest.with_suffix('.writing'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            name=str(p.relative_to(root));z.write(p,name);manifest[name]=hashlib.sha256(p.read_bytes()).hexdigest()
        names=set(protocol['code_sha256'])|{'configs/algorithmic_groups_v2.json','scripts/report_algorithmic_improvements.py',
            'notebooks/algorithmic_improvements_colab.ipynb','docs/algorithmic_improvements.md','requirements-algorithmic.txt'}
        for name in sorted(names):
            p=ROOT/name;actual=hashlib.sha256(p.read_bytes()).hexdigest()
            if name in protocol['code_sha256'] and actual!=protocol['code_sha256'][name]:raise ValueError('Code snapshot changed: '+name)
            z.write(p,'source/'+name);manifest['source/'+name]=actual
        z.writestr('bundle_manifest.json',json.dumps(manifest,indent=2))
    dest.with_suffix('.writing').replace(dest);print('Export:',dest)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--export',action='store_true')
    a=p.parse_args();report(a.output_root)
    if a.export:export(a.output_root)
if __name__=='__main__':main()
