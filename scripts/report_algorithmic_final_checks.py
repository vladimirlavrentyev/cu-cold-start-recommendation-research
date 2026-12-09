#!/usr/bin/env python3
"""Render final ablations without choosing a test winner."""
import argparse,json,zipfile,hashlib
from pathlib import Path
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
    figures=root/'figures';figures.mkdir(exist_ok=True)
    summary=root/'results/summary.csv'
    if not summary.exists():print('Main test not yet available; partial report can be exported.');return
    t=pd.read_csv(summary);e=pd.read_csv(root/'results/contrasts.csv')
    view=t[t.support_size==20][['dataset','method','precision5_mean','ndcg10_mean','map10_mean','ndcg10_std']].copy()
    view[view.columns[2:]]*=100;view.to_csv(root/'results/support20_percent.csv',index=False)
    print(view.round(4).to_string(index=False))
    for ds in t.dataset.unique():
        methods=['knn','group','v2_fixed','v2_schedule','global_knn_schedule','smoothed_knn_schedule','group_knn_schedule']
        fig,ax=plt.subplots(figsize=(9,4.5))
        for method in methods:
            rows=t[(t.dataset==ds)&(t.method==method)].sort_values('support_size')
            ax.plot(rows.support_size,rows.ndcg10_mean*100,label=method)
        ax.set(xlabel='Support interactions',ylabel='NDCG@10, %',title=ds+'; frozen V2 components, validation-only mixing')
        ax.set_xticks([1,3,5,10,20]);ax.legend(fontsize=8,ncol=2);ax.grid(alpha=.2)
        save(fig,figures/(ds+'_ablation_quality'))
        contrasts=[('v2_schedule','v2_fixed'),('group_knn_schedule','global_knn_schedule'),('group_knn_schedule','smoothed_knn_schedule')]
        fig,axes=plt.subplots(1,3,figsize=(14,4))
        for ax,(method,ref) in zip(axes,contrasts):
            rows=e[(e.dataset==ds)&(e.method==method)&(e.reference==ref)].sort_values('support_size')
            x=rows.support_size.to_numpy();ax.plot(x,rows.delta_pp)
            ax.fill_between(x,rows.ci95_low_pp.to_numpy(),rows.ci95_high_pp.to_numpy(),alpha=.18)
            ax.axhline(0,color='black',lw=1);ax.set_title(method+'\nminus '+ref,fontsize=9)
            ax.set_xticks([1,3,5,10,20]);ax.set_xlabel('Support');ax.grid(alpha=.2)
        axes[0].set_ylabel('NDCG@10 difference, pp; pointwise conditional CI95%')
        fig.suptitle(ds);save(fig,figures/(ds+'_direct_contrasts'))
    fp=root/'results/movielens_factorial_validation.csv'
    if fp.exists():
        f=pd.read_csv(fp);matrix=f.pivot(index='K',columns='smoothing',values='validation_score')*100
        fig,ax=plt.subplots(figsize=(6,4));image=ax.imshow(matrix.to_numpy(),aspect='auto',cmap='viridis')
        ax.set_xticks(range(len(matrix.columns)));ax.set_xticklabels(matrix.columns)
        ax.set_yticks(range(len(matrix.index)));ax.set_yticklabels(matrix.index)
        for i in range(len(matrix)):
            for j in range(len(matrix.columns)):ax.text(j,i,'%.3f'%matrix.iloc[i,j],ha='center',va='center',color='black' if image.norm(float(matrix.iloc[i,j]))>.5 else 'white')
        ax.set(xlabel='Smoothing',ylabel='Number of groups',title='MovieLens validation NDCG@10, %; matched temperature/profile')
        fig.colorbar(image,ax=ax);save(fig,figures/'movielens_factorial_validation')
    rp=root/'results/robustness_contrasts.csv'
    if rp.exists():
        r=pd.read_csv(rp)
        agg=r.groupby(['dataset','support_size','method','reference']).agg(
            mean_delta_pp=('delta_pp','mean'),split_sd_pp=('delta_pp','std'),
            positive_splits=('delta_pp',lambda x:int((x>0).sum())),splits=('delta_pp','size')).reset_index()
        agg.to_csv(root/'results/robustness_contrast_overview.csv',index=False)
        # SD over overlapping repartitions is descriptive, not an independent-dataset CI.
    notes={'primary_contrasts':'v2_schedule - v2_fixed; group_knn_schedule - each global-knn schedule.',
           'scope':'Historical test explored. Pointwise CIs conditional on users/models, not adjusted for multiple tests.',
           'factorial':'Validation only, matched profile, temperature, alpha. Only validation-selected factorial configuration evaluated on test.',
           'mixing':'Equal grids for every pair; weight belongs to the first named component, not always to groups.',
           'robustness':'Refit TRAIN only on fixed eligible user pool; weights/K frozen, no independent unseen dataset claim.'}
    (root/'report_notes.json').write_text(json.dumps(notes,indent=2))
def export(root):
    lock=read(root/'protocol.json');files=list(root.glob('*.json'))
    for folder in ('results','selection','factorial','references','figures','robustness'):
        files.extend(p for p in (root/folder).rglob('*') if p.is_file() and '.writing' not in p.name)
    names=set(lock['code_sha256'])|{'scripts/report_algorithmic_final_checks.py','configs/algorithmic_final_checks.json',
        'notebooks/algorithmic_final_checks_colab.ipynb','docs/algorithmic_final_checks.md','requirements-algorithmic.txt'}
    dest=root/'algorithmic_final_checks_bundle.zip';manifest={}
    with zipfile.ZipFile(dest.with_suffix('.writing'),'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):
            name=str(p.relative_to(root));z.write(p,name);manifest[name]=hashlib.sha256(p.read_bytes()).hexdigest()
        for name in sorted(names):
            p=ROOT/name;value=hashlib.sha256(p.read_bytes()).hexdigest()
            if name in lock['code_sha256'] and value!=lock['code_sha256'][name]:raise ValueError('Source changed: '+name)
            z.write(p,'source/'+name);manifest['source/'+name]=value
        z.writestr('bundle_manifest.json',json.dumps(manifest,indent=2))
    dest.with_suffix('.writing').replace(dest);print('Export:',dest)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',type=Path,required=True);p.add_argument('--export',action='store_true')
    a=p.parse_args();report(a.output_root)
    if a.export:export(a.output_root)
if __name__=='__main__':main()
