#!/usr/bin/env python3
"""Rebuild paper tables/figures from reported Colab aggregates, without training."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/reported'; FIG=ROOT/'paper/figures/current_results'; TAB=ROOT/'paper/tables'
FIG.mkdir(parents=True,exist_ok=True);TAB.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
COLORS=['#7c3aed','#0d9488','#64748b','#e67836','#172554']
LABELS={'FANP':'FANP','FANP-M':'FANP-M','Popularity':'Популярность','Mean rating':'Средний рейтинг','TaNP':'TaNP'}

def save(fig,name):
 fig.tight_layout()
 for ext in ['pdf','png']:fig.savefig(FIG/(name+'.'+ext),dpi=190,bbox_inches='tight')
 plt.close(fig)

def tex(s):
 return str(s).replace('\u2212','-').replace('\u2013','--').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')

def table(name,headers,rows,align=None):
 align=align or 'X'+'r'*(len(headers)-1)
 lines=[r'\begin{tabularx}{\textwidth}{'+align+'}',r'\toprule', ' & '.join(headers)+r' \\',r'\midrule']
 for row in rows:lines.append(' & '.join(tex(x) for x in row)+r' \\')
 lines.extend([r'\bottomrule',r'\end{tabularx}'])
 (TAB/(name+'.tex')).write_text('\n'.join(lines)+'\n')

fanp=pd.read_csv(DATA/'fanp_and_controls.csv');accepted=pd.read_csv(DATA/'accepted_tanp_movielens.csv').iloc[0]
fig,axes=plt.subplots(1,2,figsize=(11.4,4))
for ds,ax in zip(['movielens','lastfm'],axes):
 f=fanp[fanp.dataset==ds].copy()
 if ds=='movielens':f=pd.concat([pd.DataFrame([dict(model='TaNP',ndcg10=accepted.ndcg10)]),f],ignore_index=True)
 y=np.arange(len(f));ax.barh(y,100*f.ndcg10,color=COLORS[:len(f)],height=.62)
 ax.set_yticks(y);ax.set_yticklabels([LABELS[m] for m in f.model]);ax.invert_yaxis();ax.set_xlim(0,100)
 for i,v in enumerate(f.ndcg10):ax.text(100*v+1,i,f'{100*v:.2f}',va='center',fontsize=9)
 ax.set(title='MovieLens-1M' if ds=='movielens' else 'LastFM',xlabel='Test NDCG@10, %');ax.grid(axis='x',alpha=.15)
save(fig,'current_models')
for ds in ['movielens','lastfm']:
 f=fanp[fanp.dataset==ds]
 rows=[]
 if ds=='movielens':rows.append(['TaNP (зафиксирован)',f'{100*accepted.precision5:.3f}',f'{100*accepted.ndcg10:.3f}',f'{100*accepted.map10:.3f}','---'])
 for _,r in f.iterrows():rows.append([LABELS[r.model],f'{100*r.precision5:.3f}',f'{100*r.ndcg10:.3f}',f'{100*r.map10:.3f}',f'{r.rmse:.5f}' if pd.notna(r.rmse) else '---'])
 table(ds+'_main',['Метод','P@5, \\%','NDCG@10, \\%','MAP@10, \\%','RMSE'],rows)
 rows=[]
 for _,r in f.iterrows():
  for k in [5,7,10]:rows.append([LABELS[r.model] if k==5 else '',k,f'{100*r[f"precision{k}"]:.3f}',f'{100*r[f"ndcg{k}"]:.3f}',f'{100*r[f"map{k}"]:.3f}'])
 table(ds+'_all_metrics',['Метод','$K$','P@$K$, \\%','NDCG@$K$, \\%','MAP@$K$, \\%'],rows)
 rows=[]
 for _,r in f.iterrows():rows.append([LABELS[r.model],f'{100*r.standard_precision10:.3f}',f'{100*r.standard_ap10:.3f}'])
 table(ds+'_standard',['Метод','Стандартная P@10, \\%','Стандартная AP@10, \\%'],rows)
# Group/Personal measured means and training-seed SD (not inference noise).
g=pd.read_csv(DATA/'group_transfer_mean_metrics.csv');effects=pd.read_csv(DATA/'group_transfer_effects_support20.csv')
fig,axes=plt.subplots(1,2,figsize=(11.4,4))
for arm,col,label in zip(['group_full','group_half','group_off','personal'],COLORS,['Group, полный','Group, половина','Group, выключен','Personal, переобучен']):
 f=g[g.arm==arm];x=f.support_size.to_numpy();y=100*f.ndcg10_mean.to_numpy();sd=100*f.ndcg10_seed_std.to_numpy()
 axes[0].plot(x,y,color=col,label=label,lw=1.8);axes[0].fill_between(x,y-sd,y+sd,color=col,alpha=.09)
axes[0].set(xlabel='Число известных взаимодействий',ylabel='NDCG@10, %',ylim=(73.3,73.66),xticks=[1,3,5,10,20],title='Среднее и SD трёх обучений');axes[0].legend(fontsize=7);axes[0].grid(alpha=.2)
y=np.arange(2);means=100*effects.mean_delta.to_numpy();lo=100*effects.ci_low.to_numpy();hi=100*effects.ci_high.to_numpy()
axes[1].errorbar(means,y,xerr=[means-lo,hi-means],fmt='o',capsize=4,color=COLORS[0])
axes[1].axvline(0,color='black',lw=1);axes[1].set_yticks(y);axes[1].set_yticklabels(['Group − Personal','Group: включён − выключен'],fontsize=8)
axes[1].set(xlabel='Разница NDCG@10, п.п.',title='Support=20: оценка и bootstrap CI95%');axes[1].grid(axis='x',alpha=.2)
save(fig,'group_transfer')
rows=[]
for _,r in g[g.support_size==20].iterrows():rows.append([{'group_full':'Group, полный','group_half':'Group, половина','group_off':'Group, выключен','personal':'Personal'}[r.arm],f'{100*r.ndcg10_mean:.4f}',f'{100*r.ndcg10_seed_std:.4f}',f'{100*r.standard_precision10_mean:.3f}',f'{100*r.standard_ap10_mean:.3f}',f'{r.rmse_mean:.5f}'])
table('group_support20',['Режим','NDCG@10','SD','P@10*','AP@10*','RMSE'],rows)
rows=[]
for _,r in effects.iterrows():rows.append(['Обучение Group − Personal' if r.effect=='training_effect' else 'Включение групповой ветки',f'{100*r.mean_delta:.4f}',f'[{100*r.ci_low:.4f}; {100*r.ci_high:.4f}]',f'{100*r.fraction_practically_helped:.2f}',f'{100*r.fraction_practically_harmed:.2f}'])
table('group_effects',['Эффект','Среднее, п.п.','CI95\%, п.п.','Помощь, \\%','Вред, \\%'],rows)
fig,ax=plt.subplots(figsize=(7.5,3))
for j,(field,label,col) in enumerate([('fraction_practically_helped','Выигрыш > 1 п.п.',COLORS[1]),('fraction_practically_harmed','Ухудшение > 1 п.п.',COLORS[3])]):
 ax.bar(np.arange(2)+(j-.5)*.28,100*effects[field],width=.28,label=label,color=col)
ax.set_xticks([0,1]);ax.set_xticklabels(['Group − Personal','Включение ветки готовой модели']);ax.set(ylabel='Доля пользователей, %',ylim=(0,11));ax.legend(fontsize=8);ax.grid(axis='y',alpha=.2)
save(fig,'group_help_harm')
rows=[]
for _,r in g.iterrows():rows.append([int(r.support_size),r.arm,f'{100*r.ndcg10_mean:.4f}',f'{100*r.ndcg10_seed_std:.4f}',f'{r.rmse_mean:.5f}'])
table('group_all_support',['Support','Режим','NDCG@10, \\%','SD, п.п.','RMSE'],rows)
# Fixed common test: dataset-size hypothesis and composition effect.
f=pd.read_csv(DATA/'movielens_train_size.csv');boot=json.loads((DATA/'train_size_inference.json').read_text())
rows=[]
for _,r in f.iterrows():rows.append([{'precision5':'P@5','ndcg10':'NDCG@10','map10':'MAP@10','standard_precision10':'P@10*','standard_ap10':'AP@10*','rmse':'RMSE'}[r.metric],f'{r.train40:.5f}',f'{r.train30:.5f}',f'{r.difference:+.5f}'])
table('train_size',['Метрика','Train 40–200','Train 30–200','Разница'],rows)
fig,axes=plt.subplots(1,2,figsize=(10.8,3.6))
part=f.iloc[:3];x=np.arange(3)
axes[0].bar(x-.17,part.train40,width=.34,color=COLORS[2],label='Train 40–200');axes[0].bar(x+.17,part.train30,width=.34,color=COLORS[0],label='Train 30–200')
axes[0].set_xticks(x);axes[0].set_xticklabels(['P@5','NDCG@10','MAP@10']);axes[0].set(ylabel='Метрика, %',ylim=(0,100),title='Одинаковые 656 test-пользователей');axes[0].legend(fontsize=8)
v=boot['mean_ndcg10_delta_pp'];lo,hi=boot['conditional_ci95_pp'];axes[1].errorbar([v],[0],xerr=[[v-lo],[hi-v]],fmt='o',capsize=5,color=COLORS[0]);axes[1].axvline(0,color='black',lw=1);axes[1].set_yticks([]);axes[1].set(xlabel='Train30 − Train40, NDCG@10, п.п.',title='Условный user-bootstrap CI95%');axes[1].grid(axis='x',alpha=.2)
save(fig,'train_size')
f=pd.read_csv(DATA/'movielens_embedding_history.csv');rows=[]
for _,r in f.iterrows():rows.append([f'{int(r.embedding)} / {int(r.history_min)}+',int(r.train_users),int(r.original_test_users),f'{r.original_ndcg10_pct:.2f}',f'{r.common_ndcg10_pct:.2f}',f'{r.common_map10_pct:.2f}'])
table('embedding_history',['Emb. / история','Train','Test свой','NDCG свой','NDCG общий','MAP общий'],rows)
# Auxiliary protocols, never pool these results as one experiment.
f=pd.read_csv(DATA/'lastfm_protocol_variants.csv');rows=[]
for _,r in f.iterrows():rows.append([r.variant,int(r.selected_epoch_zero_based),f'{r.precision5_pct:.2f}',f'{r.ndcg10_pct:.2f}',f'{r.map10_pct:.2f}'])
table('lastfm_variants',['Вариант','Эпоха','P@5','NDCG@10','MAP@10'],rows)
f=pd.read_csv(DATA/'lastfm_protocols.csv');rows=[]
for _,r in f.iterrows():rows.append(['Архив TaNP' if r.protocol.startswith('Published') else 'Наша сборка',f'{int(r.train_users)}/{int(r.validation_users)}/{int(r.test_users)}',f'{r.precision5_pct:.2f}',f'{r.ndcg10_pct:.2f}',f'{r.map10_pct:.2f}'])
table('lastfm_protocols',['Протокол','Train/Val/Test','P@5','NDCG@10','MAP@10'],rows)
f=pd.read_csv(DATA/'movielens_year.csv');rows=[]
for metric in ['precision5','ndcg10','map10']:
 a=f[(f.variant=='no_year')&(f.metric==metric)].iloc[0];b=f[(f.variant=='with_year')&(f.metric==metric)].iloc[0]
 rows.append([metric,f'{a.ours_pct:.2f}',f'{b.ours_pct:.2f}',f'{b.ours_pct-a.ours_pct:+.2f}'])
table('year',['Метрика','Без года','С годом','Разница, п.п.'],rows)
f=pd.read_csv(DATA/'movielens_cluster_fix.csv');rows=[]
for _,r in f.iterrows():rows.append([r.metric,f'{r.old_pct:.3f}',f'{r.fixed_pct:.3f}',f'{r.fixed_pct-r.old_pct:+.3f}'])
table('cluster_fix',['Метрика','До исправления','После','Разница, п.п.'],rows)
fig,ax=plt.subplots(figsize=(8,3.4));y=np.arange(len(f));ax.barh(y,f.fixed_pct-f.old_pct,color=COLORS[0]);ax.set_yticks(y);ax.set_yticklabels(f.metric);ax.axvline(0,color='black',lw=1);ax.invert_yaxis();ax.set(xlabel='После − до, п.п.',title='Исправление оси кластеризационного target');ax.grid(axis='x',alpha=.15);save(fig,'cluster_fix')
legacy=pd.read_csv(ROOT/'results/tanp_gating_film_seed2020_summary.csv'); rows=[]
for _,row in legacy.iterrows():
 name={'lastfm_20':'LastFM','movielens_1m':'MovieLens','gowalla_reconstructed':'Gowalla (recon.)'}[row.dataset]
 for k in [5,7,10]:rows.append([name if k==5 else '',k,f'{100*row[f"precision{k}"]:.2f}',f'{100*row[f"ndcg{k}"]:.2f}',f'{100*row[f"map{k}"]:.2f}'])
table('historical_all_metrics',['Dataset','$K$','P@$K$, \\%','NDCG@$K$, \\%','MAP@$K$, \\%'],rows)
print('Generated tables:',len(list(TAB.glob('*.tex'))),'Figures:',len(list(FIG.glob('*.pdf'))))
