#!/usr/bin/env python3
"""Render manuscript tables/figures from reported aggregates; no training here."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results/reported'; TABLES=ROOT/'paper/tables'; FIGURES=ROOT/'paper/figures/current_results/prefinal'
TABLES.mkdir(parents=True,exist_ok=True); FIGURES.mkdir(parents=True,exist_ok=True)
def read(name):
 with (DATA/(name+'.csv')).open() as f:return list(csv.DictReader(f))
def number(x,d=2):return f'{float(x):.{d}f}'
def signed(x,d=3):return f'{float(x):+.{d}f}'
def table(name,caption,label,cols,headers,rows,note=None):
 out=[r'\begin{table}[htbp]',r'\centering',r'\small',r'\caption{'+caption+r'}\label{'+label+'}',r'\begin{tabularx}{\textwidth}{@{}'+cols+'@{}}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']
 for row in rows:out.append(' & '.join(str(v) for v in row)+r' \\')
 out += [r'\bottomrule',r'\end{tabularx}']
 if note:out += [r'\par\medskip',r'\begin{minipage}{\textwidth}\footnotesize '+note+r'\end{minipage}']
 out += [r'\end{table}']
 (TABLES/('prefinal_'+name+'.tex')).write_text('\n'.join(out)+'\n')
DS={'movielens':'MovieLens','lastfm':'LastFM'}
rows=[]
for ds in ['movielens','lastfm']:
 for r in read('episode_composition'):
  if r['dataset']==ds:
   split={'training':'Обучение','validation':'Валидация','testing':'Тест'}[r['split']]
   rows.append([DS[ds],split,r['users'],'20',r['query_min']+'--'+r['query_max']])
table('datasets','Состав фиксированных эпизодов после подготовки.','tab:datasets','llrrr',['Набор','Часть','Пользователи','$|S_i|$','$|Q_i|$'],rows,'Границы общей истории: MovieLens 40--200, LastFM 30--200. На LastFM нули --- заранее сформированные отрицательные примеры.')
papers=read('neural_paper_tables'); fanp=read('fanp_and_controls'); accepted=read('accepted_tanp_movielens')[0]
rows=[]
for ds in ['movielens','lastfm']:
 if ds=='movielens':
  rows.append([DS[ds],'TaNP',1,10,*[number(100*float(accepted[k])) for k in ['precision5','ndcg10','map10']]])
 else:
  r=read('lastfm_protocols')[0]
  rows.append([DS[ds],'TaNP',1,10,r['precision5_pct'],r['ndcg10_pct'],r['map10_pct']])
 for r in fanp:
  if r['dataset']==ds and r['model'] in ['FANP','FANP-M','Mean rating' if ds=='movielens' else 'Popularity']:
   label={'Mean rating':'Средний рейтинг','Popularity':'Популярность'}.get(r['model'],r['model'])
   rows.append([DS[ds],label,r['training_seeds'],r['inference_repeats'],*[number(100*float(r[k])) for k in ['precision5','ndcg10','map10']]])
table('neural','Нейронные и простые базовые методы в восстановленном протоколе при истории 20.','tab:neural','lXrrrrr',['Набор','Метод','Обуч.','Вывод','$P^*@5$','NDCG@10','$MAP^*@10$'],rows,'Метрики в процентах. «Обуч.» --- число независимых обучений, «Вывод» --- число оценок одной модели. Десять выборок скрытой переменной не оценивают вариативность обучения. Для TaNP на LastFM показан вариант с фиксированной историей; FANP и FANP-M реализованы независимо. Опубликованные оценки приведены в приложении~\\ref{app:allmetrics}.')
table('selected','Конфигурации компонентов, выбранные по валидации.','tab:selected','lXrrrrX',['Набор','Профиль','$k$','$\\lambda$','$\\tau$','$h$','Вес группы'],[
 ['MovieLens','Отклонения рейтинга, SVD',120,1,1,20,'Постоянный: 0.75; переменный: $10/(10+n)$'],['LastFM','Положительные события, SVD',15,1,1,3,'Постоянный: 0.75; переменный: $n/(1+n)$']], 'Общая размерность представлений --- 16. Для MovieLens $\\lambda_0=10$, для сходства объектов $\\eta=10$. SVD --- усечённое сингулярное разложение.')
main=read('algorithmic_main_support20')
lookup={(r['dataset'],r['method']):r for r in main}
methods=[('global','Общая статистика'),('smoothed','Сглаженная статистика'),('group','Группы'),('knn','Соседство'),('v2_fixed','Группы + соседство, постоянный вес'),('v2_schedule','Группы + соседство, вес от истории')]
rows=[]
for ds in ['movielens','lastfm']:
 for method,label in methods:
  r=lookup[(ds,method)];rows.append([DS[ds],label,*[number(r[k]) for k in ['precision5_mean','ndcg10_mean','map10_mean']],number(r['ndcg10_std'],3)])
table('algorithmic','Алгоритмические методы на основном разбиении, история 20.','tab:algorithmic','lXrrrr',['Набор','Метод','$P^*@5$','NDCG@10','$MAP^*@10$','SD'],rows,'Средние значения в процентах; SD --- стандартное отклонение NDCG@10 между тремя инициализациями кластеризации в процентных пунктах. Детерминированные методы имеют нулевой SD. В LastFM сглаженная и исходная общая статистики совпадают.')
contrasts=read('algorithmic_contrasts_support20')+read('algorithmic_schedule_fixed')
def contrast(ds,m,r):
 if m=='v2_fixed' and r=='knn':
  return next(x for x in read('algorithmic_component_contrasts_support20') if x['dataset']==ds and x['method']=='hybrid_fixed' and x['reference']=='knn_refined')
 return next(x for x in contrasts if x['dataset']==ds and x['method']==m and x['reference']==r)
selected=[('movielens','v2_schedule','knn','Г+С(д) $-$ С'),('movielens','v2_schedule','group','Г+С(д) $-$ Г'),('movielens','group_knn_schedule','global_knn_schedule','Г+С(д) $-$ О+С(д)'),('movielens','group_knn_schedule','smoothed_knn_schedule','Г+С(д) $-$ У+С(д)'),('movielens','v2_schedule','v2_fixed','Г+С(д) $-$ Г+С(п)'),('lastfm','v2_fixed','knn','Г+С(п) $-$ С'),('lastfm','group_knn_fixed','global_knn_fixed','Г+С(п) $-$ О+С(п)'),('lastfm','v2_schedule','v2_fixed','Г+С(д) $-$ Г+С(п)')]
rows=[]
for ds,m,r,label in selected:
 x=contrast(ds,m,r);rows.append([DS[ds],label,signed(x['delta_pp']),f"[{signed(x['ci95_low_pp'])}; {signed(x['ci95_high_pp'])}]"])
table('contrasts','Парные эффекты при истории 20 на основном разбиении; 95\\%-е перцентильные bootstrap-интервалы.','tab:contrasts','lXrr',['Набор','Сравнение','$\\Delta$, п.п.','95\\%-интервал'],rows,'Г --- группы; С --- соседство; О --- общая статистика; У --- сглаженная общая статистика; (п) --- постоянный вес; (д) --- вес от длины истории. Веса всех смесей выбраны по одинаковой валидационной сетке. Процедура интервалов задана в разделе~\\ref{sec:statistics}. В LastFM постоянные смеси О+С и У+С выбрали вес статистики 0 и совпадают с С; одинаковые строки не являются независимыми сравнениями.')
robust=read('algorithmic_robustness_support20')
robsel=[('movielens','v2_schedule','knn','Г+С(д) $-$ С'),('movielens','group_knn_schedule','global_knn_schedule','Г+С(д) $-$ О+С(д)'),('movielens','group_knn_schedule','smoothed_knn_schedule','Г+С(д) $-$ У+С(д)'),('movielens','group_knn_fixed','smoothed_knn_fixed','Г+С(п) $-$ У+С(п)'),('movielens','v2_schedule','v2_fixed','Г+С(д) $-$ Г+С(п)'),('lastfm','group_knn_fixed','global_knn_fixed','Г+С(п) $-$ О+С(п)'),('lastfm','v2_schedule','knn','Г+С(д) $-$ С'),('lastfm','v2_schedule','v2_fixed','Г+С(д) $-$ Г+С(п)')]
rows=[]
for ds,m,r,label in robsel:
 x=next(x for x in robust if x['dataset']==ds and x['method']==m and x['reference']==r)
 rows.append([DS[ds],label,signed(x['mean_delta_pp']),number(x['split_sd_pp'],3),x['positive_splits']+'/3'])
table('robustness','Сводка парных эффектов на трёх дополнительных разбиениях, история 20.','tab:robustness','lXrrr',['Набор','Сравнение','Среднее, п.п.','SD, п.п.','$\\Delta>0$'],rows,'Параметры и веса фиксированы по основному разбиению. Последняя колонка --- число разбиений с положительной средней разностью.')
rows=[]
for ds in ['movielens','lastfm']:
 for r in read('algorithmic_schedule_fixed_resplits'):
  if r['dataset']==ds:
   rows.append([DS[ds],r['resplit_seed'],signed(r['delta_pp']),f"[{signed(r['ci95_low_pp'])}; {signed(r['ci95_high_pp'])}]"])
table('resplit_values','Переменный вес минус постоянный: отдельные разбиения при истории 20.','tab:resplit_values','lrrr',['Набор','Генератор','$\\Delta$, п.п.','95\\%-интервал'],rows,'Сравниваются две смеси группового и соседского компонентов. 95\\%-е перцентильные bootstrap-интервалы рассчитаны по процедуре раздела~\\ref{sec:statistics}. Это сравнение правил веса, а не добавочного вклада групп относительно сглаживания и соседства.')
factor=read('group_factorial_validation');rows=[]
for r in factor:rows.append([r['K'],number(r['smoothing'],0),number(100*float(r['validation_score']),3),number(100*float(r['clustering_seed_sd']),3),r['smallest_group']+'--'+r['largest_group']])
table('factorial','Раздельное варьирование числа групп и сглаживания MovieLens.','tab:factorial','rrrrr',['$k$','$\\lambda$','NDCG@10, \\%','SD, п.п.','Размер группы'],rows,'Метрика усреднена по валидационным пользователям, пяти размерам истории и трём инициализациям. Размеры групп относятся к сохранённой диагностике выбранного разбиения.')
metrics=['precision5','ndcg5','map5','precision7','ndcg7','map7','precision10','ndcg10','map10']
for ds in ['lastfm','movielens']:
 rows=[]
 for r in papers:
  if r['dataset']==ds:rows.append([r['model']+' (статья)',*[number(r[k]) for k in metrics]])
 if ds=='movielens':rows.append(['TaNP (проект)',*[number(100*float(accepted[k])) for k in metrics]])
 else:rows.append(['TaNP (проект)',*[number(read('lastfm_fixed_support_percent')[0][k]) for k in metrics]])
 for r in fanp:
  if r['dataset']==ds and r['model'] in ['FANP','FANP-M','Mean rating' if ds=='movielens' else 'Popularity']:
   label={'Mean rating':'Средний рейтинг','Popularity':'Популярность'}.get(r['model'],r['model']+' (проект)')
   rows.append([label,*[number(100*float(r[k])) for k in metrics]])
 table('all_'+ds,'Полные программные метрики '+DS[ds]+', проценты.','tab:all_'+ds,'X'+'r'*9,['Метод','$P^*_5$','$N_5$','$M^*_5$','$P^*_7$','$N_7$','$M^*_7$','$P^*_{10}$','$N_{10}$','$M^*_{10}$'],rows,'$N_K$ обозначает NDCG@$K$, $M^*_K$ --- $MAP^*@K$. Опубликованные строки взяты из соответствующих статей. Определения точности отличаются от стандартной бинарной релевантности.')
labels=['Исходная потеря: MSE','Кросс-энтропия','Кросс-энтропия + квадрат расстояния','Кросс-энтропия + преобразование группы','Кросс-энтропия + фиксированная история','Все три изменения','Все изменения + средняя сеть','Все изменения + широкая сеть']
rows=[]
for r,label in zip(read('lastfm_protocol_variants'),labels):rows.append([label,r['selected_epoch_zero_based'],r['precision5_pct'],r['precision7_pct'],r['ndcg10_pct'],r['map10_pct']])
table('variants','Варианты аудита LastFM на одном разбиении.','tab:variants','Xrrrrr',['Вариант','Эпоха','$P^*@5$','$P^*@7$','NDCG@10','$MAP^*@10$'],rows,'Эпохи нумеруются с нуля. Значения качества в процентах, выбор по валидационной NDCG@10. MSE --- квадратичная ошибка. Состав вариантов сохранён до сравнения тестовых результатов.')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.bbox':'tight'})
fig,axes=plt.subplots(1,2,figsize=(10.4,3.4),gridspec_kw={'width_ratios':[1,1]})
for ax,ds in zip(axes,['movielens','lastfm']):
 if ds=='movielens':pairs=[('group_knn_schedule','smoothed_knn_schedule','(Г+С) − (У+С)'),('group_knn_schedule','global_knn_schedule','(Г+С) − (О+С)'),('v2_schedule','knn','(Г+С) − С')]
 else:pairs=[('group_knn_fixed','smoothed_knn_fixed','(Г+С) − (У+С)'),('group_knn_fixed','global_knn_fixed','(Г+С) − (О+С)'),('v2_fixed','knn','(Г+С) − С')]
 for y,(m,r,label) in enumerate(pairs):
  x=contrast(ds,m,r);v=float(x['delta_pp']);low=float(x['ci95_low_pp']);high=float(x['ci95_high_pp'])
  ax.errorbar(v,y,xerr=[[max(0,v-low)],[max(0,high-v)]],fmt='o',capsize=3,color='#315d8c',lw=1.7)
 ax.set_yticks(range(len(pairs)));ax.set_yticklabels([p[2] for p in pairs]);ax.axvline(0,color='#555555',lw=.8);ax.grid(axis='x',alpha=.17);ax.set_title(DS[ds]);ax.set_xlabel('Разность NDCG@10, п.п.');ax.invert_yaxis()
fig.tight_layout(w_pad=3);fig.savefig(FIGURES/'paired_effects.pdf');fig.savefig(FIGURES/'paired_effects.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(figsize=(7,2.8));z=np.array([[100*float(next(r['validation_score'] for r in factor if int(r['K'])==k and float(r['smoothing'])==l)) for l in [1,10]] for k in [40,80,120]])
im=ax.imshow(z,cmap='Blues',aspect='auto',vmin=74.35,vmax=74.6)
for i in range(3):
 for j in range(2):ax.text(j,i,f'{z[i,j]:.3f}',ha='center',va='center',color='white' if z[i,j]>74.53 else '#12243b',fontsize=12)
ax.set_xticks([0,1]);ax.set_xticklabels(['1','10']);ax.set_yticks([0,1,2]);ax.set_yticklabels(['40','80','120']);ax.set_xlabel('Сглаживание λ');ax.set_ylabel('Число групп k');fig.colorbar(im,ax=ax,label='Валидационная NDCG@10, %');fig.tight_layout();fig.savefig(FIGURES/'group_factorial.pdf');fig.savefig(FIGURES/'group_factorial.png',dpi=180);plt.close(fig)
print('Manuscript: rendered tables and 2 figures from reported evidence; no experiment executed.')
