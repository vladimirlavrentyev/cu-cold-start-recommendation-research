"""Stage-two group/kNN study. V1 inputs are read-only; no test-based selection."""
from pathlib import Path
import copy
import gzip
import json
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from .algorithmic_groups import TrainingContext
from .algorithmic_experiment import (ROOT, read, sha, digest, write_once, atomic_json,
    atomic_csv, load_data, nested_support, metric_values, bootstrap_ci)

CODE_FILES = ['src/cold_start_research/algorithmic_improvements.py',
              'src/cold_start_research/algorithmic_groups.py',
              'src/cold_start_research/algorithmic_experiment.py',
              'src/cold_start_research/fanp_data.py',
              'scripts/run_algorithmic_improvements.py']

def group_weight(spec, size):
    mode = spec['mode']
    if mode == 'constant': return float(spec['weight'])
    if mode == 'per_support': return float(spec['weights'][str(size)])
    c = float(spec['scale'])
    if mode == 'short_group': return c / (c + size)
    if mode == 'long_group': return size / (c + size)
    raise ValueError('Unknown mixing schedule')

def fuse(group, knn, spec):
    """Same candidates/order per row; only prediction ranks enter the mixture."""
    if len(group) != len(knn): raise ValueError('Unpaired banks')
    result = []
    for a, b in zip(group, knn):
        if (a['seed'], a['user_id'], a['support_size']) != (b['seed'], b['user_id'], b['support_size']):
            raise ValueError('Unpaired user/support/seed')
        if not np.array_equal(a['items'], b['items']) or not np.array_equal(a['labels'], b['labels']):
            raise ValueError('Different candidates or targets')
        w = group_weight(spec, a['support_size'])
        if not 0 <= w <= 1: raise ValueError('Invalid group weight')
        ga = rankdata(a['scores'], method='average') / len(a['scores'])
        kb = rankdata(b['scores'], method='average') / len(b['scores'])
        result.append({**a, 'scores': w * ga + (1-w) * kb,
                       'diagnostics': {'mixing_weight': w}, 'rating_scores': False})
    return result

def score(bank):
    # Each support size and each clustering seed receives equal weight.
    values = []
    for row in bank:
        y, s, ids = row['labels'], row['scores'], row['items']
        order = np.lexsort((ids, -s))[:10]
        discount = np.log2(np.arange(2, len(order)+2))
        ideal = ((2. ** np.sort(y)[::-1][:10] - 1) / discount).sum()
        values.append({'seed':row['seed'], 'support_size':row['support_size'],
                       'ndcg10':float(((2. ** y[order] - 1) / discount).sum()/ideal) if ideal else 0.})
    frame = pd.DataFrame(values)
    return float(frame.groupby(['seed','support_size']).ndcg10.mean().mean())

def metrics(bank, dataset, method):
    rows = []
    for row in bank:
        m = metric_values(row['labels'], row['scores'], row['items'], dataset)
        if not row['rating_scores']: m.pop('mse', None)
        rows.append({'dataset':dataset, 'method':method,
                     **{k:row[k] for k in ('seed','user_id','support_size')}, **m,
                     **{'diagnostic_'+k:float(v) for k,v in row['diagnostics'].items()
                        if isinstance(v,(float,int,np.number)) and np.isfinite(v)}})
    return pd.DataFrame(rows)

class Experiment:
    def __init__(self, parts, content, contract, dataset, config):
        self.parts, self.ds, self.config = parts, dataset, config
        self.contexts = {seed:TrainingContext(dataset,parts['training'],contract['num_items'],
            content=content, seed=config['svd_seed'],svd_dim=config['svd_dim'])
            for seed in config['clustering_seeds']}

    def bank(self, spec, split):
        result = []
        for seed, ctx in self.contexts.items():
            model = ctx.fit(spec, seed=seed)
            for sx,sy,qx,qy in self.parts[split]:
                for size in self.config['support_sizes']:
                    items,labels = nested_support(sx,sy,size,self.config['support_seed'])
                    scores,diag = model.predict(items,labels,qx[:,0])
                    result.append({'seed':seed,'user_id':int(sx[0,1]),'support_size':size,
                        'items':qx[:,0].copy(),'labels':qy.copy(),'scores':scores,
                        'diagnostics':diag,'rating_scores':self.ds=='movielens' and spec['method']!='popularity'})
        return result

def protocol(source, data, output, config, datasets):
    import sklearn, scipy
    output, source = Path(output), Path(source)
    if output.resolve() == source.resolve(): raise ValueError('V2 output must differ from V1 source')
    selections = read(source/'selected_specs.json')
    old = read(source/'protocol.json')
    contracts = {ds:load_data(Path(data)/ds,ds)[0] for ds in datasets}
    for ds in datasets:
        if old['data'][ds] != contracts[ds]: raise ValueError('V1 data changed: '+ds)
    for name, expected in old['code_sha256'].items():
        if sha(ROOT/name) != expected: raise ValueError('V1 numerical code changed: '+name)
    lock={'config':config,'datasets':datasets,'source_selection_sha256':sha(source/'selected_specs.json'),
          'source_protocol_sha256':sha(source/'protocol.json'),'data':contracts,
          'code_sha256':{n:sha(ROOT/n) for n in CODE_FILES},
          'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}}
    write_once(output/'protocol.json',lock)
    write_once(output/'plan.json',config)
    write_once(output/'source_selected_specs.json',selections)
    if (source/'results/test_summary.csv').is_file():
        (output/'references').mkdir(parents=True,exist_ok=True)
        (output/'references/v1_test_summary.csv').write_bytes((source/'results/test_summary.csv').read_bytes())
    return selections

def select_one(exp, original, output):
    ds,c = exp.ds,exp.config
    trials=[]
    def trial(spec, stage):
        key=digest(spec)[:20];path=Path(output)/'search'/ds/(key+'.json')
        if path.exists(): row=read(path);print(ds,stage,key,'cached',flush=True)
        else:
            start=time.perf_counter();print(ds,stage,key,'start',flush=True)
            value=score(exp.bank(spec,'validation'))
            row={'id':key,'stage':stage,'spec':spec,'validation_score':value,'seconds':time.perf_counter()-start}
            atomic_json(path,row)
            print('  NDCG10 %.6f | %.1fs'%(value,row['seconds']),flush=True)
        if row['spec']!=spec: raise ValueError('Cache collision')
        if not any(t['id']==key for t in trials): trials.append(row)
        return row
    def best(rows): return sorted(rows,key=lambda r:(-r['validation_score'],digest(r['spec'])))[0]
    group=copy.deepcopy(original['selected_specs']['group_soft'])
    structural=[trial({**group,'n_groups':k},'groups') for k in sorted(set(c['groups'][ds]+[group['n_groups']]))]
    winner=best(structural)['spec']
    refined=[trial({**winner,'smoothing':s,'temperature':t},'smoothing_temperature')
             for s in c['smoothing'] for t in c['temperatures']]
    refined.append(best(structural));newgroup=best(refined)['spec']
    neighbors=[trial({**original['selected_specs']['item_knn'],'neighbors':k},'knn') for k in c['knn_neighbors']]
    newknn=best(neighbors)['spec']
    gb,kb=exp.bank(newgroup,'validation'),exp.bank(newknn,'validation')
    hybrids=[]
    def mix_trial(spec,family):
        val=score(fuse(gb,kb,spec));hybrids.append({'family':family,'spec':spec,'validation_score':val})
    for w in c['group_weights']: mix_trial({'mode':'constant','weight':w},'hybrid_fixed')
    for scale in c['schedule_scales']:
        for mode in ('short_group','long_group'):mix_trial({'mode':mode,'scale':scale},'hybrid_schedule')
    weights={}
    for size in c['support_sizes']:
        a=[x for x in gb if x['support_size']==size];b=[x for x in kb if x['support_size']==size]
        options=[(score(fuse(a,b,{'mode':'constant','weight':w})),w) for w in c['group_weights']]
        weights[str(size)]=sorted(options,key=lambda x:(-x[0],x[1]))[0][1]
    mix_trial({'mode':'per_support','weights':weights},'hybrid_per_support')
    chosen={family:best([r for r in hybrids if r['family']==family]) for family in
            ('hybrid_fixed','hybrid_schedule','hybrid_per_support')}
    selection={'dataset':ds,'group_v1':group,'group_refined':newgroup,'knn_v1':original['selected_specs']['item_knn'],
        'knn_refined':newknn,'global':original['selected_specs']['popularity' if ds=='lastfm' else 'mean_rating'],
        'smoothed':original['selected_specs'].get('shrunk_mean',original['selected_specs']['popularity']),
        'hybrids':chosen,'selection_metric':'mean validation NDCG10 across supports and clustering seeds',
        'n_trials':len(trials),'note':'Support-specific mixing is flexible, diagnostic; test is already explored.'}
    write_once(Path(output)/'selection'/(ds+'.json'),selection)
    atomic_csv(pd.DataFrame([{**{k:v for k,v in r.items() if k!='spec'},'spec_json':json.dumps(r['spec'],sort_keys=True)} for r in trials]),
               Path(output)/'results'/(ds+'_validation_search.csv'))
    atomic_json(Path(output)/'results'/(ds+'_hybrid_validation.json'),hybrids)
    print(ds,'selection locked:',json.dumps(selection),flush=True)
    return selection

def evaluate_one(exp, selection, output, tag='main'):
    ds=exp.ds;cache=Path(output)/'evaluation'/tag/(ds+'.csv.gz');done=cache.with_suffix('.complete.json')
    if done.exists():
        if sha(cache)!=read(done)['sha256']:raise ValueError('Evaluation cache changed')
        print(ds,tag,'cached',flush=True);return pd.read_csv(cache)
    gb,kb=exp.bank(selection['group_refined'],'testing'),exp.bank(selection['knn_refined'],'testing')
    banks={'group_refined':gb,'knn_refined':kb}
    for name,key in [('global','global'),('smoothed','smoothed'),('group_v1','group_v1'),('knn_v1','knn_v1')]:
        print(ds,tag,name,flush=True);banks[name]=exp.bank(selection[key],'testing')
    banks['adaptive_matched']=exp.bank({**selection['group_refined'],'adaptive':True},'testing')
    for name,value in selection['hybrids'].items(): banks[name]=fuse(gb,kb,value['spec'])
    rows=pd.concat([metrics(bank,ds,name) for name,bank in banks.items()],ignore_index=True)
    atomic_csv(rows,cache);atomic_json(done,{'sha256':sha(cache),'selection_sha256':digest(selection)})
    # Main predictions allow later paired checks without refitting.
    path=cache.parent/(ds+'_predictions_support20.jsonl.gz')
    with gzip.open(path,'wt',encoding='utf-8') as f:
        for name,bank in banks.items():
            for row in bank:
                if row['support_size']==20:
                    f.write(json.dumps({'method':name,**{k:row[k] for k in ('seed','user_id')},
                        **{k:row[k].tolist() for k in ('items','labels','scores')}})+'\n')
    return rows

def summarize(rows, output, config, prefix=''):
    root=Path(output)/'results';group=['dataset','method','seed','support_size']
    if 'resplit_seed' in rows:group=['resplit_seed']+group
    cols=[c for c in rows if c not in group+['user_id'] and pd.api.types.is_numeric_dtype(rows[c])]
    perseed=rows.groupby(group,as_index=False)[cols].mean()
    if 'mse' in perseed:perseed['rmse']=np.sqrt(perseed.mse)
    keys=[x for x in group if x!='seed'];numeric=[c for c in perseed if c not in group]
    table=perseed.groupby(keys)[numeric].agg(['mean','std']);table.columns=['_'.join(x) for x in table.columns]
    table=table.reset_index();atomic_csv(table,root/(prefix+'summary.csv'))
    atomic_csv(rows,root/(prefix+'per_user.csv.gz'))
    effects=[]
    for identity,part in rows.groupby(['dataset','support_size']+(['resplit_seed'] if 'resplit_seed' in rows else [])):
        ds,size=identity[:2]
        pivot=part.pivot(index=['seed','user_id'],columns='method',values='ndcg10')
        for ref in ('global','smoothed','knn_refined','group_refined'):
            for method in pivot:
                if method==ref:continue
                delta=pivot[method]-pivot[ref]
                if delta.isna().any():raise ValueError('Unpaired evaluation')
                peruser=delta.groupby('user_id').mean();ci=bootstrap_ci(peruser.values,config['bootstrap_repeats'])
                effects.append({'dataset':ds,'support_size':size,'method':method,'reference':ref,
                    **({'resplit_seed':identity[2]} if len(identity)>2 else {}),
                    'delta_pp':100*peruser.mean(),'ci95_low_pp':100*ci[0],'ci95_high_pp':100*ci[1],
                    'helped_over_1pp_percent':100*(peruser>config['practical_delta']).mean(),
                    'harmed_over_1pp_percent':100*(peruser<-config['practical_delta']).mean(),
                    'users':len(peruser),'scope':'Conditional pointwise user bootstrap, fixed eligible pool and fitted seeds.'})
    atomic_csv(pd.DataFrame(effects),root/(prefix+'paired_effects.csv'))
    return table

def repartition(parts, seed, train_fraction=.7, validation_fraction=.1):
    pool=sum([parts[s] for s in ('training','validation','testing')],[])
    pool=sorted(pool,key=lambda row:int(row[0][0,1]))
    ids=[int(row[0][0,1]) for row in pool]
    if len(set(ids))!=len(ids):raise ValueError('Repeated user in eligible pool')
    order=np.random.default_rng(seed).permutation(len(pool));n=int(len(pool)*train_fraction);m=int(len(pool)*validation_fraction)
    if min(n,m,len(pool)-n-m)<1:raise ValueError('Too few pooled users')
    return {name:[pool[i] for i in ix] for name,ix in
            zip(('training','validation','testing'),(order[:n],order[n:n+m],order[n+m:]))}

def run_phase(source, data, output, config, datasets, phase):
    originals=protocol(source,data,output,config,datasets)
    if phase=='search':
        selected={}
        for ds in datasets:
            contract,parts,content=load_data(Path(data)/ds,ds)
            selected[ds]=select_one(Experiment(parts,content,contract,ds,config),originals[ds],output)
        write_once(Path(output)/'selected_specs.json',selected);return
    selected=read(Path(output)/'selected_specs.json');all_rows=[]
    for ds in datasets:
        contract,parts,content=load_data(Path(data)/ds,ds)
        if phase=='evaluate':
            exp=Experiment(parts,content,contract,ds,config)
            all_rows.append(evaluate_one(exp,selected[ds],output))
        elif phase=='robustness':
            for seed in config['robustness_seeds']:
                newparts=repartition(parts,seed,config['robustness_train_fraction'],config['robustness_validation_fraction'])
                # Freeze K, profiles and schedules chosen in main experiment. Do not retune on new test.
                split_selection=copy.deepcopy(selected[ds]);tag='resplit_'+str(seed)
                write_once(Path(output)/'robustness'/tag/(ds+'_users.json'),
                    {s:[int(row[0][0,1]) for row in newparts[s]] for s in newparts})
                exp=Experiment(newparts,content,contract,ds,config)
                rows=evaluate_one(exp,split_selection,output,tag);rows['resplit_seed']=seed;all_rows.append(rows)
        else:raise ValueError('Unknown phase')
    return summarize(pd.concat(all_rows,ignore_index=True),output,config,'robustness_' if phase=='robustness' else '')
