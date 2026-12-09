"""Final ablations of group-kNN recommendation, preserving V1/V2 numerics."""
from pathlib import Path
import copy,json,time
import numpy as np
import pandas as pd
from .algorithmic_experiment import ROOT,read,sha,digest,write_once,atomic_json,atomic_csv,load_data,bootstrap_ci
from .algorithmic_improvements import Experiment,fuse,score,metrics,repartition

CODE_FILES=['src/cold_start_research/algorithmic_final_checks.py',
    'src/cold_start_research/algorithmic_improvements.py',
    'src/cold_start_research/algorithmic_groups.py',
    'src/cold_start_research/algorithmic_experiment.py',
    'src/cold_start_research/fanp_data.py','scripts/run_algorithmic_final_checks.py']
PAIRS={
 'group_knn':('group','knn'),
 'global_knn':('global','knn'),
 'smoothed_knn':('smoothed','knn'),
 'global_group':('global','group'),
 'smoothed_group':('smoothed','group')}
# Direction: first minus second. Fixed comparisons, not chosen by test score.
CONTRASTS=[('v2_schedule','v2_fixed'),('v2_schedule','knn'),('v2_schedule','group'),
 ('group_knn_schedule','global_knn_schedule'),('group_knn_schedule','smoothed_knn_schedule'),
 ('group_knn_fixed','global_knn_fixed'),('group_knn_fixed','smoothed_knn_fixed'),
 ('group_knn_schedule','global_group_schedule'),('group_knn_schedule','smoothed_group_schedule'),
 ('group_knn_schedule','group_knn_fixed'),('group_factorial','group')]

def choose_mixes(a,b,config):
    trials=[]
    for weight in config['group_weights']:
        spec={'mode':'constant','weight':float(weight)}
        trials.append({'family':'fixed','spec':spec,'validation_score':score(fuse(a,b,spec))})
    for scale in config['schedule_scales']:
        for mode in ('short_group','long_group'):
            spec={'mode':mode,'scale':float(scale)}
            trials.append({'family':'schedule','spec':spec,'validation_score':score(fuse(a,b,spec))})
    selected={family:sorted([r for r in trials if r['family']==family],
        key=lambda r:(-r['validation_score'],digest(r['spec'])))[0] for family in ('fixed','schedule')}
    return selected,trials

def effects(rows,config,contrasts,split_column=None):
    result=[];keys=['dataset','support_size']+([split_column] if split_column else [])
    for identity,part in rows.groupby(keys):
        pivot=part.pivot(index=['seed','user_id'],columns='method',values='ndcg10')
        for method,ref in contrasts:
            if method not in pivot or ref not in pivot:continue
            delta=pivot[method]-pivot[ref]
            if delta.isna().any():raise ValueError('Unpaired observations')
            user=delta.groupby('user_id').mean();ci=bootstrap_ci(user.to_numpy(),config['bootstrap_repeats'])
            seed=delta.groupby('seed').mean()
            result.append({'dataset':identity[0],'support_size':int(identity[1]),
                **({split_column:int(identity[2])} if split_column else {}),
                'method':method,'reference':ref,'delta_pp':100*user.mean(),
                'ci95_low_pp':100*ci[0],'ci95_high_pp':100*ci[1],
                'seed_sd_delta_pp':100*seed.std(ddof=1) if len(seed)>1 else 0.,'users':len(user),
                'helped_over_1pp_percent':100*(user>config['practical_delta']).mean(),
                'harmed_over_1pp_percent':100*(user<-config['practical_delta']).mean(),
                'scope':'Conditional, pointwise paired user bootstrap; not adjusted for multiple comparisons.'})
    return pd.DataFrame(result)

def protocol(source,data,output,c,datasets):
    import scipy,sklearn
    source,output=Path(source),Path(output)
    if source.resolve()==output.resolve():raise ValueError('Use a new V3 output directory')
    old=read(source/'protocol.json');selections=read(source/'selected_specs.json')
    for name,value in old['code_sha256'].items():
        if sha(ROOT/name)!=value:raise ValueError('V2 numerical code changed: '+name)
    contracts={ds:load_data(Path(data)/ds,ds)[0] for ds in datasets}
    for ds in datasets:
        if contracts[ds]!=old['data'][ds]:raise ValueError('V2 episodes changed: '+ds)
    lock={'config':c,'datasets':datasets,'data':contracts,
          'source_selection_sha256':sha(source/'selected_specs.json'),
          'source_protocol_sha256':sha(source/'protocol.json'),
          'code_sha256':{name:sha(ROOT/name) for name in CODE_FILES},
          'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}}
    write_once(output/'protocol.json',lock);write_once(output/'plan.json',c)
    write_once(output/'v2_selected_specs.json',selections)
    (output/'references').mkdir(exist_ok=True)
    for name in ('protocol.json','selected_specs.json'):
        (output/'references'/('v2_'+name)).write_bytes((source/name).read_bytes())
    return selections

def existing(source,output,c):
    source,output=Path(source),Path(output)
    pairs=[('hybrid_schedule','hybrid_fixed'),('hybrid_schedule','knn_refined'),
           ('hybrid_schedule','group_refined'),('hybrid_fixed','knn_refined')]
    for prefix in ('','robustness_'):
        p=source/'results'/(prefix+'per_user.csv.gz')
        if p.exists():
            frame=pd.read_csv(p)
            result=effects(frame,c,pairs,'resplit_seed' if prefix else None)
            atomic_csv(result,output/'results'/('v2_'+prefix+'direct_effects.csv'))
            print('Existing V2:',prefix or 'main',len(result),'contrasts',flush=True)

def select_one(exp,old,output):
    ds,c=exp.ds,exp.config;folder=Path(output)
    # These components are exactly the V2 selections, not a new test winner.
    components={k:old[v] for k,v in [('group','group_refined'),('knn','knn_refined'),('global','global'),('smoothed','smoothed')]}
    val={}
    for name,spec in components.items():
        print(ds,'validation component',name,flush=True);val[name]=exp.bank(spec,'validation')
    mixes={};all_trials=[]
    for pair,(left,right) in PAIRS.items():
        print(ds,'mixing grid',pair,flush=True)
        selected,trials=choose_mixes(val[left],val[right],c)
        mixes[pair]=selected
        all_trials.extend({'pair':pair,**row} for row in trials)
    factorial=[]
    base=copy.deepcopy(components['group'])
    if ds=='movielens':
        # Change ONLY K and smoothing. All six combinations, same temperature/profile.
        for k in c['factorial_groups_movielens']:
            for smooth in c['factorial_smoothing']:
                spec={**base,'n_groups':k,'smoothing':float(smooth)}
                key=digest(spec)[:20];p=folder/'factorial'/ds/(key+'.json')
                if p.exists():row=read(p);print(ds,'factorial',k,smooth,'cached',flush=True)
                else:
                    print(ds,'factorial',k,smooth,flush=True);start=time.perf_counter()
                    bank=exp.bank(spec,'validation');values=metrics(bank,ds,'factorial')
                    seeds=values.groupby(['seed','support_size']).ndcg10.mean()
                    seed_means=values.groupby('seed').ndcg10.mean()
                    sizes=[ctx.fit(spec,seed).group_sizes for seed,ctx in exp.contexts.items()]
                    row={'spec':spec,'K':k,'smoothing':float(smooth),'validation_score':float(seeds.mean()),
                        'clustering_seed_sd':float(seed_means.std(ddof=1)) if len(seed_means)>1 else 0.,
                        'smallest_group':int(min(x.min() for x in sizes)),
                        'largest_group':int(max(x.max() for x in sizes)),
                        'seconds':time.perf_counter()-start}
                    atomic_json(p,row)
                if row['spec']!=spec:raise ValueError('Factorial cache mismatch')
                factorial.append(row)
        base=sorted(factorial,key=lambda x:(-x['validation_score'],digest(x['spec'])))[0]['spec']
        atomic_csv(pd.DataFrame([{k:v for k,v in r.items() if k!='spec'} for r in factorial]),folder/'results'/(ds+'_factorial_validation.csv'))
    chosen={'dataset':ds,'components':components,'mixtures':mixes,'group_factorial':base,
        'v2_fixed':old['hybrids']['hybrid_fixed']['spec'],'v2_schedule':old['hybrids']['hybrid_schedule']['spec'],
        'scope':'Frozen V2 components; equal validation mixing budgets; K/smoothing factorial separate from mixture ablations.'}
    write_once(folder/'selection'/(ds+'.json'),chosen)
    atomic_json(folder/'results'/(ds+'_mixing_validation.json'),all_trials)
    return chosen

def evaluate_one(exp,chosen,output,tag):
    ds=exp.ds;cache=Path(output)/'evaluation'/tag/(ds+'.csv.gz');done=cache.with_suffix('.complete.json')
    request={'selection_sha256':digest(chosen),'tag':tag}
    if done.exists():
        marker=read(done)
        if marker['request']!=request or marker['sha256']!=sha(cache):raise ValueError('Evaluation cache mismatch')
        print(ds,tag,'cached',flush=True);return pd.read_csv(cache)
    banks={}
    for name,spec in chosen['components'].items():
        print(ds,tag,name,flush=True);banks[name]=exp.bank(spec,'testing')
    frames=[metrics(bank,ds,name) for name,bank in banks.items()]
    for pair,(left,right) in PAIRS.items():
        for family,row in chosen['mixtures'][pair].items():
            frames.append(metrics(fuse(banks[left],banks[right],row['spec']),ds,pair+'_'+family))
    for name in ('v2_fixed','v2_schedule'):
        frames.append(metrics(fuse(banks['group'],banks['knn'],chosen[name]),ds,name))
    if ds=='movielens':frames.append(metrics(exp.bank(chosen['group_factorial'],'testing'),ds,'group_factorial'))
    rows=pd.concat(frames,ignore_index=True);atomic_csv(rows,cache)
    atomic_json(done,{'sha256':sha(cache),'request':request});return rows

def summarize(rows,output,c,prefix=''):
    folder=Path(output)/'results';keys=['dataset','method','seed','support_size']
    if 'resplit_seed' in rows:keys=['resplit_seed']+keys
    numeric=[x for x in rows if x not in keys+['user_id'] and pd.api.types.is_numeric_dtype(rows[x])]
    perseed=rows.groupby(keys,as_index=False)[numeric].mean()
    if 'mse' in perseed:perseed['rmse']=np.sqrt(perseed.mse)
    groups=[x for x in keys if x!='seed'];columns=[x for x in perseed if x not in keys]
    table=perseed.groupby(groups)[columns].agg(['mean','std']);table.columns=['_'.join(x) for x in table.columns]
    atomic_csv(table.reset_index(),folder/(prefix+'summary.csv'))
    atomic_csv(rows,folder/(prefix+'per_user.csv.gz'))
    atomic_csv(effects(rows,c,CONTRASTS,'resplit_seed' if prefix else None),folder/(prefix+'contrasts.csv'))

def run_phase(source,data,output,c,datasets,phase):
    old=protocol(source,data,output,c,datasets)
    if phase=='existing':existing(source,output,c);return
    if phase=='search':
        chosen={}
        for ds in datasets:
            contract,parts,content=load_data(Path(data)/ds,ds)
            chosen[ds]=select_one(Experiment(parts,content,contract,ds,c),old[ds],output)
        write_once(Path(output)/'selected_specs.json',chosen);return
    chosen=read(Path(output)/'selected_specs.json');frames=[]
    for ds in datasets:
        contract,parts,content=load_data(Path(data)/ds,ds)
        if phase=='evaluate':
            frames.append(evaluate_one(Experiment(parts,content,contract,ds,c),chosen[ds],output,'main'))
        elif phase=='robustness':
            for seed in c['robustness_seeds']:
                split=repartition(parts,seed,c['robustness_train_fraction'],c['robustness_validation_fraction'])
                tag='resplit_'+str(seed)
                write_once(Path(output)/'robustness'/tag/(ds+'_users.json'),
                    {key:[int(r[0][0,1]) for r in value] for key,value in split.items()})
                row=evaluate_one(Experiment(split,content,contract,ds,c),chosen[ds],output,tag)
                row['resplit_seed']=seed;frames.append(row)
        else:raise ValueError('Unknown phase')
    summarize(pd.concat(frames,ignore_index=True),output,c,'robustness_' if phase=='robustness' else '')
