"""Statistics and manuscript artifacts generated only from the frozen registry."""
import itertools, math, json, csv, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from .core import now,write,read,sha,jobdir,record,sum_energy,DATASETS
from .models import MODELS,CORE
from .final_eval import verify_frozen

def mean_or_null(values):
    return float(np.mean(values)) if values and all(v is not None for v in values) else None
def gs(a,e,s,l,w=(1/3,1/3,1/3),gamma=1):
    if any(v is None or not np.isfinite(v) or v<=0 for v in (a,e,s,l)):return None
    w=np.asarray(w);assert np.all(w>=0) and np.isclose(w.sum(),1) and gamma>0
    return float(a**gamma/np.exp(np.dot(w,np.log([e/.001,s,l]))))
def holm(p):
    p=np.asarray(p,float);assert np.all(np.isfinite(p));ix=np.argsort(p);out=np.empty(len(p));out[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))));return out.tolist()
def flip_p(diff):
    d=np.asarray(diff,float);obs=abs(d.mean());return sum(abs(np.mean(d*np.asarray(s)))>=obs-1e-12 for s in itertools.product((-1,1),repeat=len(d)))/2**len(d)
def bootstrap(x,cfg):
    x=np.asarray(x,float);rng=np.random.default_rng(cfg['bootstrap_seed']);v=rng.choice(x,(cfg['bootstrap_resamples'],len(x)),replace=True).mean(1);return np.quantile(v,[.025,.975]).tolist()
def paired(a,b,cfg):
    d=np.asarray(a)-np.asarray(b);s=float(d.std(ddof=1));p=float(stats.ttest_rel(a,b).pvalue) if s>0 else None
    return dict(n=len(d),differences_pp=(d*100).tolist(),mean_difference_pp=float(d.mean()*100),sd_difference_pp=s*100,bootstrap_ci_pp=(np.asarray(bootstrap(d,cfg))*100).tolist(),paired_t=float(d.mean()/s*np.sqrt(len(d))) if s>0 else None,p_t=p,d_z=float(d.mean()/s) if s>0 else None,p_signflip=flip_p(d),status='PASS' if s>0 else 'UNDEFINED_T_ZERO_VARIANCE')
def mcnemar(a,b):
    assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['labels'],b['labels']);a0=a['predictions']==a['labels'];b0=b['predictions']==b['labels'];n01=int((~a0&b0).sum());n10=int((a0&~b0).sum());n=n01+n10
    return dict(b=n01,c=n10,chi2_cc=max(0,abs(n01-n10)-1)**2/n if n else 0.,p_exact=float(stats.binomtest(n01,n,.5).pvalue) if n else 1.,prediction_disagreement=int((a['predictions']!=b['predictions']).sum()))
def artifact_rows(root,items,plan):
    rows=[]
    for key,item in items.items():
        j=item['job'];p=jobdir(root,j);r=record(root,j);t=read(p/'final_test.json') if (p/'final_test.json').exists() else None;prof=read(p/'profiling.json') if (p/'profiling.json').exists() else None
        acc=t['metrics']['accuracy'] if t else None;co2=r['training_co2_kg'];source_cost_id=j['id'];stage=r['stage_co2_kg'];parent=r.get('source');teacher=None
        if 'parent' in j:co2=record(root,plan[j['parent']])['training_co2_kg'];source_cost_id=j['parent']
        if 'teacher' in j:teacher=record(root,plan[j['teacher']])['training_co2_kg']
        l=prof['cpu']['mean_ms'] if prof else None;s=prof['serialized_mb'] if prof else None;c=prof['complexity'] if prof else {};c0=c.get('fp32_reference_complexity',c)
        row=dict(job_id=key,**{k:j.get(k) for k in ('dataset','model','seed','cohort','kind','init','ratio','temperature','alpha','width')},benchmark=item['benchmark'],validation_accuracy=r['validation']['accuracy'],best_epoch=r['best_epoch'],accuracy=acc,precision=t['metrics']['macro_precision'] if t else None,macro_f1=t['metrics']['macro_f1'] if t else None,roc_auc=t['metrics']['roc_auc_ovr_macro'] if t else None,parameters=c.get('parameter_count'),gmacs=c.get('gmacs'),fp32_reference_parameters=c0.get('parameter_count'),fp32_reference_gmacs=c0.get('gmacs'),size_mb=s,latency_ms=l,latency_sd_ms=prof['cpu']['sample_sd_ms'] if prof else None,gpu_latency_ms=(prof['gpu'] or {}).get('mean_ms') if prof else None,training_co2_kg=co2,compression_stage_co2_kg=stage if j['kind'] not in ('train','kd') else None,teacher_co2_kg=teacher,teacher_plus_kd_co2_kg=teacher+co2 if teacher is not None and co2 is not None else None,green_score=gs(acc,co2,s,l),cost_source_job=source_cost_id,source_checkpoint_sha256=parent['sha256'] if parent else None,checkpoint_sha256=r['artifact']['sha256'],record_path=str(p/'result.json'),record_sha256=sha(p/'result.json'),test_path=str(p/'final_test.json') if t else None,profile_path=str(p/'profiling.json') if prof else None,verification_status=r['verification_status'],test_device=t['device'] if t else None)
        rows.append(row)
    return rows

def export(root,name,rows,columns=None):
    # CSV/TeX is a view; JSON retains original precision and full provenance.
    out=root/'publication';out.mkdir(parents=True,exist_ok=True);write(out/f'{name}.json',rows);df=pd.DataFrame(rows)
    if columns is not None:df=df.reindex(columns=columns)
    df.to_csv(out/f'{name}.csv',index=False);df.to_latex(out/f'{name}.tex',index=False,escape=True,float_format='%.6g',na_rep='--');return df

def sensitivity(rows,exponents):
    weights=[(i/10,j/10,(10-i-j)/10) for i in range(11) for j in range(11-i)];out=[]
    for ds in DATASETS:
        candidates=[r for r in rows if r['dataset']==ds and r['kind']=='train' and r['model'] in CORE];assert len(candidates)<=3
        for gamma in exponents:
            for w in weights:
                vals={r['model']:gs(r['accuracy'],r['training_co2_kg'],r['size_mb'],r['latency_ms'],w,gamma) for r in candidates};valid=len(vals)==3 and all(v is not None for v in vals.values());best=max(vals.values()) if valid else None;winners=[k for k,v in vals.items() if valid and np.isclose(v,best,rtol=1e-12,atol=1e-15)];out.append(dict(dataset=ds,gamma=gamma,w_energy=w[0],w_storage=w[1],w_latency=w[2],scores=vals,winners=winners,status='PASS' if valid else 'UNVERIFIED'))
    return out

def pareto(rows,keys):
    out=[]
    for d in DATASETS:
        rr=[r for r in rows if r['dataset']==d and all(r[k] is not None for k in ['accuracy']+keys)]
        for r in rr:
            dominated=any(q['accuracy']>=r['accuracy'] and all(q[k]<=r[k] for k in keys) and (q['accuracy']>r['accuracy'] or any(q[k]<r[k] for k in keys)) for q in rr);out.append(dict(dataset=d,job_id=r['job_id'],accuracy=r['accuracy'],**{k:r[k] for k in keys},non_dominated=not dominated))
    return out

def plots(root,bench,cohorts,main_sens,ext_sens,carbon,stats_rows,ablation):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    out=root/'publication'/'figures';out.mkdir(parents=True,exist_ok=True)
    def savefig(name):plt.tight_layout();plt.savefig(out/f'{name}.pdf',bbox_inches='tight');plt.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight');plt.close()
    for r in bench:
        if r['kind']!='train' or r['model']!='GreenNet':continue
        run=read(r['record_path']);h=[e for e in run['training_history'] if e.get('training')];d=r['dataset'];fig,ax=plt.subplots(2,1,figsize=(6,5));ax[0].plot([e['epoch'] for e in h],[e['training']['loss'] for e in h],label='Train');ax[0].plot([e['epoch'] for e in h],[e['validation']['loss'] for e in h],label='Validation');ax[0].set_ylabel('Loss (CE)');ax[0].legend();ax[1].plot([e['epoch'] for e in h],[100*e['validation']['accuracy'] for e in h]);ax[1].set(xlabel='Epoch',ylabel='Validation accuracy (%)');fig.suptitle(d+' — single seed, no uncertainty band');savefig('convergence_'+d)
    for d in DATASETS:
        rr=[r for r in bench if r['dataset']==d and r['model']=='GreenNet' and r['kind'] in ('train','kd') and r['test_path']]
        if rr:
            fig,ax=plt.subplots(1,len(rr),figsize=(5*len(rr),4),squeeze=False)
            for a,r in zip(ax[0],rr):
                cm=np.asarray(read(r['test_path'])['metrics']['confusion_matrix']);im=a.imshow(cm,cmap='Blues');a.set(title=r['kind'],xlabel='Predicted class',ylabel='True class');fig.colorbar(im,ax=a)
            savefig('confusion_'+d)
        for kind in ('unstructured','structured'):
            rr=[a for a in ablation if a['dataset']==d and a['kind']==kind and a['validation_accuracy'] is not None]
            if rr:
                plt.figure(figsize=(7,4));
                for m in MODELS:
                    vals=sorted([a for a in rr if a['model']==m],key=lambda a:a['ratio'])
                    if vals:plt.plot([100*a['ratio'] for a in vals],[100*a['validation_accuracy'] for a in vals],marker='o',label=m)
                plt.xlabel('Target ratio (%)');plt.ylabel('Validation accuracy (%)');plt.legend(fontsize=7);savefig('pruning_'+kind+'_'+d)
        rr=[r for r in bench if r['dataset']==d and r['kind'] in ('train','kd') and r['accuracy'] is not None and r['training_co2_kg'] is not None]
        if rr:
            plt.figure(figsize=(7,4));front=pareto(rr,['training_co2_kg']);
            for r in rr:plt.scatter(r['training_co2_kg']*1000,r['accuracy']*100);plt.annotate(r['model']+(' KD' if r['kind']=='kd' else ''),(r['training_co2_kg']*1000,r['accuracy']*100),fontsize=7)
            p=sorted([a for a in front if a['non_dominated']],key=lambda a:a['training_co2_kg']);plt.plot([a['training_co2_kg']*1000 for a in p],[a['accuracy']*100 for a in p],'--');plt.xscale('log');plt.xlabel('Target-task CO₂ (g, estimated)');plt.ylabel('Test accuracy (%)');savefig('pareto_'+d)
        rr=[r for r in bench if r['dataset']==d and r['kind']=='train' and r['green_score'] is not None]
        if rr:
            plt.figure(figsize=(7,4));plt.barh([r['model'] for r in rr],[r['green_score'] for r in rr]);plt.xlabel('Equal-weight Green Score');savefig('green_score_'+d)
        rr=[r for r in cohorts if r['dataset']==d and r['cohort']=='reference' and r['model'] in CORE and r['accuracy'] is not None]
        if rr:
            plt.figure(figsize=(6,4));
            for i,m in enumerate(CORE):
                vals=[100*r['accuracy'] for r in rr if r['model']==m];
                if vals:plt.scatter([i]*len(vals),vals);plt.errorbar(i,np.mean(vals),yerr=np.std(vals,ddof=1) if len(vals)>1 else 0,fmt='o',capsize=4)
            plt.xticks(range(3),CORE,rotation=15);plt.ylabel('Test accuracy (%), actual seeds');savefig('seed_accuracy_'+d)
        for name,grid in [('main',main_sens),('extended',ext_sens)]:
            gr=[r for r in grid if r['dataset']==d];valid=[r for r in gr if r['status']=='PASS'];
            if valid:
                plt.figure(figsize=(6,3));plt.bar(CORE,[sum(m in r['winners'] for r in valid) for m in CORE]);plt.ylabel('Preference-grid first-place count');plt.title(f'{d} — {name} grid; ties counted');plt.xticks(rotation=15);savefig('sensitivity_'+name+'_'+d)
        cc=[r for r in carbon if r['dataset']==d and r['historical_kg']==64]
        if cc:
            for key,label in [('allocated_total_kg','Allocated training CO₂ (kg)'),('allocated_green_score','Green Score')]:
                plt.figure(figsize=(7,4));
                for m in MODELS:
                    vals=sorted([r for r in cc if r['model']==m and r[key] is not None],key=lambda r:r['reuse']);
                    if vals:plt.plot([r['reuse'] for r in vals],[r[key] for r in vals],marker='o',label=m)
                plt.xscale('log');plt.yscale('log');plt.xlabel('Hypothetical checkpoint reuse');plt.ylabel(label);plt.legend(fontsize=7);savefig(key+'_'+d)

def analyze(root,jobs,plan,cfg,protocol):
    f=verify_frozen(root,protocol);rows=artifact_rows(root,f['selected'],plan);bench=[r for r in rows if r['benchmark']];ab=[];registry=[];events=[]
    for j in jobs:
        p=jobdir(root,j);r=read(p/'result.json') if (p/'result.json').exists() else {'status':'PENDING'};registry.append({'job':j,'result':r,'final_test':read(p/'final_test.json') if (p/'final_test.json').exists() else None,'profiling':read(p/'profiling.json') if (p/'profiling.json').exists() else None});events.extend(read(x) for x in sorted((p/'energy').glob('*.json')))
        if j['kind'] in ('kd','unstructured','structured'):
            au=r.get('compression_audit',{});ab.append(dict(job_id=j['id'],dataset=j['dataset'],model=j['model'],kind=j['kind'],ratio=j.get('ratio'),temperature=j.get('temperature'),alpha=j.get('alpha'),status=r['status'],validation_accuracy=r.get('validation',{}).get('accuracy'),best_epoch=r.get('best_epoch'),co2_kg=r.get('training_co2_kg'),parameters=r.get('parameter_count'),gmacs=r.get('complexity',{}).get('gmacs'),serialized_mb=r.get('serialized_mb'),eligible_sparsity=au.get('after',{}).get('eligible_sparsity'),all_parameter_sparsity=au.get('after',{}).get('all_parameter_sparsity'),regrowth=au.get('regrown_masked_weights'),newly_masked_nonzero=au.get('newly_masked_nonzero'),prediction_disagreement=au.get('validation_prediction_disagreement'),source_sha256=(r.get('source') or {}).get('sha256'),record_path=str(p/'result.json')))
    write(root/'experiment_registry.json',registry);write(root/'overall_results.json',dict(schema_version=1,generated_at=now(),protocol_id=protocol,freeze_sha256=f['freeze_sha256'],results=rows,ablations=ab,energy_events=events,project_energy_co2_kg=sum_energy(events),known_measured_subtotal_co2_kg=sum(x['co2_kg'] for x in events if x.get('co2_kg') is not None),unresolved_energy_events=sum(x.get('co2_kg') is None for x in events),known_monitored_duration_s=sum(x.get('duration_s',0) for x in events),known_energy_kwh=sum(x['energy_kwh'] for x in events if x.get('energy_kwh') is not None)))
    cols=['job_id','model','kind','accuracy','precision','macro_f1','roc_auc','parameters','gmacs','fp32_reference_parameters','fp32_reference_gmacs','size_mb','latency_ms','latency_sd_ms','training_co2_kg','green_score','verification_status']
    for i,d in enumerate(DATASETS,3):export(root,f'main_table_{i}_{d}',[r for r in bench if r['dataset']==d],cols)
    export(root,'main_table_6_kd_grid',[a for a in ab if a['kind']=='kd']);export(root,'main_table_7_unstructured',[a for a in ab if a['kind']=='unstructured']);export(root,'main_table_8_structured',[a for a in ab if a['kind']=='structured'])
    orig=[r for r in bench if r['kind']=='train'];cor=[];constraints=[];carbon=[];allocation=[]
    for d in DATASETS:
        rr=[r for r in orig if r['dataset']==d];valid=[r for r in rr if r['green_score'] is not None and r['parameters'] and r['gmacs']]
        for k in ('parameters','gmacs'):
            rho=float(stats.spearmanr([1/r[k] for r in valid],[r['green_score'] for r in valid]).statistic) if len(valid)==6 else None;cor.append(dict(dataset=d,proxy='inverse_'+k,rho=rho,n=len(valid)))
        core=[r for r in rr if r['model'] in CORE];
        for tol in (.5,1,2,5,7):
            valid=len(core)==3 and all(r['accuracy'] is not None and r['green_score'] is not None for r in core);eligible=[r for r in core if valid and (max(q['accuracy'] for q in core)-r['accuracy'])*100<=tol+1e-10];constraints.append(dict(dataset=d,tolerance_pp=tol,winner=max(eligible,key=lambda r:r['green_score'])['model'] if eligible else None,scope='retrospective held-out trade-off only'))
        for r in rr:
            for n in (1000,10000,100000,1000000):
                for hist in (12,64,240):
                    e=r['training_co2_kg'];extra=hist/n if r['init']=='imagenet_v1' else 0.;tot=e+extra if e is not None else None;carbon.append(dict(dataset=d,model=r['model'],reuse=n,historical_kg=hist,allocated_historical_kg=extra,target_co2_kg=e,allocated_total_kg=tot,allocated_green_score=gs(r['accuracy'],tot,r['size_mb'],r['latency_ms']),target_green_score=r['green_score'],job_id=r['job_id']))
        # 3^4 assignments per reuse; four independently hypothetical pretrained inventories.
        pre=[r for r in rr if r['init']=='imagenet_v1'];
        if len(pre)==4:
            for n in (1000,10000,100000,1000000):
                for vals in itertools.product((12,64,240),repeat=4):
                    assume=dict(zip([r['model'] for r in pre],vals));scores={r['model']:gs(r['accuracy'],r['training_co2_kg']+assume.get(r['model'],0)/n if r['training_co2_kg'] is not None else None,r['size_mb'],r['latency_ms']) for r in rr};valid=all(v is not None for v in scores.values()) and len(scores)==6;allocation.append(dict(dataset=d,reuse=n,assumptions=assume,scores=scores,winner=max(scores,key=scores.get) if valid else None,status='PASS' if valid else 'UNVERIFIED'))
    export(root,'main_table_9_spearman',cor);export(root,'main_table_11_accuracy_constraints',constraints);sm=sensitivity(orig,[.5,1,2,3,5]);se=sensitivity(orig,[1,2,4,8,16]);write(root/'publication'/'sensitivity_main_raw.json',sm);write(root/'publication'/'sensitivity_extended_raw.json',se)
    def counts(gr):return [dict(dataset=d,model=m,first_place=sum(m in r['winners'] for r in gr if r['dataset']==d),valid_scenarios=sum(r['status']=='PASS' for r in gr if r['dataset']==d),expected_scenarios=330,ties=sum(len(r['winners'])>1 for r in gr if r['dataset']==d)) for d in DATASETS for m in CORE]
    export(root,'main_table_10_sensitivity',counts(sm));export(root,'supp_table_14_extended_sensitivity',counts(se));export(root,'main_table_17_reference_allocation',[r for r in carbon if r['historical_kg']==64 and r['reuse']==100000]);write(root/'publication'/'carbon_allocation_raw.json',carbon);write(root/'publication'/'historical_independent_scenarios.json',allocation)
    seed_summ=[];pair=[]
    for cohort,ds_list,models in [('reference',DATASETS,CORE),('gray_control',DATASETS[:2],CORE),('capacity_control',['CIFAR-10'],CORE[:2]),('init_control',['CIFAR-10'],['MobileNetV2'])]:
        for d in ds_list:
            group=[r for r in rows if r['cohort']==cohort and r['dataset']==d and r['model'] in models and r['kind']=='train'];labels=['scratch','imagenet_v1'] if cohort=='init_control' else models;g={k:{r['seed']:r['accuracy'] for r in group if (r['init'] if cohort=='init_control' else r['model'])==k and r['accuracy'] is not None} for k in labels};
            for k,v in g.items():
                if set(v)==set(cfg['seeds']):a=list(v.values());seed_summ.append(dict(cohort=cohort,dataset=d,model=k,n=len(a),mean_accuracy=np.mean(a),sample_sd=np.std(a,ddof=1),bootstrap_ci=bootstrap(a,cfg),seed_values=v,parameters=next((r['parameters'] for r in group if (r['init'] if cohort=='init_control' else r['model'])==k),None),gmacs=next((r['gmacs'] for r in group if (r['init'] if cohort=='init_control' else r['model'])==k),None),mean_size_mb=mean_or_null([r['size_mb'] for r in group if (r['init'] if cohort=='init_control' else r['model'])==k]),mean_latency_ms=mean_or_null([r['latency_ms'] for r in group if (r['init'] if cohort=='init_control' else r['model'])==k]),mean_training_co2_kg=mean_or_null([r['training_co2_kg'] for r in group if (r['init'] if cohort=='init_control' else r['model'])==k])))
            a=labels[1] if cohort=='init_control' else labels[0];other=[labels[0]] if cohort=='init_control' else labels[1:];
            for b in other:
                if set(g[a])==set(g[b])==set(cfg['seeds']):pair.append(dict(cohort=cohort,dataset=d,model=a,comparator=b,**paired([g[a][s] for s in cfg['seeds']],[g[b][s] for s in cfg['seeds']],cfg)))
    for cohort in set(r['cohort'] for r in pair):
        rr=[r for r in pair if r['cohort']==cohort];expected={'reference':6,'gray_control':4,'capacity_control':1,'init_control':1}[cohort];
        if len(rr)==expected and all(r['p_t'] is not None for r in rr):
            for r,p in zip(rr,holm([r['p_t'] for r in rr])):r['p_holm']=p
        else:
            for r in rr:r['p_holm']=None;r['family_status']='INCOMPLETE_OR_UNDEFINED'
    export(root,'main_table_12_seed_summaries',seed_summ);export(root,'main_table_12_paired_statistics',[r for r in pair if r['cohort']=='reference']);export(root,'supp_table_1_paired',[r for r in pair if r['cohort']=='reference']);export(root,'supp_tables_3_4_gray',[r for r in seed_summ if r['cohort']=='gray_control']);export(root,'supp_table_5_gray_paired',[r for r in pair if r['cohort']=='gray_control']);export(root,'main_table_14_controlled',[r for r in seed_summ if r['cohort'] in ('capacity_control','init_control')]);export(root,'main_table_14_controlled_pairs',[r for r in pair if r['cohort'] in ('capacity_control','init_control')]);write(root/'overall_statistics.json',dict(seed_summaries=seed_summ,paired=pair,signflip_note='At n=5, smallest two-sided exact p=0.0625 for all nonzero differences. No equivalence inference.'))
    mc=[]
    for d in DATASETS:
        rr=[r for r in bench if r['dataset']==d and r['test_path']];gn=next((r for r in rr if r['model']=='GreenNet' and r['kind']=='train'),None)
        if gn:
            def pred(r):q=read(r['test_path'])['predictions'];assert sha(q['path'])==q['sha256'];return np.load(q['path'])
            with pred(gn) as a:
                for r in rr:
                    if r['job_id']==gn['job_id']:continue
                    with pred(r) as b:mc.append(dict(dataset=d,comparator=r['model'],kind=r['kind'],reference_job=gn['job_id'],comparator_job=r['job_id'],**mcnemar(a,b)))
    if len(mc)==54:
        for r,p in zip(mc,holm([r['p_exact'] for r in mc])):r['p_holm']=p
    else:
        for r in mc:r['p_holm']=None;r['family_status']='INCOMPLETE_54_TEST_FAMILY'
    test_audit=[];by_id={r['job_id']:r for r in rows}
    for r in bench:
        j=plan[r['job_id']]
        if j['kind'] not in ('unstructured','structured') or not r['test_path']:continue
        parent=by_id.get(j['parent'])
        if not parent or not parent['test_path']:continue
        ra=read(parent['test_path'])['predictions'];rb=read(r['test_path'])['predictions']
        assert sha(ra['path'])==ra['sha256'] and sha(rb['path'])==rb['sha256']
        with np.load(ra['path']) as a,np.load(rb['path']) as b:
            assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['labels'],b['labels'])
            dif=np.abs(a['logits']-b['logits']);test_audit.append(dict(job_id=j['id'],parent_job=j['parent'],reference_checkpoint=parent['checkpoint_sha256'],compressed_checkpoint=r['checkpoint_sha256'],prediction_disagreement=int(np.sum(a['predictions']!=b['predictions'])),mean_abs_logit_difference=float(dif.mean()),max_abs_logit_difference=float(dif.max()),reference_predictions=ra,compressed_predictions=rb))
    export(root,'pruning_test_prediction_integrity',test_audit)
    export(root,'main_table_13_mcnemar',mc);[export(root,f'supp_table_{i}_mcnemar_{d}',[r for r in mc if r['dataset']==d]) for i,d in enumerate(DATASETS,6)]
    export(root,'main_table_15_recovery_co2',[a for a in ab if a['ratio']==cfg['primary_pruning_ratio'] and a['kind'] in ('unstructured','structured')]);kd=[]
    for d in DATASETS:
        base=next((r for r in orig if r['dataset']==d and r['model']=='GreenNet'),None);k=next((r for r in bench if r['dataset']==d and r['kind']=='kd'),None)
        if base and k:kd.append(dict(dataset=d,base_accuracy=base['accuracy'],kd_accuracy=k['accuracy'],delta_pp=(k['accuracy']-base['accuracy'])*100 if k['accuracy'] is not None and base['accuracy'] is not None else None,base_co2_kg=base['training_co2_kg'],kd_co2_kg=k['training_co2_kg'],teacher_plus_kd_co2_kg=k['teacher_plus_kd_co2_kg'],base_job=base['job_id'],kd_job=k['job_id']))
    export(root,'main_table_16_kd_tradeoff',kd);export(root,'supp_table_13_kd_tradeoff',kd);export(root,'supp_table_2_scratch',[r for r in orig if r['model'] in CORE[:2]]);export(root,'supp_tables_9_10_11_pruning',[a for a in ab if a['kind']=='unstructured']);export(root,'supp_table_12_pruning_profile',[r for r in bench if r['kind'] in ('train','unstructured','structured') and r['model'] in CORE]);deploy=[r for r in bench if r['model'] in CORE and r['kind'] in ('train','dynamic','static') and not (r['model']=='TinyML-ResNet8' and r['kind']=='dynamic')];export(root,'main_table_18_host_profiling',deploy);memory=[]
    for r in deploy:
        if r['profile_path']:
            prof=read(r['profile_path']);memory.append(dict(job_id=r['job_id'],dataset=r['dataset'],model=r['model'],kind=r['kind'],**(prof['memory'] or {})))
    export(root,'supp_table_15_host_memory',memory);write(root/'publication'/'pareto_accuracy_carbon.json',pareto(bench,['training_co2_kg']));write(root/'publication'/'pareto_resources.json',pareto(bench,['training_co2_kg','size_mb','latency_ms']));plots(root,bench,rows,sm,se,carbon,pair,ab)
    from .visuals import additional_visuals
    visual_issues=additional_visuals(root,bench,rows,plan,cfg,registry)
    issues=list(visual_issues)
    for x in test_audit:
        if x['prediction_disagreement']==0:issues.append({'job_id':x['job_id'],'issue':'Identical original/pruned final test predictions; inspect direct logit and effective weight diagnostics before submission'})
    for j in registry:
        if j['result']['status']!='COMPLETED':issues.append({'job_id':j['job']['id'],'issue':j['result']['status']})
    for r in rows:
        if r['accuracy'] is None or r['profile_path'] is None:issues.append({'job_id':r['job_id'],'issue':'Missing final evaluation/profiling'})
        if r['green_score'] is None and r['benchmark']:issues.append({'job_id':r['job_id'],'issue':'Green Score unresolved; missing or invalid resource input'})
        if r['verification_status']=='WARNING':issues.append({'job_id':r['job_id'],'issue':'Review identical pruning predictions and diagnostics'})
    if len(mc)!=54:issues.append({'issue':'Incomplete McNemar family; no adjusted claims'})
    for d in DATASETS:
        for m in ('MobileNetV2','EfficientNet-B0'):
            j=next((j for j in jobs if j.get('benchmark') and j['kind']=='train' and j['dataset']==d and j['model']==m),None)
            if j and not (jobdir(root,j)/'latency_diagnostics.json').exists():issues.append({'job_id':j['id'],'issue':'Latency diagnostic missing'})
    write(root/'publication'/'manuscript_consistency.json',dict(timestamp=now(),protocol_id=protocol,status='WARNING' if issues else 'EVIDENCE_COMPLETE_REVIEW_REQUIRED',issues=issues,benchmark_expected=57,benchmark_available=len(bench),mcnemar_expected=54,mcnemar_available=len(mc),notes='No automatic reviewer acceptance claim. Tables/figures must be reviewed against the latest manuscript; no legacy values inserted.'))
    print('Analysis written:',root/'publication','issues:',len(issues))
