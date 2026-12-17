"""Only module that opens official test data. Requires immutable selection manifest."""
import os, time, hashlib
import numpy as np
import torch
from sklearn.metrics import precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,classification_report
from .core import now,write,read,sha,digest,raw,Tagged,loader,jobdir,record,energy
from .engine import load_model,evaluate

def freeze(root,jobs,protocol,allow_failed=False,ack_warnings=False):
    p=root/'freeze.json'
    if p.exists():return read(p)
    rec={};failed=[]
    for j in jobs:
        rp=jobdir(root,j)/'result.json'
        if not rp.exists():raise RuntimeError('Missing job: '+j['id'])
        r=read(rp)
        if r.get('status')!='COMPLETED':
            if not (allow_failed and j['kind'] in ('structured','unstructured','dynamic','static') and r.get('status')=='FAILED'):raise RuntimeError('Unresolved job: '+j['id'])
            failed.append({'job':j,'reason':r.get('error')});continue
        assert r['protocol_id']==protocol
        if sha(r['artifact']['path'])!=r['artifact']['sha256']:raise RuntimeError('Corrupt selected artifact')
        rec[j['id']]=r
    warnings=[j['id'] for j in jobs if j['id'] in rec and rec[j['id']].get('verification_status')=='WARNING']
    if warnings and not ack_warnings:raise RuntimeError(f'{len(warnings)} pruning warnings require review. Inspect compression_audit records; only then use --acknowledge-pruning-warnings if justified.')
    selected={}; winners={}
    for d in sorted({j['dataset'] for j in jobs}):
        candidates=[j for j in jobs if j['dataset']==d and j['kind']=='kd'];assert candidates
        winner=sorted(candidates,key=lambda j:(-rec[j['id']]['validation']['accuracy'],j['temperature'],j['alpha']))[0];winners[d]={'job_id':winner['id'],'selection':'maximum validation accuracy; ties lower T then lower initial alpha','validation_accuracy':rec[winner['id']]['validation']['accuracy']}
    for j in jobs:
        if j['id'] not in rec:continue
        if j['kind']=='train' or j.get('benchmark') or (j['kind']=='kd' and winners[j['dataset']]['job_id']==j['id']):
            selected[j['id']]={'job':j,'artifact':rec[j['id']]['artifact'],'result_sha256':sha(jobdir(root,j)/'result.json'),'benchmark':bool(j.get('benchmark') or j['kind']=='kd')}
    r=dict(schema_version=1,protocol_id=protocol,frozen_at=now(),selection_policy='All original/controlled runs; predetermined 30% CORE pruning and quantization; one validation-selected KD per dataset. Other sweep configurations validation-only.',kd_winners=winners,selected=selected,failed_acknowledged=failed,pruning_warnings_acknowledged=warnings,legacy_test_exposure_acknowledged=True);r['freeze_sha256']=digest(r);write(p,r);return r

def verify_frozen(root,protocol):
    f=read(root/'freeze.json');v=dict(f);h=v.pop('freeze_sha256');assert digest(v)==h and f['protocol_id']==protocol
    for item in f['selected'].values():
        j=item['job'];assert sha(item['artifact']['path'])==item['artifact']['sha256'] and sha(jobdir(root,j)/'result.json')==item['result_sha256'],'Frozen artifact or training record changed'
    return f

def metrics(z,y):
    pred=z.argmax(1);prob=torch.softmax(torch.from_numpy(z),1).numpy();o={'accuracy':float((pred==y).mean()),'macro_precision':precision_score(y,pred,average='macro',zero_division=0),'weighted_precision':precision_score(y,pred,average='weighted',zero_division=0),'macro_recall':recall_score(y,pred,average='macro',zero_division=0),'weighted_recall':recall_score(y,pred,average='weighted',zero_division=0),'macro_f1':f1_score(y,pred,average='macro',zero_division=0),'roc_auc_ovr_macro':None,'confusion_matrix':confusion_matrix(y,pred,labels=list(range(10))).tolist(),'class_report':classification_report(y,pred,labels=list(range(10)),output_dict=True,zero_division=0)}
    try:o['roc_auc_ovr_macro']=roc_auc_score(y,prob,multi_class='ovr',average='macro',labels=list(range(10)))
    except ValueError:pass
    return o,pred,prob

def final_test(root,jobs,plan,cfg,protocol,parts_by_ds):
    f=verify_frozen(root,protocol)
    for ds in sorted({j['dataset'] for j in jobs}):
        candidates=[j for j in jobs if j['dataset']==ds and j['id'] in f['selected']]
        if not candidates:continue
        b=raw(ds,cfg,train=False);assert len(b)==10000;ys=np.asarray(b.targets);data_sha=hashlib.sha256(np.asarray(b.data).tobytes()).hexdigest();label_sha=hashlib.sha256(ys.astype('<i8').tobytes()).hexdigest();test=Tagged(b,np.arange(len(b)),'test');dl=loader(test,cfg);parts=parts_by_ds(ds)
        write(root/'splits'/f'{ds}_official_test.json',dict(dataset=ds,role='official_test',count=len(b),class_counts=np.bincount(ys,minlength=10).tolist(),data_sha256=data_sha,labels_sha256=label_sha,freeze_sha256=f['freeze_sha256']))
        for j in candidates:
            p=jobdir(root,j);rp=p/'final_test.json'
            if rp.exists():
                a=read(rp);assert a['freeze_sha256']==f['freeze_sha256'] and sha(a['predictions']['path'])==a['predictions']['sha256'] and a['test_data_sha256']==data_sha;continue
            # Quantized ops are CPU only. Same test partition and transforms for all.
            device='cpu' if j['kind'] in ('dynamic','static') else cfg['device'];m=load_model(root,j,plan,cfg,parts[2]).to(device)
            with energy(root,j,'final_test',cfg) as er:
                v,z,y,ids=evaluate(m,dl,device,allowed='test',arrays=True)
            assert np.array_equal(ids,np.arange(len(b))) and np.array_equal(y,ys);o,pred,prob=metrics(z,y);o.update(loss=v['loss'],n=v['n']);q=p/'test_predictions.npz';tmp=p/'test_predictions.tmp.npz';np.savez_compressed(tmp,logits=z,labels=y,ids=ids,predictions=pred,probabilities=prob);os.replace(tmp,q)
            write(rp,dict(schema_version=1,experiment=j,checkpoint=f['selected'][j['id']]['artifact'],freeze_sha256=f['freeze_sha256'],test_data_sha256=data_sha,test_labels_sha256=label_sha,timestamp=now(),device=device,metrics=o,predictions={'path':str(q),'sha256':sha(q)},energy_event_id=er['event_id'],status='COMPLETED',selection_used_test=False));print('FINAL TEST',j['id'],o['accuracy'],flush=True);del m
