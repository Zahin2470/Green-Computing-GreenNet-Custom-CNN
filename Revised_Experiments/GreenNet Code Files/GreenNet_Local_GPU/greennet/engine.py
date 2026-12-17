"""Training and compression: no official test datasets are instantiated here."""
import copy, time, math, hashlib, traceback, os, contextlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import prune
from torch.utils.data import Subset
from .core import (now,write,read,save,checked_load,sha,digest,seed_all,rng_state,restore_rng,loader,jobdir,record,energy,sum_energy,partitions)
from .models import build,shape,parameter_count


def tensor_hash(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):
        if isinstance(v,torch.Tensor):
            v=v.detach().cpu().contiguous();h.update(k.encode());h.update(str(v.dtype).encode());h.update(str(tuple(v.shape)).encode());h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def cpu_state(m):
    from collections import OrderedDict
    source=m.state_dict();out=OrderedDict((k,v.detach().cpu().clone() if isinstance(v,torch.Tensor) else copy.deepcopy(v)) for k,v in source.items())
    if hasattr(source,'_metadata'):out._metadata=copy.deepcopy(source._metadata)
    return out
def eligible(m):return [(name,layer) for name,layer in m.named_modules() if isinstance(layer,(nn.Conv2d,nn.Linear))]
def effective(m):return {n:((l.weight_orig*l.weight_mask) if hasattr(l,'weight_mask') else l.weight).detach().cpu().clone() for n,l in eligible(m)}
def sparsity(m):
    w=effective(m);n=sum(v.numel() for v in w.values());z=sum(int((v==0).sum()) for v in w.values());alln=allz=0
    for name,p in m.named_parameters():
        if name.endswith('weight_orig'):continue
        alln+=p.numel();allz+=int((p==0).sum())
    for nme,l in eligible(m):
        if hasattr(l,'weight_orig'):alln+=l.weight_orig.numel();allz+=int(((l.weight_orig*l.weight_mask)==0).sum())
    return {'eligible_count':n,'eligible_zeros':z,'eligible_sparsity':z/n,'all_parameter_count':alln,'all_parameter_zeros':allz,'all_parameter_sparsity':allz/alln}
def unstructured(m,ratio):
    before=effective(m);sp=sparsity(m);targets=eligible(m);prune.global_unstructured([(l,'weight') for _,l in targets],pruning_method=prune.L1Unstructured,amount=ratio)
    count=sum(int((l.weight_mask==0).sum()) for _,l in targets);new=sum(int(((l.weight_mask.cpu()==0)&(before[n]!=0)).sum()) for n,l in targets)
    assert count==round(sp['eligible_count']*ratio)
    return {'before':sp,'masked_count':count,'newly_masked_nonzero':new,'mask_sha256':tensor_hash({n:l.weight_mask for n,l in targets}),'reference_effective_sha256':tensor_hash(before),'immediate_effective_sha256':tensor_hash(effective(m))}
def verify_mask(m,a):
    targets=eligible(m);assert all(hasattr(l,'weight_mask') for _,l in targets)
    assert tensor_hash({n:l.weight_mask for n,l in targets})==a['mask_sha256'],'Mask changed'
    regrowth=sum(int(torch.count_nonzero((l.weight_orig*l.weight_mask)[l.weight_mask==0])) for _,l in targets)
    assert regrowth==0;return regrowth

def structural(m,ratio,example):
    import torch_pruning as tp
    m=m.cpu().eval();before=parameter_count(m);ignored=[l for l in m.modules() if isinstance(l,nn.Linear)]
    with torch.enable_grad():
        p=tp.pruner.MagnitudePruner(m,example_inputs=example,importance=tp.importance.MagnitudeImportance(p=2),pruning_ratio=ratio,global_pruning=False,iterative_steps=1,ignored_layers=ignored)
        p.step()
    with torch.inference_mode():y=m(example)
    after=parameter_count(m)
    assert after<before and y.shape==(1,10) and torch.isfinite(y).all(),'Structural pruning did not produce a valid smaller model'
    return {'reference_parameter_count':before,'compressed_parameter_count':after,'parameter_reduction':1-after/before,'target_channel_ratio':ratio}
def quant_ops(m):
    out={'qconv':0,'qlinear':0,'fp32conv':0,'fp32linear':0}
    for l in m.modules():
        n=type(l).__name__.lower();mod=type(l).__module__.lower()
        if 'quantized' in mod and 'conv' in n:out['qconv']+=1
        elif 'quantized' in mod and 'linear' in n and 'packed' not in n:out['qlinear']+=1
        elif isinstance(l,nn.Conv2d):out['fp32conv']+=1
        elif isinstance(l,nn.Linear):out['fp32linear']+=1
    return out

def calibration(cal,cfg):
    assert cal.role=='calibration'; y=np.asarray(cal.base.targets)[cal.indices]; rng=np.random.default_rng(cfg['calibration_seed']);ix=np.sort(np.concatenate([rng.permutation(np.flatnonzero(y==k))[:cfg['calibration_per_class']] for k in range(10)]));assert len(ix)==cfg['calibration_per_class']*10
    return loader(Subset(cal,ix),cfg,batch=32),cal.indices[ix].tolist()
@contextlib.contextmanager
def quantization_scope(enabled=True):
    # FX CPU quantized kernels include operators lacking a registered deterministic
    # implementation. Never relax the training policy; record this CPU-only exception.
    old=torch.are_deterministic_algorithms_enabled();warn=torch.is_deterministic_algorithms_warn_only_enabled()
    if enabled:torch.use_deterministic_algorithms(False)
    try:yield
    finally:
        if enabled:torch.use_deterministic_algorithms(old,warn_only=warn)

def convert(m,j,cal,cfg):
    with quantization_scope():return _convert(m,j,cal,cfg)

def _convert(m,j,cal,cfg):
    m=m.cpu().eval();x=torch.zeros(1,*shape(j['dataset']));k=j['kind'];ids=[];stage_times={};ts=time.perf_counter()
    if k=='dynamic':
        m=torch.ao.quantization.quantize_dynamic(m,{nn.Linear},dtype=torch.qint8).eval();stage_times['conversion_s']=time.perf_counter()-ts
    else:
        from torch.ao.quantization import get_default_qconfig_mapping
        from torch.ao.quantization.quantize_fx import prepare_fx,convert_fx
        prepared=prepare_fx(m,get_default_qconfig_mapping(cfg['quant_backend']),(x,));dl,ids=calibration(cal,cfg);stage_times['prepare_s']=time.perf_counter()-ts;ts=time.perf_counter()
        with torch.inference_mode():
            for xb,_,_ in dl:prepared(xb)
        stage_times['calibration_s']=time.perf_counter()-ts;ts=time.perf_counter();m=convert_fx(prepared).eval();stage_times['conversion_s']=time.perf_counter()-ts
    q=quant_ops(m)
    assert q['qlinear']>0 and (k!='static' or q['qconv']>0),f'Unsupported quantization conversion: {q}'
    with torch.inference_mode(): assert torch.isfinite(m(x)).all()
    m._greennet_quantized=True
    return m,{'strict_determinism_cpu_quantization':False,'phase_durations_seconds':stage_times,'backend':cfg['quant_backend'],'train_only_calibration_indices':ids,'operator_counts':q,'full_integer_execution_claim':False}

def evaluate(m,dl,device,allowed='validation',arrays=False):
    role=getattr(dl.dataset,'role',None)
    if role!=allowed:raise RuntimeError(f'Loader role {role} not allowed for {allowed} evaluation')
    m.eval();loss=hits=n=0;out=[];ys=[];ids=[]
    with quantization_scope(getattr(m,'_greennet_quantized',False)),torch.inference_mode():
        for x,y,i in dl:
            x=x.to(device);y=y.to(device);z=m(x)
            if not torch.isfinite(z).all():raise RuntimeError('Nonfinite logits')
            loss+=F.cross_entropy(z,y,reduction='sum').item();hits+=int((z.argmax(1)==y).sum());n+=len(y)
            if arrays:out.append(z.cpu().numpy());ys.append(y.cpu().numpy());ids.append(i.numpy())
    r={'loss':loss/n,'accuracy':hits/n,'n':n}
    if arrays:return r,np.concatenate(out),np.concatenate(ys),np.concatenate(ids)
    return r

def recipe(j,cfg,steps):
    d=j['dataset'];k=j['kind'];r=j['recipe'];e=cfg['recovery_epochs'][d] if k in ('unstructured','structured') else cfg['epochs'][d];b=cfg['controlled_batch_size'] if r=='matched_gray' else cfg['batch_size'];
    if r=='recovery':return dict(epochs=e,batch=b,optimizer='Adam',lr=.0001,weight_decay=0.,scheduler='none',label_smoothing=0.,clip=None)
    if r=='kd':return dict(epochs=e,batch=b,optimizer='SGD',lr=.05,weight_decay=.0001,scheduler='warmup_cosine',warmup=3,floor=0.,label_smoothing=0.,clip=None)
    if r=='matched_gray':return dict(epochs=e,batch=b,optimizer='SGD',lr=.01,peak_lr=.05,weight_decay=.0001,scheduler='onecycle',div_factor=5.,pct_start=.3,label_smoothing=0.,clip=1.)
    if r=='matched_cifar' or (j['model'] in ('GreenNet','TinyML-ResNet8') and d=='CIFAR-10'):return dict(epochs=e,batch=b,optimizer='SGD',lr=.01,peak_lr=.05,weight_decay=.0005,scheduler='onecycle',div_factor=5.,pct_start=.3,label_smoothing=.1,clip=1.)
    if j['model'] in ('GreenNet','TinyML-ResNet8'):return dict(epochs=e,batch=b,optimizer='SGD',lr=.05,weight_decay=.0001,scheduler='warmup_cosine',warmup=1 if d=='MNIST' else 2,floor=0. if d=='MNIST' else .01,label_smoothing=0.,clip=1. if d=='Fashion-MNIST' else None)
    return dict(epochs=e,batch=b,optimizer='Adam',lr=.001,weight_decay=.0001,scheduler='cosine',label_smoothing=.1 if d=='CIFAR-10' else 0.,clip=None)

def optimizers(m,r,nsteps):
    p=m.parameters();opt=torch.optim.Adam(p,lr=r['lr'],weight_decay=r['weight_decay']) if r['optimizer']=='Adam' else torch.optim.SGD(p,lr=r['lr'],momentum=.9,nesterov=True,weight_decay=r['weight_decay']);s=r['scheduler'];ep=r['epochs']
    if s=='onecycle': sch=torch.optim.lr_scheduler.OneCycleLR(opt,max_lr=r['peak_lr'],epochs=ep,steps_per_epoch=nsteps,pct_start=r['pct_start'],div_factor=r['div_factor'],final_div_factor=1e4)
    elif s=='cosine':sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=ep,eta_min=1e-6)
    elif s=='warmup_cosine':
        warm=r['warmup'];floor=r['floor'];sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:(i+1)/warm if i<warm else floor+(1-floor)*.5*(1+math.cos(math.pi*(i-warm)/max(1,ep-warm))))
    else:sch=torch.optim.lr_scheduler.LambdaLR(opt,lambda i:1.)
    return opt,sch

def checkpoint(root,j,model,opt,sch,epoch,best_epoch,best_acc,history,best_ref,rec,protocol,energy_ids,started,split,environment,config,keep):
    p=jobdir(root,j);created=now();ck=p/'checkpoints'/f'epoch_{epoch:04d}_{os.urandom(5).hex()}.pt';state={'model':cpu_state(model),'optimizer':opt.state_dict(),'scheduler':sch.state_dict(),'scaler':None,'rng':rng_state(),'epoch':epoch,'best_epoch':best_epoch,'best_accuracy':best_acc,'history':history,'prior_best_ref':best_ref,'energy_ids':energy_ids,'protocol_id':protocol,'job_id':j['id']};ref=save(ck,state)
    stage_rows=[read(p/'energy'/f'{i}.json') for i in energy_ids];meta=dict(schema_version=1,checkpoint_id=ck.stem,experiment_id=j['id'],experiment_started_at=started,created_at=created,last_modified_at=created,checkpoint=ref,checkpoint_type='best_and_latest' if epoch==best_epoch else 'latest',experiment=j,recipe=rec,configuration=config,protocol_id=protocol,config_fingerprint=digest(config),split={k:v for k,v in split.items() if not k.endswith('indices')},environment=environment,epoch=epoch,total_epochs=rec['epochs'],metrics=history[-1] if history else None,best_validation_accuracy=best_acc,best_epoch=best_epoch,selection='maximum validation accuracy; first epoch on tie',architecture_fingerprint=digest({k:[str(v.dtype),list(v.shape)] for k,v in model.state_dict().items() if isinstance(v,torch.Tensor)}),model_state_sha256=tensor_hash(model.state_dict()),cumulative_co2_kg=sum_energy(stage_rows),cumulative_energy_kwh=sum(r['energy_kwh'] for r in stage_rows) if stage_rows and all(r['energy_kwh'] is not None for r in stage_rows) else None,elapsed_monitored_seconds=sum(r['duration_s'] for r in stage_rows),energy_event_ids=energy_ids,integrity_status='PASS')
    write(ck.with_suffix('.json'),meta);prev=read(p/'latest.json') if (p/'latest.json').exists() else None;best=ref if epoch==best_epoch else best_ref;write(p/'latest.json',{'latest':ref,'best':best,'epoch':epoch,'protocol_id':protocol});write(p/'best.json',best);write(p/'training_history.json',history)
    if not keep and prev:
        for old in (prev['latest'],prev['best']):
            if old and old['path'] not in {ref['path'],best['path']}:
                Path(old['path']).unlink(missing_ok=True)
                mp=Path(old['path']).with_suffix('.json');m=read(mp);m.update(binary_retained=False,retired_at=now());write(mp,m)
    return best

def load_model(root,j,plan,cfg,cal=None):
    r=record(root,j);assert r['status']=='COMPLETED';ref=r['artifact'];state=checked_load(ref)
    if j['kind']=='structured':
        m=checked_load(r['topology'])['model']
    elif j['kind'] in ('dynamic','static'):
        parent=plan[j['parent']];m=load_model(root,parent,plan,cfg);m,_=convert(m,j,cal,cfg)
    else:m=build(j)
    m.load_state_dict(state['model'],strict=True);return m.cpu().eval()

def compare(m,parent,dl,device):
    a,za,ya,ia=evaluate(parent.to(device),dl,device,arrays=True);b,zb,yb,ib=evaluate(m.to(device),dl,device,arrays=True);assert np.array_equal(ia,ib) and np.array_equal(ya,yb)
    dif=np.abs(za-zb);wa=effective(parent);wb=effective(m);same=set(wa)==set(wb) and all(wa[k].shape==wb[k].shape for k in wa)
    out={'validation_examples':len(ia),'validation_prediction_disagreement':int(np.sum(za.argmax(1)!=zb.argmax(1))),'max_abs_logit_difference':float(dif.max()),'mean_abs_logit_difference':float(dif.mean()),'reference_effective_sha256':tensor_hash(wa),'compressed_effective_sha256':tensor_hash(wb),'same_weight_shapes':same}
    if same:
        diffs=[(wa[k]-wb[k]).abs() for k in wa];out.update(max_abs_weight_difference=max(float(v.max()) for v in diffs),mean_abs_weight_difference=sum(float(v.sum()) for v in diffs)/sum(v.numel() for v in diffs))
    return out

def execute(root,j,plan,cfg,protocol,parts):
    p=jobdir(root,j);p.mkdir(parents=True,exist_ok=True);tr,va,cal,split=parts;kind=j['kind'];device=torch.device(cfg['device']);r=recipe(j,cfg,0);environment=read(root/'project.json')['environment'];seed_all(j['seed'],cfg['deterministic']);start=now();prev=read(p/'result.json') if (p/'result.json').exists() else None
    if prev and prev.get('status')=='COMPLETED':
        checked_load(prev['artifact']);return prev
    if prev:start=prev['started_at']
    write(p/'result.json',dict(schema_version=1,experiment=j,protocol_id=protocol,started_at=start,status='RUNNING',verification_status='UNVERIFIED'))
    write(p/'experiment_config.json',dict(experiment=j,recipe=r,settings=cfg,split_sha256=split['validation_sha256'],protocol_id=protocol,environment=environment))
    write(p/'environment.json',environment)
    parent=None;source=None;audit={};topology=None;teacher=None;init_ref=None
    if 'parent' in j:
        parent=load_model(root,plan[j['parent']],plan,cfg,cal);source=record(root,plan[j['parent']])['artifact'];m=copy.deepcopy(parent)
    else:
        m=build(j,download=(kind=='train'))
        if j['init']=='imagenet_v1' and kind=='train':
            # torchvision checks upstream URL hash prefix; record full cached files.
            from .models import MobileNet_V2_Weights, MobileNet_V3_Small_Weights, EfficientNet_B0_Weights, ShuffleNet_V2_X1_0_Weights
            w={'MobileNetV2':MobileNet_V2_Weights.IMAGENET1K_V1,'MobileNetV3-Small':MobileNet_V3_Small_Weights.IMAGENET1K_V1,'EfficientNet-B0':EfficientNet_B0_Weights.IMAGENET1K_V1,'ShuffleNetV2':ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1}[j['model']]
            q=Path(torch.hub.get_dir())/'checkpoints'/w.url.rsplit('/',1)[-1]
            assert q.exists(),'Pretrained file missing from hub cache'
            init_ref=[{'file':str(q),'sha256':sha(q),'weight_id':str(w),'url':w.url}]
            previous=p/'pretrained_source.json'
            if previous.exists() and read(previous)!=init_ref:raise RuntimeError('Pretrained source changed since initial execution')
            write(previous,init_ref)
    if 'teacher' in j:
        teacher=load_model(root,plan[j['teacher']],plan,cfg,cal).to(device).eval();teacher.requires_grad_(False);source=record(root,plan[j['teacher']])['artifact']
    if j['cohort']=='capacity_control':
        assert abs(parameter_count(m)-174794)/174794<.02,'Parameter matching failed'
    dlv=loader(va,cfg);events=[];history=[];best_epoch=0;best_acc=-1.;best_ref=None;quantized=kind in ('dynamic','static');a_file=p/'compression_setup.json'
    if kind in ('unstructured','structured','dynamic','static'):
        if a_file.exists() and not quantized:
            setup=read(a_file);assert setup['source_sha256']==source['sha256'];audit=setup['audit'];events=setup['energy_ids'];topology=setup.get('topology')
            if kind=='unstructured':
                for _,l in eligible(m):prune.identity(l,'weight')
                m.load_state_dict(checked_load(setup['initial'])['model']);verify_mask(m,audit)
            else:m=checked_load(topology)['model']
        else:
            with energy(root,j,kind+'_application' if not quantized else kind+'_conversion',cfg) as er:
                if kind=='unstructured':audit=unstructured(m,j['ratio'])
                elif kind=='structured':
                    audit=structural(m,j['ratio'],torch.zeros(1,*shape(j['dataset'])))
                    topology=save(p/'topology.pt',{'model':m});write(p/'topology.json',dict(checkpoint=topology,created_at=now(),job=j,source=source))
                else:m,audit=convert(m,j,cal,cfg);er['phase_durations_seconds']=audit['phase_durations_seconds'];er['substage_energy_status']='combined conversion monitor, not separate calibration and conversion energy'
            events=[er['event_id']]
            if not quantized:
                initial=save(p/'initial_compressed.pt',{'model':cpu_state(m)});write(p/'initial_compressed.json',dict(created_at=now(),job=j,checkpoint=initial,source=source,audit=audit));write(a_file,dict(source_sha256=source['sha256'],audit=audit,initial=initial,topology=topology,energy_ids=events))
    if quantized:
        val=evaluate(m,dlv,'cpu');best_acc=val['accuracy'];history=[dict(epoch=0,validation=val,timestamp=now())];best_epoch=0
    else:
        m=m.to(device);dl=loader(tr,cfg,batch=r['batch'],shuffle=True,seed=j['seed']);opt,sch=optimizers(m,r,len(dl));latest=p/'latest.json';first=1
        if latest.exists():
            ptr=read(latest);state=checked_load(ptr['latest']);assert state['protocol_id']==protocol and state['job_id']==j['id'];m.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);sch.load_state_dict(state['scheduler']);restore_rng(state['rng']);first=state['epoch']+1;best_epoch=state['best_epoch'];best_acc=state['best_accuracy'];history=state['history'];events=state['energy_ids'];best_ref=ptr['best']
            write(p/f'resume_{os.urandom(5).hex()}.json',dict(timestamp=now(),resumed_from=ptr['latest'],next_epoch=first))
        elif kind in ('unstructured','structured'):
            val=evaluate(m,dlv,device);best_acc=val['accuracy'];history=[dict(epoch=0,validation=val,timestamp=now(),training=None)];best_ref=checkpoint(root,j,m,opt,sch,0,0,best_acc,history,None,r,protocol,events,start,split,environment,cfg,cfg['keep_all_epoch_checkpoints'])
        for ep in range(first,r['epochs']+1):
            # Epoch-specific loader generator makes shuffling reproducible across epoch-boundary resume.
            dl=loader(tr,cfg,batch=r['batch'],shuffle=True,seed=j['seed']*100000+ep);assert dl.dataset.role=='train' and dlv.dataset.role=='validation'
            m.train();n=hit=0;loss_sum=0.;alpha=None;lr0=opt.param_groups[0]['lr']
            phase='recovery' if kind in ('unstructured','structured') else ('kd_student' if kind=='kd' else 'original')
            def train_epoch():
                nonlocal n,hit,loss_sum,alpha
                ts=time.perf_counter()
                for x,y,_ in dl:
                    x=x.to(device,non_blocking=True);y=y.to(device,non_blocking=True);opt.zero_grad(set_to_none=True);z=m(x);loss=F.cross_entropy(z,y,label_smoothing=r['label_smoothing'])
                    if kind=='kd':
                        T=j['temperature'];alpha=j['alpha']+(cfg['kd_terminal_alpha']-j['alpha'])*(ep-1)/max(1,r['epochs']-1)
                        with torch.no_grad():zt=teacher(x)
                        loss=(1-alpha)*loss+alpha*T*T*F.kl_div(F.log_softmax(z/T,1),F.softmax(zt/T,1),reduction='batchmean')
                    if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
                    loss.backward()
                    if r['clip']:torch.nn.utils.clip_grad_norm_(m.parameters(),r['clip'])
                    opt.step()
                    if r['scheduler']=='onecycle':sch.step()
                    loss_sum+=loss.item()*len(y);hit+=int((z.argmax(1)==y).sum());n+=len(y)
                if device.type=='cuda':torch.cuda.synchronize(device)
                if r['scheduler']!='onecycle':sch.step()
                return time.perf_counter()-ts
            def validate_epoch():
                ts=time.perf_counter();v=evaluate(m,dlv,device);return v,time.perf_counter()-ts
            if cfg.get('energy_boundary','combined_epoch')=='separate_train_validation':
                with energy(root,j,phase+'_train_only',cfg,epoch=ep,fit_component=True) as er:
                    train_s=train_epoch();er['train_duration_s']=train_s
                with energy(root,j,phase+'_validation_only',cfg,epoch=ep,fit_component=True) as ev:
                    val,val_s=validate_epoch();ev['validation_duration_s']=val_s
                epoch_events=[er['event_id'],ev['event_id']]
            else:
                with energy(root,j,phase+'_train_validation',cfg,epoch=ep,fit_component=True) as er:
                    train_s=train_epoch();val,val_s=validate_epoch();er.update(train_duration_s=train_s,validation_duration_s=val_s,train_only_co2_kg=None,validation_only_co2_kg=None,substage_energy_status='combined monitor; no independent allocation')
                epoch_events=[er['event_id']]
            events.extend(epoch_events);history.append(dict(epoch=ep,timestamp=now(),training={'loss':loss_sum/n,'accuracy':hit/n,'n':n},validation=val,train_duration_s=train_s,validation_duration_s=val_s,lr_start=lr0,lr_next=opt.param_groups[0]['lr'],alpha=alpha,energy_event_ids=epoch_events))
            if val['accuracy']>best_acc:best_acc=val['accuracy'];best_epoch=ep
            if kind=='unstructured':verify_mask(m,audit)
            best_ref=checkpoint(root,j,m,opt,sch,ep,best_epoch,best_acc,history,best_ref,r,protocol,events,start,split,environment,cfg,cfg['keep_all_epoch_checkpoints']);print(f"{j['id']} epoch {ep}/{r['epochs']} val={val['accuracy']:.4f} best={best_acc:.4f}",flush=True)
        m.load_state_dict(checked_load(best_ref)['model']);m.eval()
        if kind=='unstructured':
            audit['regrown_masked_weights']=verify_mask(m,audit);expected=effective(m)
            for _,l in eligible(m):prune.remove(l,'weight')
            assert tensor_hash(expected)==tensor_hash(effective(m));audit['after']=sparsity(m);assert audit['after']['eligible_zeros']>=audit['masked_count']
        val=evaluate(m,dlv,device);assert abs(val['accuracy']-best_acc)<1e-9,'Restored model validation accuracy changed'
    if kind in ('unstructured','structured'):
        audit.update(compare(m,parent,dlv,device));audit['identical_predictions_warning']=audit['validation_prediction_disagreement']==0
        if kind=='unstructured' and audit['newly_masked_nonzero']>0:assert audit['reference_effective_sha256']!=audit['compressed_effective_sha256'],'Unexpected identical effective weights'
    m=m.cpu().eval()
    import io
    from .profiling import complexity,subnormal
    buffer=io.BytesIO();torch.save(m.state_dict(),buffer);serialized_bytes=len(buffer.getvalue());del buffer
    model_complexity=complexity(m,j) if not quantized else {'parameter_count':None,'gmacs':None,'gmac_status':'NOT_APPLICABLE_QUANTIZED'}
    if kind=='unstructured':
        audit['subnormal_weights_reference']={name:subnormal(w) for name,w in effective(parent).items()}
        audit['subnormal_weights_selected']={name:subnormal(w) for name,w in effective(m).items()}
    artifact=save(p/'selected_model.pt',{'model':cpu_state(m)});write(p/'selected_model.json',dict(schema_version=1,experiment=j,checkpoint=artifact,created_at=now(),experiment_started_at=start,configuration=cfg,recipe=r,best_epoch=best_epoch,best_validation_accuracy=best_acc,source=source,protocol_id=protocol,config_fingerprint=digest(cfg),environment=environment,split_sha256=split['validation_sha256'],checkpoint_type='final_validation_selected',integrity_status='WARNING' if audit.get('identical_predictions_warning') else 'PASS',history=history,compression_audit=audit))
    rows=[read(p/'energy'/f'{i}.json') for i in events];fit=[x for x in rows if x.get('fit_component')];rout=dict(schema_version=1,experiment=j,protocol_id=protocol,started_at=start,completed_at=now(),status='COMPLETED',verification_status='WARNING' if audit.get('identical_predictions_warning') else 'PASS',source=source,pretrained_files=init_ref,artifact=artifact,topology=topology,recipe=r,split_sha256=split['validation_sha256'],best_epoch=best_epoch,validation=val,training_history=history,compression_audit=audit,energy_event_ids=events,energy_records=rows,training_co2_kg=sum_energy(fit),stage_co2_kg=sum_energy(rows),duration_s=sum(x['duration_s'] for x in rows),parameter_count=None if quantized else parameter_count(m),complexity=model_complexity,serialized_state_bytes=serialized_bytes,serialized_mb=serialized_bytes/1e6,test_evaluated=False)
    write(p/'result.json',rout);write(p/'training_history.json',history);return rout
