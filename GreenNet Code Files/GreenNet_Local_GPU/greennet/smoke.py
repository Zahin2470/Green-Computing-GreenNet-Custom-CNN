"""Synthetic-data smoke checks: never downloads or opens official datasets."""
import tempfile,copy,importlib.util
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from .core import *
from .engine import *
from .models import *
from .analysis import gs,holm,flip_p,mcnemar
from .profiling import subnormal
class Fake(Dataset):
    def __init__(self,ds,n=40):self.targets=np.arange(n)%10;self.x=torch.randn((n,*shape(ds)),generator=torch.Generator().manual_seed(19))
    def __len__(self):return len(self.targets)
    def __getitem__(self,i):return self.x[i],int(self.targets[i])

def smoke(cfg,strict=False):
    seed_all(42,cfg['deterministic']);passed=[];skipped=[];torch.set_num_threads(1)
    for ds in DATASETS:
        for model in MODELS:
            j={'dataset':ds,'model':model,'init':'scratch'};m=build(j);m.eval()
            with torch.inference_mode():assert m(torch.zeros(1,*shape(ds))).shape==(1,10)
            if model=='GreenNet':assert parameter_count(m)==(174794 if ds=='CIFAR-10' else 12698)
            if model=='TinyML-ResNet8':assert parameter_count(m)==(204526 if ds=='CIFAR-10' else 204058)
    assert parameter_count(build({'dataset':'CIFAR-10','model':'TinyML-ResNet8','init':'scratch','width':24}))==174490
    passed.append('18 model forwards and reference parameter counts')
    t,v=stratified(np.repeat(np.arange(10),6000),2026);assert len(t)==55000 and len(v)==5000 and not set(t)&set(v);passed.append('stratified partition / nonoverlap')
    m=build({'dataset':'MNIST','model':'GreenNet','init':'scratch'}).eval();a=unstructured(m,.3);assert a['newly_masked_nonzero']>0;verify_mask(m,a);before=effective(m)
    for _,l in eligible(m):prune.remove(l,'weight')
    assert tensor_hash(before)==tensor_hash(effective(m));passed.append('mask applied, preserved and materialized')
    fake=Fake('MNIST');cal=Tagged(fake,np.arange(20),'calibration');val=Tagged(fake,np.arange(20,30),'validation');test=Tagged(fake,np.arange(30,40),'test');c=copy.deepcopy(cfg);c['workers']=0;c['device']='cpu';c['calibration_per_class']=2;c['measure_energy']=False
    try:evaluate(m,loader(test,c),'cpu');raise AssertionError('test guard failed')
    except RuntimeError:pass
    passed.append('test-loader role guard')
    for kind in ('dynamic','static'):
        j={'dataset':'MNIST','model':'GreenNet','kind':kind};q,a=convert(copy.deepcopy(m),j,cal,c);assert evaluate(q,loader(val,c),'cpu')['n']==10;passed.append(kind+' quantization conversion on synthetic training-role data')
    if importlib.util.find_spec('torch_pruning'):
        z=build({'dataset':'MNIST','model':'GreenNet','init':'scratch'});au=structural(z,.3,torch.zeros(1,1,28,28));assert au['parameter_reduction']>0;passed.append('dependency-aware structured pruning')
    elif strict:raise RuntimeError('torch-pruning unavailable')
    else:skipped.append('structured pruning (dependency unavailable)')
    assert np.isclose(gs(.9,.001,1,1),.9);assert np.allclose(holm([.01,.04,.03]),[.03,.06,.06]);assert flip_p(np.ones(5))==.0625;assert mcnemar(dict(ids=np.arange(2),labels=np.array([0,1]),predictions=np.array([0,0])),dict(ids=np.arange(2),labels=np.array([0,1]),predictions=np.array([0,1])))['b']==1;passed.append('Green Score, Holm, exact sign flip, McNemar')
    tiny=torch.tensor([0.,np.nextafter(np.float32(0),np.float32(1)),1.],dtype=torch.float32);assert subnormal(tiny)['count']==1;passed.append('IEEE bitwise subnormal counter')
    # Synthetic full training and deliberate epoch-boundary interruption/resume.
    from unittest.mock import patch
    from . import engine
    j={'id':'synthetic_train','dataset':'MNIST','model':'GreenNet','seed':42,'cohort':'reference','kind':'train','recipe':'reference','init':'scratch'};c['epochs']={'MNIST':2,'Fashion-MNIST':2,'CIFAR-10':2};c['batch_size']=10;c['eval_batch_size']=10;train=Tagged(fake,np.arange(20),'train');split={'validation_sha256':'synthetic','train_count':20,'validation_count':10};parts=(train,val,cal,split)
    with tempfile.TemporaryDirectory() as temp:
        base=Path(temp);r1=base/'full';r2=base/'resume';en={'test_fixture':True};write(r1/'project.json',{'environment':en});write(r2/'project.json',{'environment':en});a=execute(r1,j,{j['id']:j},c,'synthetic',parts)
        original=engine.checkpoint
        def interrupt(*args,**kwargs):
            ret=original(*args,**kwargs)
            if args[5]==1:raise KeyboardInterrupt('simulated interruption after durable epoch checkpoint')
            return ret
        try:
            with patch.object(engine,'checkpoint',interrupt):execute(r2,j,{j['id']:j},c,'synthetic',parts)
        except KeyboardInterrupt:pass
        b=execute(r2,j,{j['id']:j},c,'synthetic',parts);assert tensor_hash(checked_load(a['artifact'])['model'])==tensor_hash(checked_load(b['artifact'])['model']);assert a['best_epoch']==b['best_epoch'];passed.append('synthetic epoch resume reproduces selected state exactly')
        # Quantized state-dict save/reconstruction, and final artifact checksum.
        qj={'dataset':'MNIST','model':'GreenNet','kind':'static'};q,_=convert(build(j).eval(),qj,cal,c);ref=save(base/'q.pt',{'model':cpu_state(q)});z,_=convert(build(j).eval(),qj,cal,c);z.load_state_dict(checked_load(ref)['model']);x=torch.zeros(1,1,28,28);
        with quantization_scope():assert torch.equal(q(x),z(x))
        passed.append('FX quantized state-dict roundtrip')
    if strict:
        # Check local CPU quantized backends for every core model and both input shapes.
        for ds in ('MNIST','CIFAR-10'):
            f=Fake(ds);calibration_ds=Tagged(f,np.arange(20),'calibration');val_ds=Tagged(f,np.arange(20,30),'validation')
            for mn in CORE:
                for k in ('dynamic','static'):
                    jj={'dataset':ds,'model':mn,'init':'scratch','kind':k};q,info=convert(build(jj).eval(),jj,calibration_ds,c);evaluate(q,loader(val_ds,c),'cpu')
        passed.append('all 12 core quantization backend probes')
        # Test shape-dependent structured pruning at the primary ratio. Non-core unsupported
        # cases are explicitly recorded; primary core failures stop local preflight.
        for ds in ('MNIST','CIFAR-10'):
            for mn in MODELS:
                jj={'dataset':ds,'model':mn,'init':'scratch'}
                try:structural(build(jj).eval(),cfg['primary_pruning_ratio'],torch.zeros(1,*shape(ds)))
                except Exception as exc:
                    if mn in CORE:raise
                    skipped.append(f'{ds} {mn}: structural probe failed: {exc}')
        passed.append('primary core structural compression probes')
        from .profiling import complexity
        z=build({'dataset':'MNIST','model':'GreenNet','init':'scratch'}).eval();assert complexity(z,{'dataset':'MNIST'})['gmacs'] is not None,'ptflops unable to estimate GMACs'
        passed.append('ptflops complexity estimator')
    if cfg['device'].startswith('cuda'):
        if not torch.cuda.is_available():raise RuntimeError('CUDA not available')
        dev=torch.device(cfg['device'])
        for ds in ('MNIST','CIFAR-10'):
            for mn in MODELS:
                z=build({'dataset':ds,'model':mn,'init':'scratch'}).to(dev).train();x=torch.randn(2,*shape(ds),device=dev);z(x).sum().backward();torch.cuda.synchronize(dev);del z,x
        passed.append('CUDA forwards/backwards for all six architectures at both input shapes')
    print('PASS:',*passed,sep='\n- ');print('SKIPPED:',skipped);return {'passed':passed,'skipped':skipped}
