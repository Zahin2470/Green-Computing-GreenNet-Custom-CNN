"""Native CPU/GPU benchmark and diagnostic-only subnormal investigations."""
import time, hashlib, threading, subprocess, sys, os, copy
from pathlib import Path
import numpy as np
import torch
import psutil
from torch import nn
from .core import write,read,now,sha,jobdir,record,loader,partitions,energy
from .models import shape,parameter_count
from .engine import load_model,evaluate,quantization_scope

def input_tensor(ds):
    return torch.randn((1,*shape(ds)),generator=torch.Generator().manual_seed(2026),dtype=torch.float32).contiguous()
def sync(device):
    if str(device).startswith('cuda'):torch.cuda.synchronize(device)
def timings(m,x,cfg):
    dev=x.device;times=[];m.eval()
    with quantization_scope(getattr(m,'_greennet_quantized',False)),torch.inference_mode():
        for _ in range(cfg['warmups']):m(x)
        sync(dev)
        for _ in range(cfg['timed_repetitions']):
            start=time.perf_counter_ns();m(x);sync(dev);times.append((time.perf_counter_ns()-start)/1e6)
    return times
def summary(a):
    a=np.asarray(a,dtype=float);return dict(mean_ms=float(a.mean()),sample_sd_ms=float(a.std(ddof=1)) if len(a)>1 else None,median_ms=float(np.median(a)),p95_ms=float(np.percentile(a,95)),p99_ms=float(np.percentile(a,99)),n=len(a))
def subnormal(t):
    if not isinstance(t,torch.Tensor) or t.dtype not in (torch.float16,torch.float32,torch.float64,torch.bfloat16):return None
    # Inspect raw IEEE bits, not a floating comparison affected by FTZ/DAZ.
    dtype={torch.float16:torch.int16,torch.bfloat16:torch.int16,torch.float32:torch.int32,torch.float64:torch.int64}[t.dtype];bits=t.detach().cpu().contiguous().reshape(-1).view(dtype).numpy();unsigned=bits.view({torch.int16:np.uint16,torch.int32:np.uint32,torch.int64:np.uint64}[dtype]);mant={torch.float16:10,torch.bfloat16:7,torch.float32:23,torch.float64:52}[t.dtype];exp={torch.float16:5,torch.bfloat16:8,torch.float32:8,torch.float64:11}[t.dtype];low=(1<<mant)-1;count=np.count_nonzero(((unsigned>>mant)&((1<<exp)-1)==0)&((unsigned&low)!=0));return {'count':int(count),'elements':int(t.numel()),'dtype':str(t.dtype)}
def leaves(x):
    if isinstance(x,torch.Tensor):yield x
    elif isinstance(x,(tuple,list)):
        for v in x:yield from leaves(v)
    elif isinstance(x,dict):
        for v in x.values():yield from leaves(v)
def layer_diagnostics(m,x):
    rows={};hooks=[];starts={}
    def pre(n):return lambda *args:starts.update({n:time.perf_counter_ns()})
    def post(n):
        def f(_m,_i,o):
            tensors=list(leaves(o));r=rows.setdefault(n,{'timings_ms':[],'activation_subnormals':[],'largest_output_bytes':0});r['timings_ms'].append((time.perf_counter_ns()-starts[n])/1e6);r['activation_subnormals'] += [a for t in tensors if (a:=subnormal(t)) is not None];r['largest_output_bytes']=max([r['largest_output_bytes']]+[t.numel()*t.element_size() for t in tensors])
        return f
    for n,l in m.named_modules():
        if n and not list(l.children()):hooks.extend([l.register_forward_pre_hook(pre(n)),l.register_forward_hook(post(n))])
    try:
        with quantization_scope(getattr(m,'_greennet_quantized',False)),torch.inference_mode():m(x)
    finally:
        for h in hooks:h.remove()
    return rows

def complexity(m,j):
    # Preserve legacy ptflops pytorch-backend convention; also report conv/linear MACs as distinct metric.
    out={'parameter_count':parameter_count(m),'gmacs':None,'gmac_status':'UNVERIFIED','conv_linear_gmacs':None}
    try:
        from ptflops import get_model_complexity_info
        a,_=get_model_complexity_info(m.cpu().eval(),shape(j['dataset']),as_strings=False,print_per_layer_stat=False,verbose=False,backend='pytorch');out.update(gmacs=float(a)/1e9,gmac_status='ESTIMATED_PTFlops_pytorch')
    except Exception as e:out['gmac_error']=str(e)
    total=[0];hs=[]
    def f(l,inp,o):
        if isinstance(l,nn.Conv2d):total[0]+=o.numel()*(l.in_channels//l.groups)*l.kernel_size[0]*l.kernel_size[1]
        else:total[0]+=o.numel()*l.in_features
    for l in m.modules():
        if isinstance(l,(nn.Conv2d,nn.Linear)):hs.append(l.register_forward_hook(f))
    try:
        with torch.inference_mode():m(input_tensor(j['dataset']))
        out['conv_linear_gmacs']=total[0]/1e9
    finally:
        for h in hs:h.remove()
    return out

def memory_worker(root,j,plan,cfg,parts):
    p=jobdir(root,j);proc=psutil.Process();base=proc.memory_info().rss;sample=[];stop=threading.Event()
    def poll():
        while not stop.is_set():sample.append(proc.memory_info().rss);stop.wait(.005)
    t=threading.Thread(target=poll,daemon=True);t.start()
    try:
        m=load_model(root,j,plan,cfg,parts[2]);loaded=proc.memory_info().rss;setup_peak=max([base,loaded]+sample);sample.clear();x=input_tensor(j['dataset']);timings(m,x,cfg);sample.append(proc.memory_info().rss);peak=max([loaded]+sample);stop.set();t.join();layers=layer_diagnostics(m,x);largest=max([0]+[a['largest_output_bytes'] for a in layers.values()])
    finally:stop.set();t.join()
    return dict(timestamp=now(),job_id=j['id'],baseline_rss_bytes=base,post_load_rss_bytes=loaded,setup_sampled_peak_rss_bytes=setup_peak,inference_sampled_peak_rss_bytes=peak,inference_rss_increase_bytes=max(0,peak-loaded),baseline_to_peak_increase_bytes=max(0,peak-base),largest_leaf_output_bytes=largest,largest_leaf_output_kib=largest/1024,isolated_process=True,sampling_interval_ms=5,notes='Sampled process RSS includes Python, dataset and native runtime; largest leaf output is not peak live activation or MCU SRAM.')

def diagnose(root,j,plan,cfg,parts):
    p=jobdir(root,j)/'latency_diagnostics.json'
    if p.exists():return read(p)
    m=load_model(root,j,plan,cfg,parts[2]);x=input_tensor(j['dataset']);dl=loader(parts[1],cfg);stats={'parameters':{n:subnormal(t) for n,t in m.named_parameters()},'buffers':{n:subnormal(t) for n,t in m.named_buffers()}};records=[];preds={};logits={};original_backend=torch.backends.mkldnn.enabled
    try:
        for backend in (original_backend,not original_backend):
            torch.backends.mkldnn.enabled=backend
            for flush in (False,True):
                supported=torch.set_flush_denormal(flush);r={'mkldnn_enabled':backend,'flush_denormal':flush,'flush_supported':supported}
                if not supported:r['status']='UNSUPPORTED';records.append(r);continue
                try:
                    r['rounds_ms']=[timings(m,x,cfg) for _ in range(cfg['profile_rounds'])];r['summary']=summary(np.ravel(r['rounds_ms']));r['layer_diagnostics']=layer_diagnostics(m,x);val,z,y,ids=evaluate(m,dl,'cpu',arrays=True);r['validation_accuracy']=val['accuracy'];key=str((backend,flush));preds[key]=z.argmax(1);logits[key]=z;r['status']='COMPLETED'
                except Exception as e:r.update(status='FAILED',error=str(e))
                records.append(r)
        comparisons=[]
        for backend in (original_backend,not original_backend):
            a,b=str((backend,False)),str((backend,True))
            if a in preds and b in preds:comparisons.append(dict(mkldnn_enabled=backend,prediction_disagreement=int(np.sum(preds[a]!=preds[b])),max_abs_logit_difference=float(np.max(np.abs(logits[a]-logits[b])))))
    finally:torch.backends.mkldnn.enabled=original_backend;torch.set_flush_denormal(cfg['flush_denormal'])
    r=dict(schema_version=1,job_id=j['id'],timestamp=now(),checkpoint=record(root,j)['artifact'],input_sha256=hashlib.sha256(x.numpy().tobytes()).hexdigest(),input_shape=list(x.shape),input_values=x.tolist(),bitwise_subnormal_counts=stats,conditions=records,validation_comparisons=comparisons,interpretation='Diagnostic only; do not choose final timing condition based on favorable scores. Hooks add overhead. Identical synthetic input for identical shape.');write(p,r);return r

def inference_energy(root,j,m,x,cfg,device):
    seconds=cfg.get('inference_energy_seconds',0)
    if seconds<3*cfg['energy_sampling_seconds'] or not cfg['measure_energy']:return None
    p=jobdir(root,j)/f'inference_energy_{str(device).replace(":","_")}.json'
    if p.exists():return read(p)
    m=m.to(device).eval();x=x.to(device);count=0
    with energy(root,j,'inference_energy_'+str(device),cfg,minimum_seconds=seconds) as er:
        ts=time.perf_counter()
        with quantization_scope(getattr(m,'_greennet_quantized',False)),torch.inference_mode():
            while time.perf_counter()-ts<seconds:
                m(x);sync(device);count+=1
        er['images']=count;er['device']=str(device);er['input_shape']=list(x.shape)
    rr=read(jobdir(root,j)/'energy'/f"{er['event_id']}.json");result=dict(event=rr,images=count,co2_kg_per_image=rr['co2_kg']/count if rr['co2_kg'] is not None else None,energy_kwh_per_image=rr['energy_kwh']/count if rr['energy_kwh'] is not None else None,scope='Host-machine repeated fixed-input loop; not an isolated device or MCU power measurement');write(p,result);m.cpu();return result

def profile_group(root,jobs,plan,cfg,parts_by_ds,config_path):
    # Interleave complete benchmark rounds across models of each dataset; no test input involved.
    for ds in sorted({j['dataset'] for j in jobs}):
        js=[j for j in jobs if j['dataset']==ds];parts=parts_by_ds(ds);x=input_tensor(ds);inp_sha=hashlib.sha256(x.numpy().tobytes()).hexdigest();group_hash=hashlib.sha256('|'.join(j['id']+record(root,j)['artifact']['sha256'] for j in js).encode()).hexdigest();pending=[j for j in js if not (jobdir(root,j)/'profiling.json').exists()]
        if not pending:continue
        # Load only one model at a time for GPU peak allocation; CPU models are reconstructed per round.
        for round_no in range(cfg['profile_rounds']):
            ordered=js[round_no%len(js):]+js[:round_no%len(js)]
            if round_no%2:ordered=list(reversed(ordered))
            for position,j in enumerate(ordered):
                if j not in pending:continue
                p=jobdir(root,j);rp=p/'profile_rounds'/f'{round_no:03d}.json'
                if rp.exists():
                    if read(rp)['group_hash']!=group_hash:raise RuntimeError('Profiling group changed; start fresh project')
                    continue
                m=load_model(root,j,plan,cfg,parts[2]);cpu_times=timings(m,x,cfg);gpu_times=None;gpu_mem=None
                if j['kind'] not in ('dynamic','static') and cfg['device'].startswith('cuda'):
                    dev=torch.device(cfg['device']);torch.cuda.empty_cache();baseline=torch.cuda.memory_allocated(dev);torch.cuda.reset_peak_memory_stats(dev);m=m.to(dev);xx=x.to(dev);gpu_times=timings(m,xx,cfg);gpu_mem=dict(baseline_allocated_bytes=baseline,peak_allocated_bytes=torch.cuda.max_memory_allocated(dev),peak_reserved_bytes=torch.cuda.max_memory_reserved(dev));m=m.cpu();del xx;torch.cuda.empty_cache()
                write(rp,dict(timestamp=now(),round=round_no,position=position,group_hash=group_hash,cpu_ms=cpu_times,gpu_ms=gpu_times,gpu_memory=gpu_mem));del m
        for j in pending:
            p=jobdir(root,j);m=load_model(root,j,plan,cfg,parts[2]);rr=[read(p/'profile_rounds'/f'{i:03d}.json') for i in range(cfg['profile_rounds'])];r=record(root,j);metrics=(r.get('complexity') or complexity(m,j)) if j['kind'] not in ('dynamic','static') else {'parameter_count':None,'gmacs':None,'conv_linear_gmacs':None,'gmac_status':'NOT_APPLICABLE_QUANTIZED'}
            if j['kind'] in ('dynamic','static'):
                parent=plan[j['parent']];refm=load_model(root,parent,plan,cfg);refc=complexity(refm,parent);metrics.update(fp32_reference_complexity=refc);del refm
            # state-dict-only bytes; excludes optimizer, metadata and Python object serialization.
            import io
            buffer=io.BytesIO();torch.save(m.state_dict(),buffer);size=len(buffer.getvalue());del buffer
            ie={}
            if j.get('benchmark') or j['kind']=='kd':
                ie['cpu']=inference_energy(root,j,m,x,cfg,'cpu')
                if j['kind'] not in ('dynamic','static') and cfg['device'].startswith('cuda'):ie['gpu']=inference_energy(root,j,m,x,cfg,cfg['device'])
            del m
            memory=None;mp=p/'memory.json'
            if not mp.exists():
                run=subprocess.run([sys.executable,'-m','greennet.run','--config',str(config_path),'memory','--job',j['id']],capture_output=True,text=True)
                if run.returncode:write(p/'memory_failure.json',dict(timestamp=now(),error=run.stderr[-5000:]))
            if mp.exists():memory=read(mp)
            gpu=[v for x0 in rr for v in (x0['gpu_ms'] or [])];out=dict(schema_version=1,job_id=j['id'],timestamp=now(),checkpoint=r['artifact'],input_sha256=inp_sha,input_shape=list(x.shape),input_values=x.tolist(),dtype='float32',layout='contiguous NCHW',threads=cfg['cpu_threads'],interop_threads=cfg['cpu_interop_threads'],flush_denormal_requested=cfg['flush_denormal'],mkldnn=torch.backends.mkldnn.enabled,quant_backend=cfg['quant_backend'],warmups=cfg['warmups'],repetitions=cfg['timed_repetitions'],rounds=rr,cpu=summary([v for z in rr for v in z['cpu_ms']]),gpu=summary(gpu) if gpu else None,gpu_memory=[z['gpu_memory'] for z in rr],serialized_state_bytes=size,serialized_mb=size/1e6,serialized_mib=size/2**20,storage_screen_1mib=size<=2**20,memory=memory,complexity=metrics,inference_energy=ie,energy_status='Timing pass intentionally uninstrumented; separate repeated-inference energy events when available',system_load=os.getloadavg() if hasattr(os,'getloadavg') else None)
            write(p/'profiling.json',out)
