"""Atomic JSON/torch records, manifest, data partitions, environment, energy ledger."""
import os, sys, json, hashlib, platform, random, uuid, math, time, copy, contextlib, importlib.metadata as md
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
from .models import MODELS, CORE, shape, build, parameter_count

DATASETS=['MNIST','Fashion-MNIST','CIFAR-10']
def now(): return datetime.now(timezone.utc).isoformat()
def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False)
def digest(x): return hashlib.sha256(canonical(x).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x): return None
    if isinstance(x,Path): return str(x)
    return x
def validate_record(path,obj):
    p=Path(path);name={'result.json':'experiment-result-v1.json','final_test.json':'final-test-v1.json','overall_results.json':'overall-results-v1.json'}.get(p.name)
    if p.parent.name=='energy':name='energy-event-v1.json'
    if p.parent.name=='checkpoints' and p.name.startswith('epoch_') and p.suffix=='.json':name='epoch-checkpoint-v1.json'
    if name:
        from jsonschema import Draft202012Validator
        schema=json.loads((Path(__file__).parent.parent/'schemas'/name).read_text());Draft202012Validator(schema).validate(obj)
def write(path,obj):
    obj=clean(obj);validate_record(path,obj)
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    with open(tmp,'w',encoding='utf8') as f:
        json.dump(clean(obj),f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    os.replace(tmp,p)
def read(path): return json.loads(Path(path).read_text(encoding='utf8'))
def save(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+uuid.uuid4().hex+'.tmp')
    with open(tmp,'wb') as f: torch.save(obj,f); f.flush();os.fsync(f.fileno())
    os.replace(tmp,p); return {'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size}
def checked_load(ref):
    if sha(ref['path'])!=ref['sha256']: raise RuntimeError('Checkpoint checksum mismatch '+ref['path'])
    # Full Python pickle is used for local, internally generated optimizer/RNG/structured topology only.
    return torch.load(ref['path'],map_location='cpu',weights_only=False)
def seed_all(s,det=True):
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
    torch.use_deterministic_algorithms(det)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=det
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
def rng_state():return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
def restore_rng(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'])
    if r['cuda']:torch.cuda.set_rng_state_all(r['cuda'])
def env():
    import torchvision, psutil, subprocess
    versions={}
    for pkg in ('torch','torchvision','torch-pruning','codecarbon','ptflops','numpy','scipy','scikit-learn','pandas','matplotlib','psutil','jsonschema','ipykernel'):
        try:versions[pkg]=md.version(pkg)
        except md.PackageNotFoundError:versions[pkg]=None
    try: driver=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True,timeout=10).strip()
    except Exception:driver=None
    try: affinity=psutil.Process().cpu_affinity()
    except Exception: affinity=None
    cpu_model=platform.processor()
    if Path('/proc/cpuinfo').exists():
        cpu_model=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),cpu_model)
    return {'python':sys.version,'platform':platform.platform(),'machine':platform.machine(),'cpu':cpu_model,'physical_cores':psutil.cpu_count(logical=False),'logical_cores':psutil.cpu_count(),'affinity':affinity,'ram_bytes':psutil.virtual_memory().total,'versions':versions,'cuda_build':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'gpu':[{'name':torch.cuda.get_device_name(i),'memory_bytes':torch.cuda.get_device_properties(i).total_memory,'capability':torch.cuda.get_device_capability(i)} for i in range(torch.cuda.device_count())],'nvidia_smi':driver,'quant_engines':list(torch.backends.quantized.supported_engines),'mkldnn':torch.backends.mkldnn.enabled,'torch_config':torch.__config__.show()}

def configure(cfg):
    torch.use_deterministic_algorithms(cfg['deterministic'])
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=cfg['deterministic']
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(cfg['cpu_threads'])
    if torch.get_num_interop_threads()!=cfg['cpu_interop_threads']:torch.set_num_interop_threads(cfg['cpu_interop_threads'])
    if cfg['quant_backend'] not in torch.backends.quantized.supported_engines:raise RuntimeError('Configured quantization backend unsupported; choose before running, use new result directory.')
    torch.backends.quantized.engine=cfg['quant_backend']
    supported=torch.set_flush_denormal(cfg['flush_denormal'])
    return {'flush_requested':cfg['flush_denormal'],'flush_supported':supported}

def make_plan(cfg):
    jobs=[]; refs={}
    def add(ds,model,seed,cohort,kind='train',**kw):
        j=dict(dataset=ds,model=model,seed=seed,cohort=cohort,kind=kind,init='scratch' if model in MODELS[:2] else 'imagenet_v1',**{})
        j.update(kw);j['id']=f"{cohort}__{ds}__{model}__s{seed}__{kind}"+(f"__r{j['ratio']:.2f}" if 'ratio' in j else '')+(f"__T{j['temperature']}__a{j['alpha']}" if 'temperature' in j else '')+(f"__{j['init']}" if cohort=='init_control' else '')
        jobs.append(j);return j['id']
    for d in DATASETS:
        for m in MODELS:
            for s in (cfg['seeds'] if m in CORE else [cfg['reference_seed']]):
                j=add(d,m,s,'reference',recipe='reference',benchmark=s==cfg['reference_seed'],primary_seed=m in CORE)
                if s==cfg['reference_seed']:refs[d,m]=j
    for d in DATASETS[:2]:
        for m in CORE:
            for s in cfg['seeds']:add(d,m,s,'gray_control',recipe='matched_gray')
    for s in cfg['seeds']:
        add('CIFAR-10','GreenNet',s,'capacity_control',recipe='matched_cifar')
        add('CIFAR-10','TinyML-ResNet8',s,'capacity_control',recipe='matched_cifar',width=24)
        for init in ('scratch','imagenet_v1'):add('CIFAR-10','MobileNetV2',s,'init_control',recipe='matched_cifar',init=init)
    for d in DATASETS:
        for T in cfg['kd_temperatures']:
            for a in cfg['kd_alphas']:add(d,'GreenNet',cfg['reference_seed'],'kd_grid','kd',recipe='kd',temperature=T,alpha=a,teacher=refs[d,'MobileNetV2'])
        for m in MODELS:
            for k in ('unstructured','structured'):
                for r in cfg['pruning_ratios']:add(d,m,cfg['reference_seed'],'pruning_grid',k,recipe='recovery',ratio=r,parent=refs[d,m],benchmark=m in CORE and r==cfg['primary_pruning_ratio'])
            if m in CORE:
                for k in ('dynamic','static'):add(d,m,cfg['reference_seed'],'quantization',k,recipe='conversion',parent=refs[d,m],benchmark=True)
    assert len({j['id'] for j in jobs})==len(jobs)
    return jobs

class Cutout:
    def __call__(self,x):
        h,w=x.shape[-2:]; y=random.randrange(h);z=random.randrange(w);x=x.clone();x[:,max(0,y-8):min(h,y+8),max(0,z-8):min(w,z+8)]=0;return x

def transform(ds,train):
    norm={'MNIST':((.1307,),(.3081,)),'Fashion-MNIST':((.2860,),(.3530,)),'CIFAR-10':((.4914,.4822,.4465),(.2023,.1994,.2010))}[ds]
    seq=[]
    if train and ds=='Fashion-MNIST':seq+=[transforms.RandomHorizontalFlip()]
    if train and ds=='CIFAR-10':seq+=[transforms.RandomCrop(32,padding=4),transforms.RandomHorizontalFlip(),transforms.ColorJitter(.1,.1,.1)]
    seq += [transforms.ToTensor(),transforms.Normalize(*norm)]
    if train and ds=='CIFAR-10':seq.append(Cutout())
    return transforms.Compose(seq)

def raw(ds,cfg,train=True,augment=False):
    cls={'MNIST':datasets.MNIST,'Fashion-MNIST':datasets.FashionMNIST,'CIFAR-10':datasets.CIFAR10}[ds]
    return cls(root=cfg['data_dir'],train=train,download=True,transform=transform(ds,augment))
def stratified(y,seed):
    y=np.asarray(y);g=np.random.default_rng(seed);v=np.sort(np.concatenate([g.permutation(np.flatnonzero(y==k))[:500] for k in range(10)]));t=np.setdiff1d(np.arange(len(y)),v)
    assert len(v)==5000 and len(t)==len(y)-5000 and len(np.intersect1d(t,v))==0 and np.all(np.bincount(y[v],minlength=10)==500)
    return t,v
class Tagged(Dataset):
    def __init__(self,base,indices,role):self.base=base;self.indices=np.asarray(indices);self.role=role
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):
        k=int(self.indices[i]);x,y=self.base[k];return x,int(y),k

def partitions(ds,cfg,root):
    b=raw(ds,cfg);y=np.asarray(b.targets);t,v=stratified(y,cfg['partition_seed']); data=np.asarray(b.data)
    expected=50000 if ds=='CIFAR-10' else 60000
    assert len(y)==expected
    record={'dataset':ds,'partition_seed':cfg['partition_seed'],'train_indices':t.tolist(),'validation_indices':v.tolist(),'train_count':len(t),'validation_count':len(v),'official_test_expected_count':10000,'train_class_counts':np.bincount(y[t],minlength=10).tolist(),'validation_class_counts':np.bincount(y[v],minlength=10).tolist(),'train_data_sha256':hashlib.sha256(data.tobytes()).hexdigest(),'train_labels_sha256':hashlib.sha256(y.astype('<i8').tobytes()).hexdigest(),'validation_sha256':hashlib.sha256(v.astype('<i8').tobytes()).hexdigest(),'train_sha256':hashlib.sha256(t.astype('<i8').tobytes()).hexdigest()}
    p=root/'splits'/f'{ds}.json'
    if p.exists() and read(p)!=record:raise RuntimeError('Dataset or split changed')
    write(p,record);return Tagged(raw(ds,cfg,augment=True),t,'train'),Tagged(b,v,'validation'),Tagged(b,t,'calibration'),record

def worker_seed(_):
    s=torch.initial_seed()%2**32;random.seed(s);np.random.seed(s)
def loader(data,cfg,batch=None,shuffle=False,seed=0):
    return DataLoader(data,batch_size=batch or cfg['eval_batch_size'],shuffle=shuffle,num_workers=cfg['workers'],pin_memory=cfg['device'].startswith('cuda'),generator=torch.Generator().manual_seed(seed),worker_init_fn=worker_seed)
def jobdir(root,j):return root/'jobs'/j['id']
def record(root,j):return read(jobdir(root,j)/'result.json')
def sum_energy(rows):
    if not rows:return None
    values=[r.get('co2_kg') for r in rows]
    return sum(values) if all(v is not None for v in values) else None
@contextlib.contextmanager
def energy(root,j,stage, cfg, **extra):
    """Non-overlapping events; failures and short events never masquerade as zero."""
    if torch.cuda.is_available():torch.cuda.synchronize()
    key=uuid.uuid4().hex;p=jobdir(root,j)/'energy'/f'{key}.json';start=time.perf_counter();row=dict(schema_version=1,experiment_id=j['id'],event_id=key,stage=stage,started_at=now(),status='RUNNING',sampling_seconds=cfg['energy_sampling_seconds'],**extra);write(p,row);tracker=None;err=None
    if cfg['measure_energy']:
        try:
            from codecarbon import EmissionsTracker, OfflineEmissionsTracker
            cls=OfflineEmissionsTracker if cfg.get('country_iso_code') else EmissionsTracker
            opts={'country_iso_code':cfg['country_iso_code']} if cfg.get('country_iso_code') else {}
            tracker=cls(project_name=j['id']+'_'+stage,measure_power_secs=cfg['energy_sampling_seconds'],save_to_file=False,log_level='error',tracking_mode='machine',**opts);tracker.start()
        except Exception as e:err=str(e);tracker=None
    try:
        yield row
        row['status']='COMPLETED'
    except BaseException:
        row['status']='INTERRUPTED';raise
    finally:
        if torch.cuda.is_available():torch.cuda.synchronize()
        elapsed=time.perf_counter()-start;kg=None;data={}
        if tracker:
            try:
                kg=tracker.stop();d=getattr(tracker,'final_emissions_data',None)
                if d is not None:
                    for k in ('energy_consumed','cpu_energy','gpu_energy','ram_energy','cpu_power','gpu_power','ram_power','emissions_rate','country_name','country_iso_code','region','duration','tracking_mode'):
                        data[k]=getattr(d,k,None)
            except Exception as e:err=str(e);kg=None
        valid=kg is not None and math.isfinite(float(kg)) and float(kg)>0 and elapsed>=cfg['energy_sampling_seconds']
        row.update(ended_at=now(),duration_s=elapsed,co2_kg=float(kg) if valid else None,energy_kwh=data.get('energy_consumed') if valid else None,raw_codecarbon_estimate_kg=kg,monitor_data=data,measurement_status='ESTIMATED' if valid else 'UNRESOLVED',error=err or (None if valid else 'disabled, below sampling interval, missing or nonpositive estimate'))
        write(p,row)

def prepare_project(cfg,root):
    root.mkdir(parents=True,exist_ok=True); e=env(); code={str(p.relative_to(Path(__file__).parent.parent)):sha(p) for p in sorted(list(Path(__file__).parent.glob('*.py'))+list((Path(__file__).parent.parent/'schemas').glob('*.json')))};settings={k:v for k,v in cfg.items() if k not in ('results_dir','data_dir')}; spec={'settings':settings,'environment':e,'code_sha256':code}; ident=digest(spec);p=root/'project.json'
    if p.exists() and read(p)['protocol_id']!=ident:raise RuntimeError('Configuration/environment/code changed. Use a new results_dir, not mixed results.')
    if not p.exists():write(p,dict(schema_version=1,protocol_id=ident,created_at=now(),**spec))
    jobs=make_plan(cfg);write(root/'experiment_plan.json',jobs);return jobs,ident
