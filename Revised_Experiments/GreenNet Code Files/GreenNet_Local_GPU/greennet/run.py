"""CLI for a local notebook or VS Code terminal; one process writes at a time."""
import os
# Set before importing torch, for strict CUDA deterministic matrix multiplication.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse, contextlib, json, subprocess, sys, traceback, shutil, uuid
from pathlib import Path
from .core import *
from .engine import execute
from .final_eval import freeze,verify_frozen,final_test
from .profiling import profile_group,diagnose,memory_worker
from .analysis import analyze

@contextlib.contextmanager
def lock(root):
    p=root/'writer.lock';root.mkdir(parents=True,exist_ok=True)
    try:fd=os.open(p,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError(f'Existing writer lock {p}. Verify previous runner is stopped before removing a stale lock.')
    try:
        os.write(fd,f'pid={os.getpid()} utc={now()}'.encode());os.close(fd);yield
    finally:p.unlink(missing_ok=True)

def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--config',default='config.json');ap.add_argument('command',choices=['plan','check','smoke','prepare','fit','diagnose','freeze','profile','test','analyze','status','all','memory']);ap.add_argument('--cohort');ap.add_argument('--kind');ap.add_argument('--dataset',choices=DATASETS);ap.add_argument('--model',choices=MODELS);ap.add_argument('--seed',type=int);ap.add_argument('--job');ap.add_argument('--allow-failed-compression',action='store_true');ap.add_argument('--retry-failed',action='store_true');ap.add_argument('--continue-on-failure',action='store_true');ap.add_argument('--acknowledge-pruning-warnings',action='store_true');args=ap.parse_args(argv)
    cfg_path=Path(args.config).resolve();cfg=read(cfg_path);assert cfg['schema_version']==1
    if cfg.get('energy_boundary') not in ('combined_epoch','separate_train_validation'):raise RuntimeError('Invalid energy boundary')
    if cfg['precision']!='fp32':raise RuntimeError('This implementation supports FP32 training only; do not silently switch to AMP.')
    if cfg['reference_seed'] not in cfg['seeds'] or len(set(cfg['seeds']))!=len(cfg['seeds']) or len(cfg['seeds'])<5:raise RuntimeError('At least five unique seeds including reference_seed required.')
    if cfg['profile_rounds']<2 or cfg['warmups']<10 or cfg['timed_repetitions']<100:raise RuntimeError('Profiling budget below protocol minimum.')
    cfg['data_dir']=str((cfg_path.parent/cfg['data_dir']).resolve());cfg['results_dir']=str((cfg_path.parent/cfg['results_dir']).resolve());root=Path(cfg['results_dir']);jobs=make_plan(cfg);plan={j['id']:j for j in jobs}
    if args.command=='plan':
        from collections import Counter
        print('Total jobs:',len(jobs));print(json.dumps(dict(Counter(j['kind'] for j in jobs)),indent=2));print(json.dumps(dict(Counter(j['cohort'] for j in jobs)),indent=2));return
    if args.command=='check':
        e=env();print(json.dumps(e,indent=2));missing=[p for p in ('torch-pruning','ptflops','codecarbon','jsonschema','ipykernel') if e['versions'].get(p) is None]
        if missing:raise RuntimeError('Missing dependencies: '+', '.join(missing))
        if cfg['device'].startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('CUDA unavailable: install compatible NVIDIA PyTorch wheel/driver, no silent CPU fallback.')
        if cfg['device'].startswith('cuda'):
            dev=torch.device(cfg['device']);a=torch.randn(16,16,device=dev);(a@a).sum().item();torch.cuda.synchronize(dev)
        configure(cfg);print('Environment check passed. GPU-specific full training remains unverified.');return
    if args.command=='smoke':
        configure(cfg)
        missing=[p for p in ('torch-pruning','ptflops','codecarbon','jsonschema','ipykernel') if env()['versions'].get(p) is None]
        if missing:raise RuntimeError('Missing dependencies: '+', '.join(missing))
        from .smoke import smoke
        with lock(root):
            _,pid=prepare_project(cfg,root);result=smoke(cfg,strict=True);write(root/'preflight.json',dict(schema_version=1,protocol_id=pid,timestamp=now(),status='PASS',**result))
        return
    configure(cfg)
    if cfg['device'].startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Configured CUDA device unavailable; no silent CPU fallback.')
    jobs,protocol=prepare_project(cfg,root);plan={j['id']:j for j in jobs};cache={}
    def parts(ds):
        if ds not in cache:cache[ds]=partitions(ds,cfg,root)
        return cache[ds]
    def filt(j):return all(getattr(args,k) is None or j[k if k!='job' else 'id']==getattr(args,k) for k in ('cohort','kind','dataset','model','seed','job'))
    if args.command=='memory':
        j=plan[args.job];verify_frozen(root,protocol);write(jobdir(root,j)/'memory.json',memory_worker(root,j,plan,cfg,parts(j['dataset'])));return
    if args.command=='status':
        from collections import Counter
        state=[dict(job=j,status=read(jobdir(root,j)/'result.json')['status'] if (jobdir(root,j)/'result.json').exists() else 'PENDING') for j in jobs];print(dict(Counter(r['status'] for r in state)));print('Frozen:',(root/'freeze.json').exists());write(root/'progress.json',dict(timestamp=now(),jobs=state));return
    def do_fit():
        if (root/'freeze.json').exists():raise RuntimeError('Project is frozen: fitting prohibited. New protocol/results directory required to change models.')
        pf=root/'preflight.json'
        if not pf.exists() or read(pf).get('protocol_id')!=protocol or read(pf).get('status')!='PASS':raise RuntimeError('Run the local smoke stage and pass all required checks before fitting.')
        selection=[j for j in jobs if filt(j)];
        if not selection:raise RuntimeError('No jobs match filters')
        def jobrun(j):
            p=jobdir(root,j);rp=p/'result.json';prev=read(rp) if rp.exists() else None
            if prev and prev.get('status')=='COMPLETED':return execute(root,j,plan,cfg,protocol,parts(j['dataset']))
            if prev and prev.get('status')=='FAILED' and not args.retry_failed:
                if args.continue_on_failure:return prev
                raise RuntimeError('Previously failed job '+j['id']+'; inspect error and explicitly retry.')
            for dep in ('parent','teacher'):
                if dep in j:jobrun(plan[j[dep]])
            try:return execute(root,j,plan,cfg,protocol,parts(j['dataset']))
            except BaseException as e:
                status='INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'FAILED';old=read(rp) if rp.exists() else {};new=dict(old,schema_version=1,experiment=j,protocol_id=protocol,status=status,verification_status='FAILED' if status=='FAILED' else 'UNVERIFIED',ended_at=now(),error=str(e),traceback=traceback.format_exc());write(p/f'failure_{uuid.uuid4().hex}.json',new);write(rp,new);print(status,j['id'],str(e),flush=True)
                if torch.cuda.is_available():torch.cuda.empty_cache()
                if status=='INTERRUPTED' or not args.continue_on_failure:raise
                return new
        for j in selection:
            jobrun(j)
            counts={};summ=[]
            for x in jobs:
                q=jobdir(root,x)/'result.json';r=read(q) if q.exists() else {'status':'PENDING'};st=r['status'];counts[st]=counts.get(st,0)+1;summ.append(dict(job_id=x['id'],status=st,verification_status=r.get('verification_status'),record_path=str(q) if q.exists() else None))
            write(root/'progress.json',dict(schema_version=1,timestamp=now(),protocol_id=protocol,counts=counts,jobs=summ))
    def do_diag():
        for j in jobs:
            if j.get('benchmark') and j['kind']=='train' and j['model'] in ('MobileNetV2','EfficientNet-B0') and filt(j):
                print('DIAGNOSTIC',j['id'],flush=True);diagnose(root,j,plan,cfg,parts(j['dataset']))
    with lock(root):
        if not (root/'environment.lock.txt').exists():
            txt=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True);(root/'environment.lock.txt').write_text(txt,encoding='utf8')
        if args.command=='all' and not (root/'freeze.json').exists() and not (root/'preflight.json').exists():
            missing=[p for p in ('torch-pruning','ptflops','codecarbon','jsonschema','ipykernel') if env()['versions'].get(p) is None]
            if missing:raise RuntimeError('Missing dependencies: '+', '.join(missing))
            from .smoke import smoke
            result=smoke(cfg,strict=True);write(root/'preflight.json',dict(schema_version=1,protocol_id=protocol,timestamp=now(),status='PASS',**result))
        if args.command in ('prepare','all'):
            for ds in DATASETS:parts(ds);print('Prepared training/validation/calibration only:',ds)
        if args.command in ('fit','all'):
            if not (root/'freeze.json').exists() or args.command=='fit':do_fit()
        if args.command in ('diagnose','all'):do_diag()
        if args.command in ('freeze','all'):
            f=freeze(root,jobs,protocol,args.allow_failed_compression,args.acknowledge_pruning_warnings);print('Frozen:',len(f['selected']),'selected checkpoints; KD winners:',f['kd_winners'])
        if args.command in ('profile','all'):
            f=verify_frozen(root,protocol);profile_group(root,[j for j in jobs if j['id'] in f['selected']],plan,cfg,parts,cfg_path)
        if args.command in ('test','all'):
            if args.command=='all' or not any(getattr(args,k) is not None for k in ('cohort','kind','dataset','model','seed','job')):final_test(root,jobs,plan,cfg,protocol,parts)
            else:final_test(root,[j for j in jobs if filt(j)],plan,cfg,protocol,parts)
        if args.command in ('analyze','all'):analyze(root,jobs,plan,cfg,protocol)

if __name__=='__main__':main()
