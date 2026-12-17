"""Additional resource, timing, radar and qualitative validation Grad-CAM figures."""
import numpy as np
import torch
from .core import read,write,partitions,jobdir,DATASETS
from .engine import load_model

def cam(m,x):
    activations=[];gradients=[]
    def hook(_m,_i,o):
        activations.append(o.detach().clone());o.register_hook(lambda g:gradients.append(g.detach().clone()))
    h=m.stage4.dsblock.pw.register_forward_hook(hook)
    try:
        m.eval();m.zero_grad(set_to_none=True)
        with torch.enable_grad():
            z=m(x);cls=int(z.argmax(1).item());z[0,cls].backward()
        a=activations[-1];g=gradients[-1];v=torch.relu((a*g.mean((2,3),keepdim=True)).sum(1,keepdim=True));v=torch.nn.functional.interpolate(v,size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0];v=v-v.min();v=v/v.max() if v.max()>0 else v
        return cls,v.detach().cpu().numpy()
    finally:h.remove();m.zero_grad(set_to_none=True)

def additional_visuals(root,bench,rows,plan,cfg,registry):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    out=root/'publication'/'figures';out.mkdir(parents=True,exist_ok=True);issues=[]
    def save(name):plt.tight_layout();plt.savefig(out/f'{name}.pdf',bbox_inches='tight');plt.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight');plt.close()
    orig=[r for r in bench if r['kind']=='train'];ratios=[];diagnostic=[]
    for d in DATASETS:
        rr=[r for r in orig if r['dataset']==d];gn=next((r for r in rr if r['model']=='GreenNet'),None);mv=next((r for r in rr if r['model']=='MobileNetV2'),None)
        if gn and mv and gn['green_score'] and mv['green_score']:ratios.append({'dataset':d,'ratio':gn['green_score']/mv['green_score'],'greennet_job':gn['job_id'],'baseline_job':mv['job_id']})
        valid=[r for r in rr if all(r.get(k) is not None and r[k]>0 for k in ('accuracy','training_co2_kg','size_mb','latency_ms','green_score'))]
        if valid:
            a=np.linspace(0,2*np.pi,5,endpoint=False);theta=np.r_[a,a[0]];fig,ax=plt.subplots(subplot_kw={'projection':'polar'},figsize=(7,6));labels=['Accuracy','Inverse CO₂','Inverse size','Inverse latency','Green Score'];vectors=np.array([[r['accuracy'],1/r['training_co2_kg'],1/r['size_mb'],1/r['latency_ms'],r['green_score']] for r in valid]);vectors/=vectors.max(axis=0)
            for r,v in zip(valid,vectors):ax.plot(theta,np.r_[v,v[0]],label=r['model'])
            ax.set_xticks(a,labels);ax.set_ylim(0,1);ax.legend(fontsize=7,loc='upper right',bbox_to_anchor=(1.35,1.18));ax.set_title(f'{d}: relative observed metrics (not independent objectives)');save('radar_'+d)
        for r in rr:
            if r['model'] not in ('MobileNetV2','EfficientNet-B0'):continue
            p=jobdir(root,plan[r['job_id']])/'latency_diagnostics.json'
            if p.exists():
                diag=read(p)
                for c in diag['conditions']:
                    if c.get('status')=='COMPLETED':diagnostic.append({'dataset':d,'model':r['model'],'backend':c['mkldnn_enabled'],'flush':c['flush_denormal'],'mean_ms':c['summary']['mean_ms'],'job_id':r['job_id']})
        if gn:
            try:
                tr,va,cal,split=partitions(d,cfg,root);j=plan[gn['job_id']];m=load_model(root,j,plan,cfg,cal).cpu();y=np.asarray(va.base.targets)[va.indices];fig,ax=plt.subplots(2,3,figsize=(8,5));meta=[];mean,std={'MNIST':((.1307,),(.3081,)),'Fashion-MNIST':((.286,),(.353,)),'CIFAR-10':((.4914,.4822,.4465),(.2023,.1994,.2010))}[d]
                for i,k in enumerate((0,4,9)):
                    index=int(np.flatnonzero(y==k)[0]);x,label,rawid=va[index];pred,heat=cam(m,x.unsqueeze(0));img=(x*torch.tensor(std)[:,None,None]+torch.tensor(mean)[:,None,None]).clamp(0,1).numpy();img=img[0] if img.shape[0]==1 else img.transpose(1,2,0);ax[0,i].imshow(img,cmap='gray' if img.ndim==2 else None);ax[0,i].set_title(f'True {label}; pred {pred}');ax[1,i].imshow(img,cmap='gray' if img.ndim==2 else None);ax[1,i].imshow(heat,cmap='jet',alpha=.45,vmin=0,vmax=1);ax[0,i].axis('off');ax[1,i].axis('off');meta.append({'sample_id':rawid,'true_label':label,'predicted_label':pred,'heatmap':heat.tolist()})
                fig.suptitle(f'{d}: predefined validation examples, Grad-CAM (qualitative)');save('gradcam_'+d);write(root/'publication'/f'gradcam_{d}.json',{'job_id':j['id'],'checkpoint_sha256':gn['checkpoint_sha256'],'layer':'stage4.dsblock.pw','sample_rule':'first validation example of classes 0,4,9; not chosen by correctness','samples':meta})
            except Exception as e:plt.close('all');issues.append({'job_id':gn['job_id'],'issue':'Grad-CAM generation failed: '+str(e)})
        mem=[]
        for r in bench:
            if r['dataset']==d and r['profile_path']:
                a=read(r['profile_path']).get('memory');
                if a:mem.append((r['model']+' '+r['kind'],a['largest_leaf_output_kib']))
        if mem:
            plt.figure(figsize=(7,max(4,.27*len(mem))));plt.barh([x[0] for x in mem],[x[1] for x in mem]);plt.xlabel('Largest observed leaf output (KiB; not peak live activation)');save('memory_'+d)
    write(root/'publication'/'cross_dataset_green_score_ratios.json',ratios)
    if ratios:plt.figure(figsize=(6,4));plt.bar([r['dataset'] for r in ratios],[r['ratio'] for r in ratios]);plt.ylabel('GreenNet / MobileNetV2 observed Green Score');save('cross_dataset_scalability')
    write(root/'publication'/'latency_diagnostic_summary.json',diagnostic)
    for m in ('MobileNetV2','EfficientNet-B0'):
        rr=[r for r in diagnostic if r['model']==m]
        if rr:
            plt.figure(figsize=(8,4));plt.bar(range(len(rr)),[r['mean_ms'] for r in rr]);plt.xticks(range(len(rr)),[r['dataset']+'\nMKLDNN '+str(r['backend'])+'\nFTZ '+str(r['flush']) for r in rr],rotation=45,ha='right',fontsize=7);plt.ylabel('Mean diagnostic CPU latency (ms)');save('latency_diagnostics_'+m)
    return issues
