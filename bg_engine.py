"""Experimental ROI PatchCore-style detector. Frozen CNN, bounded sampled memory,
exact nearest neighbour distances. No production classifier mutation."""
import os,sys,time,json,hashlib,shutil,tempfile,csv,math
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict,Counter
import numpy as np
import psutil
import hardware_policy as hp
import torch
import torchvision
import torch.nn.functional as F
from torchvision.models import resnet18
from torchvision.models.feature_extraction import create_feature_extractor
import patch_dataset as ds,patch_verify as pv,roi_config
import bg_preprocess as bg
from dataclasses import replace
from roi_patches import load_source,extract_loaded

VERSION='roi-patchcore-background-experimental-v1';DIM=384
FILES=('audit.json','sources.jsonl','patches.jsonl')
def stamp():return datetime.now(timezone.utc).isoformat()
def manifest_id(p):return {f:ds.sha(p/f) for f in FILES}
def runtime_id():
    import cv2
    return dict(torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,opencv=cv2.__version__)
def engine_id():return {n:ds.sha(Path(__file__).with_name(n)) for n in ('bg_engine.py','bg_preprocess.py','roi_patches.py','patch_settings.py','roi_config.py','locate.py','hardware_policy.py')}
def compatible_engine(record):
    now=engine_id();legacy={**now,'bg_engine.py':'3da13d28b26403024ec5e7aecc2c6b40eaae8bf8056fd45f5aa07b8bbad24a99'}
    legacy.pop('hardware_policy.py',None)
    return record in (now,legacy)
def guard():
    hp.memory_guard()
def atomic_npz(path,**arrays):
    path=Path(path);fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.',suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as f:np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def checked_settings(opt):
    v=dict(threads=int(opt.get('threads',4)),batch=int(opt.get('batch',4)),candidates=int(opt.get('candidates',2048)),limit=int(opt.get('limit',512)),ratio=float(opt.get('ratio',.1)),device=opt.get('device','auto'),allow_unverified_weights=opt.get('allow_unverified_weights') is True)
    if not hp.runtime_limits(v['threads'],v['batch']) or not 128<=v['candidates']<=8192 or not 16<=v['limit']<=2048 or not 0<v['ratio']<=1 or v['device'] not in ('auto','cpu','cuda'):raise ValueError('DL settings out of range')
    if opt.get('allow_runtime_transition') is True:v['allow_runtime_transition']=True
    return v
class Extractor:
    def __init__(self,weights,opt,preprocessing):
        self.preprocessing=bg.validate(preprocessing)
        guard();torch.set_num_threads(min(opt['threads'],os.cpu_count() or 1));torch.manual_seed(42)
        self.device,note=hp.resolve_device(opt['device'],torch)
        if note:print(note,flush=True)
        weights=Path(weights).resolve(strict=True)
        if not weights.is_file() or weights.stat().st_size>64*2**20:raise ValueError('Invalid ResNet18 weights file')
        self.digest=ds.sha(weights)
        if not self.digest.startswith('f37072fd') and not opt['allow_unverified_weights']:raise ValueError('Use approved official ResNet18 ImageNet1K V1 weights (download_resnet18_weights.bat). Random/unverified weights are test-only.')
        model=resnet18(weights=None);model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.net=create_feature_extractor(model,return_nodes={'layer2':'l2','layer3':'l3'}).eval().to(self.device)
        self.mean=torch.tensor([.485,.456,.406],device=self.device).view(1,3,1,1);self.std=torch.tensor([.229,.224,.225],device=self.device).view(1,3,1,1)
    def features(self,patches):
        return [v for v,_,_,_ in self.spatial(patches)]
    def spatial(self,patches):
        return hp.safe_forward(self._spatial,patches,torch,self.device)
    def _spatial(self,patches):
        # Group equal native shapes; pad to minimum 32 and multiples of 32, never resize source.
        out=[None]*len(patches);groups=defaultdict(list)
        for i,p in enumerate(patches):groups[p.image.shape].append((i,p))
        with torch.inference_mode():
            for (h,w),items in groups.items():
                H=max(32,(h+31)//32*32);W=max(32,(w+31)//32*32)
                x=torch.from_numpy(np.stack([p.image for _,p in items])).to(self.device,dtype=torch.float32).unsqueeze(1)/255
                if self.preprocessing['padding']=='replicate':x=F.pad(x,(0,W-w,0,H-h),mode='replicate')
                else:
                    yi=torch.as_tensor(bg.pad_indices(h,H,'reflect'),device=self.device);xi=torch.as_tensor(bg.pad_indices(w,W,'reflect'),device=self.device);x=x.index_select(2,yi).index_select(3,xi)
                x=x.repeat(1,3,1,1)
                mask=torch.from_numpy(np.stack([p.mask>0 for _,p in items]).astype(np.float32)).to(self.device).unsqueeze(1);mask=F.pad(mask,(0,W-w,0,H-h))
                z=self.net((x-self.mean)/self.std);a=F.avg_pool2d(z['l2'],3,1,1,count_include_pad=False);b=F.avg_pool2d(z['l3'],3,1,1,count_include_pad=False);b=F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)
                v=F.normalize(torch.cat((a,b),dim=1),dim=1).permute(0,2,3,1);valid=F.adaptive_max_pool2d(mask,a.shape[-2:])[:,0]>0
                for j,(i,p) in enumerate(items):out[i]=(v[j][valid[j]].cpu().numpy().astype(np.float32,copy=False),valid[j].cpu().numpy(),H,W)
        if any(v is None or not len(v[0]) or not np.isfinite(v[0]).all() for v in out):raise ValueError('Invalid or empty embedding')
        return out

def batches(row,audit,extractor,batch,stop):
    gray,h=load_source(row['path']);coverage={}
    if h!=row['sha256']:raise ValueError('Source changed: '+row['path'])
    processed,_=bg.transform(gray,row['orientation'],extractor.preprocessing)
    settings=ds.settings_from(audit['settings']);pending=[];pixels=0
    available=psutil.virtual_memory().available
    batch=min(batch,1 if available<2*2**30 else 2 if available<4*2**30 else batch)
    budget=hp.batch_budget(extractor.device,torch) # memory-aware padded input budget
    for p in extract_loaded(row['path'],gray,h,audit['config'],settings=settings,coverage=coverage,cancel=stop):
        if stop():raise InterruptedError('Paused')
        if p.orientation!=row['orientation']:raise ValueError('Orientation mismatch')
        p=replace(p,image=processed[p.y:p.y+p.height,p.x:p.x+p.width].copy())
        size=((p.height+31)//32*32)*((p.width+31)//32*32)
        if pending and pixels+size>budget:
            for q,v in zip(pending,extractor.features(pending)):yield q.group,v
            pending=[];pixels=0
        pending.append(p);pixels+=size
        if len(pending)>=batch:
            for q,v in zip(pending,extractor.features(pending)):yield q.group,v
            pending=[];pixels=0
    if stop():raise InterruptedError('Paused')
    if pending:
        for q,v in zip(pending,extractor.features(pending)):yield q.group,v
    if set(coverage)!=set(settings.groups) or any(a<=0 or a!=b for a,b,_ in coverage.values()):raise ValueError('Incomplete ROI coverage')

def coreset(v,k):
    if k>=len(v):return v.copy()
    # Approximate greedy k-center in fixed random projection of the bounded reservoir.
    rng=np.random.default_rng(42);project=v@rng.standard_normal((DIM,32),dtype=np.float32)/np.sqrt(32);project=project.astype(np.float32)
    d=np.full(len(v),np.inf,np.float32);idx=int(np.argmax(np.sum((project-project.mean(0))**2,axis=1)));chosen=[]
    for _ in range(k):
        chosen.append(idx);d=np.minimum(d,np.sum((project-project[idx])**2,axis=1));d[chosen]=-1;idx=int(np.argmax(d))
    return v[chosen].copy()
def nearest(v,bank):
    # Exact search with bounded 256 x 512 blocks; normalized L2 distance.
    out=[]
    for start in range(0,len(v),256):
        a=v[start:start+256];best=np.full(len(a),np.inf,np.float32)
        for j in range(0,len(bank),512):
            b=bank[j:j+512];d=np.sum(a*a,1)[:,None]+np.sum(b*b,1)[None,:]-2*(a@b.T);best=np.minimum(best,d.min(1))
        out.append(np.sqrt(np.maximum(best,0)))
    return np.concatenate(out)
def get_rows(manifest,split,label=None):
    return [r for r in pv.records(manifest/'sources.jsonl') if r['split']==split and not r['duplicate'] and not r.get('exclusion') and (label is None or r['label']==label)]
def check_manifest(manifest,progress,stop):
    before=manifest_id(manifest);_,r=pv.verify(manifest,progress,stop)
    if r['status']!='complete':raise InterruptedError('Manifest verification cancelled') if r['status']=='cancelled' else ValueError('Manifest verification failed: '+str(r['error']))
    if manifest_id(manifest)!=before:raise ValueError('Manifest changed during verification')
    return json.loads((manifest/'audit.json').read_text(encoding='utf-8')),before

def train(manifest,output,weights,opt,progress,stop,resume=False,preprocessing=None):
    start=time.monotonic();peak_rss=psutil.Process().memory_info().rss;manifest=Path(manifest).resolve(strict=True);out=Path(output).resolve();opt=checked_settings(opt)
    audit,mid=check_manifest(manifest,progress,stop);rows=get_rows(manifest,'training','OK')
    if {r['orientation'] for r in rows}!={'TOP','BOTTOM'}:raise ValueError('Normal training examples required for both orientations')
    if any(out.is_relative_to(Path(p).resolve()) for p in audit['folders'].values()):raise ValueError('Output must be outside source folders')
    preprocessing=bg.validate(preprocessing);ext=Extractor(weights,opt,preprocessing);base=dict(preprocessing=preprocessing,version=VERSION,manifest=mid,config=audit['config'],settings=audit['settings'],runtime=runtime_id(),engine=engine_id(),weight_sha256=ext.digest,weight_provenance='torchvision_resnet18_imagenet1k_v1_candidate' if ext.digest.startswith('f37072fd') else 'local_unverified_candidate',options=opt,device=ext.device)
    if resume:
        if (out/'model.json').exists():raise ValueError('Completed model is immutable')
        if not out.is_dir():raise ValueError('Checkpoint folder missing')
    else:out.mkdir(parents=True,exist_ok=False)
    cp=out/'training_checkpoint.npz';banks={};priorities={};seen=Counter();index=0
    if resume:
        if cp.stat().st_size>180*2**20:raise ValueError('Checkpoint exceeds limit')
        with np.load(cp,allow_pickle=False) as z:
            doc=json.loads(str(z['meta'].item()))
            if doc['base']!=base:raise ValueError('Training checkpoint identity mismatch')
            index=doc['next'];seen.update(doc['seen'])
            if not 0<=index<=len(rows):raise ValueError('Invalid checkpoint index')
            for key in doc['keys']:banks[key]=z['v_'+key].copy();priorities[key]=z['p_'+key].copy()
    def save(next_i):
        guard();
        if shutil.disk_usage(out).free<256*2**20:raise OSError('Insufficient free disk for checkpoint')
        atomic_npz(cp,meta=np.array(json.dumps(dict(base=base,next=next_i,seen=dict(seen),keys=list(banks)))),**{'v_'+k:v for k,v in banks.items()},**{'p_'+k:v for k,v in priorities.items()})
    if not resume:save(0)
    for i in range(index,len(rows)):
        guard()
        if stop():raise InterruptedError(f'Paused; resume from checkpoint in {out}')
        r=rows[i];seed=int(hashlib.sha256((r['sha256']+str(i)).encode()).hexdigest()[:16],16);rng=np.random.default_rng(seed)
        for group,v in batches(r,audit,ext,opt['batch'],stop):
            peak_rss=max(peak_rss,psutil.Process().memory_info().rss)
            key=r['orientation']+'_'+group;seen[key]+=len(v);p=rng.random(len(v));a=np.concatenate((banks.get(key,np.empty((0,DIM),np.float32)),v));b=np.concatenate((priorities.get(key,np.empty(0)),p));n=min(opt['candidates'],len(b));ix=np.argsort(b,kind='stable')[:n];banks[key]=a[ix];priorities[key]=b[ix]
        if (i+1)%10==0 or i+1==len(rows):save(i+1)
        progress(f'Normal features {i+1}/{len(rows)} · {(i+1)/max(time.monotonic()-start,.001):.2f} images/s · RSS {psutil.Process().memory_info().rss/2**20:.0f} MiB')
    selected={}
    for key,v in banks.items():
        if stop():raise InterruptedError('Paused before coreset; resume')
        guard();k=min(len(v),opt['limit'],max(1,math.ceil(len(v)*opt['ratio'])));selected[key]=coreset(v,k);progress(f'Coreset {key}: {len(v)} → {k}')
    expected={o+'_'+g for o in ('TOP','BOTTOM') for g in audit['settings']['groups']}
    if set(selected)!=expected:raise ValueError('Missing orientation/ROI bank')
    if manifest_id(manifest)!=mid:raise ValueError('Manifest changed')
    shutil.copyfile(weights,out/'resnet18.pth');atomic_npz(out/'banks.npz',**selected)
    if ds.sha(out/'resnet18.pth')!=ext.digest:raise ValueError('Weight copy changed')
    doc=dict(base,created_utc=stamp(),training_images=len(rows),training_cells=sorted({r['cell_id'] for r in get_rows(manifest,'training')}),training_hashes=sorted({r['sha256'] for r in get_rows(manifest,'training')}),bank_sha256=ds.sha(out/'banks.npz'),bank_counts={k:len(v) for k,v in selected.items()},observed_vectors=dict(seen),candidate_counts={k:len(v) for k,v in banks.items()},production_ready=False,thresholds=None,method='bounded uniform priority reservoir followed by projected greedy k-center; native padded grayscale; L2 normalized layer2+layer3; max nearest distance',elapsed_seconds=time.monotonic()-start,peak_sampled_rss_mib=max(peak_rss,psutil.Process().memory_info().rss)/2**20)
    ds.atomic(out/'model.json',doc);cp.unlink(missing_ok=True);return dict(status='complete',model=str(out),metadata=doc)

def compatible_runtime(record,opt):
    current=runtime_id()
    if record==current:return True
    if opt.get('allow_runtime_transition') is not True or set(record)!=set(current):return False
    # Experimental CPU/cu128 transition only; exact semantic dependency versions still required.
    for k in ('torch','torchvision'):
        a,b=str(record[k]).split('+',1),str(current[k]).split('+',1)
        if len(a)!=2 or len(b)!=2 or a[0]!=b[0] or a[1] not in ('cpu','cu128') or b[1] not in ('cpu','cu128'):return False
    return all(record[k]==current[k] for k in ('numpy','opencv'))

def load_model(path,opt):
    path=Path(path).resolve(strict=True);doc=json.loads((path/'model.json').read_text(encoding='utf-8'))
    if doc['version']!=VERSION or not compatible_engine(doc['engine']) or not compatible_runtime(doc['runtime'],opt):raise ValueError('Model engine/runtime version mismatch; choose matching runtime or explicit experimental Shadow transition')
    if (path/'banks.npz').stat().st_size>64*2**20 or ds.sha(path/'banks.npz')!=doc['bank_sha256']:raise ValueError('Memory bank integrity/size mismatch')
    with np.load(path/'banks.npz',allow_pickle=False) as z:banks={k:z[k].copy() for k in z.files}
    expected={o+'_'+g for o in ('TOP','BOTTOM') for g in doc['settings']['groups']}
    if set(banks)!=expected or any(v.dtype!=np.float32 or v.ndim!=2 or v.shape[1]!=DIM or not 1<=len(v)<=2048 or not np.isfinite(v).all() or len(v)!=doc['bank_counts'][k] for k,v in banks.items()):raise ValueError('Invalid bank')
    ext=Extractor(path/'resnet18.pth',opt,doc['preprocessing'])
    if ext.digest!=doc['weight_sha256']:raise ValueError('Weight integrity mismatch')
    return doc,banks,ext
