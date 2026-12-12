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
from roi_patches import load_source,extract_loaded

VERSION='roi-patchcore-experimental-v1';DIM=384
FILES=('audit.json','sources.jsonl','patches.jsonl')
def stamp():return datetime.now(timezone.utc).isoformat()
def manifest_id(p):return {f:ds.sha(p/f) for f in FILES}
def runtime_id():
    import cv2
    return dict(torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,opencv=cv2.__version__)
def engine_id():return {n:ds.sha(Path(__file__).with_name(n)) for n in ('patchcore_engine.py','roi_patches.py','patch_settings.py','roi_config.py','locate.py','hardware_policy.py')}
def compatible_engine(record):
    now=engine_id();legacy={**now,'patchcore_engine.py':'5083521ac61f896f36ee98f0a5f33430e43d0081edd00be7573f180da3022f32'}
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
    return v
class Extractor:
    def __init__(self,weights,opt):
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
        return hp.safe_forward(self._features,patches,torch,self.device)
    def _features(self,patches):
        # Group equal native shapes; pad to minimum 32 and multiples of 32, never resize source.
        out=[None]*len(patches);groups=defaultdict(list)
        for i,p in enumerate(patches):groups[p.image.shape].append((i,p))
        with torch.inference_mode():
            for (h,w),items in groups.items():
                H=max(32,(h+31)//32*32);W=max(32,(w+31)//32*32)
                x=torch.from_numpy(np.stack([p.image for _,p in items])).to(self.device,dtype=torch.float32).unsqueeze(1)/255
                x=F.pad(x,(0,W-w,0,H-h),mode='replicate').repeat(1,3,1,1)
                mask=torch.from_numpy(np.stack([p.mask>0 for _,p in items]).astype(np.float32)).to(self.device).unsqueeze(1);mask=F.pad(mask,(0,W-w,0,H-h))
                z=self.net((x-self.mean)/self.std);a=F.avg_pool2d(z['l2'],3,1,1,count_include_pad=False);b=F.avg_pool2d(z['l3'],3,1,1,count_include_pad=False);b=F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)
                v=F.normalize(torch.cat((a,b),dim=1),dim=1).permute(0,2,3,1);valid=F.adaptive_max_pool2d(mask,a.shape[-2:])[:,0]>0
                for j,(i,p) in enumerate(items):out[i]=v[j][valid[j]].cpu().numpy().astype(np.float32,copy=False)
        if any(v is None or not len(v) or not np.isfinite(v).all() for v in out):raise ValueError('Invalid or empty embedding')
        return out

def batches(row,audit,extractor,batch,stop):
    gray,h=load_source(row['path']);coverage={}
    if h!=row['sha256']:raise ValueError('Source changed: '+row['path'])
    settings=ds.settings_from(audit['settings']);pending=[];pixels=0
    available=psutil.virtual_memory().available
    batch=min(batch,1 if available<2*2**30 else 2 if available<4*2**30 else batch)
    budget=hp.batch_budget(extractor.device,torch) # memory-aware padded input budget
    for p in extract_loaded(row['path'],gray,h,audit['config'],settings=settings,coverage=coverage,cancel=stop):
        if stop():raise InterruptedError('Paused')
        if p.orientation!=row['orientation']:raise ValueError('Orientation mismatch')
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

def train(manifest,output,weights,opt,progress,stop,resume=False):
    start=time.monotonic();peak_rss=psutil.Process().memory_info().rss;manifest=Path(manifest).resolve(strict=True);out=Path(output).resolve();opt=checked_settings(opt)
    audit,mid=check_manifest(manifest,progress,stop);rows=get_rows(manifest,'training','OK')
    if {r['orientation'] for r in rows}!={'TOP','BOTTOM'}:raise ValueError('Normal training examples required for both orientations')
    if any(out.is_relative_to(Path(p).resolve()) for p in audit['folders'].values()):raise ValueError('Output must be outside source folders')
    ext=Extractor(weights,opt);base=dict(version=VERSION,manifest=mid,config=audit['config'],settings=audit['settings'],runtime=runtime_id(),engine=engine_id(),weight_sha256=ext.digest,weight_provenance='torchvision_resnet18_imagenet1k_v1_candidate' if ext.digest.startswith('f37072fd') else 'local_unverified_candidate',options=opt,device=ext.device)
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

def load_model(path,opt):
    path=Path(path).resolve(strict=True);doc=json.loads((path/'model.json').read_text(encoding='utf-8'))
    if doc['version']!=VERSION or not compatible_engine(doc['engine']) or doc['runtime']!=runtime_id():raise ValueError('Model engine/runtime version mismatch')
    if (path/'banks.npz').stat().st_size>64*2**20 or ds.sha(path/'banks.npz')!=doc['bank_sha256']:raise ValueError('Memory bank integrity/size mismatch')
    with np.load(path/'banks.npz',allow_pickle=False) as z:banks={k:z[k].copy() for k in z.files}
    expected={o+'_'+g for o in ('TOP','BOTTOM') for g in doc['settings']['groups']}
    if set(banks)!=expected or any(v.dtype!=np.float32 or v.ndim!=2 or v.shape[1]!=DIM or not 1<=len(v)<=2048 or not np.isfinite(v).all() or len(v)!=doc['bank_counts'][k] for k,v in banks.items()):raise ValueError('Invalid bank')
    ext=Extractor(path/'resnet18.pth',opt)
    if ext.digest!=doc['weight_sha256']:raise ValueError('Weight integrity mismatch')
    return doc,banks,ext

def evaluate(manifest,model,output,split,opt,progress,stop,low=None,high=None,baseline=None):
    start=time.monotonic();peak_rss=psutil.Process().memory_info().rss;opt=checked_settings(opt);manifest=Path(manifest).resolve(strict=True);out=Path(output).resolve();audit,mid=check_manifest(manifest,progress,stop);doc,banks,ext=load_model(model,opt)
    if split not in ('validation','testing'):raise ValueError('Evaluation split must be validation or testing')
    if doc['config']!=audit['config'] or doc['settings']!=audit['settings']:raise ValueError('ROI/patch settings mismatch')
    rows=get_rows(manifest,split)
    if not rows:raise ValueError('Empty evaluation')
    if {r['cell_id'] for r in rows}&set(doc['training_cells']) or {r['sha256'] for r in rows}&set(doc['training_hashes']):raise ValueError('Evaluation overlaps model training')
    if split=='testing':
        cal=frozen_thresholds(model)
        if not cal:raise ValueError('Freeze thresholds using validation before testing')
        if {r['cell_id'] for r in rows}&set(cal['validation_cells']) or {r['sha256'] for r in rows}&set(cal['validation_hashes']):raise ValueError('Test overlaps calibration data')
        if low is not None or high is not None:raise ValueError('Testing uses frozen thresholds only')
        low,high=cal['thresholds']
    if (low is None)!=(high is None) or low is not None and not 0<=low<high<=2.0001:raise ValueError('Specify both valid distance thresholds or neither')
    # No threshold fitting from testing; manually entered thresholds are not persisted by evaluation.
    if any(out.is_relative_to(Path(p).resolve()) for p in audit['folders'].values()):raise ValueError('Output must be outside source folders')
    out.mkdir(parents=True,exist_ok=False);results=[];reference={}
    if baseline:
        with open(baseline,encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r.get('included','').lower()=='true':
                    if r['sha256'] in reference:raise ValueError('Duplicate baseline hash')
                    reference[r['sha256']]=r
    fields=['path','cell_id','orientation','sha256','actual','dl_score','dl_category','worst_roi','xgb_reference_score','xgb_reference_category','shadow_category']
    with (out/'scores.partial.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i,r in enumerate(rows):
            if stop():raise InterruptedError('Evaluation cancelled; partial CSV retained, rerun for final report')
            guard();scores={}
            for group,v in batches(r,audit,ext,opt['batch'],stop):
                scores[group]=max(scores.get(group,0),float(nearest(v,banks[r['orientation']+'_'+group]).max()));peak_rss=max(peak_rss,psutil.Process().memory_info().rss)
            if set(scores)!=set(audit['settings']['groups']):raise ValueError('Missing ROI score')
            worst=max(scores,key=scores.get);s=scores[worst];category='Uncalibrated' if low is None else 'OK Candidate' if s<low else 'Need Review' if s<high else 'High NG Candidate'
            ref=reference.get(r['sha256']);ref=ref if ref and ref.get('actual')==r['label'] and ref.get('cell_id')==r['cell_id'] and ref.get('orientation')==r['orientation'] and ref.get('xgb_score') not in ('',None) and ref.get('category')==ref.get('advanced_category') and ref.get('final_score')==ref.get('xgb_score') else None
            rec=dict(path=r['path'],cell_id=r['cell_id'],orientation=r['orientation'],sha256=r['sha256'],actual=r['label'],dl_score=s,dl_category=category,worst_roi=worst,xgb_reference_score=ref.get('xgb_score','') if ref else '',xgb_reference_category=ref.get('category','') if ref else '',shadow_category=ref.get('category','') if ref else '')
            w.writerow(rec);results.append(rec);progress(f'{split}: {i+1}/{len(rows)} · {(i+1)/max(time.monotonic()-start,.001):.2f} img/s')
        f.flush();os.fsync(f.fileno())
    if manifest_id(manifest)!=mid:raise ValueError('Manifest changed during evaluation')
    def metrics(rs,field):
        c=Counter((r['actual'],r[field]) for r in rs);n=len(rs);ng=sum(r['actual']=='NG' for r in rs);ok=n-ng;miss=c['NG','OK Candidate'];flag=n-c['OK','OK Candidate']-miss
        return dict(images=n,ng=ng,ok=ok,underkill=miss,ng_capture=1-miss/ng if ng else None,ok_acceptance=c['OK','OK Candidate']/ok if ok else None,high_ng_overkill=c['OK','High NG Candidate']/ok if ok else None,manual_review=flag/n if n else None,matrix={a:{b:c[a,b] for b in ('OK Candidate','Need Review','High NG Candidate')} for a in ('OK','NG')})
    def auc(rs,field):
        pairs=sorted((float(r[field]),r['actual']) for r in rs if r.get(field) not in ('',None));n=sum(y=='NG' for _,y in pairs);m=len(pairs)-n
        if not n or not m:return None
        rank=0.;i=0
        while i<len(pairs):
            j=i+1
            while j<len(pairs) and pairs[j][0]==pairs[i][0]:j+=1
            rank+=sum(y=='NG' for _,y in pairs[i:j])*(i+j+1)/2;i=j
        return (rank-n*(n+1)/2)/(n*m)
    matched=[r for r in results if r['xgb_reference_category'] in ('OK Candidate','Need Review','High NG Candidate')];report=dict(status='complete',split=split,images=len(results),model_sha256=ds.sha(Path(model)/'model.json'),manifest=mid,elapsed_seconds=time.monotonic()-start,worker_rss_mib=psutil.Process().memory_info().rss/2**20,thresholds=None if low is None else [low,high],dl_metrics=None if low is None else metrics(results,'dl_category'),reference_matched=len(matched),reference_metrics=metrics(matched,'xgb_reference_category') if matched else None,matched_dl_metrics=metrics(matched,'dl_category') if matched and low is not None else None,production_ready=False,note='Offline experimental evaluation. Reference categories are historical CSV values, not live XGBoost inference; no production decision changed.')
    report.update(dl_auc=auc(results,'dl_score'),matched_reference_auc=auc(matched,'xgb_reference_score') if matched else None,matched_dl_auc=auc(matched,'dl_score') if matched else None,peak_sampled_rss_mib=max(peak_rss,psutil.Process().memory_info().rss)/2**20,images_per_second=len(results)/max(time.monotonic()-start,.001))
    if split=='validation':
        values=np.array([r['dl_score'] for r in results]);grid=sorted(set(float(x) for x in np.quantile(values,np.linspace(0,1,31)))|{float(r['dl_score']) for r in results if r['actual']=='NG'}|{0.,2.})
        with (out/'threshold_candidates.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(['normal_threshold','ng_missed','ok_accepted','flagged_images'])
            for t in grid:
                missed=sum(r['actual']=='NG' and r['dl_score']<t for r in results);accepted=sum(r['actual']=='OK' and r['dl_score']<t for r in results);w.writerow([t,missed,accepted,len(results)-missed-accepted])
    os.replace(out/'scores.partial.csv',out/'scores.csv');report['scores_sha256']=ds.sha(out/'scores.csv');ds.atomic(out/'evaluation.json',report);return report

def calibrate(model,report,low,high):
    """Freeze explicitly chosen thresholds using a completed validation report only."""
    model=Path(model).resolve(strict=True);report=Path(report).resolve(strict=True);r=json.loads(report.read_text(encoding='utf-8'));m=json.loads((model/'model.json').read_text(encoding='utf-8'))
    if r.get('status')!='complete' or r.get('split')!='validation' or r.get('model_sha256')!=ds.sha(model/'model.json'):raise ValueError('Choose validation report for this model, not test results')
    if not 0<=low<high<=2.0001:raise ValueError('Invalid thresholds')
    csvfile=report.with_name('scores.csv')
    if ds.sha(csvfile)!=r.get('scores_sha256'):raise ValueError('Validation score file changed')
    rows=list(csv.DictReader(csvfile.open(encoding='utf-8-sig',newline='')))
    if len(rows)!=r['images'] or set(x['actual'] for x in rows)!={'OK','NG'} or len({x['sha256'] for x in rows})!=len(rows) or any(not math.isfinite(float(x['dl_score'])) or not 0<=float(x['dl_score'])<=2.0001 for x in rows):raise ValueError('Validation needs both labels')
    train_cells=set(m['training_cells']);train_hashes=set(m['training_hashes'])
    if any(x['cell_id'] in train_cells or x['sha256'] in train_hashes for x in rows):raise ValueError('Validation leakage')
    counts=Counter((x['actual'],'OK Candidate' if float(x['dl_score'])<low else 'Need Review' if float(x['dl_score'])<high else 'High NG Candidate') for x in rows)
    if (model/'calibration.json').exists():raise ValueError('Calibration already frozen; copy model to new version for experiments')
    d=dict(status='complete',model_sha256=ds.sha(model/'model.json'),report_sha256=ds.sha(report),scores_sha256=ds.sha(csvfile),thresholds=[low,high],validation_cells=sorted({x['cell_id'] for x in rows}),validation_hashes=sorted({x['sha256'] for x in rows}),matrix={a:{b:counts[a,b] for b in ('OK Candidate','Need Review','High NG Candidate')} for a in ('OK','NG')},production_ready=False,created_utc=stamp())
    ds.atomic(model/'calibration.json',d);return d

def frozen_thresholds(model):
    model=Path(model);p=model/'calibration.json'
    if not p.exists():return None
    d=json.loads(p.read_text(encoding='utf-8'));v=d['thresholds']
    if d['model_sha256']!=ds.sha(model/'model.json') or len(v)!=2 or not 0<=v[0]<v[1]<=2.0001:raise ValueError('Invalid frozen calibration')
    return d

def inspect_folder(model,folder,output,opt,progress,stop):
    start=time.monotonic();opt=checked_settings(opt);folder=Path(folder).resolve(strict=True);out=Path(output).resolve();doc,banks,ext=load_model(model,opt);cal=frozen_thresholds(model);files=ds.source_files(folder)
    if not files or out.is_relative_to(folder):raise ValueError('Choose image folder and separate output')
    out.mkdir(parents=True,exist_ok=False);n=0;errors=0
    with (out/'scores.partial.csv').open('w',encoding='utf-8-sig',newline='') as f:
        fields=['path','cell_id','orientation','sha256','dl_score','dl_category','worst_roi','error'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i,p in enumerate(files):
            if stop():raise InterruptedError('Cancelled; partial CSV retained')
            guard();r=dict(path=str(p));scores={}
            try:
                from locate import parse_filename
                if p.resolve().parent!=folder:raise ValueError('Source escapes folder')
                m=parse_filename(p);r.update(cell_id=m['cell_id'].upper(),orientation=m['filename_orientation'],sha256=ds.sha(p))
                for group,v in batches(r,doc,ext,opt['batch'],stop):scores[group]=max(scores.get(group,0),float(nearest(v,banks[r['orientation']+'_'+group]).max()))
                if set(scores)!=set(doc['settings']['groups']):raise ValueError('Missing ROI score')
                worst=max(scores,key=scores.get);s=scores[worst];cat='Uncalibrated' if not cal else 'OK Candidate' if s<cal['thresholds'][0] else 'Need Review' if s<cal['thresholds'][1] else 'High NG Candidate';r.update(dl_score=s,dl_category=cat,worst_roi=worst,error='')
            except InterruptedError:raise
            except Exception as e:r.update(dl_category='Need Review',error=str(e));errors+=1
            w.writerow(r);n+=1;progress(f'Experimental folder inference {i+1}/{len(files)} · {n/max(time.monotonic()-start,.001):.2f} img/s')
        f.flush();os.fsync(f.fileno())
    os.replace(out/'scores.partial.csv',out/'scores.csv');report=dict(status='complete',images=n,errors=errors,elapsed_seconds=time.monotonic()-start,worker_rss_mib=psutil.Process().memory_info().rss/2**20,thresholds=cal['thresholds'] if cal else None,production_ready=False,note='Experimental standalone inference; never updates existing inspection decisions.');ds.atomic(out/'inference.json',report);return report
