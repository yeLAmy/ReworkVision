"""Independent feature/bank experiments; no modification of baseline models.
Train OK only, score validation only. Candidate cache bounded by reservoir size.
"""
import json,time,math,hashlib,shutil
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import bg_engine as e
import hardware_policy as hp
from bg_benchmark import stats,summarize,write_csv
from spatial_scoring import spatial_stats
from bg_engine import torch,F,defaultdict as dd,create_feature_extractor,resnet18

PRESETS={'MS-01':(256,('layer1',)), 'MS-02':(256,('layer1','layer2')), 'MS-03':(128,('layer2','layer3')), 'MS-04':(128,('layer1','layer2')),'MS-00':(256,('layer2','layer3'))}
BANKS={'MB-00':(2048,.1,512),'MB-01':(2048,.25,512),'MB-02':(4096,.125,512),'MB-03':(4096,.25,1024)}
METHODS=('max','top01pct_mean','top1pct_mean','top5pct_mean','p95','p99','mean','border75_top5','border75_p99')
class FineExtractor(e.Extractor):
    def __init__(self,weights,opt,preprocessing,layers):
        super().__init__(weights,opt,preprocessing);self.layers=tuple(layers)
        model=resnet18(weights=None);model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True),strict=True)
        self.net=create_feature_extractor(model,return_nodes={k:k for k in layers}).eval().to(self.device)
        self.pending=[]
    def spatial(self,patches):
        return hp.safe_forward(self._spatial,patches,torch,self.device)
    def _spatial(self,patches):
        out=[None]*len(patches);groups=dd(list)
        for i,p in enumerate(patches):groups[p.image.shape].append((i,p))
        with torch.inference_mode():
            for (h,w),items in groups.items():
                H=max(32,(h+31)//32*32);W=max(32,(w+31)//32*32)
                x=torch.from_numpy(np.stack([p.image for _,p in items])).to(self.device,dtype=torch.float32).unsqueeze(1)/255
                x=F.pad(x,(0,W-w,0,H-h),mode='replicate').repeat(1,3,1,1)
                mask=torch.from_numpy(np.stack([p.mask>0 for _,p in items]).astype(np.float32)).to(self.device).unsqueeze(1);mask=F.pad(mask,(0,W-w,0,H-h))
                z=self.net((x-self.mean)/self.std);a=[F.avg_pool2d(z[k],3,1,1,count_include_pad=False) for k in self.layers];shape=a[0].shape[-2:]
                a=[v if v.shape[-2:]==shape else F.interpolate(v,size=shape,mode='bilinear',align_corners=False) for v in a];v=F.normalize(torch.cat(a,dim=1),dim=1).permute(0,2,3,1);valid=F.adaptive_max_pool2d(mask,shape)[:,0]>0
                for j,(i,p) in enumerate(items):out[i]=(v[j][valid[j]].cpu().numpy().astype(np.float32,copy=False),valid[j].cpu().numpy(),H,W)
        if any(v is None or not len(v[0]) or not np.isfinite(v[0]).all() for v in out):raise ValueError('Invalid embedding')
        return out
    def features(self,patches):
        res=self.spatial(patches)
        self.pending.extend((p,valid) for p,(_,valid,_,_) in zip(patches,res));return [v for v,_,_,_ in res]

def coreset(v,k):
    if k>=len(v):return v.copy()
    rng=np.random.default_rng(42);p=(v@rng.standard_normal((v.shape[1],32),dtype=np.float32)/np.sqrt(32)).astype(np.float32);d=np.full(len(v),np.inf,np.float32);idx=int(np.argmax(np.sum((p-p.mean(0))**2,axis=1)));chosen=[]
    for _ in range(k):
        chosen.append(idx);d=np.minimum(d,np.sum((p-p[idx])**2,axis=1));d[chosen]=-1;idx=int(np.argmax(d))
    return v[chosen].copy()

def run(manifest,weights,output,opt,presets,bank_variants,progress,stop):
    start=time.monotonic();opt=e.checked_settings(opt);manifest=Path(manifest).resolve(strict=True);weights=Path(weights).resolve(strict=True);out=Path(output).resolve();audit,mid=e.check_manifest(manifest,progress,stop)
    if not presets or not bank_variants or any(p not in PRESETS for p in presets) or any(b not in BANKS for b in bank_variants):raise ValueError('Invalid experiment queue')
    if any(out.is_relative_to(Path(p).resolve()) for p in list(audit['folders'].values())+[manifest]):raise ValueError('Output must be outside source folders')
    train=e.get_rows(manifest,'training','OK');val=e.get_rows(manifest,'validation');alltrain=e.get_rows(manifest,'training');
    if {r['cell_id'] for r in alltrain}&{r['cell_id'] for r in val} or {r['sha256'] for r in alltrain}&{r['sha256'] for r in val}:raise ValueError('Training/validation overlap')
    if any({r['label'] for r in val if r['orientation']==o}!={'OK','NG'} for o in ('TOP','BOTTOM')):raise ValueError('Both classes required per orientation')
    out.mkdir(parents=True,exist_ok=True);config=dict(manifest=mid,weights=e.ds.sha(weights),presets=list(presets),bank_variants=list(bank_variants),opt=opt,engine=e.ds.sha(Path(__file__)),runtime=e.runtime_id());cp=out/'queue_config.json'
    if cp.exists():
        if json.loads(cp.read_text(encoding='utf-8'))!=config:raise ValueError('Resume requires identical experiment configuration')
    else:e.ds.atomic(cp,config)
    results=[];maxpool=max(BANKS[b][0] for b in bank_variants)
    for preset in presets:
        tile,layers=PRESETS[preset];sub=out/preset;sub.mkdir(exist_ok=True);done=sub/'complete.json'
        if done.exists():
            completed=json.loads(done.read_text(encoding='utf-8'))
            if any(e.ds.sha(sub/k)!=v for k,v in completed['artifacts'].items()):raise ValueError('Completed experiment artifacts changed: '+preset)
            results.extend(completed['results']);continue
        if stop():raise InterruptedError('Queue paused')
        a={**audit,'settings':{**audit['settings'],'tile':tile,'overlap':tile//4,'overrides':[]}}
        ext=FineExtractor(weights,opt,e.bg.config('BG-03',32),layers);expected={o+'_'+g for o in ('TOP','BOTTOM') for g in a['settings']['groups']};pool={};prior={};cache=sub/'candidate_cache.npz';t=time.monotonic()
        if cache.exists() and (sub/'candidate_cache.json').exists():
            meta=json.loads((sub/'candidate_cache.json').read_text(encoding='utf-8'))
            if cache.stat().st_size>180*2**20 or meta.get('sha256')!=e.ds.sha(cache):raise ValueError('Candidate cache integrity mismatch')
            with np.load(cache,allow_pickle=False) as z:
                pool={k:z['v_'+k].copy() for k in expected};prior={k:z['p_'+k].copy() for k in expected}
            dim=sum({'layer1':64,'layer2':128,'layer3':256}[k] for k in layers)
            if any(v.dtype!=np.float32 or v.ndim!=2 or v.shape[1]!=dim or not 1<=len(v)<=maxpool or not np.isfinite(v).all() or prior[k].shape!=(len(v),) or not np.isfinite(prior[k]).all() for k,v in pool.items()):raise ValueError('Invalid candidate cache arrays')
        else:
            for i,r in enumerate(train):
                if stop():raise InterruptedError('Queue paused; completed feature configurations are reusable')
                e.guard();rng=np.random.default_rng(int(hashlib.sha256((r['sha256']+str(i)).encode()).hexdigest()[:16],16));ext.pending.clear()
                for g,v in e.batches(r,a,ext,opt['batch'],stop):
                    ext.pending.pop(0);k=r['orientation']+'_'+g;p=rng.random(len(v));vv=np.concatenate((pool.get(k,np.empty((0,v.shape[1]),np.float32)),v));pp=np.concatenate((prior.get(k,np.empty(0)),p));ix=np.argsort(pp,kind='stable')[:maxpool];pool[k]=vv[ix];prior[k]=pp[ix]
                progress(f'{preset} training {i+1}/{len(train)}')
            if set(pool)!=expected:raise ValueError('Incomplete candidate pool')
            if shutil.disk_usage(sub).free<512*2**20:raise OSError('Insufficient free disk for candidate cache')
            e.atomic_npz(cache,**{'v_'+k:v for k,v in pool.items()},**{'p_'+k:v for k,v in prior.items()});e.ds.atomic(sub/'candidate_cache.json',dict(sha256=e.ds.sha(cache)))
        banks={}
        for b in bank_variants:
            cap,ratio,limit=BANKS[b];banks[b]={k:coreset(v[np.argsort(prior[k],kind='stable')[:cap]],min(limit,max(1,math.ceil(min(cap,len(v))*ratio)))) for k,v in pool.items()}
            e.atomic_npz(sub/(b+'_banks.npz'),**banks[b])
        training_seconds=time.monotonic()-t;scored={b:[] for b in banks};t=time.monotonic()
        for i,r in enumerate(val):
            if stop():raise InterruptedError('Queue paused; candidate cache retained')
            e.guard();groups={b:defaultdict(list) for b in banks};ext.pending.clear()
            for g,v in e.batches(r,a,ext,opt['batch'],stop):
                p,valid=ext.pending.pop(0);ys,xs=np.nonzero(valid);edge=(ys==0)|(xs==0)|(ys==valid.shape[0]-1)|(xs==valid.shape[1]-1)
                for b,bank in banks.items():groups[b][g].append((e.nearest(v,bank[r['orientation']+'_'+g]),edge))
            for b,gs in groups.items():
                rr={k:r[k] for k in ('sha256','cell_id','orientation')};rr['actual']=r['label'];roi={}
                for g,parts in gs.items():
                    d=np.concatenate([p[0] for p in parts]);edge=np.concatenate([p[1] for p in parts]);s=stats(d);w=stats(d*np.where(edge,.75,1).astype(np.float32));s.update(border75_top5=w['top5pct_mean'],border75_p99=w['p99']);roi[g]=s
                for m in METHODS:rr[m]=max(s[m] for s in roi.values())
                scored[b].append(rr)
            progress(f'{preset} validation {i+1}/{len(val)}')
        seconds=time.monotonic()-t;current=[]
        for b,rows in scored.items():
            metrics,sweep=summarize(rows,METHODS);write_csv(sub/(b+'_scores.csv'),rows);write_csv(sub/(b+'_metrics.csv'),metrics)
            best={o:max((m for m in metrics if m['scope']==o),key=lambda m:(m['ok_accepted'],m['auc'])) for o in ('TOP','BOTTOM')};accepted=sum(m['ok_accepted'] for m in best.values());rec=dict(preset=preset,bank=b,tile=tile,layers=list(layers),bank_counts={k:len(v) for k,v in banks[b].items()},training_seconds=training_seconds,shared_validation_seconds=seconds,images=len(rows),ok_accepted=accepted,ok_acceptance=accepted/sum(r['actual']=='OK' for r in rows),flagged=len(rows)-accepted,underkill=0,orientation=best,production_ready=False);current.append(rec)
        # Small CPU batch/thread timing probe on same 2 validation views, no threshold tuning.
        probes=[];sample=[next(r for r in val if r['orientation']==o) for o in ('TOP','BOTTOM')]
        for threads,batch in dict.fromkeys([(opt['threads'],opt['batch']),(min(hp.limits(hp.detect())[0],max(1,opt['threads']*2)),opt['batch']),(opt['threads'],min(hp.limits(hp.detect())[1],opt['batch']*2))]):
            if stop():raise InterruptedError('Queue paused')
            torch.set_num_threads(threads);tt=time.monotonic();count=0
            for r in sample:
                ext.pending.clear()
                for g,v in e.batches(r,a,ext,batch,stop):ext.pending.pop(0);e.nearest(v,banks[bank_variants[0]][r['orientation']+'_'+g]);count+=len(v)
            probes.append(dict(threads=threads,batch=batch,images=2,seconds=time.monotonic()-tt,features=count))
        torch.set_num_threads(opt['threads']);e.ds.atomic(sub/'speed_probe.json',probes)
        if e.manifest_id(manifest)!=mid or e.ds.sha(weights)!=config['weights']:raise ValueError('Inputs changed')
        e.ds.atomic(sub/'experiment_metadata.json',dict(preset=preset,layers=list(layers),settings=a['settings'],config=a['config'],preprocessing=ext.preprocessing,weights_sha256=config['weights'],manifest=mid,bank_sha256={b:e.ds.sha(sub/(b+'_banks.npz')) for b in bank_variants},production_ready=False,shadow_loader_compatible=False))
        artifacts={p.name:e.ds.sha(p) for p in sub.iterdir() if p.is_file() and p.name!='complete.json'}
        e.ds.atomic(done,dict(results=current,artifacts=artifacts));results.extend(current)
        e.ds.atomic(out/'queue_summary.json',dict(status='partial',results=results,production_ready=False))
    report=dict(status='complete',results=results,elapsed_seconds=time.monotonic()-start,production_ready=False,note='Validation-selected only. Candidate caches are bounded. Speed probes are small, not production throughput. Experimental banks are not compatible with BG-03 shadow loader.')
    e.ds.atomic(out/'queue_summary.json',report);return report
