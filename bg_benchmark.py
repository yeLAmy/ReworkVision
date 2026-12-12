"""Validation-only, read-only scoring benchmark for the immutable v1 model."""
import csv, json, math, time, os
from pathlib import Path
from collections import defaultdict, Counter, deque
import numpy as np
import bg_engine as e
from bg_engine import Extractor as SpatialExtractor
from locate import parse_filename, locate_with_method

METHODS=('max','top01pct_mean','top1pct_mean','top5pct_mean','p95','p99','mean')
TOL=1e-5

def stats(d):
    d=np.asarray(d)
    if not len(d) or not np.isfinite(d).all():raise ValueError('Invalid distances')
    s=np.sort(d)
    return dict(max=float(s[-1]),**{key:float(s[-max(1,math.ceil(len(s)*ratio)):].mean()) for key,ratio in [('top01pct_mean',.001),('top1pct_mean',.01),('top5pct_mean',.05)]},p95=float(np.quantile(s,.95)),p99=float(np.quantile(s,.99)),mean=float(d.mean()))

class TrackingExtractor(SpatialExtractor):
    def __init__(self,original):self.__dict__.update(original.__dict__);self.pending=deque()
    def features(self,patches):
        res=self.spatial(patches)
        self.pending.extend((p,valid,H,W) for p,(_,valid,H,W) in zip(patches,res))
        return [v for v,_,_,_ in res]

def measure(row,audit,ext,banks,opt,stop):
    groups=defaultdict(list);hot={};counts=Counter();ext.pending.clear()
    for g,v in e.batches(row,audit,ext,opt['batch'],stop):
        p,valid,H,W=ext.pending.popleft()
        if p.group!=g:raise ValueError('Spatial tracking mismatch')
        d=e.nearest(v,banks[row['orientation']+'_'+g]);groups[g].append(d)
        ys,xs=np.nonzero(valid);idx=int(d.argmax());rr,cc=int(ys[idx]),int(xs[idx]);gh,gw=valid.shape
        edge=(ys==0)|(ys==gh-1)|(xs==0)|(xs==gw-1)
        counts[g]+=int(edge.sum())
        item=dict(roi=g,patch_x=p.x,patch_y=p.y,patch_width=p.width,patch_height=p.height,grid_row=rr,grid_col=cc,grid_height=gh,grid_width=gw,hotspot_x=min(p.x+p.width-1,p.x+(cc+.5)*W/gw),hotspot_y=min(p.y+p.height-1,p.y+(rr+.5)*H/gh),grid_border=bool(edge[idx]),padding_present=bool(H!=p.height or W!=p.width),max=float(d[idx]))
        if g not in hot or item['max']>hot[g]['max']:hot[g]=item
    if ext.pending:raise ValueError('Unconsumed spatial tracking')
    result={}
    for g,parts in groups.items():
        d=np.concatenate(parts);result[g]=dict(stats(d),feature_count=len(d),border_feature_count=counts[g],**{k:v for k,v in hot[g].items() if k!='max'})
    # Approximate nominal body from the same fitted side ROI centre lines.
    # This is a localization proxy only: outside may be a protruding defect.
    gray,digest=e.load_source(row['path'])
    if digest!=row['sha256']:raise ValueError('Source changed during localization')
    _,end,rois,_,_=locate_with_method(gray,row['orientation'])
    def center_at(poly,y):
        a=(poly[0]+poly[1])/2.;b=(poly[2]+poly[3])/2.
        return float(a[0]+(b[0]-a[0])*(y-a[1])/max(1.,b[1]-a[1]))
    for v in result.values():
        x,y=v['hotspot_x'],v['hotspot_y'];left=center_at(rois['left'],y);right=center_at(rois['right'],y)
        signed=min(x-left,right-x,y-end if row['orientation']=='TOP' else end-y)
        v['nominal_body_distance_px']=float(signed);v['nominal_zone']='outside' if signed< -8 else 'inside' if signed>8 else 'edge_band'
    return result

def auc(rows,key):
    ok=[r[key] for r in rows if r['actual']=='OK'];ng=[r[key] for r in rows if r['actual']=='NG']
    if not ok or not ng:return None
    a=np.sort(ok);b=np.asarray(ng);l=np.searchsorted(a,b,'left');r=np.searchsorted(a,b,'right');return float(np.sum((l+r)/2)/(len(a)*len(b)))

def operating(rows,key,t):
    ok=sum(r['actual']=='OK' for r in rows);ng=len(rows)-ok
    miss=sum(r['actual']=='NG' and r[key]<t for r in rows);accepted=sum(r['actual']=='OK' and r[key]<t for r in rows)
    return dict(threshold=t,underkill=miss,ng_capture=(ng-miss)/ng if ng else None,ok_accepted=accepted,ok_acceptance=accepted/ok if ok else None,ok_flagged=ok-accepted,ok_flag_rate=(ok-accepted)/ok if ok else None,flagged_images=len(rows)-miss-accepted,review_rate=(len(rows)-miss-accepted)/len(rows))

def summarize(rows,methods):
    metrics=[];sweep=[]
    for scope in ('ALL','TOP','BOTTOM'):
        rs=[r for r in rows if scope=='ALL' or r['orientation']==scope];ok=sum(r['actual']=='OK' for r in rs);ng=len(rs)-ok
        if not ok or not ng:continue
        for key in methods:
            threshold=min(r[key] for r in rs if r['actual']=='NG')
            metrics.append(dict(scope=scope,method=key,images=len(rs),ok=ok,ng=ng,auc=auc(rs,key),**operating(rs,key,threshold)))
            for t in sorted({r[key] for r in rs}|{math.nextafter(max(r[key] for r in rs),math.inf)}):sweep.append(dict(scope=scope,method=key,**operating(rs,key,t)))
    return metrics,sweep

def write_csv(path,rows,fields=None):
    if not rows and not fields:return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())

def reference_data(reference,model_hash):
    if not reference:return {},{},'not_requested'
    p=Path(reference);companion=p.with_name('evaluation.json')
    if not companion.is_file():raise ValueError('Reference needs scores.csv and its original evaluation.json in the same folder')
    d=json.loads(companion.read_text(encoding='utf-8'))
    if d.get('status')!='complete' or d.get('split')!='validation' or d.get('model_sha256')!=model_hash or d.get('scores_sha256')!=e.ds.sha(p):raise ValueError('Reference evaluation identity/hash mismatch')
    refs={};ids=defaultdict(list)
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            h=r['sha256'];s=float(r['dl_score'])
            if h in refs or not math.isfinite(s):raise ValueError('Invalid reference score/hash')
            refs[h]=r;ids[(r['cell_id'],r['orientation'])].append(r)
    if len(refs)!=d['images']:raise ValueError('Reference count mismatch')
    return refs,ids,'verified_report'

def compare_ref(row,score,refs,ids,state):
    if state=='not_requested':return dict(reference_status=state,reference_score='',reference_delta='')
    r=refs.get(row['sha256']);key=(row['cell_id'],row['orientation'])
    if r is None:status='hash_mismatch' if key in ids else 'identity_not_found'
    elif (r['cell_id'],r['orientation'],r['actual'])!=(*key,row['label']):status='metadata_mismatch'
    else:
        s=float(r['dl_score']);delta=score-s
        return dict(reference_status='match' if abs(delta)<=TOL else 'score_mismatch',reference_score=s,reference_delta=delta)
    return dict(reference_status=status,reference_score='',reference_delta='')

def baseline_rows(folder,rows):
    root=Path(folder).resolve(strict=True);report=json.loads((root/'benchmark.json').read_text(encoding='utf-8'))
    if report.get('status')!='complete' or report.get('split')!='validation':raise ValueError('Choose completed validation benchmark')
    with (root/'benchmark_scores.csv').open(encoding='utf-8-sig',newline='') as f:old=list(csv.DictReader(f))
    def identity(r,label):return (r['sha256'],r['cell_id'],r['orientation'],r[label])
    if len(old)!=len(rows) or len({r['sha256'] for r in old})!=len(old) or {identity(r,'actual') for r in old}!={identity(r,'label') for r in rows}:raise ValueError('Baseline validation image identities do not match')
    for r in old:
        for k in METHODS:
            r[k]=float(r[k])
            if not math.isfinite(r[k]):raise ValueError('Nonfinite baseline score')
    metrics,_=summarize(old,METHODS);reported={(m['scope'],m['method']):m for m in report['metrics']}
    for m in metrics:
        ref=reported[(m['scope'],m['method'])]
        if any(abs(m[k]-ref[k])>1e-8 for k in ('auc','threshold','underkill','ok_accepted','flagged_images')):raise ValueError('Baseline report and score CSV disagree')
    return metrics,dict(report_sha256=e.ds.sha(root/'benchmark.json'),scores_sha256=e.ds.sha(root/'benchmark_scores.csv'),model_sha256=report['model_sha256'],identity_matches=len(old),note='Historical report and CSV reconciled; original report did not cryptographically bind CSV.')

def benchmark(manifest,model,output,opt,progress,stop,reference='',normal_folder='',baseline_benchmark=''):
    start=time.monotonic();opt=e.checked_settings(opt);manifest=Path(manifest).resolve(strict=True);model=Path(model).resolve(strict=True);out=Path(output).resolve()
    audit,mid=e.check_manifest(manifest,progress,stop);doc,banks,original=e.load_model(model,opt);ext=TrackingExtractor(original);mh=e.ds.sha(model/'model.json')
    if doc['config']!=audit['config'] or doc['settings']!=audit['settings']:raise ValueError('ROI/patch settings mismatch')
    rows=e.get_rows(manifest,'validation');allrows=list(e.pv.records(manifest/'sources.jsonl'))
    if set(r['label'] for r in rows)!={'OK','NG'} or len({r['sha256'] for r in rows})!=len(rows):raise ValueError('Validation requires unique hashes and both labels')
    if any({r['label'] for r in rows if r['orientation']==o}!={'OK','NG'} for o in ('TOP','BOTTOM')):raise ValueError('Background benchmark requires OK and NG for each orientation')
    if {r['cell_id'] for r in rows}&set(doc['training_cells']) or {r['sha256'] for r in rows}&set(doc['training_hashes']):raise ValueError('Validation overlaps training')
    roots=[Path(p).resolve() for p in audit['folders'].values()]+[model,manifest]
    if normal_folder:roots.append(Path(normal_folder).resolve(strict=True))
    if any(out.is_relative_to(p) for p in roots):raise ValueError('Output must be separate from input folders')
    comparison=baseline_rows(baseline_benchmark,rows) if baseline_benchmark else None
    refs,ids,state=reference_data(reference,mh);out.mkdir(parents=True,exist_ok=False)
    # Optional independent normal-only calibration: no IDs/hashes from any audited split.
    cal=defaultdict(list);calrows=[]
    if normal_folder:
        root=Path(normal_folder).resolve(strict=True);blocked_cells={r['cell_id'] for r in allrows}|set(doc['training_cells']);blocked_hashes={r['sha256'] for r in allrows}|set(doc['training_hashes']);seen=set();seen_views=set()
        files=e.ds.source_files(root)
        for p in files:
            if stop():raise InterruptedError('Cancelled')
            if p.resolve().parent!=root:raise ValueError('Calibration path escapes folder')
            meta=parse_filename(p);cell=meta['cell_id'].upper();ori=meta['filename_orientation'];h=e.ds.sha(p)
            if cell in blocked_cells or h in blocked_hashes or h in seen or (cell,ori) in seen_views:raise ValueError('Calibration overlap or repeated cell view: '+cell)
            seen.add(h);seen_views.add((cell,ori));calrows.append(dict(path=str(p),cell_id=cell,orientation=ori,sha256=h,label='OK'))
        n=Counter(r['orientation'] for r in calrows)
        if min(n['TOP'],n['BOTTOM'])<30:raise ValueError('Independent normal calibration needs at least 30 distinct cell views per orientation')
        for i,r in enumerate(calrows):
            e.guard();progress(f'Normal calibration {i+1}/{len(calrows)}');s=measure(r,audit,ext,banks,opt,stop)
            for g,v in s.items():
                for k in METHODS:cal[(r['orientation'],g,k)].append(v[k])
        e.ds.atomic(out/'normal_calibration.json',dict(rows=calrows,distribution={'|'.join(k):sorted(v) for k,v in cal.items()},method='empirical CDF, right-inclusive with smoothing; independent user-confirmed OK folder'))
    methods=list(METHODS)+(['norm_'+k for k in METHODS] if cal else []);results=[];roirows=[];peak=e.psutil.Process().memory_info().rss
    for i,r in enumerate(rows):
        if stop():raise InterruptedError('Cancelled; partial CSV retained; rerun to complete')
        e.guard();s=measure(r,audit,ext,banks,opt,stop);peak=max(peak,e.psutil.Process().memory_info().rss)
        rec={k:r[k] for k in ('path','cell_id','orientation','sha256')};rec['actual']=r['label']
        for k in METHODS:
            g=max(s,key=lambda g:s[g][k]);rec[k]=s[g][k];rec[k+'_roi']=g
            if cal:
                norm={g:(1+int(np.searchsorted(sorted(cal[(r['orientation'],g,k)]),v[k],side='right')))/(len(cal[(r['orientation'],g,k)])+1) for g,v in s.items()};g=max(norm,key=norm.get);rec['norm_'+k]=norm[g];rec['norm_'+k+'_roi']=g
        hot=s[rec['max_roi']];rec.update(hotspot_x=hot['hotspot_x'],hotspot_y=hot['hotspot_y'],grid_border=hot['grid_border'],padding_present=hot['padding_present'],nominal_zone=hot['nominal_zone'],nominal_body_distance_px=hot['nominal_body_distance_px'],**compare_ref(r,rec['max'],refs,ids,state));results.append(rec)
        for g,v in s.items():roirows.append(dict(sha256=r['sha256'],cell_id=r['cell_id'],orientation=r['orientation'],actual=r['label'],**v))
        if (i+1)%10==0 or i+1==len(rows):write_csv(out/'scores.partial.csv',results);write_csv(out/'roi_scores.partial.csv',roirows)
        progress(f'Benchmark validation {i+1}/{len(rows)}')
    if e.manifest_id(manifest)!=mid or e.ds.sha(model/'model.json')!=mh or e.ds.sha(model/'banks.npz')!=doc['bank_sha256'] or e.ds.sha(model/'resnet18.pth')!=doc['weight_sha256']:raise ValueError('Manifest/model changed during benchmark')
    metrics,sweep=summarize(results,methods);write_csv(out/'benchmark_scores.csv',results);write_csv(out/'roi_scores.csv',roirows);write_csv(out/'benchmark_metrics.csv',metrics);write_csv(out/'threshold_sweep.csv',sweep)
    for name in ('scores.partial.csv','roi_scores.partial.csv'):(out/name).unlink(missing_ok=True)
    report=dict(preprocessing=doc['preprocessing'],status='complete',split='validation',images=len(results),ok=sum(r['actual']=='OK' for r in results),ng=sum(r['actual']=='NG' for r in results),model_sha256=mh,manifest=mid,elapsed_seconds=time.monotonic()-start,peak_sampled_rss_mib=peak/2**20,reference_status=dict(Counter(r['reference_status'] for r in results)),reference_tolerance=TOL,normal_calibration_images=len(calrows),grid_border_max_count=sum(r['grid_border'] for r in results),nominal_zone_counts=dict(Counter(r['nominal_zone'] for r in results)),metrics=metrics,production_ready=False,note='Exploratory validation only. Flagged means Review or NG, not a reject. Grid border and nominal body zone (8 px tolerance) are proxies, not proof of padding/background causation; outside may include real protrusions. Scores use max across ROI statistics; overlapping features may be repeated. No threshold freeze or recipe change.')
    best={o:max((m for m in metrics if m['scope']==o),key=lambda m:(m['ok_accepted'],m['auc'])) for o in ('TOP','BOTTOM')};accepted=sum(m['ok_accepted'] for m in best.values());report['orientation_exploration']=dict(methods=best,ok_accepted=accepted,ok_acceptance=accepted/report['ok'],flagged_images=len(results)-accepted,underkill=0,note='Selected on same validation; not independent evidence or frozen thresholds');
    if comparison:
        previous,meta=comparison;lookup={(m['scope'],m['method']):m for m in previous};delta=[]
        for m in metrics:
            old=lookup.get((m['scope'],m['method']))
            if old:delta.append(dict(scope=m['scope'],method=m['method'],old_auc=old['auc'],new_auc=m['auc'],delta_auc=m['auc']-old['auc'],old_ok_accepted=old['ok_accepted'],new_ok_accepted=m['ok_accepted'],delta_ok_accepted=m['ok_accepted']-old['ok_accepted'],old_flagged=old['flagged_images'],new_flagged=m['flagged_images']))
        write_csv(out/'baseline_comparison.csv',delta);report['baseline_comparison']=meta
    e.ds.atomic(out/'benchmark.json',report);return {k:v for k,v in report.items() if k!='metrics'}
