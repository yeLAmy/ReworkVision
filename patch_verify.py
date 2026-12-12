"""Read-only source/manifest integration check; one decoded image at a time."""
import json, os, platform, sys, time, tempfile, hashlib, math
from pathlib import Path
from collections import Counter
from datetime import datetime, timezone
import cv2, numpy as np, psutil
import roi_config
from locate import parse_filename
from roi_patches import load_source, extract_loaded
from patch_settings import PatchSettings
from patch_dataset import KEYS, SCAN_SCOPE, source_files, scan, sha


def records(path):
    with path.open('r', encoding='utf-8') as f:
        for line in f:
            if len(line)>1_000_000: raise ValueError('Oversized manifest record')
            yield json.loads(line)


def verify(directory, progress=lambda s:None, cancel=lambda:False):
    directory=Path(directory).resolve(strict=True)
    start=time.perf_counter(); proc=psutil.Process(); rss0=proc.memory_info().rss; rssmax=rss0
    result={'status':'failed','started_utc':datetime.now(timezone.utc).isoformat(), 'scope':'Manifest integrity and reproducibility, not defect detection accuracy', 'runtime':{'python':sys.version,'opencv':cv2.__version__,'numpy':np.__version__,'platform':platform.platform(),'logical_cpus':os.cpu_count(),'system_ram_bytes':psutil.virtual_memory().total},'images_verified':0,'patches_verified':0,'duplicates_skipped':0,'counts':{},'error':None}
    counts=Counter(); elapsed_images=[]; current=None
    def stop():
        if cancel(): raise InterruptedError('Verification cancelled')
    try:
        audit=json.loads((directory/'audit.json').read_text(encoding='utf-8'))
        if audit.get('status')!='complete' or audit.get('issues'):raise ValueError('Only a completed, clean audit can be verified')
        if audit.get('scan_scope')!=SCAN_SCOPE:raise ValueError('Legacy recursive manifest; regenerate using selected-folder-only audit')
        config=audit['config']; expected=roi_config.config(config['active_rois'],config['merge_corners'])
        if config!=expected:raise ValueError('ROI engine or configuration changed; regenerate manifest')
        s=audit['settings']; settings=PatchSettings(tuple(s['groups']),s['tile'],s['overlap'],tuple(tuple(v) for v in s['overrides']),s['min_fill'],s['orientation'])
        if settings.orientation!='filename' or not set(settings.groups)<=set(roi_config.groups(config)):raise ValueError('Invalid dataset patch settings')
        roots={k:Path(audit['folders'][k]).resolve(strict=True) for k in KEYS}
        for i,a in enumerate(roots.values()):
            if not a.is_dir() or directory.is_relative_to(a) or any(a.is_relative_to(b) or b.is_relative_to(a) for b in list(roots.values())[i+1:]):raise ValueError('Invalid source/output folder separation')
        modern=audit.get('schema')==2
        if modern:
            if audit.get('extractor_sha256') and audit['extractor_sha256']!=sha(Path(__file__).with_name('roi_patches.py')):raise ValueError('Patch extractor changed; regenerate manifest')
            expected_rows,issues,_,_=scan(roots,audit['policy'],audit['exclude_validation'],progress,cancel,audit.get('manual_keep',[]))
            if issues:raise ValueError('Current source audit is blocked')
            if list(records(directory/'sources.jsonl'))!=expected_rows:raise ValueError('Source manifest differs from current audited sources')
        cells={}; views={}; hashes={}; paths=set(); source_counts=Counter(); patch_rows=records(directory/'patches.jsonl')
        total=int(audit['sources']); seen=0
        for r in records(directory/'sources.jsonl'):
            stop(); seen+=1; current=r['path']; p=Path(current).resolve(strict=True); key=r['split']+'_'+r['label'].lower()
            if key not in roots or r['label'] not in ('OK','NG') or p.parent != roots[key] or p in paths:raise ValueError('Invalid source path or label')
            paths.add(p); source_counts[key]+=1; m=parse_filename(p); cell=m['cell_id'].upper(); orient=m['filename_orientation']; h=r['sha256']
            if r['cell_id']!=cell or r['orientation']!=orient:raise ValueError('Source identity mismatch')
            if not modern and cells.setdefault(cell,r['split'])!=r['split']:raise ValueError('Cell ID crosses dataset splits')
            v=(r['split'],cell,orient); identity=(v,r['label'],h)
            if not modern and views.setdefault(v,identity)!=identity:raise ValueError('Conflicting cell view')
            if type(r['duplicate']) is not bool:raise ValueError('Invalid duplicate flag')
            duplicate=r['duplicate'] if modern else h in hashes
            if not modern and duplicate and hashes[h]!=identity:raise ValueError('Conflicting source hash')
            if duplicate!=r['duplicate']:raise ValueError('Duplicate flag mismatch')
            hashes[h]=identity
            progress(f'Verifying {seen}/{total} · {orient} · {result["patches_verified"]} patches')
            t=time.perf_counter(); gray,digest=load_source(p)
            if digest!=h:raise ValueError('Source hash changed')
            if modern and r['exclusion']:del gray;continue
            if duplicate:result['duplicates_skipped']+=1;del gray;continue
            coverage={}; n=0
            for q in extract_loaded(p,gray,digest,config,settings=settings,coverage=coverage,cancel=cancel):
                stop(); row=next(patch_rows,None)
                target={k:v for k,v in r.items() if k not in ('duplicate','exclusion')}
                target.update(group=q.group,x=q.x,y=q.y,width=q.width,height=q.height)
                if row!=target:raise ValueError('Missing, altered, or out-of-order patch record')
                if q.orientation!=orient or not np.array_equal(q.image,gray[q.y:q.y+q.height,q.x:q.x+q.width]) or q.mask.shape!=q.image.shape or not q.mask.any():raise ValueError('Patch pixel, orientation or mask mismatch')
                n+=1; result['patches_verified']+=1; rssmax=max(rssmax,proc.memory_info().rss)
            stop()
            if set(coverage)!=set(settings.groups) or any(a<=0 or a!=b for a,b,_ in coverage.values()) or sum(c for _,_,c in coverage.values())!=n:raise ValueError('Incomplete ROI coverage or patch count')
            result['images_verified']+=1; counts[r['split']+'_'+orient+'_images']+=1;counts[r['split']+'_'+orient+'_patches']+=n;elapsed_images.append(time.perf_counter()-t);del gray
        if next(patch_rows,None) is not None:raise ValueError('Unexpected extra patch records')
        if seen!=total or not all(source_counts[k]>0 for k in KEYS) or any(source_counts[k]!=audit['counts'].get(k) for k in KEYS) or result['patches_verified']!=audit['counts'].get('patches') or result['duplicates_skipped']!=audit['counts'].get('duplicate_skipped',0):raise ValueError('Audit count mismatch')
        if any(v!=audit['counts'].get(k) for k,v in counts.items() if k.endswith('_patches')):raise ValueError('Orientation patch counts disagree with audit')
        # Detect files added/removed since audit, including exact duplicates.
        for base in roots.values():
            for p in source_files(base):
                stop()
                if p.resolve().parent != base or p.resolve() not in paths:raise ValueError('New source since audit: '+str(p))
        result['status']='complete'
    except Exception as e:
        result['status']='cancelled' if isinstance(e,InterruptedError) else 'failed';result['error']=str(e);result['last_source']=current
    finally:
        if 'patch_rows' in locals():patch_rows.close()
    seconds=time.perf_counter()-start;rssmax=max(rssmax,proc.memory_info().rss)
    result.update(counts=dict(counts),elapsed_seconds=seconds,images_per_second=result['images_verified']/max(seconds,1e-9),rss_start_mib=rss0/2**20,rss_max_sampled_mib=rssmax/2**20,source_processing_p95_ms=float(np.percentile(elapsed_images,95)*1000) if elapsed_images else None,finished_utc=datetime.now(timezone.utc).isoformat())
    fd,name=tempfile.mkstemp(prefix='integration_',suffix='.json.tmp',dir=directory); out=Path(name).with_suffix('')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(result,f,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(name,out)
    finally:
        if os.path.exists(name):os.unlink(name)
    return out,result
