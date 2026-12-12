"""Selected-folder audit and resumable, coordinate-only patch generation."""
import hashlib,json,os,shutil,tempfile,csv
from pathlib import Path
from dataclasses import asdict
from collections import Counter,defaultdict
from locate import parse_filename
from roi_patches import load_source,extract_loaded
from patch_settings import PatchSettings
import roi_config
KEYS=tuple(f'{s}_{l}' for s in ('training','validation','testing') for l in ('ok','ng'))
EXT={'.png','.jpg','.jpeg','.bmp','.tif','.tiff'}
SCAN_SCOPE='selected_folder_only'
def source_files(base):
    return sorted(p for p in Path(base).iterdir() if p.is_file() and p.suffix.lower() in EXT)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def atomic(path,doc):
    path=Path(path); fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.',suffix='.tmp')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(doc,f,indent=2,ensure_ascii=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def settings_from(s):return PatchSettings(tuple(s['groups']),s['tile'],s['overlap'],tuple(tuple(v) for v in s['overrides']),s['min_fill'],s['orientation'])
def roots_for(folders,out):
    roots={k:Path(folders[k]).resolve(strict=True) for k in KEYS}
    for i,a in enumerate(roots.values()):
        if not a.is_dir() or out.is_relative_to(a) or any(a.is_relative_to(b) or b.is_relative_to(a) for b in list(roots.values())[i+1:]):raise ValueError('Source folders must be distinct, non-nested; output outside sources')
    return roots
def scan(roots,policy='all',exclude_validation=False,progress=lambda s:None,cancel=lambda:False,manual_keep=None):
    manual_keep=set(manual_keep or []);matched_manual=set()
    if policy not in ('all','earliest','latest','block','manual'):raise ValueError('Invalid repeat policy')
    rows=[];issues=[];warnings=[];counts=Counter();cells=defaultdict(set);hashes=defaultdict(list);views=defaultdict(list)
    for key,base in roots.items():
        split,label=key.split('_');files=source_files(base)
        if not files:issues.append({'type':'empty_folder','folder':key})
        for i,p in enumerate(files,1):
            if cancel():raise InterruptedError('Audit cancelled; restart audit')
            progress(f'Auditing {key}: {i}/{len(files)}')
            try:
                if p.resolve().parent!=base:raise ValueError('Source escapes selected folder')
                m=parse_filename(p);r=dict(path=str(p),split=split,label=label.upper(),cell_id=m['cell_id'].upper(),orientation=m['filename_orientation'],sha256=sha(p),duplicate=False,exclusion='');rows.append(r);counts[key]+=1
                cells[r['cell_id']].add(split);hashes[r['sha256']].append(r);views[(split,r['cell_id'],r['orientation'])].append(r)
            except Exception as e:issues.append({'type':'invalid_source','path':str(p),'error':str(e)})
    for c,s in cells.items():
        if len(s)>1:
            item=dict(type='cell_split_overlap',cell_id=c,splits=sorted(s))
            if exclude_validation and s=={'training','validation'}:
                warnings.append(item)
                for r in rows:
                    if r['cell_id']==c and r['split']=='validation':r['exclusion']='training_cell_overlap'
            else:issues.append(item)
    for h,g in hashes.items():
        # Even excluded rows cannot hide conflicting labels/identity.
        identities={(r['label'],r['cell_id'],r['orientation']) for r in g}
        live=[r for r in g if not r['exclusion']]
        if len(identities)>1 or len({r['split'] for r in live})>1:issues.append(dict(type='hash_conflict',sha256=h,paths=[r['path'] for r in g]))
        else:
            for r in live[1:]:r['duplicate']=True;counts['duplicate_skipped']+=1
    for key,g in views.items():
        if len({r['label'] for r in g})>1:issues.append(dict(type='view_label_conflict',key=list(key),paths=[r['path'] for r in g]));continue
        live=[r for r in g if not r['duplicate'] and not r['exclusion']]
        if len(live)>1:
            item=dict(type='multiple_distinct_views',key=list(key),paths=[r['path'] for r in live])
            if policy=='block':issues.append(item)
            elif policy=='manual':
                chosen={r['path'] for r in live}&manual_keep;matched_manual.update(chosen)
                if not chosen:issues.append(dict(item,type='manual_selection_required'))
                else:
                    warnings.append(item)
                    for r in live:
                        if r['path'] not in chosen:r['exclusion']='repeat_manual'
            else:
                warnings.append(item)
                if policy!='all':
                    ordered=sorted(live,key=lambda r:(parse_filename(r['path'])['captured_at'],r['path']))
                    keep=ordered[0 if policy=='earliest' else -1]
                    for r in live:
                        if r is not keep:r['exclusion']='repeat_'+policy
    if policy=='manual' and manual_keep-matched_manual:issues.append(dict(type='stale_manual_selection',paths=sorted(manual_keep-matched_manual)))
    for r in rows:
        if r['exclusion']:counts['excluded']+=1
        elif not r['duplicate']:counts['included']+=1;counts['included_'+r['split']+'_'+r['label'].lower()]+=1
    for k in KEYS:
        if not counts['included_'+k]:issues.append(dict(type='empty_after_exclusions',folder=k))
    return rows,issues,warnings,counts

def run(folders,output,config,settings=None,progress=lambda s:None,cancel=lambda:False,policy='all',exclude_validation=False,resume=None,manual_keep=None):
    settings=settings or PatchSettings(tuple(roi_config.groups(config)))
    if settings.orientation!='filename' or not set(settings.groups)<=set(roi_config.groups(config)):raise ValueError('Invalid dataset settings')
    out=Path(output).resolve();roots=roots_for(folders,out);out.mkdir(parents=True,exist_ok=True)
    dest=Path(resume).resolve(strict=True) if resume else Path(tempfile.mkdtemp(prefix='PatchDataset_',dir=out))
    if any(dest.is_relative_to(a) for a in roots.values()):raise ValueError('Invalid destination')
    cp=dest/'dataset_checkpoint.json';partial=dest/'patches.partial.jsonl';rows=[];issues=[];warnings=[];counts=Counter()
    base=dict(extractor_sha256=sha(Path(__file__).with_name('roi_patches.py')),schema=2,scan_scope=SCAN_SCOPE,config=config,settings=json.loads(json.dumps(asdict(settings))),folders={k:str(v) for k,v in roots.items()},policy=policy,exclude_validation=bool(exclude_validation),manual_keep=sorted(set(manual_keep or [])) if policy=='manual' else [])
    def report(status):
        data=dict(base,status=status,sources=len(rows),counts=dict(counts),issues=issues,warnings=warnings);atomic(dest/'audit.json',data);return dest,data
    def stop():
        if cancel():raise InterruptedError('Paused/cancelled')
    # On resume never modify checkpoint or prior audit until identity is checked.
    if resume:
        saved=json.loads(cp.read_text(encoding='utf-8'))
        if saved['base']!=base:raise ValueError('Resume configuration mismatch')
    try:
        rows,issues,warnings,counts=scan(roots,policy,exclude_validation,progress,cancel,base['manual_keep'])
    except InterruptedError:
        if resume:raise
        issues=[{'type':'cancelled','error':'Audit interrupted; restart audit'}];return report('cancelled')
    signature=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    if resume:
        if signature!=saved['signature'] or issues:raise ValueError('Sources changed or audit blocked; start a new manifest')
        if not partial.is_file() or partial.stat().st_size<saved['offset']:raise ValueError('Missing/truncated partial manifest')
        if sha(dest/'sources.jsonl')!=saved['sources_sha']:raise ValueError('Sources manifest changed')
        counts=Counter(saved['counts']);start=saved['next'];offset=saved['offset']
    else:
        with (dest/'sources.jsonl').open('w',encoding='utf-8') as f:
            for r in rows:f.write(json.dumps(r)+'\n')
        with (dest/'audit_details.csv').open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.writer(f);w.writerow(['severity','type','details']);w.writerows([('block',i['type'],json.dumps(i)) for i in issues]+[('warning',i['type'],json.dumps(i)) for i in warnings])
        if issues:return report('blocked')
        start=offset=0;partial.touch();saved=dict(base=base,signature=signature,sources_sha=sha(dest/'sources.jsonl'),next=0,offset=0,counts=dict(counts));atomic(cp,saved)
    try:
        with partial.open('r+b') as f:
            f.truncate(offset);f.seek(offset)
            for i in range(start,len(rows)):
                stop();r=rows[i]
                if not r['duplicate'] and not r['exclusion']:
                    if i%100==0 and shutil.disk_usage(dest).free<256*1024**2:raise OSError('Less than 256 MiB free')
                    progress(f'Extracting {i+1}/{len(rows)} · {r["orientation"]}')
                    gray,h=load_source(r['path']);coverage={};n=0
                    if h!=r['sha256']:raise ValueError('Source changed: '+r['path'])
                    for p in extract_loaded(r['path'],gray,h,config,settings=settings,coverage=coverage,cancel=cancel):
                        stop();row={k:v for k,v in r.items() if k not in ('duplicate','exclusion')};row.update(group=p.group,x=p.x,y=p.y,width=p.width,height=p.height);f.write((json.dumps(row)+'\n').encode());n+=1
                    stop()
                    if set(coverage)!=set(settings.groups) or any(a<=0 or a!=b for a,b,_ in coverage.values()):raise ValueError('Incomplete ROI coverage: '+r['path'])
                    counts['patches']+=n;counts[r['split']+'_'+r['orientation']+'_patches']+=n
                # Commit complete images only; crash rolls back at most 24 images.
                if (i+1)%25==0 or i+1==len(rows):
                    f.flush();os.fsync(f.fileno());saved.update(next=i+1,offset=f.tell(),counts=dict(counts));atomic(cp,saved)
        os.replace(partial,dest/'patches.jsonl');result=report('complete');cp.unlink(missing_ok=True);return result
    except Exception as e:
        issues.append({'type':'cancelled' if isinstance(e,InterruptedError) else 'extraction_error','error':str(e)});return report('cancelled' if isinstance(e,InterruptedError) else 'failed')
