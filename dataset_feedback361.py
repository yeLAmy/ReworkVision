"""Fail-closed feedback audit, immutable staging and post-training copy."""
import json,hashlib,os,shutil,tempfile,uuid
from pathlib import Path
from datetime import datetime,timezone
from locate import parse_filename
from source_manager361 import digest
from patch_dataset import atomic
EXT={'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}
def roots(root):
    root=Path(root).resolve(strict=True)
    layouts=[{'training':('01_Training','TRAINING'),'validation':('02_Validation','VALIDATION'),'testing':('03_Test','TEST')}]
    flat={(s,l):root/d/(p+'_'+l) for s,(d,p) in layouts[0].items() for l in ('OK','NG')}
    if all(p.is_dir() for p in flat.values()):return [(s,l,None,p) for (s,l),p in flat.items()]
    nested=[(s,l,o,root/d/o/l) for s,d in [('training','Train'),('validation','Validation'),('testing','Test')] for o in ('TOP','BOTTOM') for l in ('OK','NG')]
    if all(p.is_dir() for s,l,o,p in nested):return nested
    raise ValueError('Select the existing dataset root containing all Train/Validation/Test class folders. No new split is created automatically.')
def audit(root,samples,model,manifest,progress=lambda *a:None,doc=None):
    root=Path(root).resolve(strict=True);rs=roots(root);protected=set();protected_sha=set();hashes={};views={};dest={};existing_paths={};scanned=0
    # Include every original holdout cell, even excluded ones, from immutable audited manifest.
    manifest=Path(manifest);a=json.loads((manifest/'audit.json').read_text(encoding='utf-8'));src=manifest/'sources.jsonl'
    if a.get('status')!='complete' or a.get('issues'):raise ValueError('Select a completed audited PatchDataset manifest.')
    with src.open(encoding='utf-8') as f:rows=[json.loads(line) for line in f]
    if len(rows)!=a.get('sources'):raise ValueError('Manifest source count mismatch')
    for r in rows:
        if r['split'] not in ('training','validation','testing'):raise ValueError('Invalid manifest split')
        if r['split'] in ('validation','testing'):protected.add(r['cell_id'].upper());protected_sha.add(r['sha256'])
    if not protected:raise ValueError('Manifest lacks protected holdouts')
    for s,l,o,p in rs:
        if s=='training':dest[(o,l)]=p
        for f in p.rglob('*'):
            if f.suffix.lower() not in EXT or not f.is_file():continue
            if f.is_symlink() or not f.resolve().is_relative_to(p.resolve()):raise ValueError('Unsafe dataset link: '+str(f))
            scanned+=1
            if scanned%50==0:progress(scanned,0,'Auditing dataset files')
            m=parse_filename(f);cid=m['cell_id'].upper();view=m['filename_orientation'];h=digest(f)
            if o and o!=view:raise ValueError('Dataset orientation mismatch: '+str(f))
            if s!='training':protected.add(cid);protected_sha.add(h);continue
            k=(cid,view)
            if h in hashes and hashes[h]!=(l,k):raise ValueError('Existing training hash conflict: '+str(f))
            if k in views and views[k]!=l:raise ValueError('Existing training view label conflict: '+str(f))
            hashes[h]=(l,k);views[k]=l;existing_paths.setdefault(h,f)
    known=list((model or {}).get('samples',{}).items())
    if doc:
        import advanced
        for bank in advanced.model_bank(doc.get('phase2') or {}).values():known.extend(bank.get('samples',{}).items())
    for h,v in known:
        m=parse_filename(v['filename']);k=(m['cell_id'].upper(),m['filename_orientation']);l='NG' if v['y'] else 'OK'
        if h in hashes and hashes[h]!=(l,k) or k in views and views[k]!=l:raise ValueError('Recipe/dataset label conflict: '+v['filename'])
        hashes[h]=(l,k);views[k]=l
    accepted=[];seen=set()
    for f,l,mode in samples:
        f=Path(f);m=parse_filename(f);cid=m['cell_id'].upper();o=m['filename_orientation'];h=digest(f);k=(cid,o)
        if l not in ('OK','NG') or mode in ('top','bottom') and mode.upper()!=o:raise ValueError('Invalid manual label/orientation: '+f.name)
        if cid in protected or h in protected_sha:raise ValueError('Protected Validation/Test sample: '+f.name)
        if h in hashes and hashes[h]!=(l,k) or k in views and views[k]!=l:raise ValueError('Label conflict: '+f.name)
        if h in seen:continue
        seen.add(h);hashes[h]=(l,k);views[k]=l;target=existing_paths.get(h,dest.get((o,l),dest.get((None,l)))/f.name)
        if target.exists() and digest(target)!=h:raise ValueError('Destination filename collision: '+str(target))
        accepted.append(dict(source=str(f),label=l,mode=mode,sha256=h,target=str(target),cell_id=cid,orientation=o))
    return accepted

def stage(root,entries):
    root=Path(root);base=root/'_feedback_pending';base.mkdir(exist_ok=True);folder=base/uuid.uuid4().hex;folder.mkdir()
    for i,e in enumerate(entries):
        p=folder/e['label']/Path(e['source']).name;p.parent.mkdir(exist_ok=True)
        if p.exists():raise ValueError('Staging filename collision: '+p.name)
        shutil.copyfile(e['source'],p)
        if digest(p)!=e['sha256']:raise ValueError('Source changed while staging')
        e['staged']=str(p)
    atomic(folder/'transaction.json',dict(status='staged',entries=entries));return folder

def commit(folder,entries,model,skipped,doc):
    folder=Path(folder);root=folder.parent.parent;result=[];skip={s.split(':',1)[0] for s in skipped}
    atomic(folder/'transaction.json',dict(status='trained_pending_copy',entries=entries,recipe_revision=doc.get('revision') if doc else None))
    for e in entries:
        h=e['sha256'];p=Path(e['target']);s=Path(e['staged']);v=model.get('samples',{}).get(h)
        if not v or v['y']!=int(e['label']=='NG') or s.name in skip:result.append(dict(e,status='not_trained'));continue
        try:
            if digest(s)!=h:raise ValueError('Staged hash changed')
            if p.exists():
                if digest(p)!=h:raise ValueError('Destination collision')
                status='already_present'
            else:
                fd,tmp=tempfile.mkstemp(dir=p.parent,prefix='.feedback-',suffix='.partial');os.close(fd)
                try:
                    shutil.copyfile(s,tmp)
                    if digest(tmp)!=h:raise ValueError('Copy verification failed')
                    with open(tmp,'rb+') as f:os.fsync(f.fileno())
                    if os.name=='nt':os.rename(tmp,p)
                    else:os.link(tmp,p)
                finally:Path(tmp).unlink(missing_ok=True)
                status='added'
            result.append(dict(e,status=status))
        except Exception as exc:result.append(dict(e,status='copy_failed',error=str(exc)))
    report=dict(status='copy_incomplete' if any(r['status']=='copy_failed' for r in result) else 'complete',timestamp=datetime.now(timezone.utc).isoformat(),recipe_revision=doc.get('revision') if doc else None,entries=result)
    atomic(folder/'transaction.json',report);history=root/'_feedback_history';history.mkdir(exist_ok=True);atomic(history/(folder.name+'.json'),report)
    return report
