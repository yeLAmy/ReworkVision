"""Workspace resource discovery and safe, explicit consolidation. No model loading or data edits."""
import os, sys, re, json, hashlib
from pathlib import Path
from comparison_checkpoint import digest, read, atomic, lock
import workspace364 as ws

WEIGHTS={
    'weights':('resnet18-f37072fd.pth','f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'),
    'teacher_small':('pretrained_teacher_small.pth','a16ded54719674435576aee641152616a640dfc6dc2b83115dab6e226610ae7d'),
    'teacher_medium':('pretrained_teacher_medium.pth','f7356663c8e00ada12ae01fb8c8aad0a1de2f800f8eadf252a46d29bbdfdf718'),
}
ROLES=(*WEIGHTS,'repro_manifest','manifest','queue','comparison','bg03','efficientad')
NAMES=('REWORK_WORKSPACE','Workspace','ReworkVision_Workspace')
MARKERS={'repro_manifest':'audit.json','manifest':'audit.json','queue':'queue_summary.json','comparison':'comparison_summary.json','bg03':'model.json','efficientad':'validation_calibration.json'}

def app_root():
    return Path(sys.executable if getattr(sys,'frozen',False) else __file__).resolve().parent

def valid_workspace(path):
    try:
        p=Path(path);d=read(p/'workspace.json')
        return p.is_dir() and d.get('schema')==1 and bool(re.fullmatch('[0-9a-f]{32}',str(d.get('id',''))))
    except (OSError,ValueError,TypeError,AttributeError):return False

def auto_connect(app=None):
    """Keep explicit valid workspace. Only attach to a unique nearby existing identity."""
    config=ws.local();current=config.get('workspace')
    if current and valid_workspace(current) and (not config.get('workspace_id') or ws.workspace_id(current)==config['workspace_id']):return {'status':'Remembered','workspace':str(Path(current).resolve())}
    app=Path(app or app_root()).resolve();found={}
    for p in (app,*list(app.parents)[:7]):
        if p==p.parent or p==Path.home().resolve():break
        for q in (p,*(p/n for n in NAMES)):
            if valid_workspace(q):found[str(q.resolve())]=ws.workspace_id(q)
    known=config.get('workspace_id')
    if not known and current:
        ids=list(config.get('datasets',{}));known=ids[0] if len(ids)==1 else None
        if len(ids)>1:return {'status':'Choose manually','candidates':list(found),'reason':'Previous workspace identity ambiguous'}
    if known:found={p:i for p,i in found.items() if i==known}
    if len(found)!=1:return {'status':'Choose manually' if found else 'Not configured','candidates':list(found)}
    p=ws.open_workspace(next(iter(found)));return {'status':'Auto-connected','workspace':str(p)}

def _paths(paths):
    seen=set()
    for p in paths:
        if not p:continue
        try:
            q=Path(p).expanduser()
            if q.is_symlink() or not q.exists():continue
            q=q.resolve();k=os.path.normcase(str(q))
            if k not in seen:seen.add(k);yield q
        except (OSError,ValueError,TypeError):continue

def weight_candidates(role, w=None, app=None, saved=(), python=''):
    name=WEIGHTS[role][0];app=Path(app or app_root());out=[]
    if w:
        p=ws.resource(w,role)
        if p:out.append(p)
        out.append(Path(w)/ws.ROLES[role]/name)
    out += [app/'weights'/name,app/'dl_portable'/'weights'/name]
    if python:out.append(Path(python).parent/'weights'/name)
    out += list(saved)+[ws.local_dir()/'dl_weights'/name]
    return list(_paths(out))

def weight_hash(role,p):
    p=Path(p)
    if not p.is_file() or p.suffix.lower()!='.pth' or not 0<p.stat().st_size<256*2**20:raise ValueError('Invalid weight file')
    h=digest(p)
    for n in ('weights_manifest.json','teacher_manifest.json'):
        m=p.parent/n
        if m.is_file():
            claims=read(m).get('sha256',{});claimed=claims.get(p.name)
            if claimed is not None and claimed!=h:raise ValueError('Weight manifest hash mismatch: '+p.name)
    if h!=WEIGHTS[role][1]:raise ValueError('Different from the verified project weight identity; manual review required')
    return h

def tree_hash(root,progress=lambda s:None):
    root=Path(root);rows={}
    if not root.is_dir():raise ValueError('Resource must be a folder')
    for p in sorted(root.rglob('*')):
        if p.is_symlink():raise ValueError('Linked resource: '+str(p))
        if not p.is_file() or p.name.endswith(('.lock','.partial','.tmp','-wal','-shm')) or p.name.startswith('.rv-'):continue
        rel=p.relative_to(root).as_posix();ws.relsafe(rel)
        progress('Hashing '+root.name+'/'+rel);st=p.stat();h=digest(p);a=p.stat()
        if (st.st_size,st.st_mtime_ns)!=(a.st_size,a.st_mtime_ns):raise ValueError('Resource changed during hashing')
        rows[rel]={'sha256':h,'size':st.st_size}
    if not rows:raise ValueError('Empty resource')
    return ws.rev(rows)

def verify(role,path,weights='',progress=lambda s:None):
    p=Path(path)
    if role in WEIGHTS:return weight_hash(role,p)
    d=read(p/MARKERS[role])
    if role in ('manifest','repro_manifest'):
        from dl_jobs import complete_manifest
        if not complete_manifest(p):raise ValueError('Incomplete or blocked audit')
        if role=='repro_manifest':
            from safety363 import MANIFEST
            if {n:digest(p/n) for n in MANIFEST}!=MANIFEST:raise ValueError('Not the exact original 596-image audited validation manifest')
    elif role=='queue':
        if d.get('status')!='complete' or not weights:raise ValueError('Completed orientation queue and verified ResNet18 required')
        from model_registry36 import model_record
        model_record(p,'orientation',weights)
        from safety363 import MANIFEST
        for ms in ('MS-01','MS-03'):
            if read(p/ms/'experiment_metadata.json').get('manifest')!=MANIFEST:raise ValueError('Queue does not match the original audited manifest')
    elif role=='comparison':
        if d.get('status')!='complete':raise ValueError('Comparison not complete')
        # Verify each calibrated EfficientAD model without loading any serialized weights.
        from model_registry36 import model_record
        expected={r['model'] for r in d.get('reports',[]) if str(r.get('model','')).startswith('EA-')}
        if not expected or any(not (p/name).is_dir() for name in expected):raise ValueError('Missing completed EfficientAD artifacts')
        for name in sorted(expected):
            if name not in ('EA-00','EA-01','EA-02','EA-03'):raise ValueError('Unexpected EfficientAD preset')
            model_record(p/name,'efficientad')
        if not (p/'comparison_metrics.csv').is_file():raise ValueError('Missing comparison metrics')
    elif role in ('bg03','efficientad'):
        from model_registry36 import model_record
        model_record(p,role)
    return tree_hash(p,progress)

def candidate_folders(w,role,exports,saved):
    out=[];p=ws.resource(w,role)
    if p:out.append(p)
    parent=Path(w)/ws.ROLES[role]
    for base in _paths([parent,*exports]):
        if not base.is_dir():continue
        for q in sorted(base.iterdir()):
            if q.is_dir() and not q.is_symlink() and (q/MARKERS[role]).is_file():out.append(q)
            if role=='efficientad' and q.is_dir() and not q.is_symlink() and q.name.startswith('Comparison'):
                out += [a for a in sorted(q.glob('EA-*')) if a.is_dir() and not a.is_symlink() and (a/MARKERS[role]).is_file()]
    out+=list(saved)
    return list(_paths(out))

def integrity_path(w):return Path(w)/'08_Settings'/'resource_integrity3642.json'
def integrity(w):
    p=integrity_path(w);return read(p).get('resources',{}) if p.is_file() else {}

def scan(w,saved=None,exports=(),app=None,python='',progress=lambda s:None,roles=ROLES):
    """Read only. Record exact identity and conflict alternatives; never pick newest by date."""
    w=Path(w).resolve();saved=saved or {};prior=integrity(w);result={};weight=''
    exports=list(exports)+[Path.home()/'ReworkVision'/'Exports']
    # All selected paths are verified; missing resources may be found in known folders.
    for role in roles:
        progress('Scanning '+role);selected=ws.resource(w,role);bound=ws.bindings(w).get(role)
        paths=weight_candidates(role,w,app,saved.get(role,()),python) if role in WEIGHTS else candidate_folders(w,role,exports,saved.get(role,()))
        candidates=[]
        for p in paths:
            try:
                h=verify(role,p,weight,progress)
                previous=prior.get(role,{})
                if p.is_relative_to(w) and previous.get('path')==p.relative_to(w).as_posix() and previous.get('sha256')!=h:raise ValueError('Previously recorded resource changed')
                candidates.append(dict(path=str(p),sha256=h,valid=True))
            except Exception as e:candidates.append(dict(path=str(p),valid=False,issue=str(e)))
        ok=[c for c in candidates if c['valid']];bad=[c for c in candidates if not c['valid']];chosen=None
        current=next((c for c in candidates if selected and Path(c['path'])==selected.resolve()),None)
        if bound and (not current or not current['valid']):status='Review required';recommendation='Keep binding; restore exact verified bytes or explicitly select a verified resource.'
        elif current:
            chosen=current;status='Verified';recommendation='Keep existing binding; do not copy duplicates or switch models.'
        elif len({c['sha256'] for c in ok})==1 and ok and not bad:
            chosen=ok[0];status='Available';recommendation='Copy/register verified resource once.'
        elif candidates:
            status='Review required';recommendation='Multiple versions or invalid candidates; select manually. No automatic overwrite.'
        else:status='Missing';recommendation='Locate approved resource with Import / Select Resource.'
        if chosen and role in WEIGHTS:
            canonical=w/ws.ROLES[role]/WEIGHTS[role][0]
            if canonical.exists() and canonical.resolve()!=Path(chosen['path']).resolve():
                try:
                    if weight_hash(role,canonical)!=chosen['sha256']:raise ValueError('Different canonical weight')
                except Exception as e:status='Review required';recommendation=str(e);chosen=None
            if chosen and role=='weights':weight=chosen['path']
        # Alternative valid content and invalid files remain visible even when existing binding is verified.
        duplicates=sum(1 for c in ok if chosen and c['sha256']==chosen['sha256'] and c['path']!=chosen['path'])
        alternatives=sum(1 for c in ok if chosen and c['sha256']!=chosen['sha256'])
        result[role]=dict(status=status,binding=str(selected or ''),choice=chosen,duplicates=duplicates,alternatives=alternatives,invalid=len(bad),recommendation=recommendation,candidates=candidates)
    return result

def consolidate(w,report,progress=lambda s:None):
    """Reverify then bind/copy. Originals retained. No arbitrary recipe or model selection."""
    w=Path(w).resolve();out={};weight=''
    with lock(w/'.resource_center.lock'):
        known=integrity(w)
        for role,item in report.items():
            c=item.get('choice')
            if not c or item['status'] not in ('Available','Verified'):continue
            p=Path(c['path']);progress('Registering '+role)
            try:
                if verify(role,p,weight,progress)!=c['sha256']:raise ValueError('Source changed after scan')
                current=ws.resource(w,role);bound=ws.bindings(w).get(role)
                if bound and (not current or current.resolve()!=p.resolve()):raise ValueError('Binding changed after scan')
                if role in WEIGHTS:
                    target=ws.inside(w,ws.ROLES[role]+'/'+WEIGHTS[role][0]);h=c['sha256']
                    if target.exists():
                        if weight_hash(role,target)!=h:raise ValueError('Canonical weight conflict')
                    else:ws.publish(p,target)
                    if weight_hash(role,target)!=h:raise ValueError('Canonical copy mismatch')
                    ws.set_resource(w,role,target)
                    if role=='weights':weight=str(target)
                else:
                    # Source directory already managed or copy exactly once; do not select a different existing model.
                    target=p if p.resolve().is_relative_to(w) else ws.inside(w,ws.ROLES[role]+'/'+p.name)
                    if target.exists() and target.resolve()!=p.resolve() and verify(role,target,weight,progress)!=c['sha256']:raise ValueError('Destination resource conflict; do not overwrite')
                    old_bindings=ws.bindings(w)
                    try:
                        target=ws.adopt(w,role,p,progress)
                        if verify(role,target,weight,progress)!=c['sha256']:raise ValueError('Resource copy mismatch')
                    except Exception:
                        if ws.bindings(w)!=old_bindings:atomic(w/'08_Settings'/'bindings.json',old_bindings)
                        raise
                known[role]={'path':target.relative_to(w).as_posix(),'sha256':c['sha256']}
                out[role]={'status':'Registered','path':str(target),'duplicates_skipped':item['duplicates']}
                atomic(integrity_path(w),{'schema':1,'resources':known})
            except Exception as e:out[role]={'status':'Review required','issue':str(e)}
        # A single canonical manifest accompanies portable weights; only write verified entries.
        weights={}
        for role,(name,_) in WEIGHTS.items():
            p=w/ws.ROLES[role]/name
            if p.is_file():
                try:weights[name]=weight_hash(role,p)
                except Exception:pass
        if weights:atomic(w/'07_Resources'/'Pretrained_Weights'/'weights_manifest.json',{'schema':1,'sha256':weights,'source':'verified project resource identities; originals preserved'})
    return out
