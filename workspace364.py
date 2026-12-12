"""Portable workspace and safe additive dataset exchange. No inspection-engine changes."""
import os, json, hashlib, shutil, tempfile, zipfile, re, uuid, sqlite3
from pathlib import Path, PurePosixPath, PureWindowsPath
from datetime import datetime, timezone
from collections import defaultdict, Counter
from comparison_checkpoint import atomic, read, digest, lock

DIRS=('01_Recipes','02_Models','03_Datasets','04_Experiments','05_Validation','06_Inspection','07_Resources','08_Settings','09_Backups')
EXT={'.jpg','.jpeg','.png','.bmp','.tif','.tiff'}
LAYOUT={'training':('01_Training','TRAINING'),'validation':('02_Validation','VALIDATION'),'testing':('03_Test','TEST')}
ROLES={'repro_manifest':'03_Datasets/Manifests','manifest':'03_Datasets/Manifests','queue':'04_Experiments','comparison':'04_Experiments','bg03':'02_Models','efficientad':'02_Models','recipe':'01_Recipes','weights':'07_Resources/Pretrained_Weights','teacher_small':'07_Resources/Pretrained_Weights','teacher_medium':'07_Resources/Pretrained_Weights'}

def now():return datetime.now(timezone.utc).isoformat()
def local_dir():return Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'ReworkVision'
def config_path():return local_dir()/'workspace364_local.json'
def local():return read(config_path()) if config_path().is_file() else {}
def active():
    d=local();v=d.get('workspace');p=Path(v) if v else None
    if not p or not (p/'workspace.json').is_file():return None
    try:
        return p if not d.get('workspace_id') or workspace_id(p)==d['workspace_id'] else None
    except (OSError,ValueError,KeyError,TypeError):return None
def local_set(**kw):
    d=local();d.update(kw);atomic(config_path(),d)
def workspace_id(w):return read(Path(w)/'workspace.json')['id']
def create(w):
    w=Path(w).resolve();w.mkdir(parents=True,exist_ok=True)
    if not (w/'workspace.json').exists():atomic(w/'workspace.json',dict(schema=1,id=uuid.uuid4().hex,created=now()))
    for n in DIRS:(w/n).mkdir(exist_ok=True)
    for n in ('Manifests','Revision_History','Sync_Packages','Pending_Feedback'):(w/'03_Datasets'/n).mkdir(exist_ok=True)
    (w/'07_Resources'/'Pretrained_Weights').mkdir(exist_ok=True)
    return w

def open_workspace(w):
    w=Path(w).resolve(strict=True)
    if read(w/'workspace.json').get('schema')!=1:raise ValueError('Unsupported workspace schema')
    create(w);local_set(workspace=str(w),workspace_id=workspace_id(w));return w

def relsafe(s):
    if not isinstance(s,str) or not s or '\\' in s or ':' in s or any(ord(c)<32 for c in s):raise ValueError('Unsafe relative path')
    p=PurePosixPath(s)
    if p.is_absolute() or str(p)!=s or any(x in ('','.','..') or x.endswith(('.', ' ')) or PureWindowsPath(x).is_reserved() for x in p.parts):raise ValueError('Unsafe relative path: '+s)
    return p

def inside(root,s):
    root=Path(root).resolve();p=root.joinpath(*relsafe(s).parts)
    if not p.resolve().is_relative_to(root) or any(q.is_symlink() for q in (p,*p.parents) if q!=root and q.is_relative_to(root)):raise ValueError('Unsafe linked path: '+s)
    return p

def split_roots(root):
    root=Path(root).resolve(strict=True)
    flat=[(s,l,None,root/d/(p+'_'+l)) for s,(d,p) in LAYOUT.items() for l in ('OK','NG')]
    nested=[(s,l,o,root/d/o/l) for s,d in [('training','Train'),('validation','Validation'),('testing','Test')] for o in ('TOP','BOTTOM') for l in ('OK','NG')]
    for layout in (flat,nested):
        if all(p.is_dir() and not p.is_symlink() and p.resolve().is_relative_to(root) for s,l,o,p in layout):return layout
    raise ValueError('Select the root of the existing six class folders (or Train/Validation/Test direction folders).')

def dataset_root(w=None):
    w=w or active()
    if not w:return None
    w=Path(w);v=local().get('datasets',{}).get(workspace_id(w))
    if not v:return None
    p=inside(w,v['path']) if v['mode']=='managed' else Path(v['path'])
    return p if p.is_dir() else None

def link(w,root,managed=False):
    w=Path(w).resolve();root=Path(root).resolve(strict=True);split_roots(root)
    if managed and not root.is_relative_to(w/'03_Datasets'):raise ValueError('Managed dataset must be inside 03_Datasets')
    if w.is_relative_to(root):raise ValueError('Workspace cannot be inside Dataset')
    if not managed and root.is_relative_to(w):raise ValueError('Use Managed mode for a dataset inside the workspace')
    d=local().get('datasets',{});d[workspace_id(w)]={'mode':'managed' if managed else 'linked','path':root.relative_to(w).as_posix() if managed else str(root)};local_set(datasets=d)

def meta(name):
    stem=re.sub(r'\(\d+\)$','',Path(name).stem);m=re.fullmatch(r'MONO-SEPA_(\d{17})_([^_]+)_([^_]+)_([^_]+)_([^_]+)_([12]_1)_(.+)',stem,re.I)
    if not m:raise ValueError('Unrecognized image filename: '+name)
    datetime.strptime(m[1],'%Y%m%d%H%M%S%f');return m[4].upper(),{'1_1':'TOP','2_1':'BOTTOM'}[m[6]]
def rev(rows):return hashlib.sha256(json.dumps(rows,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def revision_dir(w):return Path(w)/'03_Datasets'/'Revision_History'
def save_revision(w,rows,parents=()):
    r=rev(rows);p=revision_dir(w)/(r+'.json')
    if not p.exists():atomic(p,dict(schema=1,revision=r,parents=list(dict.fromkeys(p for p in parents if p and p!=r)),created=now(),rows=rows))
    return r

def get_revision(w,r):
    if not re.fullmatch('[0-9a-f]{64}',str(r)):raise ValueError('Invalid revision ID')
    d=read(revision_dir(w)/(r+'.json'))
    if d['revision']!=r or rev(d['rows'])!=r:raise ValueError('Revision integrity mismatch')
    return d['rows']

def state_path(w):return Path(w)/'03_Datasets'/'dataset_registry.json'
def state(w):return read(state_path(w)) if state_path(w).exists() else {'schema':1,'common':None,'current':None,'dataset_id':None}
def cache_path(w):return local_dir()/'workspace364_cache'/(workspace_id(w)+'.json')
def scan(w,root,full=False,progress=lambda s:None,stop=lambda:False):
    root=Path(root).resolve(strict=True);cp=cache_path(w);cache=read(cp) if cp.exists() else {};old=cache.get('files',{}) if cache.get('root')==str(root) and not full else {};new={};rows={};issues=[];fold=set();i=0
    for s,l,o,folder in split_roots(root):
        for p in sorted(folder.rglob('*')):
            if stop():raise InterruptedError('Scan cancelled')
            if p.is_symlink():raise ValueError('Linked dataset entry: '+str(p))
            if not p.is_file() or p.suffix.lower() not in EXT:continue
            path=p.relative_to(root).as_posix();inside(root,path)
            if path.casefold() in fold:raise ValueError('Case-insensitive filename collision: '+path)
            fold.add(path);i+=1
            if i%25==0:progress(f'Scanning dataset: {i} images')
            try:
                cid,view=meta(p.name)
                if o and view!=o:raise ValueError('Orientation folder mismatch')
                st=p.stat();sig=[st.st_size,st.st_mtime_ns,st.st_ctime_ns];prior=old.get(path,{})
                h=prior['sha256'] if prior.get('stat')==sig else digest(p)
                after=p.stat()
                if sig!=[after.st_size,after.st_mtime_ns,after.st_ctime_ns]:raise ValueError('File changed while scanning')
                new[path]={'stat':sig,'sha256':h};rows[path]=dict(sha256=h,size=st.st_size,cell_id=cid,orientation=view,split=s,label=l)
            except Exception as exc:issues.append(dict(path=path,error=str(exc)))
    if issues:raise ValueError('Invalid dataset entries: '+json.dumps(issues[:20],ensure_ascii=False))
    atomic(cp,dict(root=str(root),files=new));return rows

def indexes(rows):
    byhash=defaultdict(list);bycell=defaultdict(list);byview=defaultdict(list)
    for p,r in rows.items():byhash[r['sha256']].append((p,r));bycell[r['cell_id']].append((p,r));byview[(r['cell_id'],r['orientation'])].append((p,r))
    return byhash,bycell,byview

def problems(rows):
    hs,cs,vs=indexes(rows);out=[]
    for h,g in hs.items():
        if len({(r['split'],r['label'],r['cell_id'],r['orientation']) for p,r in g})>1:out.append(dict(type='Hash conflict',paths=[p for p,r in g]))
        elif len(g)>1:out.append(dict(type='Duplicate',paths=[p for p,r in g]))
    for c,g in cs.items():
        if len({r['split'] for p,r in g})>1:out.append(dict(type='Split conflict',cell=c,paths=[p for p,r in g]))
    for k,g in vs.items():
        if len({r['label'] for p,r in g})>1:out.append(dict(type='Label conflict',cell=k[0],paths=[p for p,r in g]))
    return out

def compare(base,local_rows,incoming=None):
    """Three-way diff, conservative recommendations. No delete/overwrite."""
    incoming=local_rows if incoming is None else incoming
    hs,cs,vs=indexes(local_rows);bh,bc,bv=indexes(base);ih,ic,iv=indexes(incoming)
    out=[];casepaths={p.casefold():p for p in local_rows}
    for p in sorted(set(base)|set(local_rows)|set(incoming)):
        b,l,r=base.get(p),local_rows.get(p),incoming.get(p)
        if b==l==r:continue
        typ='';action='Review manually';safe=False
        if any(x and x['split']!='training' for x in (b,l,r)):
            typ='Protected holdout changed';action='BLOCK — restore original holdout; do not train'
        elif l==r:typ='Same change';action='Already present on both PCs'
        elif l!=b and r!=b:typ='Concurrent conflict';action='Keep both versions for manual resolution'
        elif r==b:typ='Local addition' if b is None else 'Local deletion' if l is None else 'Local modification';action='Keep local; export separately or review'
        elif r is None:typ='Missing / deleted';action='Do not delete; verify intent or restore'
        elif b is not None:typ='Modified content or label';action='Keep local; manually review original and incoming'
        else:
            h,c,o=r['sha256'],r['cell_id'],r['orientation'];g=hs[h]+bh[h]+ih[h];cg=cs[c]+bc[c]+ic[c];vg=vs[(c,o)]+bv[(c,o)]+iv[(c,o)]
            if any(z['split']!='training' for _,z in cg+g):typ='Split conflict';action='BLOCK — protected Cell ID or hash'
            elif any(z['label']!=r['label'] for _,z in vg) or any((z['label'],z['cell_id'],z['orientation'])!=(r['label'],c,o) for _,z in g):typ='Label / hash conflict';action='Manual review required'
            elif any(z==r for _,z in hs[h]):typ='Duplicate / rename';action='Skip identical content; preserve existing file'
            elif any(q<p and q not in base and z==r for q,z in ih[h]):typ='Duplicate incoming image';action='Skip duplicate; import one verified copy only'
            elif any(z==r for q,z in bh[h] if q!=p):typ='Rename / moved image';action='Review path change; do not duplicate'
            elif p.casefold() in casepaths:typ='Path conflict';action='Review filename collision'
            else:typ='New training image';action='Import verified copy';safe=True
        out.append(dict(path=p,type=typ,recommendation=action,safe=safe,base=b,local=l,incoming=r))
    return out

def refresh(w,root,full=False,progress=lambda s:None,stop=lambda:False):
    rows=scan(w,root,full,progress,stop);s=state(w);r=save_revision(w,rows,[s.get('current')]);s['current']=r;atomic(state_path(w),s)
    base=get_revision(w,s['common']) if s.get('common') else rows
    return dict(revision=r,common=s.get('common'),images=len(rows),bytes=sum(x['size'] for x in rows.values()),counts=dict(Counter(x['split']+'/'+x['label'] for x in rows.values())),issues=problems(rows),changes=compare(base,base,rows),full_hash=full)

def establish(w,root,progress=lambda s:None):
    with lock(Path(root)/'_feedback.lock'):
        report=refresh(w,root,True,progress);s=state(w)
        if s.get('common') and s['common']!=report['revision']:raise ValueError('Common baseline already exists; do not reset it to hide changes')
        s.update(common=report['revision'],dataset_id=s.get('dataset_id') or uuid.uuid4().hex);atomic(state_path(w),s);return report

def validate_rows(rows):
    if not isinstance(rows,dict):raise ValueError('Invalid manifest rows')
    seen=set()
    for p,r in rows.items():
        relsafe(p);cid,o=meta(PurePosixPath(p).name)
        if p.casefold() in seen or set(r)!={'sha256','size','cell_id','orientation','split','label'} or r['cell_id']!=cid or r['orientation']!=o or r['split'] not in LAYOUT or r['label'] not in ('OK','NG') or not re.fullmatch('[0-9a-f]{64}',r['sha256']) or type(r['size']) is not int or r['size']<0:raise ValueError('Invalid manifest entry: '+p)
        seen.add(p)

def validate_layout(root,p,r,layout=None):
    dest=inside(root,p)
    if not any(s==r['split'] and l==r['label'] and (o is None or o==r['orientation']) and dest.is_relative_to(folder) for s,l,o,folder in (layout if layout is not None else split_roots(root))):raise ValueError('Dataset layout mismatch: '+p)
    return dest

def zip_write(out,manifest,entries,progress=lambda s:None):
    out=Path(out).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError('Choose a new package name')
    fd,tmp=tempfile.mkstemp(dir=out.parent,suffix='.partial');os.close(fd)
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
            z.writestr('package.json',json.dumps(manifest,ensure_ascii=False,sort_keys=True))
            for i,(arc,p,h) in enumerate(entries):
                progress(f'Packaging {i+1}/{len(entries)}');ha=hashlib.sha256()
                with Path(p).open('rb') as src,z.open(arc,'w',force_zip64=True) as dst:
                    for block in iter(lambda:src.read(1024*1024),b''):ha.update(block);dst.write(block)
                if ha.hexdigest()!=h:raise ValueError('File changed during export: '+arc)
        if out.exists():raise FileExistsError('Output exists')
        os.replace(tmp,out)
    finally:Path(tmp).unlink(missing_ok=True)
    return out

def open_package(path):
    z=zipfile.ZipFile(path);names=z.namelist()
    try:
        if len(names)!=len(set(n.casefold() for n in names)) or any(z.getinfo(n).is_dir() for n in names):raise ValueError('Duplicate or directory ZIP entries')
        for n in names:relsafe(n)
        if z.getinfo('package.json').file_size>128*1024**2:raise ValueError('Oversized manifest')
        m=json.loads(z.read('package.json'))
        if m.get('schema')!=1:raise ValueError('Unsupported package schema')
        return z,m
    except Exception:z.close();raise

def extract_verified(z,arc,dest,h,size=None):
    info=z.getinfo(arc)
    if size is not None and info.file_size!=size:raise ValueError('Package size mismatch: '+arc)
    dest.parent.mkdir(parents=True,exist_ok=True);ha=hashlib.sha256()
    with z.open(arc) as src,dest.open('xb') as dst:
        for b in iter(lambda:src.read(1024*1024),b''):ha.update(b);dst.write(b)
    if ha.hexdigest()!=h:raise ValueError('Package hash mismatch: '+arc)

def publish(src,dest):
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():raise FileExistsError(str(dest))
    fd,temp=tempfile.mkstemp(dir=dest.parent,prefix='.rv-',suffix='.partial');os.close(fd)
    try:
        shutil.copyfile(src,temp)
        if digest(temp)!=digest(src):raise ValueError('Copy verification failed')
        if os.name=='nt':os.rename(temp,dest)
        else:os.link(temp,dest)
    finally:Path(temp).unlink(missing_ok=True)

def export_dataset(w,root,out,progress=lambda s:None,manifest_only=False):
    with lock(Path(root)/'_feedback.lock'):
        report=refresh(w,root,True,progress);s=state(w)
        if not s.get('common') or not s.get('dataset_id'):raise ValueError('Establish common baseline or import a baseline package first')
        b=get_revision(w,s['common']);r=get_revision(w,s['current']);changes=compare(b,b,r)
        payload={} if manifest_only else {x['path']:r[x['path']] for x in changes if x['safe']}
        m=dict(schema=1,kind='dataset',dataset_id=s['dataset_id'],base_revision=s['common'],revision=s['current'],base=b,rows=r,payload=payload,created=now(),manifest_only=manifest_only)
        return zip_write(out,m,[('images/'+p,inside(root,p),v['sha256']) for p,v in payload.items()],progress)

def import_dataset(w,root,pkg,apply=False,progress=lambda s:None,selected=None):
    with lock(Path(root)/'_feedback.lock'):
        z,m=open_package(pkg)
        with z:
            if m.get('kind')!='dataset' or not re.fullmatch('[0-9a-f]{32}',str(m.get('dataset_id'))):raise ValueError('Not a dataset package')
            b,r=m['base'],m['rows'];validate_rows(b);validate_rows(r)
            layout=split_roots(root)
            for group in (b,r):
                for p,v in group.items():validate_layout(root,p,v,layout)
            if rev(b)!=m['base_revision'] or rev(r)!=m['revision']:raise ValueError('Manifest revision mismatch')
            payload=m['payload'];expected={x['path']:r[x['path']] for x in compare(b,b,r) if x['safe']}
            if any(p not in expected or expected[p]!=v for p,v in payload.items()) or set(z.namelist())!={'package.json',*('images/'+p for p in payload)}:raise ValueError('Unexpected package payload')
            s=state(w);local_rows=scan(w,root,True,progress)
            if s.get('dataset_id') and s['dataset_id']!=m['dataset_id']:raise ValueError('Dataset identity differs')
            if s.get('common') and s['common']!=m['base_revision']:
                # A known common ancestor is required; never silently rebase.
                try:known=get_revision(w,m['base_revision'])
                except Exception:raise ValueError('Unknown common ancestor; exchange matching baseline manifests first')
                if known!=b:raise ValueError('Common ancestor differs')
            if not s.get('common') and local_rows!=b:
                result=dict(base=m['base_revision'],incoming=m['revision'],local_revision=rev(local_rows),changes=compare(b,b,local_rows),eligible=0,applied=[],issues=problems(local_rows),blocked='First link requires exact common baseline. Compare these local changes and restore or reconcile manually before adoption.')
                if apply:raise ValueError(result['blocked'])
                return result
            changes=compare(b,local_rows,r);safe=[x for x in changes if x['safe'] and x['path'] in payload]
            for x in changes:
                if x['safe'] and x['path'] not in payload:x['safe']=False;x['recommendation']='Request image payload from sender'
            # Local holdout drift blocks all imports until repaired.
            if any(b.get(p)!=other.get(p) and any(v and v['split']!='training' for v in (b.get(p),other.get(p))) for other in (local_rows,r) for p in set(b)|set(other)):
                for x in safe:x['safe']=False;x['recommendation']='BLOCK — local or incoming holdout drift'
                safe=[]
            result=dict(base=m['base_revision'],incoming=m['revision'],local_revision=rev(local_rows),changes=changes,eligible=len(safe),applied=[],issues=problems(local_rows))
            if not apply:return result
            if selected is not None:safe=[x for x in safe if x['path'] in selected]
            # Stage all eligible bytes first, then copy without replacement. Journal partial outcomes.
            if shutil.disk_usage(root).free<sum(payload[x['path']]['size'] for x in safe)*2:raise OSError('Insufficient free disk space for staging and copy')
            report_path=Path(w)/'03_Datasets'/'Sync_Packages'/('import_'+uuid.uuid4().hex+'.json')
            with tempfile.TemporaryDirectory(dir=root,prefix='_rv_sync_') as td:
                stage=Path(td)
                for x in safe:
                    p=x['path'];v=payload[p];validate_layout(root,p,v);extract_verified(z,'images/'+p,inside(stage,p),v['sha256'],v['size'])
                if scan(w,root,True,progress)!=local_rows:raise ValueError('Dataset changed during preview/staging; rescan')
                for x in safe:
                    p=x['path'];dest=validate_layout(root,p,payload[p]);publish(inside(stage,p),dest);result['applied'].append(p);atomic(report_path,result)
            final=scan(w,root,True,progress);save_revision(w,b);save_revision(w,r,[m['base_revision']]);rr=save_revision(w,final,[rev(local_rows),m['revision']]);s.update(dataset_id=m['dataset_id'],common=s.get('common') or m['base_revision'],current=rr);atomic(state_path(w),s);result['final_revision']=rr;result['identical_to_sender']=final==r;atomic(report_path,result);return result

def acknowledge(w,root,pkg,progress=lambda s:None):
    """Advance common only when peer manifest exactly equals fully hashed local content."""
    z,m=open_package(pkg)
    with z:
        if m.get('kind')!='dataset':raise ValueError('Dataset package required')
        validate_rows(m['rows']);s=state(w)
        if s.get('dataset_id')!=m['dataset_id'] or rev(m['rows'])!=m['revision']:raise ValueError('Dataset identity/revision mismatch')
        with lock(Path(root)/'_feedback.lock'):
            r=scan(w,root,True,progress)
            if r!=m['rows']:raise ValueError('PCs do not have identical dataset content yet')
            b=get_revision(w,s['common'])
            if any(b.get(p)!=r.get(p) and any(v and v['split']!='training' for v in (b.get(p),r.get(p))) for p in set(b)|set(r)):raise ValueError('Holdout revision changed; cannot acknowledge')
            assert_holdouts(w,root,r)
            rr=save_revision(w,r,[s['common']]);s.update(common=rr,current=rr);atomic(state_path(w),s);return rr

# Workspace resource management. All shared bindings use relative paths.
def bindings(w):
    p=Path(w)/'08_Settings'/'bindings.json';return read(p) if p.is_file() else {}
def resource(w,role):
    v=bindings(w).get(role)
    if v:
        p=inside(w,v)
        if p.exists():return p
    return None
def set_resource(w,role,p):
    w=Path(w).resolve();p=Path(p).resolve(strict=True)
    if role not in ROLES or not p.is_relative_to(w):raise ValueError('Resource must be inside workspace')
    d=bindings(w);d[role]=p.relative_to(w).as_posix();atomic(w/'08_Settings'/'bindings.json',d)
def adopt(w,role,source,progress=lambda s:None):
    """Copy approved resource, no deletion or silent overwrite; keep original audited bytes."""
    w=Path(w).resolve();src=Path(source).resolve(strict=True)
    if role not in ROLES:raise ValueError('Unknown resource role')
    if src.is_relative_to(w):
        set_resource(w,role,src);return src
    dest=w/ROLES[role]/src.name
    if role in ('weights','teacher_small','teacher_medium'):
        name={'weights':'resnet18-f37072fd.pth','teacher_small':'pretrained_teacher_small.pth','teacher_medium':'pretrained_teacher_medium.pth'}[role]
        if not src.is_file() or src.suffix.lower()!='.pth':raise ValueError('Select approved .pth weights')
        dest=dest.with_name(name)
    elif role=='recipe' and (not src.is_file() or src.suffix.lower()!='.vision'):raise ValueError('Select a .vision recipe')
    elif role not in ('recipe','weights','teacher_small','teacher_medium') and not src.is_dir():raise ValueError('Select a resource folder')
    if src.is_dir() and (w.is_relative_to(src) or any((src/n).is_dir() for n in ('01_Training','Train','03_Test'))):raise ValueError('Do not import a dataset or parent of workspace as a model/resource')
    if src.is_dir():
        marker={'repro_manifest':'audit.json','manifest':'audit.json','queue':'queue_summary.json','comparison':'comparison_summary.json','bg03':'model.json','efficientad':'validation_calibration.json'}[role]
        if not (src/marker).is_file():raise ValueError('Expected '+marker)
        files=[]
        for p in sorted(src.rglob('*')):
            if p.is_symlink():raise ValueError('Linked resource: '+str(p))
            if p.is_file() and not p.name.endswith(('.lock','.partial','.tmp','-wal','-shm')):files.append((p,dest/p.relative_to(src)))
    else:files=[(src,dest)]
    for i,(p,q) in enumerate(files):
        progress(f'Importing {role}: {i+1}/{len(files)}');h=digest(p)
        if q.exists():
            if digest(q)!=h:raise ValueError('Resource collision; retain both versions manually: '+str(q))
        else:
            if q.resolve().is_relative_to(w):publish(p,q)
            else:raise ValueError('Unsafe resource target')
        if digest(q)!=h:raise ValueError('Resource changed during copy')
    set_resource(w,role,dest);return dest

def discover(w,role):
    selected=resource(w,role)
    if selected:return selected
    if bindings(w).get(role):return None # missing explicit resource: do not silently replace
    w=Path(w);parent=w/ROLES[role]
    if role in ('weights','teacher_small','teacher_medium'):
        p=parent/{'weights':'resnet18-f37072fd.pth','teacher_small':'pretrained_teacher_small.pth','teacher_medium':'pretrained_teacher_medium.pth'}[role];return p if p.is_file() else None
    if role=='recipe':return None # never auto-activate an arbitrary recipe
    marker={'repro_manifest':'audit.json','manifest':'audit.json','queue':'queue_summary.json','comparison':'comparison_summary.json','bg03':'model.json','efficientad':'validation_calibration.json'}[role]
    candidates=[]
    for p in parent.iterdir() if parent.is_dir() else []:
        if not p.is_dir() or not (p/marker).is_file():continue
        try:
            d=read(p/marker)
            if role in ('repro_manifest','manifest','queue','comparison') and d.get('status')!='complete':continue
            if role=='bg03' and (d.get('preprocessing',{}).get('preset')!='BG-03' or not (p/'banks.npz').is_file()):continue
            candidates.append(p)
        except Exception:continue
    return candidates[0] if len(candidates)==1 else None

def portable(role,default=''):
    w=active();p=discover(w,role) if w else None
    if w and bindings(w).get(role) and not p:return '' # missing explicit resource, do not use stale PC path
    return str(p) if p else default

def output(sub,default):
    w=active();p=w/sub if w else None
    if p:p.mkdir(parents=True,exist_ok=True);return str(p)
    return default

def inventory(w,profile='full',progress=lambda s:None):
    """Raw datasets, local links, caches, transfer archives and runtimes are deliberately excluded."""
    w=Path(w).resolve();roots=['01_Recipes','02_Models','04_Experiments','07_Resources/Pretrained_Weights','08_Settings','03_Datasets/Manifests']
    if profile=='full':roots+=['03_Datasets/Revision_History','05_Validation','06_Inspection']
    if profile not in ('full','deployment'):raise ValueError('Invalid workspace profile')
    rows={};seen=set()
    for sub in roots:
        root=w/sub
        if not root.is_dir():continue
        for p in sorted(root.rglob('*')):
            if p.is_symlink():raise ValueError('Workspace link not portable: '+str(p))
            if not p.is_file() or p.name.endswith(('.lock','.partial','.tmp','-wal','-shm')) or p.name.startswith('.rv-'):continue
            rel=p.relative_to(w).as_posix();relsafe(rel)
            if not workspace_allowed(rel,profile):continue
            if rel.casefold() in seen:raise ValueError('Case-insensitive workspace collision')
            seen.add(rel)
            if p.suffix in ('.sqlite3','.db') and (Path(str(p)+'-wal').exists() or Path(str(p)+'-shm').exists()):raise ValueError('Close all inspection/history windows before exporting database: '+rel)
            progress('Hashing '+rel);st=p.stat();h=digest(p);after=p.stat()
            if (st.st_size,st.st_mtime_ns,st.st_ctime_ns)!=(after.st_size,after.st_mtime_ns,after.st_ctime_ns):raise ValueError('Workspace file changed during scan: '+rel)
            rows[rel]={'sha256':h,'size':st.st_size}
    return rows

def workspace_inventory_package(w,out,profile='full',progress=lambda s:None):
    rows=inventory(w,profile,progress);m=dict(schema=1,kind='workspace_inventory',workspace_id=workspace_id(w),profile=profile,rows=rows,revision=rev(rows),created=now());return zip_write(out,m,[],progress)

def export_workspace(w,out,profile='full',reference=None,progress=lambda s:None):
    w=Path(w).resolve();base={}
    if reference:
        z,m=open_package(reference)
        with z:
            if m.get('kind')!='workspace_inventory' or m['workspace_id']!=workspace_id(w) or m['profile']!=profile or rev(m['rows'])!=m['revision'] or z.namelist()!=['package.json']:raise ValueError('Use receiving PC inventory for same workspace and profile')
            base=m['rows']
    rows=inventory(w,profile,progress);payload={p:r for p,r in rows.items() if base.get(p)!=r}
    m=dict(schema=1,kind='workspace',workspace_id=workspace_id(w),profile=profile,base=base,rows=rows,revision=rev(rows),payload=payload,created=now())
    return zip_write(out,m,[('files/'+p,inside(w,p),r['sha256']) for p,r in payload.items()],progress)

def workspace_allowed(p,profile):
    pp=relsafe(p);roots=['01_Recipes','02_Models','04_Experiments','07_Resources/Pretrained_Weights','08_Settings','03_Datasets/Manifests']
    if profile=='full':roots+=['03_Datasets/Revision_History','05_Validation','06_Inspection']
    if profile=='deployment' and pp.suffix.lower() not in ('.json','.jsonl','.vision','.npz','.pth','.pt','.csv','.txt'):return False
    return any(pp.is_relative_to(PurePosixPath(r)) and pp!=PurePosixPath(r) for r in roots) and not pp.name.endswith(('.lock','.partial','.tmp','-wal','-shm'))
def import_workspace(w,pkg,apply=False,progress=lambda s:None):
    w=Path(w).resolve();z,m=open_package(pkg)
    with z:
        if m.get('kind')!='workspace' or m.get('profile') not in ('full','deployment') or not re.fullmatch('[0-9a-f]{32}',str(m.get('workspace_id'))):raise ValueError('Not a workspace transfer package')
        rows,base,payload=m['rows'],m['base'],m['payload']
        for group in (rows,base,payload):
            if len(group)!=len({p.casefold() for p in group}):raise ValueError('Case-insensitive path collision')
            for p,r in group.items():
                if not workspace_allowed(p,m['profile']) or set(r)!={'sha256','size'} or not re.fullmatch('[0-9a-f]{64}',r['sha256']) or type(r['size']) is not int or r['size']<0:raise ValueError('Invalid workspace file entry')
        if rev(rows)!=m['revision'] or payload!={p:r for p,r in rows.items() if base.get(p)!=r} or set(z.namelist())!={'package.json',*('files/'+p for p in payload)}:raise ValueError('Invalid transfer inventory')
        local_rows=inventory(w,m['profile'],progress) if (w/'workspace.json').exists() else {}
        if (w/'workspace.json').exists() and workspace_id(w)!=m['workspace_id']:raise ValueError('Different workspace identity. Import into a new empty folder or open matching workspace.')
        if not (w/'workspace.json').exists() and w.exists() and any(w.iterdir()):raise ValueError('New workspace destination must be empty')
        changes=[];safe=[];case={p.casefold():p for p in local_rows}
        for p,r in payload.items():
            l=local_rows.get(p);b=base.get(p)
            if l==r:kind='Already present'
            elif l is None and p.casefold() not in case and b is None:kind='New file';safe.append(p)
            elif l==b and l is not None and (p.startswith('08_Settings/') or p=='01_Recipes/Defaults/index.json') and p.endswith('.json'):kind='Update settings (backed up)';safe.append(p)
            else:kind='Conflict — retain local; manually import new revision'
            changes.append(dict(path=p,type=kind))
        for p in set(base)-set(rows):changes.append(dict(path=p,type='Sender removed — local retained'))
        for p,r in rows.items():
            if p not in payload and local_rows.get(p)!=r:changes.append(dict(path=p,type='Local changed since receiver inventory — retain local'))
        if any('Conflict' in x['type'] or 'Local changed' in x['type'] for x in changes):
            for x in changes:
                p=x['path']
                if p in safe and (p.startswith('08_Settings/') or p=='01_Recipes/Defaults/index.json'):
                    safe.remove(p);x['type']='Deferred settings — resolve file conflicts first'
        result=dict(workspace_id=m['workspace_id'],profile=m['profile'],changes=changes,eligible=len(safe),applied=[])
        if not apply:return result
        w.mkdir(parents=True,exist_ok=True)
        with lock(w/'.transfer.lock'):
            if shutil.disk_usage(w).free<2*sum(payload[p]['size'] for p in safe):raise OSError('Insufficient space for staged transfer')
            with tempfile.TemporaryDirectory(dir=w,prefix='.transfer_') as td:
                stage=Path(td)
                for p in safe:extract_verified(z,'files/'+p,inside(stage,p),payload[p]['sha256'],payload[p]['size'])
                if (w/'workspace.json').exists() and inventory(w,m['profile'],progress)!=local_rows:raise ValueError('Workspace changed during staging')
                if not (w/'workspace.json').exists():atomic(w/'workspace.json',dict(schema=1,id=m['workspace_id'],created=now()))
                create(w);backup=w/'09_Backups'/('transfer_'+uuid.uuid4().hex)
                for p in safe:
                    dest=inside(w,p);src=inside(stage,p)
                    if dest.exists():
                        if digest(dest)!=local_rows[p]['sha256']:raise ValueError('Destination changed')
                        publish(dest,inside(backup,p));fd,tmp=tempfile.mkstemp(dir=dest.parent);os.close(fd)
                        try:shutil.copyfile(src,tmp);os.replace(tmp,dest)
                        finally:Path(tmp).unlink(missing_ok=True)
                    else:publish(src,dest)
                    result['applied'].append(p);atomic(w/'09_Backups'/'last_transfer.json',result)
            atomic(w/'09_Backups'/'last_transfer.json',result)
        return result

def resolve_audit_source(root,row):
    """Resolve frozen audit path by class + original basename; caller verifies exact SHA256."""
    name=PureWindowsPath(row['path']).name if '\\' in row['path'] else Path(row['path']).name
    candidates=[folder/name for s,l,o,folder in split_roots(root) if s==row['split'] and l==row['label'] and (o is None or o==row['orientation'])]
    found=[p for p in candidates if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(Path(root).resolve())]
    if len(found)!=1:raise ValueError('Missing/ambiguous original audit image: '+name)
    p=found[0];cid,o=meta(p.name)
    if (cid,o)!=(row['cell_id'].upper(),row['orientation']) or digest(p)!=row['sha256']:raise ValueError('Original audit image identity mismatch: '+name)
    return p.resolve()

def health(w,root,full=False,progress=lambda s:None,stop=lambda:False):
    with lock(Path(root)/'_feedback.lock'):return refresh(w,root,full,progress,stop)

def assert_holdouts(w,root,rows=None):
    s=state(w)
    if not s.get('common'):raise ValueError('Establish or import the shared Dataset baseline before workspace training')
    b=get_revision(w,s['common']);r=rows if rows is not None else scan(w,root,True)
    changed=[p for p in set(b)|set(r) if b.get(p)!=r.get(p) and any(v and v['split']!='training' for v in (b.get(p),r.get(p)))]
    if changed:raise ValueError('Protected Validation/Test changed: '+', '.join(sorted(changed)[:8]))
    bh,bc,bv=indexes(b);rh,rc,rv=indexes(r)
    for c,g in rc.items():
        splits={v['split'] for _,v in g}
        if 'testing' in splits and len(splits)>1:raise ValueError('Test Cell ID leakage: '+c)
    for k,g in rv.items():
        if len({v['label'] for _,v in g})>1:raise ValueError('Label conflict: '+str(k))
    for h,g in rh.items():
        if len({(v['cell_id'],v['orientation'],v['label']) for _,v in g})>1:raise ValueError('Hash/label identity conflict: '+h)
    for p,row in r.items():
        if b.get(p)==row or row['split']!='training':continue
        if any(v['split']!='training' for _,v in bc[row['cell_id']]+bh[row['sha256']]+rc[row['cell_id']]+rh[row['sha256']]):raise ValueError('New training image overlaps a protected holdout: '+p)
        if any(v['label']!=row['label'] for _,v in rv[(row['cell_id'],row['orientation'])]):raise ValueError('New training label conflict: '+p)
    return r

def provenance(w,kind,artifact,manifest=None,extra=None):
    """Immutable record of exact source manifest and optional measured dataset revision."""
    w=Path(w);p=Path(artifact);data=dict(schema=1,kind=kind,artifact=p.relative_to(w).as_posix() if p.is_relative_to(w) else p.name,created=now(),dataset_id=state(w).get('dataset_id'),details=extra or {})
    if manifest:
        root=Path(manifest);data['audited_manifest']={n:digest(root/n) for n in ('audit.json','sources.jsonl','patches.jsonl') if (root/n).is_file()}
    if p.is_file():data['artifact_sha256']=digest(p)
    d=w/'02_Models'/'Provenance';d.mkdir(exist_ok=True);out=d/(uuid.uuid4().hex+'.json');atomic(out,data);return out

def record_output(role,path,manifest=None,extra=None):
    w=active();p=Path(path).resolve()
    if not w or not p.is_relative_to(w):return None
    if role in ('queue','bg03','efficientad','comparison'):
        provenance(w,role,p,manifest,extra)
        if role in ('queue','bg03','efficientad'):
            from model_registry36 import Registry
            Registry().register(p,{'queue':'orientation','bg03':'bg03','efficientad':'efficientad'}[role],portable('weights',''))
    if role not in ('queue','comparison','bg03','efficientad') or not bindings(w).get(role):set_resource(w,role,p)
    return p

def export_bundle(w,root,out,profile='full',reference=None,dataset_mode='none',progress=lambda s:None):
    """One ZIP, with independent workspace and optional additive dataset subpackages."""
    if dataset_mode not in ('none','manifest','delta'):raise ValueError('Invalid dataset transfer mode')
    out=Path(out).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix='.bundle_') as td:
        stage=Path(td);a=export_workspace(w,stage/'workspace.zip',profile,reference,progress);parts={'workspace.zip':{'sha256':digest(a),'size':a.stat().st_size}}
        if dataset_mode!='none':
            if not root:raise ValueError('Link your existing dataset first')
            b=export_dataset(w,root,stage/'dataset.zip',progress,manifest_only=dataset_mode=='manifest');parts['dataset.zip']={'sha256':digest(b),'size':b.stat().st_size}
        m=dict(schema=1,kind='bundle',workspace_id=workspace_id(w),parts=parts,created=now());return zip_write(out,m,[(n,stage/n,r['sha256']) for n,r in parts.items()],progress)

def unpack_bundle(pkg,folder):
    """Extract only two known, verified nested ZIPs into an explicitly chosen temp folder."""
    z,m=open_package(pkg);folder=Path(folder)
    with z:
        if m.get('kind')!='bundle' or not re.fullmatch('[0-9a-f]{32}',str(m.get('workspace_id'))):raise ValueError('Not a workspace bundle')
        parts=m['parts']
        if set(parts) not in ({'workspace.zip'},{'workspace.zip','dataset.zip'}) or set(z.namelist())!={'package.json',*parts}:raise ValueError('Unexpected bundle entries')
        if shutil.disk_usage(folder).free<sum(r['size'] for r in parts.values()):raise OSError('Insufficient disk space for bundle extraction')
        for n,r in parts.items():extract_verified(z,n,folder/n,r['sha256'],r['size'])
        sub,sm=open_package(folder/'workspace.zip')
        with sub:
            if sm.get('workspace_id')!=m['workspace_id'] or sm.get('kind')!='workspace':raise ValueError('Bundle workspace identity mismatch')
        return folder/'workspace.zip',folder/'dataset.zip' if 'dataset.zip' in parts else None


def training_revision(w,samples):
    root=dataset_root(w)
    if not root:raise ValueError('Link the workspace Dataset before training')
    roots={p.resolve() for split,label,orientation,p in split_roots(root) if split=='training'}
    if any(Path(p).resolve() not in roots for p in samples if p):raise ValueError('Training folders must be registered Training class directories')
    with lock(root/'_feedback.lock'):
        rows=assert_holdouts(w,root);return save_revision(w,rows,[state(w)['common']])
