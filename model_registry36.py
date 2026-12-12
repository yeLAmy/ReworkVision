"""Local experimental model catalog. No Torch import, no automatic model activation."""
import os,sys,json,math,shutil,tempfile,zipfile,hashlib
from pathlib import Path
from comparison_checkpoint import digest,atomic,read,lock,queue_hashes

def local_root():
    from workspace364 import active
    w=active()
    if w:return w/'06_Inspection'/'History'
    return Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'ReworkVision' 

def model_record(folder,kind,weights=''):
    if kind in ('bg03','orientation'): raise ValueError("Reference calibration excluded from this development copy")
    p=Path(folder).resolve(strict=True);meta={};files={}
    def add(n,expected=None):
        f=p/n;h=digest(f)
        if expected is not None and h!=expected:raise ValueError('Artifact hash mismatch: '+n)
        files[n]=h
    if kind=='bg03':
        d=read(p/'model.json')
        if d['preprocessing']['preset']!='BG-03':raise ValueError('BG-03 required')
        add('model.json');add('banks.npz',d['bank_sha256']);add('resnet18.pth',d['weight_sha256']);
        if files['model.json']!='unavailable':raise ValueError('BG-03 registration requires the frozen validated BG-03 identity; do not apply its thresholds to other banks')
        meta={'TOP':{'method':'border75_top5','threshold':None},'BOTTOM':{'method':'p99','threshold':None}}
    elif kind=='orientation':
        if read(p/'queue_summary.json')['status']!='complete':raise ValueError('Queue not complete')
        files=queue_hashes(p);bundled=p/'weights'/'resnet18-f37072fd.pth';w=(bundled if bundled.is_file() else Path(weights)).resolve(strict=True);weights=str(w);wh=digest(w)
        for o,ms,method,t in [('TOP','MS-01','mean',None),('BOTTOM','MS-03','top5pct_mean',None)]:
            d=read(p/ms/'experiment_metadata.json');done=read(p/ms/'complete.json');rec=next(r for r in done['results'] if r['bank']=='MB-01' and r['preset']==ms)['orientation'][o]
            if d['weights_sha256']!=wh or rec['method']!=method or rec['threshold']!=t or d['bank_sha256']['MB-01']!=files[ms+'/MB-01_banks.npz']:raise ValueError('Orientation model mismatch')
            for n in ('experiment_metadata.json','MB-01_banks.npz','MB-01_scores.csv'):
                if done['artifacts'][n]!=files[ms+'/'+n]:raise ValueError('Queue artifact mismatch')
            meta[o]=rec
        files['@weights']=wh
    elif kind=='efficientad':
        d=read(p/'model.json');c=read(p/'validation_calibration.json')
        if d['type']!='roi-efficientad-adapted-v1' or d['production_ready'] is not False or c.get('production_ready') is not False:raise ValueError('Experimental calibrated EA required')
        expected={'EA-00':('small',256),'EA-01':('small',128),'EA-02':('medium',256),'EA-03':('medium',128)}
        if expected.get(d['preset'])!=(d['size'],d['tile']) or any(v.get('method') not in ('max','top1pct_mean','top5pct_mean','p95','p99','mean') for v in c['orientation'].values()):raise ValueError('EA preset or method mismatch')
        add('model.json',c['model_sha256']);add('efficientad.pt',d['checkpoint_sha256']);add('scores.csv',c['score_sha256']);add('validation_calibration.json');meta=c['orientation']
    else:raise ValueError('Unknown model type')
    if set(meta)!={'TOP','BOTTOM'} or any(not math.isfinite(v['threshold']) for v in meta.values()):raise ValueError('Invalid calibration')
    key=hashlib.sha256(json.dumps([kind,files],sort_keys=True).encode()).hexdigest()
    return dict(id=key,name=p.name,kind=kind,folder=str(p),weights=str(weights) if kind=='orientation' else '',files=files,orientation=meta,production_ready=False)

def verify(r):
    n=model_record(r['folder'],r['kind'],r.get('weights',''))
    if n['id']!=r['id'] or n['files']!=r['files']:raise ValueError('Registered model changed: '+r['name'])
    return n

class Registry:
    def __init__(self,path=None):
        from workspace364 import active
        self.workspace=active() if path is None else None
        self.path=Path(path or (self.workspace/'08_Settings'/'model_registry36.json' if self.workspace else local_root()/'model_registry36.json'))
    def load(self):
        d=read(self.path) if self.path.is_file() else {'models':{},'selection':{}}
        if self.workspace:
            from workspace364 import inside
            for r in d['models'].values():
                for k in ('folder','weights'):
                    if r.get(k):r[k]=str(inside(self.workspace,r[k]))
        return d
    def save(self,d):
        if self.workspace:
            import copy
            d=copy.deepcopy(d)
            for r in d['models'].values():
                for k in ('folder','weights'):
                    if r.get(k):r[k]=Path(r[k]).resolve().relative_to(self.workspace.resolve()).as_posix()
        atomic(self.path,d)
    def register(self,folder,kind,weights=''):
        r=model_record(folder,kind,weights)
        if self.workspace:
            from workspace364 import adopt
            p=Path(r['folder']);w=Path(r['weights']) if r['weights'] else None
            if not p.is_relative_to(self.workspace):p=adopt(self.workspace,{'orientation':'queue','bg03':'bg03','efficientad':'efficientad'}[kind],p)
            if w and not w.is_relative_to(self.workspace):w=adopt(self.workspace,'weights',w)
            r=model_record(p,kind,str(w) if w else '')
        with lock(self.path.with_suffix('.lock')):
            d=self.load();d['models'][r['id']]=r;self.save(d)
        return r
    def select(self,top,bottom):
        with lock(self.path.with_suffix('.lock')):
            d=self.load()
            for k in (top,bottom):verify(d['models'][k])
            d['selection']={'TOP':top,'BOTTOM':bottom};self.save(d)
    def selected(self):
        d=self.load();return {o:verify(d['models'][d['selection'][o]]) for o in ('TOP','BOTTOM')}
    def scan(self,root,weights=''):
        root=Path(root);found=[];errors=[]
        if not root.is_dir():return found,errors
        candidates=[root]+[p for p in root.iterdir() if p.is_dir() and not p.is_symlink()]
        candidates += [p for q in list(candidates) if q.name.startswith('Comparison') for p in q.glob('EA-*') if p.is_dir()]
        for p in candidates:
            kind='orientation' if (p/'queue_summary.json').is_file() else 'efficientad' if (p/'validation_calibration.json').is_file() else 'bg03' if (p/'banks.npz').is_file() and (p/'model.json').is_file() else None
            if not kind:continue
            try:found.append(self.register(p,kind,weights))
            except Exception as exc:errors.append(f'{p.name}: {exc}')
        return found,errors


def export_model(record,output):
    """Transfer a verified minimal experimental model package (no source images)."""
    r=verify(record);out=Path(output).resolve();out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists():raise FileExistsError('Choose a new ZIP filename')
    root=Path(r['folder']);fd,tmp=tempfile.mkstemp(dir=out.parent,prefix='rvmodel_',suffix='.partial');os.close(fd)
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for name,expected in r['files'].items():
                p=Path(r['weights']) if name=='@weights' else root/name
                arc='weights/resnet18-f37072fd.pth' if name=='@weights' else name
                h=hashlib.sha256()
                with p.open('rb') as src,z.open('Model/'+arc,'w') as dest:
                    for chunk in iter(lambda:src.read(1024*1024),b''):h.update(chunk);dest.write(chunk)
                if h.hexdigest()!=expected:raise ValueError('Model changed during export: '+name)
            z.writestr('Model/package_manifest.json',json.dumps(dict(schema=1,kind=r['kind'],id=r['id'],hashes=r['files'],production_ready=False),indent=2))
        with zipfile.ZipFile(tmp) as z:
            if z.testzip() is not None:raise ValueError('ZIP verification failed')
        if out.exists():raise FileExistsError('Output already exists')
        os.replace(tmp,out)
    finally:Path(tmp).unlink(missing_ok=True)
    return str(out)
