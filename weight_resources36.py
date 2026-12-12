"""Locate and package locally approved teacher files. No network or implicit trust."""
import os,sys,shutil,tempfile
from pathlib import Path
from comparison_checkpoint import digest,atomic,read
NAMES=('pretrained_teacher_small.pth','pretrained_teacher_medium.pth')
def cache():return Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'ReworkVision'/'dl_weights'
def find(size,saved='',python=''):
    name=f'pretrained_teacher_{size}.pth';root=Path(sys.executable).resolve().parent if getattr(sys,'frozen',False) else Path(__file__).resolve().parent
    import workspace364 as ws
    from resource_center3642 import weight_hash
    role='teacher_'+size;w=ws.active();selected=ws.portable(role,'')
    if selected:
        try:weight_hash(role,selected);return selected
        except Exception:return ''
    if w and ws.bindings(w).get(role):return ''
    candidates=[root/'weights'/name,root/'dl_portable'/'weights'/name]
    if python:candidates.append(Path(python).parent/'weights'/name)
    if saved:candidates.append(Path(saved))
    candidates.append(cache()/name)
    for p in candidates:
        if not p.is_file() or p.name!=name:continue
        m=p.parent/'teacher_manifest.json'
        try:
            if m.is_file() and read(m).get('sha256',{}).get(name)!=digest(p):continue
            if not 0<p.stat().st_size<150*2**20:continue
            return str(p)
        except (OSError,ValueError,KeyError,TypeError):continue
    return ''
def package(dest,source=None):
    explicit=source is not None;source=Path(source or cache());dest=Path(dest);present=[n for n in NAMES if (source/n).is_file()]
    if len(present)!=2:
        if explicit:raise ValueError('Provide both approved teacher files in source folder')
        if present:print('Teacher cache incomplete; optional teacher packaging skipped. Provide both approved files.')
        return []
    dest.mkdir(parents=True,exist_ok=True);hashes={}
    for n in NAMES:
        p=source/n
        if not 0<p.stat().st_size<150*2**20:raise ValueError('Invalid teacher size')
        h=digest(p);prior=source/'teacher_manifest.json'
        if prior.is_file() and read(prior)['sha256'].get(n)!=h:raise ValueError('Teacher cache hash mismatch')
        q=dest/n
        if p.resolve()!=q.resolve():
            fd,tmp=tempfile.mkstemp(dir=dest);os.close(fd)
            try:
                shutil.copyfile(p,tmp)
                if digest(tmp)!=h:raise ValueError('Teacher copy verification failed')
                os.replace(tmp,q)
            finally:Path(tmp).unlink(missing_ok=True)
        hashes[n]=h
    atomic(dest/'teacher_manifest.json',{'sha256':hashes,'source':'locally supplied approved teacher files; not independently authenticated'})
    return present
def cache_from_settings():
    """Home build: reuse the two files already chosen in the comparison popup."""
    if all((cache()/n).is_file() for n in NAMES):return True
    from PySide6.QtCore import QSettings
    s=QSettings('ReworkVision','Comparison34');paths=[s.value(k,'') for k in ('small','medium')]
    if not all(paths):return False
    files=[Path(p) for p in paths]
    if not all(f.is_file() and f.name==n and 0<f.stat().st_size<150*2**20 for f,n in zip(files,NAMES)):return False
    # Copy only explicit previously selected local files; no network access.
    with tempfile.TemporaryDirectory(prefix='rv_teacher_') as td:
        stage=Path(td)
        for f,n in zip(files,NAMES):
            h=digest(f);m=f.parent/'teacher_manifest.json'
            if m.is_file() and read(m).get('sha256',{}).get(n)!=h:raise ValueError('Previously selected teacher hash mismatch')
            shutil.copyfile(f,stage/n)
            if digest(stage/n)!=h:raise ValueError('Teacher changed during copy')
        package(cache(),stage)
    return True

def workspace_has_teachers():
    import workspace364 as ws
    from resource_center3642 import weight_hash,WEIGHTS
    w=ws.active()
    if not w:return False
    try:
        for role in ('teacher_small','teacher_medium'):
            p=Path(w)/ws.ROLES[role]/WEIGHTS[role][0]
            weight_hash(role,p)
        return True
    except Exception:return False

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('dest');p.add_argument('--source');p.add_argument('--from-settings',action='store_true');p.add_argument('--workspace-first',action='store_true');a=p.parse_args()
    if a.workspace_first and not a.source and workspace_has_teachers():
        print('Verified teacher weights already in Workspace; no duplicate application teacher files. Transfer Workspace separately.');sys.exit(0)
    if a.from_settings and not a.source:cache_from_settings()
    found=package(a.dest,a.source)
    print('Teacher files included:',found if found else 'none (optional: provide both approved teacher files in local cache)')
