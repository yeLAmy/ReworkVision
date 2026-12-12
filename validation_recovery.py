"""Local, atomic validation checkpoints; no source images are retained."""
import os, json, hashlib, tempfile, uuid
from pathlib import Path
import recipe, advanced
from locate import image_files


def signature(snapshot):
    import sklearn, scipy, xgboost
    source_hashes={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ('validation.py','validation_recovery.py','roi_config.py')}
    return recipe.digest(dict(source_hashes=source_hashes,model=snapshot['model'], settings=snapshot['settings'], phase2=snapshot.get('phase2'), engine=recipe.engine(), advanced=advanced.signature(), sklearn=sklearn.__version__, scipy=scipy.__version__, xgboost=xgboost.__version__, recovery_schema=1))


def scan(ok, ng):
    files=[]
    for folder,label in ((ok,'OK'),(ng,'NG')):
        paths=image_files(folder)
        if not paths:raise ValueError('Empty '+label+' folder')
        for p in paths:files.append(dict(actual=label,filename=p.name,source=str(p.resolve()),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    return files


def identity(files):
    return sorted((r['actual'],r['filename'],r['sha256']) for r in files)


def new_path(root=None):
    root=Path(root) if root else Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'ReworkVision'/'validation_recovery'
    root.mkdir(parents=True,exist_ok=True)
    return root/(uuid.uuid4().hex+'.json')


def save(path, data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.',suffix='.tmp')
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(recipe.encode(data));f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def load(path):
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema')!=1:raise ValueError('Unsupported validation checkpoint')
    return data


def partial(path, destination):
    import csv
    data=load(path); rows=[dict(r, recovery_status='COMPLETED') for r in data['rows'] if r['included'] and r.get('category') and not r.get('retry_required')]
    if not rows:raise ValueError('No completed inspection rows to export')
    with Path(destination).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
