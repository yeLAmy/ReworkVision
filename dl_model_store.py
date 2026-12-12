"""Portable independent DL model packages; no changes to .vision baseline."""
import json,shutil,tempfile,os,hashlib,zipfile
from pathlib import Path
REQUIRED={'model.json','banks.npz','resnet18.pth'};OPTIONAL={'calibration.json'}
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def inspect(p):
    p=Path(p);d=json.loads((p/'model.json').read_text(encoding='utf-8'))
    if d.get('version')!='roi-patchcore-experimental-v1' or d.get('production_ready') is not False:raise ValueError('Unsupported model')
    if sha(p/'banks.npz')!=d['bank_sha256'] or sha(p/'resnet18.pth')!=d['weight_sha256']:raise ValueError('Model file integrity mismatch')
    if (p/'calibration.json').exists():
        c=json.loads((p/'calibration.json').read_text(encoding='utf-8'))
        if c['model_sha256']!=sha(p/'model.json'):raise ValueError('Calibration belongs to another model')
        d['calibration']=c
    return d
def export(p,target):
    p=Path(p);target=Path(target);inspect(p)
    if target.exists():raise FileExistsError('Choose a new archive name')
    try:
        with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED) as z:
            for n in sorted(REQUIRED|OPTIONAL):
                if (p/n).exists():z.write(p/n,n)
    except Exception:
        target.unlink(missing_ok=True);raise
    return target
def import_package(src,target):
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():raise FileExistsError('Choose a new model directory')
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='dl_import_') as td:
        p=Path(td)/'model';p.mkdir()
        with zipfile.ZipFile(src) as z:
            names=z.namelist()
            if len(names)!=len(set(names)) or not REQUIRED<=set(names)<=REQUIRED|OPTIONAL or sum(i.file_size for i in z.infolist())>160*2**20:raise ValueError('Invalid package members or size')
            for i in z.infolist():
                with z.open(i) as a,(p/i.filename).open('wb') as b:shutil.copyfileobj(a,b)
        inspect(p);os.rename(p,target)
    return target
