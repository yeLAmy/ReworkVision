"""Portable, JSON-only recipe packages; no executable serialization."""
import hashlib, json, math, os, tempfile, uuid, zipfile
from datetime import datetime, timezone
from pathlib import Path
from copy import deepcopy
from classification import validate
from locate import MODES
import cv2, numpy as np
import roi_config as roi
import advanced

SCHEMA=1
ROOT=Path(__file__).parent

def now(): return datetime.now(timezone.utc).isoformat()
def encode(obj): return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False).encode('utf-8')
def digest(obj): return hashlib.sha256(encode(obj)).hexdigest()
def engine():
    return {'id': 'phase1.10-feature24', 'files': {n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ('locate.py','learning.py','classification.py','score_details.py')}, 'opencv':cv2.__version__, 'numpy':np.__version__}

def check_model(model):
    if model is None:return
    if not isinstance(model,dict) or type(model['version']) is not int or model['version']<1:raise ValueError('Invalid model version')
    for key in ('mean','std','weights'):
        a=np.asarray(model[key],dtype=float)
        if a.shape!=(24,) or not np.isfinite(a).all() or (key=='std' and (a<=0).any()):raise ValueError('Invalid model '+key)
    if not math.isfinite(float(model['bias'])):raise ValueError('Invalid bias')
    if not isinstance(model['samples'],dict):raise ValueError('Invalid samples')
    for k,v in model['samples'].items():
        a=np.asarray(v['x'],dtype=float)
        if len(k)!=64 or any(c not in '0123456789abcdef' for c in k) or a.shape!=(24,) or not np.isfinite(a).all() or v['y'] not in (0,1) or not isinstance(v['filename'],str):raise ValueError('Invalid training sample')
    if {v['y'] for v in model['samples'].values()}!={0,1}:raise ValueError('Model requires both classes')
    c=roi.model_config(model)
    if any(k in model for k in ('active_rois','merge_corners','feature_engine')):
        if any(model.get(k)!=v for k,v in c.items()):raise ValueError('Incompatible ROI feature configuration')
        if np.any(np.asarray(model['weights'])[~roi.active_mask(c)]!=0):raise ValueError('Inactive ROI has nonzero weights')

def make(name,model,low,high,mode,roi_settings=None):
    c=roi_settings or roi.model_config(model)
    variant=not roi.is_legacy(c) or (model is not None and "active_rois" in model)
    return dict(schema=2 if variant else SCHEMA,id=str(uuid.uuid4()),name=name,revision=0,created=now(),updated=now(),engine=engine(),model=deepcopy(model),settings=dict(low=low,high=high,mode=mode,**(c if variant else {})),history=[])

def check(p):
    if p['schema'] not in (SCHEMA,2,3):raise ValueError('Unsupported recipe schema')
    if not isinstance(p['name'],str) or not p['name'].strip() or type(p['revision']) is not int or p['revision']<1:raise ValueError('Invalid recipe metadata')
    uuid.UUID(p['id'])
    s=p['settings']; validate(s['low'],s['high'])
    if s['mode'] not in MODES:raise ValueError('Invalid direction mode')
    current=engine(); previous=dict(current['files']); previous['learning.py']='a2e64f5d1b40b864ee7d8a09dd4f22a9a29d0ad8b5438dcd9c772c47aab94546'
    if p['engine']['id']!=current['id'] or p['engine']['files'] not in (current['files'],previous):raise ValueError('Recipe inspection engine is incompatible with this version')
    if not isinstance(p['history'],list):raise ValueError('Invalid history')
    check_model(p['model'])
    c=roi.settings_config(s)
    if p['schema']==3:
        advanced.check_state(p['phase2'])
    if p['schema']==2 or (p['schema']==3 and 'active_rois' in s):
        if any(s.get(k)!=v for k,v in c.items()):raise ValueError('Incompatible ROI feature engine')
        if p['model'] is not None and (roi.model_config(p['model'])!=c or (not roi.is_legacy(c) and 'active_rois' not in p['model'])):raise ValueError('Recipe/model ROI mismatch')
    elif not roi.is_legacy(c) or (p['model'] and 'active_rois' in p['model']):raise ValueError('ROI variants require schema 2')

def load(path):
    with zipfile.ZipFile(path) as z:
        if z.namelist()!=['recipe.json'] or z.getinfo('recipe.json').file_size>256*1024*1024:raise ValueError('Invalid recipe package')
        envelope=json.loads(z.read('recipe.json'))
    p=envelope['recipe']
    if digest(p)!=envelope['sha256']:raise ValueError('Recipe integrity check failed')
    check(p); return p

def save(path,p,reason):
    import default_recipe
    if default_recipe.protected(path):raise ValueError("Default Recipe is protected. Use Save Recipe As before modifying or training.")
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); p=deepcopy(p)
    if path.exists():
        old=load(path)
        if old['id']!=p['id'] or old['revision']!=p['revision']:raise ValueError('Recipe changed on disk or belongs to another recipe; use Save As')
        backup=path.parent/(path.stem+'.history'); backup.mkdir(exist_ok=True)
        dst=backup/f'r{old["revision"]:04d}.vision'
        if not dst.exists():
            import shutil
            shutil.copy2(path,dst)
    elif p['revision']!=0:raise ValueError('Recipe file missing; use Save As')
    p['engine']=engine();
    if p.get('schema')==3:
        advanced.check_state(p['phase2']);p['phase2']['engine']=advanced.signature()
    p['revision']+=1; p['updated']=now()
    p['history'].append({'revision':p['revision'],'time':p['updated'],'reason':reason,'model_version':p['model']['version'] if p['model'] else None})
    check(p)
    fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.tmp'); os.close(fd)
    try:
        with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED) as z:z.writestr('recipe.json',encode({'recipe':p,'sha256':digest(p)}))
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
    return p

def train_isolated(samples,model,progress=None,roi_settings=None):
    c=roi_settings or roi.model_config(model)
    if not roi.is_legacy(c) or (model and "active_rois" in model):return roi.train(samples,model,c,progress)
    import learning
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'model.json'
        if model is not None:p.write_bytes(encode(model))
        return learning.train(samples,p,progress=progress)
