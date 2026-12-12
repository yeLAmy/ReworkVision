"""Workstation-local immutable default recipe snapshots; no model changes."""
import hashlib,json,os,tempfile
from pathlib import Path
from datetime import datetime,timezone

def root():
    from workspace364 import active
    w=active()
    if w:return w/'01_Recipes'/'Defaults'
    return Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'ReworkVision'/'default_recipes' 

def protected(path):
    if path is None:return False
    return Path(path).resolve().is_relative_to(root().resolve()) or Path(path).resolve()==factory_path().resolve()

def atomic(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def state():
    p=root()/'index.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {'active':None,'autoload':True,'history':[]}

def write(s):atomic(root()/'index.json',json.dumps(s,indent=2).encode())

def register(path):
    import recipe
    path=Path(path)
    if path.stat().st_size>256*1024**2:raise ValueError('Recipe exceeds size limit')
    raw=path.read_bytes();key=hashlib.sha256(raw).hexdigest();target=root()/(key+'.vision')
    if not target.exists():atomic(target,raw)
    doc=recipe.load(target)
    if hashlib.sha256(target.read_bytes()).hexdigest()!=key or not doc['model']:raise ValueError('Invalid or untrained default recipe')
    s=state();entry={'key':key,'name':doc['name'],'revision':doc['revision'],'time':datetime.now(timezone.utc).isoformat()}
    s['active']=key;s['autoload']=True;s['history'].append(entry);write(s)
    return target,doc

def load(key=None):
    import recipe
    key=key or state()['active']
    if not isinstance(key,str) or len(key)!=64 or any(c not in '0123456789abcdef' for c in key):raise ValueError('No valid default recipe configured')
    p=root()/(key+'.vision')
    if hashlib.sha256(p.read_bytes()).hexdigest()!=key:raise ValueError('Default recipe integrity mismatch')
    return p,recipe.load(p)

def select(key):
    p,doc=load(key);s=state();s['active']=key;s['autoload']=True;s['history'].append({'key':key,'name':doc['name'],'revision':doc['revision'],'time':datetime.now(timezone.utc).isoformat()});write(s);return p,doc

def autoload(enabled):
    s=state();s['autoload']=bool(enabled);write(s)

FACTORY_DIGEST="unavailable"
def factory_path():return Path(__file__).with_name('factory_default.vision')
def factory():
    import recipe,advanced,run_checkpoint
    p=factory_path();doc=recipe.load(p)
    if recipe.digest(doc)!=FACTORY_DIGEST or not run_checkpoint.phase_state(doc).get('model'):raise ValueError('Factory recipe identity or model mismatch')
    if advanced.settings(doc)['mode']!='advanced_only' or advanced.settings(doc)['model_type']!='xgb' or advanced.limits(advanced.settings(doc),'xgb',doc['settings']['low'],doc['settings']['high'])!=(.18,.9):raise ValueError('Factory recipe configuration mismatch')
    return p,doc
def startup():
    s=state()
    if not s['autoload']:return None
    return load(s['active']) if s['active'] else factory()
def restore_factory():
    p,d=factory();s=state();s['active']=None;s['autoload']=True;write(s);return p,d
