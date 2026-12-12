"""3.4.1 local durable checkpoints. No cross-version import or untrusted pickle."""
import json,os,tempfile,hashlib
from pathlib import Path
from contextlib import contextmanager

def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def atomic(path,doc):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.',suffix='.tmp')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(doc,f,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def bind(p,doc):
    p=Path(p)
    if p.exists():
        if read(p)!=doc:raise ValueError('Resume rejected: configuration, inputs or engine changed: '+p.name)
    else:atomic(p,doc)

def ident(r):return [r['sha256'],r['cell_id'].upper(),r['orientation'],r.get('actual',r.get('label'))]

def load_rows(path,val):
    if not Path(path).exists():return [],0
    d=read(path);rows=d['rows']
    if len(rows)>len(val) or [ident(r) for r in rows]!=[ident(r) for r in val[:len(rows)]]:raise ValueError('Checkpoint row identity mismatch')
    return rows,d['peak']

def save_rows(path,rows,peak):atomic(path,dict(rows=rows,peak=peak))

@contextmanager
def lock(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        f.seek(0,2)
        if f.tell()==0:f.write(b'0');f.flush()
        f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt;msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl;fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:raise RuntimeError('This run is already active. Close the previous worker first.') from exc
        try:yield
        finally:
            f.seek(0)
            if os.name=='nt':msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)

def queue_hashes(queue):
    p=Path(queue);names=['queue_summary.json']+[f'{ms}/{n}' for ms in ('MS-01','MS-03') for n in ('experiment_metadata.json','complete.json','MB-01_banks.npz','MB-01_scores.csv')]
    return {n:digest(p/n) for n in names}

def sources_check(rows,stop):
    for r in rows:
        if stop():raise InterruptedError('Paused during input verification')
        if digest(r['path'])!=r['sha256']:raise ValueError('Source changed: '+r['path'])
