"""Multi-source scan. Existing filename-keyed engine is protected from collisions."""
import os, hashlib
from pathlib import Path
from locate import parse_filename
EXT={'.jpg','.jpeg','.png','.bmp'}
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def canonical(p):return os.path.normcase(str(Path(p).resolve()))
def within(p,q):return p==q or q in p.parents
def prepare_sources(config, progress=lambda *a:None, cancelled=lambda:False):
    files={};meta={};rows=[];stats={};seen=set();names={};identities={};hash_cache={};duplicates=0;excluded=0;errors=[];scanned=0
    exclusions=[Path(x).resolve() for x in config.get('exclude',[])]
    def check():
        if cancelled():raise InterruptedError('Scan cancelled')
    def hash_cached(p):
        if p not in hash_cache:hash_cache[p]=digest(p)
        return hash_cache[p]
    def add(p, preserve=False):
        nonlocal duplicates,excluded,scanned
        check();scanned+=1
        if scanned%128==0:progress('Scanning sources',scanned,0)
        if not preserve and p.suffix.lower() not in config.get('extensions',EXT) or p.name.lower().endswith(('.roi.png','.heatmap.png','.inspection.png','.inspection.jpg')):return
        p=p.resolve(strict=True)
        if not preserve and any(within(p,q) for q in exclusions):excluded+=1;return
        key=canonical(p)
        if key in seen:duplicates+=1;return
        seen.add(key)
        try:m=parse_filename(p)
        except ValueError:m={}
        if not preserve and config.get('orientation','ALL')!='ALL' and m.get('filename_orientation')!=config['orientation']:excluded+=1;return
        n=p.name;fold=n.casefold()
        if fold in names:
            other=names[fold]
            if n==other.name and hash_cached(p)==hash_cached(other):duplicates+=1;return
            raise ValueError(f'Filename collision: {other}\n{p}\nDifferent files cannot share a filename in the current engine. Rename upstream or inspect separately.')
        st=p.stat();identity=(m.get('cell_id','').upper(),m.get('filename_orientation'),st.st_size)
        if m and config.get('content_dedup',True) and not preserve and any(hash_cached(p)==hash_cached(other) for other in identities.get(identity,[])):
            duplicates+=1;return
        identities.setdefault(identity,[]).append(p)
        names[fold]=p;files[n]=p;meta[n]=m;stats[n]=[st.st_size,st.st_mtime_ns]
        rows.append((n,[str(v) for v in [m.get('cell_id',n),m.get('filename_orientation','UNKNOWN'),'Pending','—','','default',m.get('captured_at',''),'','—','—','—','—','—','—','—','—',n]],{}))
    def scan(root,recursive):
        root=Path(root).resolve(strict=True)
        if not root.is_dir():raise ValueError('Not a folder: '+str(root))
        if any(within(root,q) for q in exclusions):return
        def error(e):errors.append(str(e))
        for base,dirs,fs in os.walk(root,followlinks=False,onerror=error):
            check();base=Path(base)
            dirs[:]=sorted(d for d in dirs if not (base/d).is_symlink() and not getattr(base/d,"is_junction",lambda:False)() and not any(within((base/d).resolve(),q) for q in exclusions)) if recursive else []
            for n in sorted(fs):
                p=base/n
                if not p.is_symlink():add(p)
    for p in config.get('preserve',[]):add(Path(p),True)
    for item in config.get('folders',[]):scan(item['path'],item.get('recursive',False))
    for p in config.get('files',[]):add(Path(p))
    if errors:raise OSError('Incomplete scan; no changes applied:\n'+'\n'.join(errors[:10]))
    rows.sort(key=lambda r:r[0]);config['stats']=stats;config['summary']={'images':len(files),'duplicates':duplicates,'excluded':excluded};progress('Preparing inspection table',len(rows),len(rows));return files,meta,rows
