"""Hash-verified, non-destructive local export of shadow inspection originals."""
import hashlib
from pathlib import Path
import compact_inspection as compact

def export_originals(rows,dest,split=None):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);n=0;errors=[]
    for r in rows:
        try:
            src=Path(r['path']);sha=r['sha256'];raw=src.read_bytes()
            if hashlib.sha256(raw).hexdigest()!=sha:raise ValueError('Source hash mismatch')
            view=r.get('orientation');base=dest/(view if view in ('TOP','BOTTOM') else 'UNKNOWN') if (dest.parent.name=='flagged_originals' if split is None else split) else dest
            base.mkdir(parents=True,exist_ok=True)
            target=base/src.name
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()!=sha:target=base/(sha[:16]+'_'+src.name)
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest()!=sha:raise ValueError('Existing export differs')
                continue
            compact.disk_check(dest,len(raw))
            compact.write_image(target,raw)
            n+=1
        except (OSError,ValueError) as e:errors.append(f"{r.get('filename')}: {e}")
    return n,errors

def export_categories(rows,root,merge=False,split=True):
    from export_layout363 import category_folder
    groups={}
    for r in rows:groups.setdefault(category_folder(r['shadow_candidate'],merge),[]).append(r)
    out={}
    for name,group in groups.items():
        n,errors=export_originals(group,Path(root)/name,split=split);out[name]={'copied':n,'errors':errors}
    return out
