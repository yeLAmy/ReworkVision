"""Folder-based training orchestration; existing feature engine remains unchanged."""
from pathlib import Path
import hashlib
import recipe
from locate import image_files


def run(ok_folder, ng_folder, model, mode='filename', progress=None, roi_settings=None):
    folders=[(Path(p),label) for p,label in ((ok_folder,'OK'),(ng_folder,'NG')) if p]
    if len(folders)==2 and folders[0][0].resolve()==folders[1][0].resolve():
        raise ValueError('OK and NG folders must be different.')
    files=[(f,label) for p,label in folders for f in image_files(p)]
    if not files: raise ValueError('No supported images found in selected folders.')
    existing=model['samples'] if model else {}; seen={}; samples=[]; skipped=[]; duplicates=0; conflicts=[]
    for i,(f,label) in enumerate(files,1):
        if progress:progress(i,len(files),'Checking training files · '+f.name)
        try:key=hashlib.sha256(f.read_bytes()).hexdigest()
        except OSError as e:skipped.append(f'{f}: {e}'); continue
        y=int(label=='NG')
        if (key in seen and seen[key]!=y) or (key in existing and existing[key]['y']!=y):
            conflicts.append(str(f)); continue
        if key in seen or key in existing:duplicates+=1; continue
        seen[key]=y; samples.append((f,label,mode))
    if conflicts:raise ValueError('Conflicting labels; no changes saved. Resolve these files first:\n'+'\n'.join(conflicts[:20]))
    summary=dict(found=len(files),duplicates=duplicates,added_ok=0,added_ng=0,skipped=skipped)
    if not samples:return model,summary
    new,failures=recipe.train_isolated(samples,model,progress,roi_settings)
    summary['skipped'].extend(failures)
    added=[v for k,v in new['samples'].items() if k not in existing]
    summary['added_ng']=sum(v['y'] for v in added); summary['added_ok']=len(added)-summary['added_ng']
    return (new if added else model),summary
