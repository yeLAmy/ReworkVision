"""Bounded parallel inspection and durable per-image checkpoint."""
import json, os, hashlib
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from pathlib import Path
import compact_inspection as compact
import advanced, recipe

def phase_state(doc):
    if not doc:return advanced.make_state(advanced.DEFAULT.copy())
    s=doc.get('phase2') or advanced.make_state(advanced.DEFAULT.copy());m=advanced.model_bank(s).get(s['settings']['model_type']);s={**s,'model':m}
    if m and (m.get('type')!=s['settings']['model_type'] or m.get('legacy_hash')!=recipe.digest(doc['model']) or m.get('tools')!=s['settings']['tools'] or m.get('use_intensity')!=s['settings']['use_intensity'] or m.get('direction')!=doc['settings']['mode']):return advanced.make_state(s['settings'])
    return s

def run(files,folder,doc,mode,overrides,model,thresholds,progress,cancel,resume=False):
    folder=Path(folder); files=list(map(Path,files)); state=phase_state(doc); workers=state['settings']['workers']; low,high=thresholds
    manifest=folder/'checkpoint_manifest.json'; journal=folder/'checkpoint.jsonl'; rows=[]; geometry={}; done={}
    def stat(p):
        try:s=p.stat();return [s.st_size,s.st_mtime_ns]
        except OSError:return None
    source_stats={str(p.resolve()):stat(p) for p in files}
    meta=dict(snapshot=doc,files=[str(p.resolve()) for p in files],mode=mode,overrides=overrides,thresholds=list(thresholds),phase2=state,source_stats=source_stats,engine=advanced.signature(),runtime=recipe.engine())
    if resume:
        if json.loads(manifest.read_text(encoding='utf-8'))!=meta:raise ValueError('Checkpoint configuration changed')
        # Verify all completed sources before using their results; reject changed files.
        with journal.open('rb+') as fh:
            while True:
                offset=fh.tell();line=fh.readline()
                if not line:break
                if not line.endswith(b'\n'):
                    fh.seek(offset);fh.truncate();break
                r,g=json.loads(line);p=Path(r['source_path'])
                if r.get('source_sha256') and hashlib.sha256(p.read_bytes()).hexdigest()!=r['source_sha256']:raise ValueError('Completed source changed: '+str(p))
                done[r['filename']]=(r,g)
    else:manifest.write_bytes(recipe.encode(meta))
    def task(f):
        initial=source_stats[str(f.resolve())]
        if stat(f)!=initial:raise ValueError('Source changed during run: '+str(f))
        r,g=compact.inspect_file(f,None,overrides.get(f.name,mode),model,state)
        if stat(f)!=initial:raise ValueError('Source changed during inspection: '+str(f))
        return compact.classify_row(r,f,low,high),g
    import cv2,time
    cv2.setNumThreads(1); total=len(files); pending=deque(); batch=[]; last=time.monotonic()
    with journal.open('a',encoding='utf-8') as fh, ThreadPoolExecutor(max_workers=workers) as pool:
        it=iter(files)
        def fill():
            while len(pending)<workers*2 and not cancel():
                f=next(it,None)
                if f is None:break
                pending.append((f,None if f.name in done else pool.submit(task,f)))
        fill()
        while pending and not cancel():
            f,fut=pending.popleft(); r,g=done[f.name] if fut is None else fut.result()
            if fut is not None:fh.write(json.dumps([r,g],allow_nan=False,separators=(',',':'))+'\n')
            rows.append(r)
            if g is not None:geometry[f.name]=g
            batch.append((len(rows),total,f.name,r,g));fill()
            if len(batch)>=64 or time.monotonic()-last>=.35 or len(rows)==total:
                fh.flush();os.fsync(fh.fileno());progress(batch);batch=[];last=time.monotonic();compact.disk_check(folder,0,reserve=100*1024**2)
        if batch:progress(batch)
        fh.flush();os.fsync(fh.fileno())
    if len(rows)!=total:return None
    compact.disk_check(folder,journal.stat().st_size+len(recipe.encode(doc))*2,reserve=100*1024**2)
    compact.write_csv(folder/'results.csv',rows,compact.RESULT_FIELDS)
    (folder/'geometry.json').write_text(json.dumps(geometry,separators=(',',':')),encoding='utf-8')
    write_cells(folder,rows)
    (folder/'recipe_used.json').write_bytes(recipe.encode({**doc,'storage_version':compact.STORAGE_VERSION,'effective_phase2':state if doc.get('phase2')!=state else None,'effective_phase2_sha256':recipe.digest(state)}))
    (folder/'complete.json').write_text(json.dumps(dict(storage_version=compact.STORAGE_VERSION,images=len(rows))),encoding='utf-8')
    journal.unlink();manifest.unlink();return rows,str(folder)

def write_cells(folder,rows):
    cells=advanced.cells(rows);compact.write_csv(Path(folder)/'cell_results.csv',cells,['cell_id','top_score','bottom_score','images','missing_views','category']);compact.write_csv(Path(folder)/'ng_cell_ids.csv',[r for r in cells if r['category']=='High NG Candidate' and not r['cell_id'].startswith('UNKNOWN:')],['cell_id','category']);compact.write_csv(Path(folder)/'review_cell_ids.csv',[r for r in cells if r['category']=='Need Review' and not r['cell_id'].startswith('UNKNOWN:')],['cell_id','category'])
