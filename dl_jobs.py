"""GUI launcher: no torch imports, cooperative pause and file-based progress."""
import json,os,sys,tempfile,subprocess,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def portable_python():
    return (Path(sys.executable).resolve().parent if getattr(sys,'frozen',False) else ROOT)/'dl_portable'/'python.exe'
def default_python(saved=''):
    # A bundled interpreter belongs to this build, even if an older saved path exists.
    portable=portable_python()
    if portable.is_file():return str(portable)
    if saved and Path(saved).is_file():return str(saved)
    return str(Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'ReworkVision'/'dl_cpu'/'Scripts'/'python.exe')
def development_python(saved=''):
    """Opt-in setup marker is written only after a CUDA smoke test succeeds."""
    root=Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'ReworkVision'/'dl_cuda'
    candidate=root/'Scripts'/'python.exe'
    if candidate.is_file() and (root/'cuda_verified.json').is_file():return str(candidate),'auto'
    return default_python(saved),'cpu'

def complete_manifest(folder):
    if not folder:return False
    try:
        p=Path(folder)
        if not all((p/n).is_file() and (p/n).stat().st_size>0 for n in ('audit.json','sources.jsonl','patches.jsonl')):return False
        doc=json.loads((p/'audit.json').read_text(encoding='utf-8'))
        return doc.get('status')=='complete' and not doc.get('issues') and doc.get('counts',{}).get('patches',0)>0
    except (OSError,ValueError,TypeError,AttributeError):return False
def remember_audit(settings,folder):
    if not complete_manifest(folder):return False
    settings.setValue('last_completed_manifest',str(Path(folder).resolve()))
    settings.sync()
    return True
def default_manifest(settings,exports):
    import workspace364 as ws
    selected=ws.portable('manifest','')
    if complete_manifest(selected):return selected
    if ws.active() and ws.bindings(ws.active()).get('manifest'):return ''
    last=settings.value('last_completed_manifest','')
    if complete_manifest(last):return str(last)
    # Migration: existing 2.14.2 audits were not saved to this setting.
    candidates=[]
    if exports:
        try:
            for p in Path(exports).glob('PatchDataset_*'):
                if complete_manifest(p):
                    candidates.append(((p/'audit.json').stat().st_mtime_ns,str(p.resolve())))
        except OSError:pass
    if candidates:return max(candidates)[1]
    saved=settings.value('manifest','')
    return str(saved) if complete_manifest(saved) else ''
def default_weights(saved='', python=''):
    """Prefer this build's approved ResNet18 filename, not newest arbitrary weights."""
    name='resnet18-f37072fd.pth'
    portable=portable_python().parent/'weights'/name
    local=Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'.local/share')))/'ReworkVision'/'dl_weights'/name
    import workspace364 as ws
    from resource_center3642 import app_root,weight_hash
    w=ws.active();selected=ws.portable('weights','')
    if selected:
        try:weight_hash('weights',selected);return selected
        except Exception:return '' # bound/managed weight failed integrity; do not fall back silently
    if w and ws.bindings(w).get('weights'):return ''
    candidates=[app_root()/'weights'/name,portable]
    if python:candidates.append(Path(python).parent/'weights'/name)
    if saved:candidates.append(Path(saved))
    candidates.append(local)
    return next((str(p) for p in candidates if p.is_file()),'')
def run(python,job,progress=lambda s:None,cancel=lambda:False):
    exe=Path(python).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix='rv_pc_') as td:
        p=Path(td);(p/'job.json').write_text(json.dumps(job),encoding='utf-8');log=p/'worker.log';result=p/'result.json';stop=p/'stop'
        cmd=[str(exe),'-u','-c',"import sys,runpy,os; p=sys.argv.pop(1); sys.path.insert(0,os.path.dirname(p)); runpy.run_path(p,run_name='__main__')",str(ROOT/'patchcore_worker.py'),'--job',str(p/'job.json'),'--result',str(result),'--stop',str(stop)]
        env=os.environ.copy();env.pop('PYTHONHOME',None);env.pop('PYTHONPATH',None);env['PYTHONUTF8']='1';env['OMP_NUM_THREADS']=str(job.get('opt',{}).get('threads',4));env['MKL_NUM_THREADS']=env['OMP_NUM_THREADS'];env['OPENBLAS_NUM_THREADS']=env['OMP_NUM_THREADS']
        frozen=sys.platform=='win32' and getattr(sys,'frozen',False)
        if frozen:
            import ctypes
            ctypes.windll.kernel32.SetDllDirectoryW(None)
        try:
            with log.open('wb') as f:worker=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,cwd=td,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        finally:
            if frozen:ctypes.windll.kernel32.SetDllDirectoryW(str(sys._MEIPASS))
        pos=0;requested=None;pending=b''
        try:
            while worker.poll() is None:
                with log.open('rb') as f:f.seek(pos);data=f.read(65536);pos=f.tell()
                parts=(pending+data).split(b'\n');pending=parts.pop()
                if job.get('action')=='comparison34':
                    for line in parts:
                        if line.strip():progress(line.decode('utf-8',errors='replace').strip())
                elif parts:progress(parts[-1].decode('utf-8',errors='replace').strip())
                if cancel() and requested is None:stop.touch();requested=time.monotonic();progress('Pause requested; waiting for worker…')
                if requested is not None and time.monotonic()-requested>(180 if job.get('action')=='comparison34' else 30):raise InterruptedError('Worker stopped after pause timeout; last committed checkpoint remains')
                time.sleep(.25)
        finally:
            if worker.poll() is None:
                worker.terminate()
                try:worker.wait(timeout=5)
                except subprocess.TimeoutExpired:worker.kill();worker.wait()
        if result.exists():return json.loads(result.read_text(encoding='utf-8'))
        with log.open('rb') as f:f.seek(max(0,log.stat().st_size-8000));tail=f.read().decode('utf-8',errors='replace')
        return dict(status='failed',error=f'Worker exit {worker.returncode}',log=tail)
