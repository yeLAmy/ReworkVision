"""Optional DL backend launcher. Main frozen app never imports torch."""
import json, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def run_probe(python, device='auto', weights=None, cancel=lambda:False, timeout=120):
    import time
    exe=Path(python).expanduser().resolve(strict=True)
    if not exe.is_file(): raise ValueError('Choose an existing Python executable')
    if device not in ('auto','cpu','cuda'): raise ValueError('Invalid device')
    with tempfile.TemporaryDirectory(prefix='rv_dl_') as td:
        result=Path(td)/'result.json'; log=Path(td)/'worker.log'
        cmd=[str(exe),'-c',"import sys,runpy,os; p=sys.argv.pop(1); sys.path.insert(0,os.path.dirname(p)); runpy.run_path(p,run_name='__main__')",str(ROOT/'dl_worker.py'),'--output',str(result),'--device',device]
        if weights: cmd+=['--weights',str(Path(weights).resolve(strict=True))]
        env=os.environ.copy();env['PYTHONUTF8']='1'
        # Frozen application DLL search paths must not leak into external Python.
        env.pop('PYTHONHOME',None);env.pop('PYTHONPATH',None)
        if sys.platform=='win32' and getattr(sys,'frozen',False):
            import ctypes
            ctypes.windll.kernel32.SetDllDirectoryW(None)
        try:
            with log.open('wb') as f:
                p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env,cwd=td,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        finally:
            if sys.platform=='win32' and getattr(sys,'frozen',False):
                ctypes.windll.kernel32.SetDllDirectoryW(str(sys._MEIPASS))
        start=time.monotonic()
        try:
            while p.poll() is None:
                if cancel():raise InterruptedError('DL probe cancelled')
                if time.monotonic()-start>timeout:raise TimeoutError('DL probe timed out')
                time.sleep(.1)
        finally:
            if p.poll() is None:
                p.terminate()
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        if result.exists():return json.loads(result.read_text(encoding='utf-8'))
        return {'status':'failed','error':log.read_text(encoding='utf-8',errors='replace')[-4000:] or f'Worker exit {p.returncode}'}
