"""Optional Windows CPU runtime builder, using an approved official embeddable Python ZIP.
Run with the existing dl_cpu Python. Never downloads or transfers company data.
"""
import sys,struct,os,zipfile,shutil,subprocess,tempfile,argparse,json,hashlib
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('embedded_zip');p.add_argument('output');p.add_argument('--weights');p.add_argument('--runtime-only',action='store_true',help='Do not include weights; transfer verified Workspace separately');a=p.parse_args()
    if sys.platform!='win32' or struct.calcsize('P')!=8:raise SystemExit('Use the Windows x64 DL Python environment')
    src=Path(a.embedded_zip).resolve(strict=True);output=Path(a.output).resolve()
    if output.exists():raise FileExistsError('Choose new output ZIP')
    output.parent.mkdir(parents=True,exist_ok=True)
    # Stage outside the deeply nested Auto Builder source tree.
    with tempfile.TemporaryDirectory(prefix='rvdl_') as td:
        root=Path(td)/'dl_portable';root.mkdir()
        with zipfile.ZipFile(src) as z:
            if sum(i.file_size for i in z.infolist())>100*2**20:raise ValueError('Unexpected embedded ZIP size')
            for i in z.infolist():
                if i.is_dir() or Path(i.filename).name!=i.filename or ':' in i.filename or '\\' in i.filename:raise ValueError('Unexpected embedded ZIP member')
                with z.open(i) as f,(root/i.filename).open('wb') as dest:shutil.copyfileobj(f,dest)
        exe=root/'python.exe';pth=root/f'python{sys.version_info.major}{sys.version_info.minor}._pth'
        if not exe.is_file() or not pth.is_file():raise ValueError('Choose matching official Python x64 embeddable ZIP')
        env=os.environ.copy();env.pop('PYTHONHOME',None);env.pop('PYTHONPATH',None)
        version=subprocess.check_output([str(exe),'-c','import sys,struct; print(sys.version_info[:3],struct.calcsize("P"))'],env=env,cwd=root,text=True).strip()
        if version!=f'{sys.version_info[:3]} 8':raise ValueError('Embedded runtime must match DL Python exact version/architecture: '+version)
        import site
        sp=Path(site.getsitepackages()[-1]);print('Copying approved local runtime packages from',sp,flush=True)
        if not all((sp/n).exists() for n in ('torch','torchvision','cv2','numpy','psutil')):raise ValueError('Run updated setup_dl_cpu.bat first')
        shutil.copytree(sp,root/'site-packages',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        with pth.open('a',encoding='utf-8') as f:f.write('\nsite-packages\nimport site\n')
        probe="import torch,torchvision,cv2,numpy,psutil; from torchvision.models import resnet18; torch.set_num_threads(2); model=resnet18(weights=None).eval(); print(torch.__version__,torchvision.__version__,cv2.__version__,numpy.__version__); print(model(torch.zeros(1,3,64,64)).shape)"
        subprocess.run([str(exe),'-c',probe],env=env,cwd=root,check=True,timeout=180)
        if a.weights:
            w=Path(a.weights).resolve(strict=True)
            digest=hashlib.sha256(w.read_bytes()).hexdigest()
            if not digest.startswith('f37072fd'):raise ValueError('Expected official ResNet18 weights (f37072fd)')
            if not a.runtime_only:
                (root/'weights').mkdir();shutil.copy2(w,root/'weights'/'resnet18-f37072fd.pth')
        if not a.runtime_only:
            from weight_resources36 import package
            package(root/'weights')
        # Test relocation rather than relying on absolute build directory.
        moved=Path(td)/'r'/'dl_portable';moved.parent.mkdir();root.rename(moved);subprocess.run([str(moved/'python.exe'),'-c',probe],env=env,cwd=moved,check=True,timeout=180)
        # Embeddable Python ignores normal script-directory imports. Verify the
        # same explicit worker search path the app uses, with the real source.
        source=Path(__file__).resolve().parent
        check="import sys; sys.path.insert(0,sys.argv[1]); import patchcore_engine; print('PatchCore engine import PASS')"
        subprocess.run([str(moved/'python.exe'),'-c',check,str(source)],env=env,cwd=moved,check=True,timeout=180)
        probe_result=Path(td)/'probe.json'
        cmd=[str(moved/'python.exe'),str(source/'dl_worker.py'),'--output',str(probe_result),'--device','cpu']
        if a.weights:cmd+=['--weights',str(w if a.runtime_only else moved/'weights'/'resnet18-f37072fd.pth')]
        subprocess.run(cmd,env=env,cwd=moved,check=True,timeout=180)
        result=json.loads(probe_result.read_text(encoding='utf-8'))
        if result.get('status')!='complete' or not result.get('patchcore_runtime_ready'):raise RuntimeError(str(result))
        (moved/'runtime_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        tmp=output.with_name(output.name+'.partial')
        try:
            with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
                for f in moved.rglob('*'):
                    if f.is_file():z.write(f,Path('dl_portable')/f.relative_to(moved))
            os.replace(tmp,output)
        finally:tmp.unlink(missing_ok=True)
    print('SUCCESS:',output,'— approved transfer only. Extract dl_portable beside ReworkVision.exe, then select its python.exe.')
if __name__=='__main__':main()
