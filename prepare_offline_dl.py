"""Home PC only. Assemble a relocatable Windows CPU runtime; no company data."""
import argparse, hashlib, os, subprocess, sys, tempfile, urllib.request, zipfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('output');p.add_argument('--embedded-zip');p.add_argument('--weights');p.add_argument('--runtime-only',action='store_true',help='Do not include weights; transfer Workspace separately');a=p.parse_args()
    if sys.platform!='win32' or sys.version_info[:2] not in ((3,12),(3,13)):raise SystemExit('Use the Windows 3.12/3.13 DL environment')
    import torch,torchvision,cv2,numpy,psutil
    if '+cpu' not in torch.__version__ or torch.__version__.split('+')[0]!='2.10.0' or torchvision.__version__.split('+')[0]!='0.25.0' or numpy.__version__!='2.3.5' or not cv2.__version__.startswith('4.13.'):raise SystemExit('Run setup_dl_cpu.bat to install the pinned CPU runtime first')
    output=Path(a.output).resolve();output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():raise FileExistsError('Output already exists; choose another filename')
    version='.'.join(map(str,sys.version_info[:3]));root=Path(__file__).resolve().parent
    local=Path(os.environ['LOCALAPPDATA'])/'ReworkVision'/'dl_weights'/'resnet18-f37072fd.pth'
    from workspace364 import portable
    common=portable('weights','')
    weights=Path(a.weights).resolve(strict=True) if a.weights else Path(common) if common else local
    if not weights.is_file():
        weights.parent.mkdir(parents=True,exist_ok=True)
        from torchvision.models import ResNet18_Weights
        torch.hub.download_url_to_file(ResNet18_Weights.DEFAULT.url,str(weights),hash_prefix='f37072fd')
    if not hashlib.sha256(weights.read_bytes()).hexdigest().startswith('f37072fd'):raise ValueError('Invalid ResNet18 weights')
    with tempfile.TemporaryDirectory(prefix='rv_embed_') as tmp:
        embedded=Path(a.embedded_zip).resolve(strict=True) if a.embedded_zip else Path(tmp)/f'python-{version}-embed-amd64.zip'
        if not a.embedded_zip:
            url=f'https://www.python.org/ftp/python/{version}/{embedded.name}'
            print('Downloading official embeddable Python:',url,flush=True)
            with urllib.request.urlopen(url,timeout=120) as src,embedded.open('wb') as dst:
                total=0
                while True:
                    chunk=src.read(1024*1024)
                    if not chunk:break
                    total+=len(chunk)
                    if total>100*2**20:raise ValueError('Unexpected download size')
                    dst.write(chunk)
        if not zipfile.is_zipfile(embedded):raise ValueError('Invalid embeddable Python ZIP')
        cmd=[sys.executable,str(root/'make_portable_dl.py'),str(embedded),str(output),'--weights',str(weights)]
        if a.runtime_only:cmd.append('--runtime-only')
        subprocess.run(cmd,check=True)
    print('Portable runtime ZIP ready:',output,flush=True)
if __name__=='__main__':main()
