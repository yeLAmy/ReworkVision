"""Offline experimental feature backend. No training or production decisions."""
import argparse,json,os,time,traceback,hashlib
from pathlib import Path

def probe(device='auto',weights=None):
    import psutil
    import torch
    import torchvision
    from torchvision.models import resnet18
    from torchvision.models.feature_extraction import create_feature_extractor
    torch.set_num_threads(min(4,os.cpu_count() or 1));torch.manual_seed(42)
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    selected='cuda' if device!='cpu' and torch.cuda.is_available() else 'cpu'
    free=psutil.virtual_memory().available
    if free<1024**3:raise MemoryError('At least 1 GiB available RAM required for probe')
    model=resnet18(weights=None);digest=None
    if weights:
        path=Path(weights)
        if path.stat().st_size>256*1024**2:raise ValueError('Weight file exceeds 256 MiB limit')
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
    extractor=create_feature_extractor(model,return_nodes={'layer2':'layer2','layer3':'layer3'}).eval().to(selected)
    # Synthetic pixels only; random weights prove runtime, not accuracy.
    x=torch.rand((1,3,256,256),device=selected)
    mean=torch.tensor([.485,.456,.406],device=selected).view(1,3,1,1);std=torch.tensor([.229,.224,.225],device=selected).view(1,3,1,1)
    t=time.perf_counter()
    with torch.inference_mode():
        layers=extractor((x-mean)/std)
        if selected=='cuda':torch.cuda.synchronize()
    try:
        import cv2,numpy as np
        cv_version=cv2.__version__;np_version=np.__version__;ready=cv_version.startswith('4.13.') and np_version=='2.3.5';dependency_note='' if ready else 'Run updated setup_dl_cpu.bat for matching OpenCV/NumPy.'
    except ImportError as e:
        cv_version=np_version=None;ready=False;dependency_note='Run updated setup_dl_cpu.bat: '+str(e)
    return dict(patchcore_runtime_ready=ready,opencv=cv_version,numpy=np_version,dependency_note=dependency_note,status='complete',device=selected,torch=torch.__version__,torchvision=torchvision.__version__,cuda_available=torch.cuda.is_available(),available_ram_mib=round(free/2**20),worker_rss_mib=round(psutil.Process().memory_info().rss/2**20),threads=torch.get_num_threads(),feature_shapes={k:list(v.shape) for k,v in layers.items()},elapsed_seconds=time.perf_counter()-t,weights='local_pretrained_candidate' if weights else 'random_smoke_test_only',weight_sha256=digest,production_ready=False)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto');p.add_argument('--weights');a=p.parse_args()
    try:r=probe(a.device,a.weights)
    except Exception as e:r={'status':'failed','error':str(e),'traceback':traceback.format_exc()}
    Path(a.output).write_text(json.dumps(r,indent=2),encoding='utf-8');return 0 if r['status']=='complete' else 1
if __name__=='__main__':raise SystemExit(main())
