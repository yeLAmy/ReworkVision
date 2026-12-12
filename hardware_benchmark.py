import time
import hardware_policy as hp

def run(opt,progress,stop,model="",folder=""):
    if model or folder:return image_benchmark(opt,progress,stop,model,folder)
    import torch,psutil
    from torchvision.models import resnet18
    from torchvision.models.feature_extraction import create_feature_extractor
    device=opt.get('device','cpu')
    if device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable in selected Python')
    device='cuda' if device!='cpu' and torch.cuda.is_available() else 'cpu'
    h=hp.detect(gpu=True);tmax,bmax=hp.limits(h);t=opt['threads'];b=opt['batch'];pairs=list(dict.fromkeys([(max(1,t//2),b),(t,max(1,b//2)),(t,b),(min(tmax,max(1,int(t*1.5))),b),(t,min(bmax,b*2))]));results=[]
    torch.manual_seed(42);net=create_feature_extractor(resnet18(weights=None),return_nodes={'layer1':'l1','layer2':'l2','layer3':'l3'}).eval().to(device)
    for threads,batch in pairs:
        x=None
        if stop():raise InterruptedError('Cancelled')
        progress(f'Benchmark {threads} threads / {batch} patches');hp.memory_guard();torch.set_num_threads(threads)
        try:
            if device=='cuda':torch.cuda.reset_peak_memory_stats()
            peak=psutil.Process().memory_info().rss
            x=torch.zeros((batch,3,256,256),device=device)
            with torch.inference_mode():
                net(x);peak=max(peak,psutil.Process().memory_info().rss)
                if device=='cuda':torch.cuda.synchronize()
                start=time.perf_counter()
                for _ in range(3):
                    net(x);peak=max(peak,psutil.Process().memory_info().rss)
                if device=='cuda':torch.cuda.synchronize()
            elapsed=time.perf_counter()-start;results.append(dict(threads=threads,batch=batch,patches_per_second=3*batch/elapsed,peak_sampled_rss_mib=peak/2**20,peak_gpu_allocated_mib=(torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None)));del x
        except (RuntimeError,MemoryError) as ex:results.append(dict(threads=threads,batch=batch,error=str(ex)))
        x=None
        if device=='cuda':torch.cuda.empty_cache()
    good=[r for r in results if 'patches_per_second' in r]
    return dict(status='complete' if good else 'failed',device=device,cuda_available=torch.cuda.is_available(),results=results,best=max(good,key=lambda r:r['patches_per_second']) if good else None,note='Synthetic CNN throughput only; no image loading, nearest search or model accuracy. Best candidate can be saved as a device-specific manual profile.')


def image_benchmark(opt,progress,stop,model,folder):
    import bg_engine as e
    from bg_benchmark import TrackingExtractor,parse_filename
    from spatial_benchmark import measure
    from pathlib import Path
    from collections import Counter
    import psutil
    root=Path(folder).resolve(strict=True)
    if any(x.lower() in ('test','testing','03_test','test_ok','test_ng','testing_ok','testing_ng') for x in root.parts):raise ValueError('Held-out Test folder not allowed')
    selected={}
    for p in sorted(root.iterdir()):
        if not p.is_file() or p.suffix.lower() not in ('.jpg','.jpeg','.png','.bmp','.tif','.tiff') or p.resolve().parent!=root:continue
        try:o=parse_filename(p)['filename_orientation']
        except Exception:continue
        if o not in ('TOP','BOTTOM'):continue
        selected.setdefault(o,[])
        if len(selected[o])<2:selected[o].append(dict(path=str(p),sha256=e.ds.sha(p),orientation=o))
        if all(len(selected.get(o,[]))>=2 for o in ('TOP','BOTTOM')):break
    if not all(selected.get(o) for o in ('TOP','BOTTOM')):raise ValueError('Choose direct image folder with both TOP and BOTTOM')
    rows=selected['TOP']+selected['BOTTOM'];t,b=opt['threads'],opt['batch'];tm,bm=hp.limits(hp.detect());pairs=list(dict.fromkeys([(min(tm,4),min(bm,4)),(min(tm,t),min(bm,b)),(max(1,t//2),b),(t,max(1,b//2)),(min(tm,max(1,int(t*1.5))),b),(t,min(bm,b*2))]));results=[];reference=None
    for threads,batch in pairs:
        if stop():raise InterruptedError('Cancelled')
        progress(f'BG-03 {threads} threads / {batch} patches');oo=e.checked_settings(dict(threads=threads,batch=batch,device=opt['device']));doc,banks,original=e.load_model(model,oo);ext=TrackingExtractor(original);audit={k:doc[k] for k in ('config','settings')};profile=Counter();scores=[];peak=psutil.Process().memory_info().rss
        # Warmup outside timing; same images, feature/ROI pipeline and bank for all candidates.
        measure(rows[0],audit,ext,banks,oo,stop,profile=profile);profile.clear();start=time.perf_counter()
        for r in rows:
            if stop():raise InterruptedError('Cancelled')
            s=measure(r,audit,ext,banks,oo,stop,profile=profile);method='border75_top5' if r['orientation']=='TOP' else 'p99';scores.append(max(v[method] for v in s.values()));peak=max(peak,psutil.Process().memory_info().rss)
        seconds=time.perf_counter()-start
        if reference is None:reference=scores
        delta=max(abs(a-b) for a,b in zip(scores,reference));results.append(dict(threads=threads,batch=batch,images=len(rows),seconds=seconds,images_per_second=len(rows)/seconds,max_score_delta=delta,score_match=delta<=1e-5,peak_sampled_rss_mib=peak/2**20))
    good=[r for r in results if r['score_match']]
    return dict(status='complete' if good else 'failed',device=opt['device'],results=results,best=max(good,key=lambda r:r['images_per_second']) if good else None,note='Small paired BG-03 timing sample; no quality claim. Compared to first candidate within 1e-5. Model load and warmup excluded; real production throughput may differ.')
