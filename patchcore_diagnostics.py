"""Read-only PatchCore v1 spatial diagnostics. Keep original engine hashes intact."""
import csv, json, time, math
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from collections import defaultdict
import patchcore_engine as e
import hardware_policy as hp
from roi_patches import load_source, extract_loaded
from locate import parse_filename

class SpatialExtractor(e.Extractor):
    def __init__(self, original):
        self.__dict__.update(original.__dict__)
    def spatial(self, patches):
        return hp.safe_forward(self._spatial,patches,torch,self.device)
    def _spatial(self, patches):
        # Identical v1 preprocessing, pooling and mask selection; retain spatial index.
        out=[None]*len(patches); groups=defaultdict(list)
        for i,p in enumerate(patches): groups[p.image.shape].append((i,p))
        with torch.inference_mode():
            for (h,w),items in groups.items():
                H=max(32,(h+31)//32*32); W=max(32,(w+31)//32*32)
                x=torch.from_numpy(np.stack([p.image for _,p in items])).to(self.device,dtype=torch.float32).unsqueeze(1)/255
                x=F.pad(x,(0,W-w,0,H-h),mode='replicate').repeat(1,3,1,1)
                mask=torch.from_numpy(np.stack([p.mask>0 for _,p in items]).astype(np.float32)).to(self.device).unsqueeze(1);mask=F.pad(mask,(0,W-w,0,H-h))
                z=self.net((x-self.mean)/self.std);a=F.avg_pool2d(z['l2'],3,1,1,count_include_pad=False);b=F.avg_pool2d(z['l3'],3,1,1,count_include_pad=False);b=F.interpolate(b,size=a.shape[-2:],mode='bilinear',align_corners=False)
                v=F.normalize(torch.cat((a,b),dim=1),dim=1).permute(0,2,3,1);valid=F.adaptive_max_pool2d(mask,a.shape[-2:])[:,0]>0
                for j,(i,p) in enumerate(items):
                    f=v[j][valid[j]].cpu().numpy().astype(np.float32,copy=False); m=valid[j].cpu().numpy()
                    if not len(f) or not np.isfinite(f).all():raise ValueError('Invalid embedding')
                    out[i]=(f,m,H,W)
        return out

def write_image(path,im):
    ok,data=cv2.imencode('.png',im)
    if not ok:raise ValueError('PNG encode failed')
    path.write_bytes(data.tobytes())

def diagnose(model,folder,output,opt,progress,stop,reference='',cell_ids=''):
    start=time.monotonic();opt=e.checked_settings(opt); model=Path(model).resolve(strict=True);folder=Path(folder).resolve(strict=True);out=Path(output).resolve()
    if out.is_relative_to(folder) or out.is_relative_to(model):raise ValueError('Choose separate output parent')
    doc,banks,original=e.load_model(model,opt);ext=SpatialExtractor(original);settings=e.ds.settings_from(doc['settings'])
    refs={}
    if reference:
        rp=Path(reference); companion=rp.with_name('evaluation.json')
        if companion.is_file():
            refdoc=json.loads(companion.read_text(encoding='utf-8'))
            if refdoc.get('scores_sha256')!=e.ds.sha(rp) or refdoc.get('model_sha256')!=e.ds.sha(model/'model.json'):raise ValueError('Reference report hash or model mismatch')
            if refdoc.get('split')!='validation':raise ValueError('Use validation scores, not held-out testing for diagnostics')
        with Path(reference).open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if not {'sha256','dl_score','cell_id','orientation'}<=r.keys():raise ValueError('Choose PatchCore scores.csv')
                if r['sha256'] in refs:raise ValueError('Duplicate reference hash')
                refs[r['sha256']]=r
    ids={x.upper() for x in cell_ids.replace(',',' ').replace(';',' ').split()}
    files=[]
    for p in e.ds.source_files(folder):
        if ids:
            try: cell=parse_filename(p)['cell_id'].upper()
            except ValueError: continue
            if cell not in ids:continue
        files.append(p)
    if not files:raise ValueError('No matching images')
    if len(files)>200:raise ValueError('Diagnostic run limited to 200 images. Select a subset using Cell IDs.')
    out.mkdir(parents=True,exist_ok=False);summary=[]; errors=0
    for i,path in enumerate(files):
        if stop():raise InterruptedError('Cancelled; completed image reports retained')
        e.guard();progress(f'Diagnostics {i+1}/{len(files)} · {path.name}')
        try:
            if path.resolve().parent!=folder:raise ValueError('Source escapes selected folder')
            gray,digest=load_source(path);meta=parse_filename(path);orientation=meta['filename_orientation'];cell=meta['cell_id'].upper()
            # Preserve raw scores at native feature-grid coordinates. Display uses fixed 0..2 scale.
            h,w=gray.shape;scale=min(1.,1600/max(h,w));dw,dh=max(1,round(w*scale)),max(1,round(h*scale));heat=np.zeros((dh,dw),np.float32);covered=np.zeros((dh,dw),np.uint8)
            roi=defaultdict(list);detail=[];coverage={};pending=[];pixels=0
            available=e.psutil.virtual_memory().available;batch=min(opt['batch'],1 if available<2*2**30 else 2 if available<4*2**30 else opt['batch']);budget=hp.batch_budget(ext.device,torch)
            def flush():
                for p,(v,valid,H,W) in zip(pending,ext.spatial(pending)):
                    if stop():raise InterruptedError('Cancelled')
                    d=e.nearest(v,banks[orientation+'_'+p.group]);roi[p.group].append(d)
                    grid=np.zeros(valid.shape,np.float32);grid[valid]=d
                    yy,xx=np.unravel_index(int(grid.argmax()),grid.shape)
                    detail.append(dict(group=p.group,x=p.x,y=p.y,width=p.width,height=p.height,grid_row=int(yy),grid_col=int(xx),grid_height=int(grid.shape[0]),grid_width=int(grid.shape[1]),max_score=float(d.max()),feature_count=len(d)))
                    # Nearest grid-cell display avoids invented smooth detail; mask clips to ROI.
                    tile=cv2.resize(grid,(W,H),interpolation=cv2.INTER_NEAREST)[:p.height,:p.width]
                    x0,y0=round(p.x*scale),round(p.y*scale);x1,y1=min(dw,round((p.x+p.width)*scale)),min(dh,round((p.y+p.height)*scale))
                    if x1<=x0 or y1<=y0:continue
                    tile=cv2.resize(tile,(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST);mask=cv2.resize(p.mask,(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)>0
                    dest=heat[y0:y1,x0:x1];np.maximum(dest,np.where(mask,tile,0),out=dest);covered[y0:y1,x0:x1]|=mask.astype(np.uint8)
                pending.clear()
            for p in extract_loaded(path,gray,digest,doc['config'],settings=settings,coverage=coverage,cancel=stop):
                if p.orientation!=orientation:raise ValueError('Orientation mismatch')
                size=((p.height+31)//32*32)*((p.width+31)//32*32)
                if pending and (pixels+size>budget or len(pending)>=batch):flush();pixels=0
                pending.append(p);pixels+=size
            if stop():raise InterruptedError('Cancelled')
            if pending:flush()
            if set(coverage)!=set(settings.groups) or any(a<=0 or a!=b for a,b,_ in coverage.values()):raise ValueError('Incomplete ROI coverage')
            stats={}
            for g,parts in roi.items():
                d=np.concatenate(parts);k=max(1,math.ceil(len(d)*.01));stats[g]=dict(max=float(d.max()),top1pct_mean=float(np.partition(d,len(d)-k)[-k:].mean()),p99=float(np.quantile(d,.99)),mean=float(d.mean()),feature_count=len(d))
            worst=max(stats,key=lambda g:stats[g]['max']);score=stats[worst]['max'];ref=refs.get(digest);match=bool(ref and ref['cell_id'].upper()==cell and ref['orientation']==orientation)
            base=cv2.cvtColor(cv2.resize(gray,(dw,dh),interpolation=cv2.INTER_AREA),cv2.COLOR_GRAY2BGR);color=cv2.applyColorMap(np.clip(heat/2*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO);overlay=base.copy();mask=covered>0;overlay[mask]=cv2.addWeighted(base,.45,color,.55,0)[mask]
            # Single combined image, no copies of native originals; fixed legend in footer.
            roi_panel=base.copy()
            contours,_=cv2.findContours(covered,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);cv2.drawContours(roi_panel,contours,-1,(255,210,70),1)
            hot=max(detail,key=lambda x:x['max_score']);hx=round((hot['x']+(hot['grid_col']+.5)*8)*scale);hy=round((hot['y']+(hot['grid_row']+.5)*8)*scale)
            cv2.drawMarker(overlay,(hx,hy),(255,255,255),cv2.MARKER_CROSS,14,1)
            panel=np.concatenate([base,roi_panel,overlay],axis=1);
            for j,label in enumerate(('ORIGINAL','ROI COVERAGE','DL HEATMAP')):cv2.putText(panel,label,(j*dw+8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            footer=np.zeros((80,panel.shape[1],3),np.uint8)
            cv2.putText(footer,f'{orientation} | MAX {score:.6f} | {worst} | grid-cell overlay (not pixel segmentation)',(8,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(230,230,230),1,cv2.LINE_AA)
            bar=cv2.applyColorMap(np.linspace(0,255,256,dtype=np.uint8)[None,:],cv2.COLORMAP_TURBO);footer[38:52,10:266]=np.repeat(bar,14,axis=0);cv2.putText(footer,'0                 1                 2',(10,70),cv2.FONT_HERSHEY_SIMPLEX,.45,(230,230,230),1)
            name=f'{i+1:03d}_{cell}_{orientation}';write_image(out/(name+'.png'),np.concatenate([panel,footer],axis=0))
            # Optional display only: contrast stretch of covered raw distances. No score changes.
            lo,hi=map(float,np.percentile(heat[mask],[5,99]));hi=max(hi,lo+1e-6)
            adaptive=base.copy();ac=cv2.applyColorMap(np.clip((heat-lo)/(hi-lo)*255,0,255).astype(np.uint8),cv2.COLORMAP_TURBO);adaptive[mask]=cv2.addWeighted(base,.45,ac,.55,0)[mask];cv2.drawMarker(adaptive,(hx,hy),(255,255,255),cv2.MARKER_CROSS,14,1)
            cv2.putText(adaptive,'DL HEATMAP - ADAPTIVE',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            ap=panel.copy();ap[:,2*dw:]=adaptive;af=footer.copy();af[54:]=0;cv2.putText(af,f'{lo:.4f}             {hi:.4f}  (P5-P99 display only)',(10,70),cv2.FONT_HERSHEY_SIMPLEX,.45,(230,230,230),1)
            write_image(out/(name+'_adaptive.png'),np.concatenate([ap,af],axis=0))
            rec=dict(path=str(path),cell_id=cell,orientation=orientation,sha256=digest,score=score,worst_roi=worst,actual=ref.get('actual','') if match else '',reference_score=float(ref['dl_score']) if match else None,reference_delta=score-float(ref['dl_score']) if match else None,roi_scores=stats,patches=detail,overlay=name+'.png',adaptive_overlay=name+'_adaptive.png',adaptive_scale=[lo,hi],native_width=w,native_height=h,hotspot_native=[hx/scale,hy/scale],display_scale=scale,score_scale=[0,2],production_ready=False)
            e.ds.atomic(out/(name+'.json'),rec);summary.append({k:v for k,v in rec.items() if k not in ('roi_scores','patches')});summary[-1]['detail']=name+'.json'
        except InterruptedError:raise
        except Exception as exc:errors+=1;summary.append(dict(path=str(path),error=str(exc)))
    fields=['path','cell_id','orientation','sha256','actual','score','worst_roi','reference_score','reference_delta','overlay','detail','error']
    with (out/'diagnostics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(summary)
    with (out/'roi_scores.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['cell_id','orientation','sha256','actual','roi','max','top1pct_mean','p99','mean','feature_count']);writer.writeheader()
        for r in summary:
            if not r.get('detail'):continue
            d=json.loads((out/r['detail']).read_text(encoding='utf-8'))
            for g,values in d['roi_scores'].items():writer.writerow(dict(cell_id=d['cell_id'],orientation=d['orientation'],sha256=d['sha256'],actual=d['actual'],roi=g,**values))
    report=dict(status='failed' if errors==len(files) else 'partial' if errors else 'complete',images=len(files),errors=errors,reference_matched=sum(r.get('reference_score') is not None for r in summary),elapsed_seconds=time.monotonic()-start,model_sha256=e.ds.sha(model/'model.json'),production_ready=False,note='Read-only v1 MAX score; top1pct/p99/mean are diagnostic only. Fixed raw L2 scale 0–2. Overlap uses max; feature grid localization is approximate.')
    e.ds.atomic(out/'diagnostics.json',report);return report
