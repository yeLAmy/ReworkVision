"""Phase 2.14.4 validation-only experiments using immutable background model."""
from bg_benchmark import *
from spatial_scoring import EXTRA, spatial_stats
import cv2
BASE_METHODS=METHODS
METHODS=BASE_METHODS+EXTRA
DIAGNOSTIC_IDS=set("F69PN06FM5 F69PN06FM7 B69PN0B4I7 F69PN06FLV F69PN06FME F69NN05A85 E6A6N09DTY B68WN098SH C6BJN054PX D6BIN05FNU C6BIN07CM2 C6BIN0BFH9 A6BIN04J3O E6BIN0AGFT".split())

def save_map(gray,maps,path):
    # Native coordinate bins, max across ROIs for display only. Fixed 0..1 distance color scale.
    h,w=gray.shape;canvas=np.zeros(((h+7)//8,(w+7)//8),np.float32);valid=np.zeros(canvas.shape,bool)
    for grid,mask,x,y in maps.values():
        dst=canvas[y:y+grid.shape[0],x:x+grid.shape[1]];np.maximum(dst,grid,out=dst);valid[y:y+grid.shape[0],x:x+grid.shape[1]]|=mask
    heat=cv2.applyColorMap(np.uint8(np.clip(canvas,0,1)*255),cv2.COLORMAP_TURBO);heat=np.repeat(np.repeat(heat,8,axis=0),8,axis=1)[:h,:w];mask=np.repeat(np.repeat(valid,8,axis=0),8,axis=1)[:h,:w]
    original=cv2.cvtColor(gray,cv2.COLOR_GRAY2BGR);overlay=original.copy();overlay[mask]=cv2.addWeighted(original,.45,heat,.55,0)[mask];pair=np.hstack([original,overlay]);ok,buf=cv2.imencode('.png',pair);
    if not ok:raise ValueError('Heatmap encoding failed')
    path.write_bytes(buf.tobytes())

def measure(row,audit,ext,banks,opt,stop,heatmap=None,profile=None):
    t0=time.perf_counter();spatial=defaultdict(list);groups=defaultdict(list);hot={};counts=Counter();ext.pending.clear()
    for g,v in e.batches(row,audit,ext,opt['batch'],stop):
        p,valid,H,W=ext.pending.popleft()
        if p.group!=g:raise ValueError('Spatial tracking mismatch')
        t=time.perf_counter();d=e.nearest(v,banks[row['orientation']+'_'+g]);profile['nearest_seconds']+=time.perf_counter()-t;groups[g].append(d)
        ys,xs=np.nonzero(valid);idx=int(d.argmax());rr,cc=int(ys[idx]),int(xs[idx]);gh,gw=valid.shape
        edge=(ys==0)|(ys==gh-1)|(xs==0)|(xs==gw-1)
        counts[g]+=int(edge.sum())
        xx=np.minimum(p.x+p.width-1,p.x+(xs+.5)*W/gw);yy=np.minimum(p.y+p.height-1,p.y+(ys+.5)*H/gh)
        spatial[g].append((d,xx,yy,edge))
        item=dict(roi=g,patch_x=p.x,patch_y=p.y,patch_width=p.width,patch_height=p.height,grid_row=rr,grid_col=cc,grid_height=gh,grid_width=gw,hotspot_x=min(p.x+p.width-1,p.x+(cc+.5)*W/gw),hotspot_y=min(p.y+p.height-1,p.y+(rr+.5)*H/gh),grid_border=bool(edge[idx]),padding_present=bool(H!=p.height or W!=p.width),max=float(d[idx]))
        if g not in hot or item['max']>hot[g]['max']:hot[g]=item
    if ext.pending:raise ValueError('Unconsumed spatial tracking')
    profile['extract_nearest_tracking_seconds']+=time.perf_counter()-t0
    t1=time.perf_counter();result={};maps={}
    for g,parts in groups.items():
        d=np.concatenate(parts);extra,maps[g]=spatial_stats(spatial[g]);result[g]=dict(stats(d),**extra,feature_count=len(d),border_feature_count=counts[g],**{k:v for k,v in hot[g].items() if k!='max'})
    # Approximate nominal body from the same fitted side ROI centre lines.
    # This is a localization proxy only: outside may be a protruding defect.
    gray,digest=e.load_source(row['path'])
    if digest!=row['sha256']:raise ValueError('Source changed during localization')
    _,end,rois,_,_=locate_with_method(gray,row['orientation'])
    def center_at(poly,y):
        a=(poly[0]+poly[1])/2.;b=(poly[2]+poly[3])/2.
        return float(a[0]+(b[0]-a[0])*(y-a[1])/max(1.,b[1]-a[1]))
    for v in result.values():
        x,y=v['hotspot_x'],v['hotspot_y'];left=center_at(rois['left'],y);right=center_at(rois['right'],y)
        signed=min(x-left,right-x,y-end if row['orientation']=='TOP' else end-y)
        v['nominal_body_distance_px']=float(signed);v['nominal_zone']='outside' if signed< -8 else 'inside' if signed>8 else 'edge_band'
    for g,v in result.items():v['roi_mixed']=v['top5pct_mean'] if g in ('left','right') else v['p99']
    if heatmap is not None:save_map(gray,maps,heatmap)
    profile['aggregation_localization_export_seconds']+=time.perf_counter()-t1
    return result

def benchmark(manifest,model,output,opt,progress,stop,reference='',normal_folder='',baseline_benchmark=''):
    start=time.monotonic();profile=Counter();opt=e.checked_settings(opt);manifest=Path(manifest).resolve(strict=True);model=Path(model).resolve(strict=True);out=Path(output).resolve()
    audit,mid=e.check_manifest(manifest,progress,stop);doc,banks,original=e.load_model(model,opt);ext=TrackingExtractor(original);mh=e.ds.sha(model/'model.json')
    if doc['preprocessing']['preset']!='BG-03':raise ValueError('Phase 2.14.4 requires the BG-03 model')
    if doc['config']!=audit['config'] or doc['settings']!=audit['settings']:raise ValueError('ROI/patch settings mismatch')
    rows=e.get_rows(manifest,'validation');allrows=list(e.pv.records(manifest/'sources.jsonl'))
    if set(r['label'] for r in rows)!={'OK','NG'} or len({r['sha256'] for r in rows})!=len(rows):raise ValueError('Validation requires unique hashes and both labels')
    if any({r['label'] for r in rows if r['orientation']==o}!={'OK','NG'} for o in ('TOP','BOTTOM')):raise ValueError('Background benchmark requires OK and NG for each orientation')
    if {r['cell_id'] for r in rows}&set(doc['training_cells']) or {r['sha256'] for r in rows}&set(doc['training_hashes']):raise ValueError('Validation overlaps training')
    roots=[Path(p).resolve() for p in audit['folders'].values()]+[model,manifest]
    if normal_folder:roots.append(Path(normal_folder).resolve(strict=True))
    if any(out.is_relative_to(p) for p in roots):raise ValueError('Output must be separate from input folders')
    if not baseline_benchmark:raise ValueError('Previous same-model BG benchmark required')
    previous_report=json.loads((Path(baseline_benchmark)/'benchmark.json').read_text(encoding='utf-8'))
    if previous_report.get('model_sha256')!=mh:raise ValueError('Choose benchmark from the same BG model')
    comparison=baseline_rows(baseline_benchmark,rows)
    refs,ids,state=reference_data(reference,mh);out.mkdir(parents=True,exist_ok=False);(out/'diagnostic_heatmaps').mkdir()
    # Optional independent normal-only calibration: no IDs/hashes from any audited split.
    cal=defaultdict(list);calrows=[]
    if normal_folder:
        root=Path(normal_folder).resolve(strict=True);blocked_cells={r['cell_id'] for r in allrows}|set(doc['training_cells']);blocked_hashes={r['sha256'] for r in allrows}|set(doc['training_hashes']);seen=set();seen_views=set()
        files=e.ds.source_files(root)
        for p in files:
            if stop():raise InterruptedError('Cancelled')
            if p.resolve().parent!=root:raise ValueError('Calibration path escapes folder')
            meta=parse_filename(p);cell=meta['cell_id'].upper();ori=meta['filename_orientation'];h=e.ds.sha(p)
            if cell in blocked_cells or h in blocked_hashes or h in seen or (cell,ori) in seen_views:raise ValueError('Calibration overlap or repeated cell view: '+cell)
            seen.add(h);seen_views.add((cell,ori));calrows.append(dict(path=str(p),cell_id=cell,orientation=ori,sha256=h,label='OK'))
        n=Counter(r['orientation'] for r in calrows)
        if min(n['TOP'],n['BOTTOM'])<30:raise ValueError('Independent normal calibration needs at least 30 distinct cell views per orientation')
        for i,r in enumerate(calrows):
            e.guard();progress(f'Normal calibration {i+1}/{len(calrows)}');s=measure(r,audit,ext,banks,opt,stop,profile=profile)
            for g,v in s.items():
                for k in METHODS:cal[(r['orientation'],g,k)].append(v[k])
        e.ds.atomic(out/'normal_calibration.json',dict(rows=calrows,distribution={'|'.join(k):sorted(v) for k,v in cal.items()},method='empirical CDF, right-inclusive with smoothing; independent user-confirmed OK folder'))
    methods=list(METHODS)+(['norm_'+k for k in METHODS] if cal else []);results=[];roirows=[];peak=e.psutil.Process().memory_info().rss
    for i,r in enumerate(rows):
        if stop():raise InterruptedError('Cancelled; partial CSV retained; rerun to complete')
        e.guard();s=measure(r,audit,ext,banks,opt,stop,heatmap=(out/'diagnostic_heatmaps'/f"{r['cell_id']}_{r['orientation']}_{r['sha256'][:12]}.png") if r['cell_id'] in DIAGNOSTIC_IDS else None,profile=profile);peak=max(peak,e.psutil.Process().memory_info().rss)
        rec={k:r[k] for k in ('path','cell_id','orientation','sha256')};rec['actual']=r['label']
        for k in METHODS:
            g=max(s,key=lambda g:s[g][k]);rec[k]=s[g][k];rec[k+'_roi']=g
            if cal:
                norm={g:(1+int(np.searchsorted(sorted(cal[(r['orientation'],g,k)]),v[k],side='right')))/(len(cal[(r['orientation'],g,k)])+1) for g,v in s.items()};g=max(norm,key=norm.get);rec['norm_'+k]=norm[g];rec['norm_'+k+'_roi']=g
        hot=s[rec['max_roi']];rec.update(hotspot_x=hot['hotspot_x'],hotspot_y=hot['hotspot_y'],grid_border=hot['grid_border'],padding_present=hot['padding_present'],nominal_zone=hot['nominal_zone'],nominal_body_distance_px=hot['nominal_body_distance_px'],**compare_ref(r,rec['max'],refs,ids,state));results.append(rec)
        for g,v in s.items():roirows.append(dict(sha256=r['sha256'],cell_id=r['cell_id'],orientation=r['orientation'],actual=r['label'],**v))
        if (i+1)%10==0 or i+1==len(rows):write_csv(out/'scores.partial.csv',results);write_csv(out/'roi_scores.partial.csv',roirows)
        progress(f'Benchmark validation {i+1}/{len(rows)}')
    if e.manifest_id(manifest)!=mid or e.ds.sha(model/'model.json')!=mh or e.ds.sha(model/'banks.npz')!=doc['bank_sha256'] or e.ds.sha(model/'resnet18.pth')!=doc['weight_sha256']:raise ValueError('Manifest/model changed during benchmark')
    metrics,sweep=summarize(results,methods);write_csv(out/'benchmark_scores.csv',results);write_csv(out/'roi_scores.csv',roirows);write_csv(out/'benchmark_metrics.csv',metrics);write_csv(out/'threshold_sweep.csv',sweep)
    for name in ('scores.partial.csv','roi_scores.partial.csv'):(out/name).unlink(missing_ok=True)
    report=dict(preprocessing=doc['preprocessing'],status='complete',split='validation',images=len(results),ok=sum(r['actual']=='OK' for r in results),ng=sum(r['actual']=='NG' for r in results),model_sha256=mh,manifest=mid,elapsed_seconds=time.monotonic()-start,peak_sampled_rss_mib=peak/2**20,reference_status=dict(Counter(r['reference_status'] for r in results)),reference_tolerance=TOL,normal_calibration_images=len(calrows),grid_border_max_count=sum(r['grid_border'] for r in results),nominal_zone_counts=dict(Counter(r['nominal_zone'] for r in results)),metrics=metrics,production_ready=False,note='Exploratory validation only. Flagged means Review or NG, not a reject. Grid border and nominal body zone (8 px tolerance) are proxies, not proof of padding/background causation; outside may include real protrusions. Scores use max across ROI statistics; overlapping features may be repeated. No threshold freeze or recipe change.')
    best={o:max((m for m in metrics if m['scope']==o),key=lambda m:(m['ok_accepted'],m['auc'])) for o in ('TOP','BOTTOM')};accepted=sum(m['ok_accepted'] for m in best.values());report['orientation_exploration']=dict(methods=best,ok_accepted=accepted,ok_acceptance=accepted/report['ok'],flagged_images=len(results)-accepted,underkill=0,note='Selected on same validation; not independent evidence or frozen thresholds');
    if comparison:
        previous,meta=comparison;lookup={(m['scope'],m['method']):m for m in previous};delta=[]
        for m in metrics:
            old=lookup.get((m['scope'],m['method']))
            if old:delta.append(dict(scope=m['scope'],method=m['method'],old_auc=old['auc'],new_auc=m['auc'],delta_auc=m['auc']-old['auc'],old_ok_accepted=old['ok_accepted'],new_ok_accepted=m['ok_accepted'],delta_ok_accepted=m['ok_accepted']-old['ok_accepted'],old_flagged=old['flagged_images'],new_flagged=m['flagged_images']))
        write_csv(out/'baseline_comparison.csv',delta);report['baseline_comparison']=meta
    report['spatial_experiment']=dict(grid_stride_px=8,border_weight=.75,cluster_cutoff=.55,cluster_min_bins=3,local_min_support=3,roi_mixed='side top5 / end and corner p99',profile_seconds=dict(profile),diagnostic_heatmaps=len(list((out/'diagnostic_heatmaps').glob('*.png'))),note='Approximate spatial binning; not exact pixel segmentation. All six ROIs retained. Scores experimental. Nearest time is a subset of extract_nearest_tracking time; profile includes optional calibration and heatmap export.')
    if baseline_benchmark:
        root=Path(baseline_benchmark);old_report=json.loads((root/'benchmark.json').read_text(encoding='utf-8'))
        if old_report['model_sha256']==mh:
            with (root/'benchmark_scores.csv').open(encoding='utf-8-sig',newline='') as f:old={r['sha256']:r for r in csv.DictReader(f)}
            delta=max(abs(r[k]-float(old[r['sha256']][k])) for r in results for k in BASE_METHODS)
            report['control_reproduction']=dict(max_abs_delta=delta,passed=delta<=TOL,compared_images=len(results),compared_methods=len(BASE_METHODS))
            if delta>TOL:raise ValueError('Same-model control score reproduction failed')
    e.ds.atomic(out/'benchmark.json',report);return {k:v for k,v in report.items() if k!='metrics'}
