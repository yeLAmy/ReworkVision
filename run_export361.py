from compact_inspection import disk_check, RESERVE, write_image, write_csv, source_bytes, render
from pathlib import Path
from tempfile import mkdtemp
import cv2, shutil
def export_images(folder,rows,geometry,categories,original,overlay,fmt,progress=None,reserve=RESERVE,split_orientation=False,within_run=False,merge=False):
    folder=Path(folder); disk_check(folder,reserve=reserve)
    run=folder if within_run else Path(mkdtemp(prefix='export_',dir=folder)); report=[]
    chosen=[r for r in rows if r['category'] in categories]
    for i,r in enumerate(chosen,1):
        from export_layout363 import destination
        n=r['filename']; src=Path(r['source_path']); view=r.get('orientation') or r.get('filename_orientation') or 'UNKNOWN'; dest=destination(run,r['category'],view,merge,split_orientation); dest.mkdir(parents=True,exist_ok=True)
        entry=dict(filename=n,category=r['category'],original='',overlay='',error='')
        try:
            # Never export a different source under an old inspection result.
            raw=source_bytes(src,r)
            if original:
                disk_check(run,len(raw),reserve); target=dest/n
                if not target.exists():write_image(target,raw)
                elif target.read_bytes()!=raw:raise ValueError('Existing export differs')
                entry['original']=str(target.relative_to(run))
            if overlay:
                img=render(src,r,geometry.get(n)); ext='.jpg' if fmt=='jpg' else '.png'
                ok,encoded=cv2.imencode(ext,img,[cv2.IMWRITE_JPEG_QUALITY,90] if fmt=='jpg' else [cv2.IMWRITE_PNG_COMPRESSION,3])
                if not ok:raise ValueError('Overlay encoding failed')
                disk_check(run,encoded.nbytes,reserve); target=dest/(n+'.inspection'+ext)
                if not target.exists():write_image(target,encoded.tobytes())
                elif target.read_bytes()!=encoded.tobytes():raise ValueError('Existing overlay differs')
                entry['overlay']=str(target.relative_to(run))
        except Exception as e:entry['error']=str(e)
        report.append(entry)
        if progress and (i%20==0 or i==len(chosen)):progress(i,len(chosen),'Exporting selected results')
        # Stop on low disk space, but record remaining files as not exported.
        if shutil.disk_usage(run).free<reserve:
            report.extend(dict(filename=x['filename'],category=x['category'],original='',overlay='',error='Not exported: disk safety reserve') for x in chosen[i:]); break
    write_csv(run/'export.csv',report,['filename','category','original','overlay','error'])
    return str(run),len(report),sum(bool(r['error']) for r in report)
