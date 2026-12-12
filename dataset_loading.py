"""Cancellable direct-folder enumeration and metadata preparation (no GUI calls)."""
import os
from pathlib import Path
from locate import parse_filename

def prepare(folder, progress=lambda *a:None, cancelled=lambda:False):
    def check():
        if cancelled():raise InterruptedError('Dataset load cancelled')
    paths=[]; scanned=0
    progress('Scanning image files',0,0)
    with os.scandir(folder) as entries:
        for e in entries:
            check();scanned+=1
            name=e.name.lower()
            if name.endswith(('.jpg','.jpeg','.png','.bmp')) and not name.endswith(('.roi.png','.heatmap.png')) and e.is_file():paths.append(Path(e.path))
            if scanned%128==0:progress('Scanning image files',len(paths),0)
    check();paths.sort();total=len(paths);files={};metadata={};rows=[]
    progress('Parsing image metadata',0,total)
    for i,f in enumerate(paths,1):
        check();name=f.name;files[name]=f
        try:m=parse_filename(f)
        except ValueError:m={}
        metadata[name]=m
        rows.append((name,[str(v) for v in [m.get('cell_id',name),m.get('filename_orientation','UNKNOWN'),'Pending','—','','default',m.get('captured_at',''),'','—','—','—','—','—','—','—','—',name]],{}))
        if i%128==0:progress('Parsing image metadata',i,total)
    check();progress('Preparing inspection table',total,total)
    return files,metadata,rows
