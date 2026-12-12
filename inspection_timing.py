"""Report-only elapsed timing; no model or classification changes."""
import csv, json, os, time
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile


def now():
    return datetime.now().astimezone().isoformat(timespec='milliseconds')


def read(folder):
    try:
        data=json.loads((Path(folder)/'inspection_summary.json').read_text(encoding='utf-8'))
        return data if data.get('schema')==1 else None
    except (OSError, ValueError, AttributeError):
        return None


def atomic(path, writer, encoding='utf-8'):
    path=Path(path)
    with NamedTemporaryFile(mode='w',encoding=encoding,newline='',dir=path.parent,delete=False) as fh:
        tmp=Path(fh.name)
        try:
            writer(fh);fh.flush();os.fsync(fh.fileno())
        except BaseException:
            fh.close();tmp.unlink(missing_ok=True);raise
    try:os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)


def write(folder, data, stem='inspection_summary'):
    folder=Path(folder)
    atomic(folder/(stem+'.json'),lambda f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False))
    flat={k:v for k,v in data.items() if not isinstance(v,(dict,list))}
    atomic(folder/(stem+'.csv'),lambda f:(lambda w:(w.writeheader(),w.writerow(flat)))(csv.DictWriter(f,fieldnames=list(flat))),encoding='utf-8-sig')


class Timer:
    def __init__(self, operation, previous=None, resume=False):
        self.operation=operation;self.started=now();self.start=time.perf_counter()
        self.previous=previous if resume else None;self.resume=resume

    def finish(self, status, requested, rows=None, **context):
        elapsed=max(0.,time.perf_counter()-self.start)
        prev=self.previous or {}; segments=list(prev.get('segments',[]))
        segments.append(dict(started_at=self.started,finished_at=now(),elapsed_seconds=round(elapsed,6),status=status))
        known=not self.resume or bool(prev.get('timing_complete',False))
        # A resume after an unrecorded crash may have an unmeasured interval.
        # Only recorded, normally finished attempts are summed.
        total=sum(s['elapsed_seconds'] for s in segments)
        count=len(rows) if rows is not None else None
        complete=status=='complete' and count is not None and known
        return dict(schema=1,operation=self.operation,status=status,started_at=segments[0]['started_at'],finished_at=segments[-1]['finished_at'],elapsed_seconds=round(total,6),last_attempt_seconds=round(elapsed,6),timing_complete=known,requested_images=requested,processed_images=count,failed_images=sum(bool(r.get('error')) for r in rows) if rows is not None else None,images_per_second=round(count/total,6) if complete and total>0 else None,average_ms_per_image=round(1000*total/count,6) if complete and count else None,attempts=len(segments),segments=segments,**context)


def duration(seconds):
    seconds=max(0,round(seconds));h,rem=divmod(seconds,3600);m,s=divmod(rem,60)
    return f'{h:02d}:{m:02d}:{s:02d}'
