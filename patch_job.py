"""Single bounded preview task. No Qt objects touched by worker."""
import threading
import queue
import time
import traceback
from roi_patches import extract

class PreviewJob:
    def __init__(self, args):
        self.results=queue.Queue(maxsize=1)
        self.cancelled=threading.Event()
        self.started=time.monotonic()
        self.thread=threading.Thread(target=self._run,args=(args,),daemon=True)
    def start(self): self.thread.start()
    def cancel(self): self.cancelled.set()
    def _run(self,args):
        try:
            items=[]; used=0
            for p in extract(*args):
                if self.cancelled.is_set(): break
                used+=p.image.nbytes+p.mask.nbytes
                if used>64*1024**2 or len(items)>=2048:
                    raise ValueError('Preview limit reached. Increase tile size or reduce overlap.')
                items.append(p)
            result=('cancelled',None) if self.cancelled.is_set() else ('ok',items)
        except Exception as exc:
            result=('error',f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}')
        self.results.put_nowait(result)
    def poll(self):
        try: return self.results.get_nowait()
        except queue.Empty: return None

class SourceJob(PreviewJob):
    """Decode original off GUI thread; retain grayscale pixels for reuse."""
    def __init__(self,path):
        self.stage='Reading / decoding source';super().__init__((path,))
    def _run(self,args):
        from roi_patches import load_source
        try:
            result=('ok',load_source(*args))
            if self.cancelled.is_set():result=('cancelled',None)
        except Exception as exc:result=('error',f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}')
        self.results.put_nowait(result)

class LoadedPreviewJob(PreviewJob):
    def __init__(self,args,settings=None):
        self.stage='Locating cell / ROI';self.settings=settings;self.coverage={};super().__init__(args)
    def _run(self,args):
        from roi_patches import extract_loaded
        try:
            items=[];used=0
            for p in extract_loaded(*args,progress=lambda s:setattr(self,'stage',s),cancel=self.cancelled.is_set,settings=self.settings,coverage=self.coverage):
                if self.cancelled.is_set():break
                used+=p.image.nbytes+p.mask.nbytes
                if used>64*1024**2 or len(items)>=2048:raise ValueError('Preview limit reached. Increase tile size or reduce overlap.')
                items.append(p)
            result=('cancelled',None) if self.cancelled.is_set() else ('ok',items)
        except Exception as exc:result=('error',f'{type(exc).__name__}: {exc}\n{traceback.format_exc()}')
        self.results.put_nowait(result)
