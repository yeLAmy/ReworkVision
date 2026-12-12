"""Local hardware policy, independent of model/recipe. All sizes in bytes."""
import os,platform,shutil,subprocess,math
from pathlib import Path
import psutil
GIB=1024**3
PROFILES=('Conservative','Balanced','Performance')
def memory():
    m=psutil.virtual_memory();commit_headroom=None;commit_limit=None;commit_used=None
    if os.name=='nt':
        try:
            import ctypes
            from ctypes import wintypes
            class PI(ctypes.Structure):
                _fields_=[('cb',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in ('CommitTotal','CommitLimit','CommitPeak','PhysicalTotal','PhysicalAvailable','SystemCache','KernelTotal','KernelPaged','KernelNonpaged','PageSize')]+[(n,wintypes.DWORD) for n in ('HandleCount','ProcessCount','ThreadCount')]
            p=PI();p.cb=ctypes.sizeof(p)
            if ctypes.windll.psapi.GetPerformanceInfo(ctypes.byref(p),p.cb):
                commit_limit=p.CommitLimit*p.PageSize;commit_used=p.CommitTotal*p.PageSize;commit_headroom=max(0,commit_limit-commit_used)
        except Exception:pass
    return dict(ram_total=m.total,ram_available=m.available,commit_headroom=commit_headroom,commit_limit=commit_limit,commit_used=commit_used)

def detect(path=None,gpu=False):
    logical=psutil.cpu_count() or os.cpu_count() or 1
    try:logical=min(logical,len(psutil.Process().cpu_affinity()))
    except (AttributeError,OSError,NotImplementedError,psutil.Error):pass
    physical=min(logical,psutil.cpu_count(logical=False) or max(1,logical//2))
    mem=memory()
    cpu=platform.processor() or platform.machine()
    if os.name=='nt':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:cpu=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
        except OSError:pass
    p=Path(path or Path.home())
    while not p.exists() and p!=p.parent:p=p.parent
    try:disk=shutil.disk_usage(p).free
    except OSError:disk=None
    cards=[]
    if gpu:
        try:
            r=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=4,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),check=True)
            for line in r.stdout.splitlines():
                name,total,free=line.rsplit(',',2);cards.append(dict(name=name.strip(),total=int(total)*2**20,available=int(free)*2**20))
        except (OSError,ValueError,subprocess.SubprocessError):pass
    return dict(cpu=cpu,physical=physical,logical=logical,disk_free=disk,gpus=cards,**mem)
def limits(h):
    total=h['ram_total']/GIB
    return max(1,h['logical']), (8 if total<12 else 16 if total<24 else 32 if total<48 else 64 if total<96 else 128)
def recommend(h,profile='Balanced',device='cpu'):
    tmax,bmax=limits(h);p=h['physical'];total=h['ram_total']/GIB;available=h['ram_available']/GIB;commit=h.get('commit_headroom');room=min(available,commit/GIB if commit is not None else available)
    if total<24:threads=min(p,4);batch=4
    elif total<48:threads=min(p,8);batch=16
    else:threads=p;batch=32
    if profile=='Conservative':threads=max(1,threads//2);batch=max(1,batch//2)
    elif profile=='Performance':threads=min(tmax,max(threads,int(p*1.5)));batch*=2
    if device in ('auto','cuda') and h.get('gpus'):
        card=h['gpus'][0];free=card['available']/GIB;total_vram=card['total']/GIB
        threads=min(threads,8);bmax=min(bmax,8 if total_vram<4 else 32 if total_vram<8 else 64 if total_vram<16 else 128)
        batch=min(batch,2 if free<1 else 4 if free<2 else 8 if free<4 else 16 if free<6 else 32 if free<10 else bmax)
    if room<2:batch=1
    elif room<4:batch=min(batch,2)
    elif room<8:batch=min(batch,4)
    elif room<16:batch=min(batch,16)
    return dict(threads=max(1,min(threads,tmax)),batch=max(1,min(batch,bmax)),thread_max=tmax,batch_max=bmax,headroom_gib=round(room,2))
def runtime_limits(threads,batch):
    t,b=limits(detect());return 1<=threads<=t and 1<=batch<=b

def batch_budget(device='cpu',torch=None):
    # Keep the old 1 Mi-pixel cap on low-memory hosts; scale with available memory.
    h=memory();room=min(h['ram_available'],h['commit_headroom'] if h['commit_headroom'] is not None else h['ram_available'])
    budget=1024*1024 * (1 if room<8*GIB else 2 if room<16*GIB else 4 if room<32*GIB else 8)
    if device=='cuda' and torch is not None:
        free,_=torch.cuda.mem_get_info();budget=min(budget,1024*1024*(1 if free<2*GIB else 2 if free<4*GIB else 4 if free<8*GIB else 8))
    return budget
def memory_guard():
    h=memory();room=min(h['ram_available'],h['commit_headroom'] if h['commit_headroom'] is not None else h['ram_available'])
    if room<768*2**20:raise MemoryError('System RAM or Windows commit headroom below 768 MiB; stop and resume after freeing memory')
def safe_forward(fn,patches,torch,device):
    """Only retry genuine memory failures, preserve ordering and never drop a patch."""
    memory_guard();h=memory();room=min(h['ram_available'],h['commit_headroom'] if h['commit_headroom'] is not None else h['ram_available']);cap=1 if room<2*GIB else 2 if room<4*GIB else len(patches)
    if device=='cuda':
        free,_=torch.cuda.mem_get_info();cap=min(cap,1 if free<512*2**20 else 4 if free<2*GIB else 16 if free<4*GIB else cap)
    if len(patches)>cap:return [v for i in range(0,len(patches),cap) for v in safe_forward(fn,patches[i:i+cap],torch,device)]
    try:return fn(patches)
    except (MemoryError,RuntimeError) as ex:
        if not isinstance(ex,MemoryError) and not any(s in str(ex).lower() for s in ('out of memory','not enough memory','cannot allocate memory','defaultcpuallocator','allocation failed')):raise
        if len(patches)<=1:raise
    if device=='cuda':torch.cuda.empty_cache()
    half=len(patches)//2;print(f'Hardware guard: retry batch {len(patches)} as {half}+{len(patches)-half}',flush=True)
    return safe_forward(fn,patches[:half],torch,device)+safe_forward(fn,patches[half:],torch,device)


def resolve_device(requested,torch):
    if requested=='cpu':return 'cpu',None
    if requested not in ('auto','cuda'):raise ValueError('Invalid compute device')
    try:
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable in selected Python')
        t=torch.ones(1,device='cuda');torch.cuda.synchronize();del t
        return 'cuda',None
    except Exception as ex:
        if requested=='cuda':raise RuntimeError('CUDA preflight failed: '+str(ex)) from ex
        return 'cpu','Auto CPU fallback before execution: '+str(ex)
