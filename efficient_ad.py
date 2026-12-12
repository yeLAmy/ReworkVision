"""ROI-adapted EfficientAD experiment (not a claim of paper-exact reproduction).
PDN topology and pretrained teacher compatibility follow EfficientAD / Anomalib.
Refs: https://arxiv.org/abs/2303.14535 ; https://github.com/open-edge-platform/anomalib
Local native ROI patches, adaptive 64-value AE bottleneck, optional external penalty.
"""
import math, time, random, hashlib, json, os, tempfile
import comparison_checkpoint as cp
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
import bg_engine as e
from bg_benchmark import stats
from torch import nn
from bg_engine import torch,F

PRESETS={'EA-00':('small',256),'EA-01':('small',128),'EA-02':('medium',256),'EA-03':('medium',128)}
METHODS=('max','top1pct_mean','top5pct_mean','p95','p99','mean')
C=384

def norm(x):
    return (x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
class PDN(nn.Module):
    def __init__(self,size,out):
        super().__init__();self.size=size;a,b=(128,256) if size=='small' else (256,512)
        self.conv1=nn.Conv2d(3,a,4,padding=3);self.conv2=nn.Conv2d(a,b,4,padding=3)
        if size=='small':self.conv3=nn.Conv2d(b,b,3,padding=1);self.conv4=nn.Conv2d(b,out,4)
        else:self.conv3=nn.Conv2d(b,b,1);self.conv4=nn.Conv2d(b,b,3,padding=1);self.conv5=nn.Conv2d(b,out,4);self.conv6=nn.Conv2d(out,out,1)
    def forward(self,x):
        x=F.avg_pool2d(F.relu(self.conv1(norm(x))),2,2,1);x=F.avg_pool2d(F.relu(self.conv2(x)),2,2,1);x=F.relu(self.conv3(x))
        if self.size=='small':return self.conv4(x)
        return self.conv6(F.relu(self.conv5(F.relu(self.conv4(x)))))
class AE(nn.Module):
    def __init__(self):
        super().__init__();self.enc=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.ReLU(),nn.Conv2d(32,32,4,2,1),nn.ReLU(),nn.Conv2d(32,64,4,2,1),nn.ReLU(),nn.Conv2d(64,64,4,2,1),nn.ReLU(),nn.Conv2d(64,64,4,2,1),nn.ReLU(),nn.AdaptiveAvgPool2d(1));self.dec=nn.ModuleList([nn.Conv2d(64,64,3,padding=1) for _ in range(5)]);self.out=nn.Conv2d(64,C,1)
    def forward(self,x,shape):
        z=self.enc(norm(x))
        for i,layer in enumerate(self.dec):
            target=tuple(max(2,math.ceil(s/2**(4-i))) for s in shape);z=F.interpolate(z,size=target,mode='bilinear',align_corners=False);z=F.dropout(F.relu(layer(z)),.2,self.training)
        return self.out(z)

def patches(row,audit,tile,stop):
    gray,h=e.load_source(row['path']);coverage={}
    if h!=row['sha256']:raise ValueError('Source changed: '+row['path'])
    processed,_=e.bg.transform(gray,row['orientation'],e.bg.config('BG-03',32));settings=e.ds.settings_from({**audit['settings'],'tile':tile,'overlap':tile//4,'overrides':[]})
    for p in e.extract_loaded(row['path'],gray,h,audit['config'],settings=settings,coverage=coverage,cancel=stop):
        if stop():raise InterruptedError('Paused')
        if p.orientation!=row['orientation']:raise ValueError('Orientation mismatch')
        im=processed[p.y:p.y+p.height,p.x:p.x+p.width];mask=p.mask>0
        yield p.group,np.pad(im,((0,tile-p.height),(0,tile-p.width)),mode='edge'),np.pad(mask,((0,tile-p.height),(0,tile-p.width)))
    if set(coverage)!=set(settings.groups) or any(a<=0 or a!=b for a,b,_ in coverage.values()):raise ValueError('Incomplete ROI coverage')

def tensor(items,device):
    x=torch.from_numpy(np.stack([p[1] for p in items])).to(device,dtype=torch.float32)[:,None].repeat(1,3,1,1)/255
    m=torch.from_numpy(np.stack([p[2] for p in items])).to(device,dtype=torch.float32)[:,None];return x,m

def mask_at(m,z):return F.adaptive_max_pool2d(m,z.shape[-2:])>0

def load_teacher(size,path,device):
    p=Path(path).resolve(strict=True)
    if p.stat().st_size>150*2**20:raise ValueError('Teacher file too large')
    model=PDN(size,C);state=torch.load(p,map_location='cpu',weights_only=True)
    if not isinstance(state,dict):raise ValueError('Invalid teacher state dictionary')
    model.load_state_dict(state,strict=True)
    if not all(torch.isfinite(v).all() for v in model.state_dict().values()):raise ValueError('Nonfinite teacher weights')
    return model.eval().requires_grad_(False).to(device)

class Model:
    def __init__(self,size,tile,teacher_path,device):
        self.size=size;self.tile=tile;self.device=device;self.teacher=load_teacher(size,teacher_path,device) if teacher_path is not None else PDN(size,C).eval().requires_grad_(False).to(device);self.student=PDN(size,2*C).to(device);self.ae=AE().to(device);self.mu=None;self.sd=None;self.quant=None
    def to(self,device):
        self.device=device;self.teacher.to(device);self.student.to(device);self.ae.to(device);self.mu=self.mu.to(device);self.sd=self.sd.to(device);return self
    def target(self,x):return (self.teacher(x)-self.mu)/self.sd
    @torch.no_grad()
    def raw(self,items):
        x,m=tensor(items,self.device);t=self.target(x);s=self.student(x);a=self.ae(x,t.shape[-2:]);v=mask_at(m,t)[:,0]
        st=(t-s[:,:C]).square().mean(1);ae=(a-s[:,C:]).square().mean(1)
        return [(st[i][v[i]].cpu().numpy(),ae[i][v[i]].cpu().numpy()) for i in range(len(items))]
    def score(self,row,audit,batch,stop):
        groups=defaultdict(list);buf=[]
        def flush():
            for p,(s,a) in zip(buf,e.hp.safe_forward(self.raw,buf,torch,self.device)):
                q=self.quant;d=.5*(.1*(s-q[0])/max(q[1]-q[0],1e-8)+.1*(a-q[2])/max(q[3]-q[2],1e-8));groups[p[0]].append(d.astype(np.float32))
            buf.clear()
        for p in patches(row,audit,self.tile,stop):
            buf.append(p)
            if len(buf)>=batch:flush()
        if buf:flush()
        allstats=[stats(np.concatenate(parts)) for parts in groups.values()];return {k:max(s[k] for s in allstats) for k in METHODS}

def sample_one(row,audit,tile,rng,stop):
    # Reservoir uniform across all ROI patches; bounded to one tile per source.
    item=None
    for i,p in enumerate(patches(row,audit,tile,stop)):
        if rng.randrange(i+1)==0:item=p
    if item is None:raise ValueError('No training patch')
    return item

def train(train,audit,preset,teacher_path,output,opt,steps,penalty_dir,progress,stop):
    start=time.monotonic();size,tile=PRESETS[preset];device=opt['device'];torch.manual_seed(42);random.seed(42);rng=random.Random(42);torch.set_num_threads(opt['threads']);model=Model(size,tile,teacher_path,device)
    # Cell-disjoint calibration subset from normal training, never validation/test.
    cells=sorted({r['cell_id'] for r in train});rng.shuffle(cells);cal=set(cells[:max(1,len(cells)//10)]);fit=[r for r in train if r['cell_id'] not in cal];hold=[r for r in train if r['cell_id'] in cal]
    if not fit or not hold:raise ValueError('Need separate normal training calibration cells')
    batch=min(opt['batch'],2);n=0;sumv=torch.zeros(C,device=device,dtype=torch.float64);sumsq=sumv.clone()
    output.mkdir(parents=True,exist_ok=True);checkpoint=output/'training_checkpoint.pt';teacher_hash=e.ds.sha(Path(teacher_path))
    # The outer comparison identity binds the entire run, model and data configuration.
    if (output/'training_complete.json').exists():
        done=cp.read(output/'training_complete.json')
        if done!={n:cp.digest(output/n) for n in ('model.json','efficientad.pt','training_log.json')}:raise ValueError('Completed training artifact changed')
        model,doc=load_trained(output,device);progress(f'{preset} training {steps}/{steps} · restored');return model
    optimizer=torch.optim.Adam(list(model.student.parameters())+list(model.ae.parameters()),lr=1e-4,weight_decay=1e-5);logs=[];order=[];first=0;elapsed=0
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location='cpu',weights_only=True)
        if saved['preset']!=preset or saved['steps']!=steps or saved['teacher_hash']!=teacher_hash or saved['device']!=device or saved['batch']!=batch:raise ValueError('Training checkpoint configuration mismatch')
        model.student.load_state_dict(saved['student']);model.ae.load_state_dict(saved['ae']);model.mu=saved['mu'].to(device);model.sd=saved['sd'].to(device);optimizer.load_state_dict(saved['optimizer']);first=saved['step'];logs=saved['logs'];elapsed=saved['elapsed']
        if not 0<=first<=steps:raise ValueError('Invalid checkpoint step')
        rng.setstate(saved['rng']);random.setstate(saved['global_rng']);torch.set_rng_state(saved['torch_rng'])
        if device=='cuda':torch.cuda.set_rng_state_all(saved['cuda_rng'])
        lookup={r['sha256']:r for r in fit};order=[lookup[h] for h in saved['order']];progress(f'{preset} training {first}/{steps} · restored')
    else:
        # Bounded subset for channel normalization; same deterministic selection each run.
        normal=rng.sample(fit,min(128,len(fit)))
        with torch.no_grad():
            for i,r in enumerate(normal):
                if stop():raise InterruptedError('Paused')
                p=sample_one(r,audit,tile,rng,stop);x,m=tensor([p],device);t=model.teacher(x);v=t.permute(0,2,3,1)[mask_at(m,t)[:,0]].double();sumv+=v.sum(0);sumsq+=v.square().sum(0);n+=len(v)
                progress(f'{preset} teacher normalization {i+1}/{len(normal)}')
        model.mu=(sumv/n).float()[None,:,None,None];model.sd=(sumsq/n-(sumv/n).square()).clamp_min(1e-6).sqrt().float()[None,:,None,None]
    penalty=[]
    if penalty_dir:
        root=Path(penalty_dir).resolve(strict=True);penalty=sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png'))
        if not penalty:raise ValueError('External penalty directory contains no images')
        if len(penalty)>100000:raise ValueError('External penalty directory is too large')
    def commit(step):
        fd,tmp=tempfile.mkstemp(dir=output,prefix='training_',suffix='.tmp');os.close(fd)
        try:
            torch.save(dict(preset=preset,steps=steps,step=step,teacher_hash=teacher_hash,device=device,batch=batch,student=model.student.state_dict(),ae=model.ae.state_dict(),mu=model.mu,sd=model.sd,optimizer=optimizer.state_dict(),logs=logs,elapsed=elapsed+time.monotonic()-start,rng=rng.getstate(),global_rng=random.getstate(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if device=='cuda' else [],order=[r['sha256'] for r in order]),tmp)
            with open(tmp,'rb+') as f:f.flush();os.fsync(f.fileno())
            os.replace(tmp,checkpoint)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    if not checkpoint.exists():commit(0)
    for i in range(first,steps):
        if stop():commit(i);raise InterruptedError('Paused; training checkpoint saved')
        e.guard();items=[]
        for _ in range(batch):
            if not order:order=fit.copy();rng.shuffle(order)
            items.append(sample_one(order.pop(),audit,tile,rng,lambda:False))
        x,m=tensor(items,device)
        with torch.no_grad():t=model.target(x)
        s=model.student(x);a=model.ae(x,t.shape[-2:]);mask=mask_at(m,t).expand_as(t);d=(t-s[:,:C]).square()[mask];hard=torch.topk(d,max(1,math.ceil(d.numel()*.001)),sorted=False).values.mean();la=(t-a).square()[mask].mean();lsa=(a.detach()-s[:,C:]).square()[mask].mean();lp=x.new_zeros(())
        if penalty:
            p=rng.choice(penalty);im=cv2.imdecode(np.fromfile(p,dtype=np.uint8),cv2.IMREAD_COLOR)
            if im is None:raise ValueError('Unreadable external penalty image')
            im=cv2.resize(im,(tile,tile))[:,:,::-1].copy();px=torch.from_numpy(im).to(device,dtype=torch.float32).permute(2,0,1)[None]/255;lp=model.student(px)[:,:C].square().mean()
        loss=hard+la+lsa+lp
        if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
        optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
        if i==int(.95*steps):
            for g in optimizer.param_groups:g['lr']=1e-5
        if i%25==0 or i==steps-1:logs.append(dict(step=i+1,loss=float(loss.detach()),hard=float(hard.detach()),ae=float(la.detach()),stae=float(lsa.detach()),penalty=float(lp.detach())))
        if (i+1)%100==0 or i+1==steps or stop():commit(i+1)
        progress(f'{preset} training {i+1}/{steps} · batch {batch} · {device}')
    model.student.eval();model.ae.eval();raw=[[],[]]
    for i,r in enumerate(rng.sample(hold,min(128,len(hold)))):
        if stop():raise InterruptedError('Paused')
        p=sample_one(r,audit,tile,rng,stop)
        for st,ae in model.raw([p]):raw[0].append(st);raw[1].append(ae)
        progress(f'{preset} normal map calibration {i+1}/{min(128,len(hold))}')
    model.quant=[float(q) for v in raw for q in np.quantile(np.concatenate(v),[.90,.995])]
    if e.ds.sha(Path(teacher_path))!=teacher_hash:raise ValueError('Teacher changed during training')
    ck=output/'efficientad.pt';tmp=output/'efficientad.pt.tmp';torch.save(dict(teacher=model.teacher.cpu().state_dict(),student=model.student.cpu().state_dict(),ae=model.ae.cpu().state_dict(),mu=model.mu.cpu(),sd=model.sd.cpu(),quant=model.quant),tmp);
    with tmp.open('rb+') as f:f.flush();os.fsync(f.fileno())
    os.replace(tmp,ck);model.teacher.to(device);model.student.to(device);model.ae.to(device)
    e.ds.atomic(output/'model.json',dict(type='roi-efficientad-adapted-v1',preset=preset,size=size,tile=tile,steps=steps,batch=batch,teacher_sha256=teacher_hash,checkpoint_sha256=e.ds.sha(ck),training_cells=len({r['cell_id'] for r in fit}),calibration_cells=len(cal),penalty_used=bool(penalty),config=audit['config'],settings=audit['settings'],preprocessing=e.bg.config('BG-03',32),runtime=e.runtime_id(),training_device=device,training_seconds=elapsed+time.monotonic()-start,production_ready=False,quantiles=model.quant));e.ds.atomic(output/'training_log.json',logs);cp.atomic(output/'training_complete.json',{n:cp.digest(output/n) for n in ('model.json','efficientad.pt','training_log.json')});checkpoint.unlink(missing_ok=True);return model


def load_trained(folder,device):
    folder=Path(folder).resolve(strict=True);doc=json.loads((folder/'model.json').read_text(encoding='utf-8'));ck=folder/'efficientad.pt'
    if doc.get('type')!='roi-efficientad-adapted-v1' or PRESETS.get(doc['preset'])!=(doc['size'],doc['tile']) or doc.get('production_ready') is not False:raise ValueError('Invalid EA experimental model')
    if doc['config']!=e.roi_config.config(doc['config']['active_rois'],doc['config']['merge_corners']) or doc['preprocessing']!=e.bg.config('BG-03',32):raise ValueError('EA ROI/preprocessing mismatch')
    if ck.stat().st_size>350*2**20 or e.ds.sha(ck)!=doc['checkpoint_sha256']:raise ValueError('EA model integrity mismatch')
    m=Model(doc['size'],doc['tile'],None,device);state=torch.load(ck,map_location='cpu',weights_only=True)
    for name in ('teacher','student','ae'):
        net=getattr(m,name);net.load_state_dict(state[name],strict=True);net.eval()
        if not all(torch.isfinite(v).all() for v in net.state_dict().values()):raise ValueError('Invalid model weights')
    m.mu=state['mu'].to(device);m.sd=state['sd'].to(device);m.quant=list(state['quant'])
    if m.mu.shape!=(1,C,1,1) or m.sd.shape!=m.mu.shape or not torch.isfinite(m.mu).all() or not torch.isfinite(m.sd).all() or (m.sd<=0).any() or m.quant!=doc['quantiles'] or not all(math.isfinite(q) for q in m.quant):raise ValueError('Invalid normalization')
    return m,doc

def load_model(folder,device):
    folder=Path(folder);m,doc=load_trained(folder,device);cal=cp.read(folder/'validation_calibration.json')
    if cp.digest(folder/'scores.csv')!=cal['score_sha256'] or cp.digest(folder/'model.json')!=cal['model_sha256']:raise ValueError('EA calibration artifact mismatch')
    if set(cal['orientation'])!={'TOP','BOTTOM'} or any(x['method'] not in METHODS or not math.isfinite(x['threshold']) for x in cal['orientation'].values()):raise ValueError('EA calibration mismatch')
    return m,doc,cal
