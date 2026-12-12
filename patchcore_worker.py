import argparse,json,traceback,sys,os,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--result',required=True);p.add_argument('--stop',required=True);a=p.parse_args()
    try:
        import patchcore_engine as e
        job=json.loads(Path(a.job).read_text(encoding='utf-8'));progress=lambda s:print(s,flush=True);stop=lambda:Path(a.stop).exists();action=job.pop('action')
        runtime_requested=None;runtime_note=None
        if 'opt' in job:
            import hardware_policy as hp
            if job['opt'].get('allow_runtime_transition') and action!='hybrid_shadow':raise ValueError('Runtime transition is restricted to Hybrid Shadow')
            runtime_requested=dict(job['opt']);resolved,runtime_note=hp.resolve_device(job['opt'].get('device','auto'),e.torch);job['opt']['device']=resolved
            if runtime_note:progress(runtime_note)
        if action=='hardware_benchmark':
            from hardware_benchmark import run
            r=run(**job,progress=progress,stop=stop)
        elif action=='train':r=e.train(**job,progress=progress,stop=stop)
        elif action=='evaluate':r=e.evaluate(**job,progress=progress,stop=stop)
        elif action=='inspect':r=e.inspect_folder(**job,progress=progress,stop=stop)
        elif action=='diagnose':
            from patchcore_diagnostics import diagnose
            r=diagnose(**job,progress=progress,stop=stop)
        elif action=='benchmark':
            from patchcore_benchmark import benchmark
            r=benchmark(**job,progress=progress,stop=stop)
        elif action=='bg_train':
            import bg_engine
            r=bg_engine.train(**job,progress=progress,stop=stop)
        elif action=='spatial_benchmark':
            from spatial_benchmark import benchmark
            r=benchmark(**job,progress=progress,stop=stop)
        elif action=='bg_benchmark':
            from bg_benchmark import benchmark
            r=benchmark(**job,progress=progress,stop=stop)
        elif action=='experiment_queue':
            from experiment_engine import run
            r=run(**job,progress=progress,stop=stop)
        elif action=='comparison34':
            from comparison34 import run
            r=run(**job,progress=progress,stop=stop)
        elif action=='hybrid_shadow':
            if job.get('model_kind','bg03')!='bg03':
                from experimental_shadow import run
            else:
                from hybrid_dl import run
            r=run(**job,progress=progress,stop=stop)
        elif action=='calibrate':r=e.calibrate(**job)
        else:raise ValueError('Unknown operation')
        if 'opt' in job:
            r['requested_runtime']=runtime_requested;r['cuda_available']=e.torch.cuda.is_available();r['resolved_device']=job['opt']['device']
            if runtime_note:r['runtime_note']=runtime_note
            if r['resolved_device']=='cuda':
                free,total=e.torch.cuda.mem_get_info();r['cuda_gpu']={'name':e.torch.cuda.get_device_name(0),'vram_total_mib':total//2**20,'vram_free_mib':free//2**20}
    except Exception as exc:r=dict(status='paused' if isinstance(exc,InterruptedError) else 'failed',error=str(exc),traceback=traceback.format_exc())
    Path(a.result).write_text(json.dumps(r,indent=2),encoding='utf-8');return 0 if r['status']=='complete' else 1
if __name__=='__main__':raise SystemExit(main())
