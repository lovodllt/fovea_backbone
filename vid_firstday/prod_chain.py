"""Sequential gated V6 pretrain, detection finetune, and exclusive VID scoring.

All data and gate paths are explicit. Each launch takes a fresh 13-point GPU
window. A nonzero exit or missing/invalid receipt stops the chain.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import shutil
import tarfile
import sys
import time
from threading import Event, Thread

from stage1b.schedule import admission, gpu_snapshot
from v6_snn_backbone.modern_checkpoint import architecture_args, v61_sources, v61_library, v62_sources


from project_config import COCO, DET, DET_EFFECTIVE_BATCH, DET_MICROBATCH, DET_STEPS_PER_EPOCH, EPOCHS, GPU_COUNT, PROBE_SECONDS, SPEED_TARGET, TEACHER, VID_VAL
from project_config import V62_BACKBONE, V62_BACKBONE_SHA, V62_EPOCHS, V62_GATE, V62_GEMINI_SESSION, V62_TRAINING
DET_FREE_MARGIN_MIB = 3072

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()


def atomic(path, data):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n'); os.replace(tmp,path)


def admit(indices, exclusive, lockroot, *, det_training=False, required_bytes=None, cap_limits=None):
    lockroot.mkdir(parents=True,exist_ok=True)
    while True:
        rows=[]
        for i in range(13):
            snap=gpu_snapshot()
            sampled_at=time.monotonic()
            rows.append({str(x['index']):dict(x,uuid=u,monotonic=sampled_at) for u,x in snap.items() if x['index'] in indices})
            if i<12: time.sleep(5.02)
        if any(set(r)!=set(map(str,indices)) for r in rows): continue
        windows=[[r[str(i)] for r in rows] for i in indices]
        if any(len({r['uuid'] for r in w}) != 1 or not admission(w) for w in windows): continue
        if exclusive and any(any(r['used']>128 or r['util']>5 for r in w) for w in windows): continue
        if cap_limits is not None and set(cap_limits) != {w[0]["uuid"] for w in windows}:
            raise ValueError("GPU UUIDs differ from parent admission")
        locks=[]
        try:
            for w in sorted(windows,key=lambda w:w[0]['uuid']):
                f=(lockroot/(w[0]['uuid']+'.lock')).open('a'); fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB); locks.append(f)
            now=gpu_snapshot(); caps=[]
            for w in windows:
                a=w[-1]; cur=now.get(a['uuid'])
                if cur is None or cur['index'] != a['index'] or not admission([cur]): raise RuntimeError('changed GPU admission')
                if exclusive and (cur['used']>128 or cur['util']>5): raise RuntimeError('exclusive card changed')
                if det_training:
                    free=min(cur['free'], *(r['free'] for r in w))
                    cap=min(.97,(free-DET_FREE_MARGIN_MIB)/cur['total'])
                    if cap_limits is not None:
                        cap = min(cap, cap_limits[a['uuid']])
                    if required_bytes and cap*cur['total']*(1<<20)<required_bytes.get(cur['index'],0):
                        raise RuntimeError('current free memory is below the DET probe peak')
                else:
                    busy=max(max(r['used'] for r in w),cur['used'])
                    cap=.97 if busy<=128 else .5-(busy+512)/cur['total']
                if cap<=0: raise RuntimeError('insufficient share')
                caps.append(cap)
            return windows,caps,locks
        except (BlockingIOError,RuntimeError):
            for f in locks:f.close()
            time.sleep(5)


def run_job(name,cmd,indices,exclusive,root,env,*,required_bytes=None,cap_limits=None):
    is_det=name in ('finetune_probe','finetune')
    windows,caps,locks=admit(indices,exclusive,root/'gpu_locks',det_training=is_det,
                           required_bytes=required_bytes,cap_limits=cap_limits)
    job=root/'jobs'/name; job.mkdir(parents=True,exist_ok=True)
    uuids=[w[0]['uuid'] for w in windows]
    e=dict(os.environ,**env,CUDA_VISIBLE_DEVICES=','.join(uuids),PROD_MEMORY_FRACTIONS=','.join(map(str,caps)),
           OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    atomic(job/'admission.json',{'time':time.time(),'gpus':indices,'uuids':uuids,'caps':caps,'samples':windows,'exclusive_requested':exclusive,'command':cmd,
                                'free_margin_mib':DET_FREE_MARGIN_MIB if is_det else None})
    try:
        with (job/'stdout.log').open('ab') as log:
            before=observations=stop=thread=None
            if exclusive:
                from v3.locked_speed import gpu_process_sample, process_monitor, verify_exclusivity
                before=gpu_process_sample(uuids[0]); observations=[]; stop=Event()
                thread=Thread(target=process_monitor,args=(uuids[0],stop,observations),daemon=True); thread.start()
            begin=time.monotonic()
            p=subprocess.Popen(cmd,env=e,stdout=log,stderr=subprocess.STDOUT)
            own=[p.pid]
            try:
                for line in Path(f'/proc/{p.pid}/status').read_text().splitlines():
                    if line.startswith('NSpid:'): own=list(map(int,line.split()[1:]))
            except OSError: pass
            atomic(job/'progress.json',{'pid':p.pid,'started':time.time()})
            rc=p.wait(); end=time.monotonic()
            if exclusive:
                try:
                    stop.set(); thread.join(); after=gpu_process_sample(uuids[0])
                    receipt={'gpu_uuid':uuids[0],'memory_fraction':caps[0],'samples':windows[0],'current':windows[0][-1]}
                    ok,reasons=verify_exclusivity(receipt,uuids[0],own,before,observations,after,[(begin,end)])
                    atomic(job/'exclusive.json',{'passed':ok,'reasons':reasons,'own_pids':own,'before':before,'during':observations,'after':after})
                    if not ok: raise RuntimeError(f'exclusivity unverified: {reasons}')
                except Exception as exc:
                    atomic(job/'exit.json',{'returncode':rc or 1,'child_returncode':rc,'finished':time.time(),'error':str(exc)})
                    raise
        atomic(job/'exit.json',{'returncode':rc,'finished':time.time()})
        if rc: raise RuntimeError(f'{name} exited {rc}; see {job}/stdout.log')
    finally:
        for f in locks:f.close()


def check_probe(path):
    p=json.loads(path.read_text())
    if p.get('status')!='pass' or p.get('seconds',0)<PROBE_SECONDS or p.get('images',0)<=0: raise ValueError(f'invalid throughput probe: {path}')
    return p


def package_video(root, vid, fin, best, architecture):
    members=[]
    for mode in ('dense','event'):
        paths=sorted((vid/mode).glob('*.txt'))
        if len(paths)!=7: raise ValueError(f'{mode} requires seven prediction files')
        members += [(path, f'{mode}/{path.name}') for path in paths]
    members += [(vid/'status.json','status.json'),(fin/'best_ema.json','best_ema.json'),
                (root/'jobs/video/exclusive.json','exclusive.json'),(root/'chain_identity.json','chain_identity.json'),
                (vid/'dense.timing.jsonl','dense.timing.jsonl'),(vid/'event.timing.jsonl','event.timing.jsonl')]
    manifest={'status':'awaiting_official_score','score_protocol':'author VisDrone VID b5712fb','architecture':architecture,'expansion':None,
              'checkpoint_sha256':best['checkpoint_sha256'],'state_sha256':best['state_sha256'],
              'members':{name:{'sha256':sha(path),'bytes':path.stat().st_size} for path,name in members}}
    mp=root/'video_transfer_manifest.json';atomic(mp,manifest)
    archive=root/'video_predictions.tar.gz';tmp=archive.with_suffix('.gz.tmp')
    with tarfile.open(tmp,'w:gz') as tar:
        for path,name in members:tar.add(path,arcname=name,recursive=False)
        tar.add(mp,arcname='transfer_manifest.json',recursive=False)
    os.replace(tmp,archive)
    if archive.stat().st_size>300_000_000: raise ValueError('video transfer exceeds the receiver byte limit')
    archive_sha=sha(archive); label=architecture
    remote=f'v6_{label}_video_{archive_sha[:16]}.tar.gz'
    receipt={'status':'awaiting_official_score','archive_sha256':archive_sha,'archive_bytes':archive.stat().st_size,
             'remote_filename':remote,'members':manifest['members']}
    atomic(root/'awaiting_official_score.json',receipt)
    return archive, remote


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('gate','gate-sha256','run'):
        p.add_argument('--'+key,required=True)
    for key, value in (('coco-root',COCO),('teacher',TEACHER),('det-root',DET),('vid-root',VID_VAL)):
        p.add_argument('--'+key,default=str(value))
    p.add_argument('--gpus',nargs=GPU_COUNT,type=int,default=list(range(GPU_COUNT)));p.add_argument('--video-gpu',type=int,default=0)
    architecture_args(p)
    p.add_argument('--gate-max-age',type=int,default=3600);p.add_argument('--workers',type=int,default=2)
    p.add_argument('--octave',default='octave')
    p.add_argument('--det-only',action='store_true')
    p.add_argument('--code-greenlight',type=Path,help='Recorded Gemini review JSON for V6.2 training')
    a=p.parse_args()
    v62=a.architecture=='v62'
    greenlight_path=vars(a).pop('code_greenlight')
    if v62 and (a.det_only or greenlight_path is None):
        p.error('V6.2 requires an independent gate and --code-greenlight')
    if v62 and (Path(a.run).resolve()!=V62_TRAINING or Path(a.gate).resolve()!=V62_GATE/'v6_v62_gate.json'
                or Path(a.det_root).resolve()!=DET or Path(a.vid_root).resolve()!=VID_VAL):
        p.error('V6.2 uses the configured run, gate, DET and VID paths')
    if v62:
        if a.coco_root != str(COCO) or a.teacher != str(TEACHER):
            p.error('V6.2 accepts only the fixed DET training recipe')
        vars(a).pop('coco_root')
        vars(a).pop('teacher')
    # Launch-only guard. The original chain identity must remain byte-identical.
    det_only=vars(a).pop('det_only')
    root=Path(a.run).resolve();root.mkdir(parents=True,exist_ok=True)
    gate=Path(a.gate); source=json.loads(gate.read_text())
    age=time.time()-gate.stat().st_mtime
    existing=root/'chain_identity.json'
    prior=json.loads(existing.read_text()) if existing.exists() else None
    pre=root/'pretrain'
    if det_only and (prior is None or not (pre/'COMPLETE.json').is_file()):
        raise ValueError('--det-only requires the existing completed COCO chain')
    if sha(gate)!=a.gate_sha256 or any(source.get(k) is not True for k in ('passed','exclusive','math_pass')) or source.get('dropped') != 0 or (prior is None and not 0<=age<=a.gate_max_age): raise ValueError('fresh passed, exclusive, zero-drop production gate SHA/age required')
    stream_path=gate.parent/f'v6_{a.architecture}_stream.json'
    stream=json.loads(stream_path.read_text())
    from importlib.util import find_spec
    module_root=Path(find_spec('v6_snn_backbone').origin).parent
    model_name = f'{a.architecture}_model.py'
    shallow_name = 'modern_shallow.py' if a.architecture in ('modern','v61','v62') else 'prod_shallow.py'
    for key,name in (('model_sha256',model_name),('shallow_sha256',shallow_name)):
        if stream.get(key) != sha(module_root/name): raise ValueError(f'gate stream {key} disagrees with executing release')
    source_key = f'{a.architecture}_sources'
    library_key = f'{a.architecture}_graph_library_sha256'
    sources = v62_sources() if v62 else v61_sources()
    if v62:
        review = json.loads(greenlight_path.read_text())
        revision = os.environ.get('V62_CODE_REVISION','')
        if (len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision)
            or review.get('code_revision') != revision or source.get('code_revision') != revision
            or review.get('verdict') != 'green' or review.get('gemini_session') != V62_GEMINI_SESSION
            or review.get(source_key) != sources):
            raise ValueError('V6.2 gate and Gemini greenlight must match the deployed revision and sources')
    library = v61_library()
    library_sha = sha(library)
    if (source.get('architecture') != a.architecture
        or source.get('stream_sha256') != sha(stream_path)
        or source.get(source_key) != sources
        or stream.get(source_key) != sources
        or source.get('one_launch_pass') is not True
        or source.get('graph_library_sha256') != library_sha
        or source.get('frames') != 441
        or any(source.get('band_ratio',{}).get(key,0) < SPEED_TARGET for key in ('p50_ms','p95_ms'))):
        raise ValueError(f'{a.architecture} source and deployment gate identity mismatch')
    if prior and (prior['gate_sha256'] != a.gate_sha256 or {k:v for k,v in prior['arguments'].items() if k!='expansion'} != vars(a)): raise ValueError('chain restart identity differs')
    if len(set(a.gpus))!=GPU_COUNT or a.video_gpu not in a.gpus: raise ValueError('four unique GPUs and a video GPU from them required')
    for path in (a.det_root,a.vid_root) if v62 else (a.coco_root,a.teacher,a.det_root,a.vid_root):
        if not Path(path).exists(): raise FileNotFoundError(path)
    chain_identity={'gate_sha256':a.gate_sha256,'gate_age_seconds':age,
                    'gate_stream_sha256':sha(stream_path),'model_sha256':stream['model_sha256'],
                    'shallow_sha256':stream['shallow_sha256'],'arguments':vars(a)}
    py=sys.executable; torchrun=[py,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={GPU_COUNT}']
    env={'CUBLAS_WORKSPACE_CONFIG':':4096:8'}
    chain_identity[source_key] = sources
    chain_identity[library_key] = library_sha
    env[f'{a.architecture.upper()}_GATE_SOURCES'] = json.dumps(sources, sort_keys=True)
    env['V61_CONDITIONAL_LIBRARY'] = str(library)
    env['V61_CONDITIONAL_SHA256'] = library_sha
    arch_args=['--architecture',a.architecture]
    epochs = V62_EPOCHS if v62 else EPOCHS
    if v62:
        pretrained = V62_BACKBONE
        ps = sha(pretrained)
        if ps != V62_BACKBONE_SHA:
            raise ValueError('Frozen V6.1 backbone EMA differs from the V6.2 configuration')
        chain_identity.update(code_revision=revision, code_greenlight_sha256=sha(greenlight_path),
                              backbone_checkpoint_sha256=ps)
        if prior is not None and {k:v for k,v in prior.items() if k!='gate_age_seconds'} != {
            k:v for k,v in chain_identity.items() if k!='gate_age_seconds'
        }:
            raise ValueError('V6.2 resume identity differs from the original chain')
    # Preserve the original chain digest across restarts.
    if prior is None:
        atomic(root/'chain_identity.json',chain_identity)
    if v62:
        sender_log = root/'return_results.log'
        with sender_log.open('ab') as log:
            subprocess.Popen([py,'-m','vid_firstday.return_route_results',str(root),
                              sha(root/'chain_identity.json'),'--prefix','v6_v62_',
                              '--parent-pid',str(os.getpid())],
                             env=os.environ,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    else:
        probe=root/'pretrain_probe'
        if not (pre/'COMPLETE.json').exists():
            if det_only:
                raise ValueError('COCO completion receipt became unavailable')
            base=arch_args+['--data-root',a.coco_root,'--weights',a.teacher,'--workers',str(a.workers)]
            if not (probe/'probe.json').exists():
                run_job('pretrain_probe',torchrun+['-m','v6_snn_backbone.pretrain','--mode','preflight_probe','--probe-seconds',str(PROBE_SECONDS),'--out',str(probe)]+base,a.gpus,False,root,env)
            check_probe(probe/'probe.json')
            cmd=torchrun+['-m','v6_snn_backbone.pretrain','--mode','train','--out',str(pre)]+base
            if (pre/'last.pt').exists():cmd+=['--resume']
            run_job('pretrain',cmd,a.gpus,False,root,env)
        history=json.loads((pre/'curves.json').read_text()); last=history[-1]
        if not (last.get('decision','').startswith('stop') or last['epoch']==36): raise ValueError('pretrain has no authorized terminal decision')
        pretrained=pre/'best_ema.pt'; ps=sha(pretrained)
        pre_done=json.loads((pre/'COMPLETE.json').read_text())
        if last['epoch'] != EPOCHS:
            raise ValueError('V6.1 requires exactly 24 COCO epochs')
        if (pre_done['epoch'],pre_done['step'],pre_done['checkpoint_sha256']) != (last['epoch'],last['step'],ps):
            raise ValueError('pretrain completion disagrees with committed checkpoint')
        pretrained=pre/'best_backbone_ema.pt'
        ps=sha(pretrained)
        if ps != pre_done['backbone_checkpoint_sha256']:
            raise ValueError('Clean V6.1 backbone EMA differs from committed checkpoint')
    fin=root/'finetune'; fp=root/'finetune_probe'
    fb=arch_args+['--data-root',a.det_root,'--pretrain-ema',str(pretrained),'--pretrain-sha256',ps,'--workers',str(a.workers)]
    if not (fp/'probe.json').exists():
        run_job('finetune_probe',torchrun+['-m','v6_snn_backbone.finetune','--mode','preflight_probe','--probe-seconds',str(PROBE_SECONDS),'--out',str(fp)]+fb,a.gpus,False,root,env)
    det_probe=check_probe(fp/'probe.json')
    probe_peak=det_probe['peak_reserved_bytes']
    if v62 and (det_probe.get('identity',{}).get(source_key) != sources
                or det_probe.get('physical_batch') != DET_MICROBATCH
                or det_probe.get('effective_batch') != DET_EFFECTIVE_BATCH
                or probe_peak <= 0):
        raise ValueError('V6.2 DET probe identity or batch is inconsistent')
    cmd=torchrun+['-m','v6_snn_backbone.finetune','--mode','train','--out',str(fin)]+fb
    if (fin/'last.pt').exists():cmd+=['--resume']
    if not (fin/'COMPLETE.json').exists():
        run_job('finetune',cmd,a.gpus,False,root,env,
                required_bytes=dict.fromkeys(a.gpus,probe_peak))
    best=json.loads((fin/'best_ema.json').read_text()); ck=fin/'best_ema.pt'
    fin_done=json.loads((fin/'COMPLETE.json').read_text())
    if ((fin_done['epoch'],fin_done['updates']) != (epochs,epochs*DET_STEPS_PER_EPOCH) or fin_done['best'] != best
        or sha(ck)!=best['checkpoint_sha256'] or sha(fin/f'metrics_e{epochs:03}.json') != fin_done['final_metrics_sha256']):
        raise ValueError(f'finetune E{epochs}/best EMA not verified')
    vid=root/'video'
    video_cmd=[py,'-m','v6_snn_backbone.prod_video']+arch_args+['--vid-root',a.vid_root,'--checkpoint',str(ck),
               '--checkpoint-sha256',best['checkpoint_sha256'],'--state-sha256',best['state_sha256'],
               '--checkpoint-meta',str(fin/'best_ema.json'),'--output',str(vid),'--device','cuda:0']
    if vid.exists() and not (vid/'status.json').exists():
        raise RuntimeError('incomplete video output preserved; investigate before retry')
    status=json.loads((vid/'status.json').read_text()) if vid.exists() else {}
    if vid.exists() and status.get('status') not in ('inference_complete','complete'):
        raise RuntimeError('incomplete video output preserved; investigate before retry')
    if not vid.exists():
        run_job('video',video_cmd+['--inference-only'],[a.video_gpu],True,root,env)
        status=json.loads((vid/'status.json').read_text())
    if v62 and ('5090' not in status.get('gpu','') or status.get('architecture')!='v62'):
        raise ValueError('V6.2 VID requires RTX 5090 and a matching inference receipt')
    exclusive=json.loads((root/'jobs/video/exclusive.json').read_text())
    if exclusive.get('passed') is not True: raise ValueError('video exclusivity not verified')
    if v62 and (root/'awaiting_official_score.json').exists():
        receipt=json.loads((root/'awaiting_official_score.json').read_text())
        if (sha(root/'video_predictions.tar.gz') != receipt['archive_sha256']
            or receipt['members']['chain_identity.json']['sha256'] != sha(root/'chain_identity.json')
            or receipt['members']['status.json']['sha256'] != sha(vid/'status.json')):
            raise ValueError('Existing V6.2 archive receipt disagrees with the verified video run')
        return
    if status.get('status') == 'inference_complete' and (v62 or shutil.which(a.octave) is None):
        if __package__:
            from .device_job import put
        else:
            from device_job import put
        archive,remote = package_video(root,vid,fin,best,a.architecture)
        if not v62:
            put(archive,remote)
            put(root/'awaiting_official_score.json',remote+'.json')
        return
    if status.get('status') == 'inference_complete':
        cpu_env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with (root/'jobs/video/score.log').open('ab') as log:
            subprocess.run([py,'-m','v6_snn_backbone.prod_video']+arch_args+['--vid-root',a.vid_root,'--output',str(vid),'--score-only','--octave',a.octave],env=cpu_env,stdout=log,stderr=subprocess.STDOUT,check=True)
    result=json.loads((vid/'status.json').read_text())
    if result.get('status') != 'complete': raise ValueError('video scoring incomplete')
    for mode in ('dense','event'):
        if mode not in result.get('official_vid_scores',{}) or not (vid/(mode+'.official.json')).is_file(): raise ValueError(f'missing official {mode} score')
    atomic(root/'COMPLETE.json',{'status':'complete','gate_sha256':a.gate_sha256,'pretrain_checkpoint_sha256':ps,'detector_checkpoint_sha256':best['checkpoint_sha256'],'detector_state_sha256':best['state_sha256'],'video_status_sha256':sha(vid/'status.json'),'scores':{m:sha(vid/(m+'.official.json')) for m in ('dense','event')}})


if __name__=='__main__':main()
