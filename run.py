"""Run V6.1 using the project configuration."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import io
import tarfile
from urllib.request import build_opener, ProxyHandler

import project_config as cfg
if cfg.REPO == cfg.CLUSTER_CODE:
    sys.path.append(str(cfg.EVAL_DEPS))


def check(device):
    import torch
    from v6_snn_backbone import finetune, pretrain, prod_video
    from v6_snn_backbone.v61_model import Model, enable_deployment
    from vid_firstday import prod_chain, score_final, v61_gate
    for name, expected in prod_video.FULL_HIGH_GATE_SOURCES.items():
        if hashlib.sha256((cfg.REPO / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Full-high source changed: {name}')
    torch.set_num_threads(2)
    torch.manual_seed(cfg.SEED)
    model = Model().to(device).eval()
    if device == 'cuda':
        enable_deployment(model, mutable_cache=True)
    with torch.no_grad():
        x = torch.randn(1,3,96,128,device=device)
        _,state,_ = model.step(x)
        quiet = model.route_preview(x,state)
        y=x.clone()
        y[:,:,:40,:50]+=2
        _,_,warm=model.step(y,state)
        if int(quiet['active_count']) or int(warm['dropped'].sum()) or not int(warm['active_count']):
            raise RuntimeError('Unexpected static/motion behavior')
    print('Core imports, Full-high source identity and cold/warm forward OK',
          sum(p.numel() for p in model.parameters()), 'parameters;', device)


def compile_graph():
    src=cfg.REPO/'v6_snn_backbone/v61_conditional.cu'
    lib=cfg.GRAPH_LIBRARY
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        lib.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run([str(cfg.CUDA_TOOLKIT/'bin/nvcc'),'-std=c++17','-O2','-shared',
                        '-Xcompiler','-fPIC','-rdc=true','--cudart','shared','-arch=sm_120',
                        str(src),'-o',str(lib),'-lcudadevrt'],check=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('check','gate','train','receive','score','sync'))
    parser.add_argument('--gpu',type=int,default=0)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--det-only',action='store_true',help='Require a completed COCO chain before fine-tuning')
    args=parser.parse_args()
    if args.det_only and args.action!='train':
        parser.error('--det-only requires train')
    if args.action=='check':
        return check(args.device)
    if args.action=='receive':
        os.execv(sys.executable,[sys.executable,'-m','vid_firstday.relay'])
    if args.action=='score':
        from vid_firstday.score_final import score
        archives=list(cfg.LOCAL_INBOX.glob('v6_v61_video_*.tar.gz'))
        if len(archives)!=1:
            raise ValueError(f'Expected one V6.1 prediction archive in {cfg.LOCAL_INBOX}, found {len(archives)}')
        return score(archives[0],cfg.RESULTS/'v61_vid_official.json',2)
    if cfg.REPO != cfg.CLUSTER_CODE:
        raise RuntimeError(f'Run {args.action} in the cluster checkout {cfg.CLUSTER_CODE}')
    if args.action=='sync':
        with build_opener(ProxyHandler({})).open(f'http://{cfg.RELAY_HOST}:{cfg.RELAY_PORT}/code',timeout=20) as response:
            archive=response.read()
        with tarfile.open(fileobj=io.BytesIO(archive)) as source:
            files={entry.name for entry in source if entry.isfile()}
            for name in files:
                path=cfg.REPO/name
                if not path.resolve().is_relative_to(cfg.REPO):
                    raise ValueError(name)
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(source.extractfile(name).read())
            manifest=cfg.REPO/'.deployed_files'
            if manifest.exists():
                for obsolete in set(manifest.read_text().splitlines())-files:
                    (cfg.REPO/obsolete).unlink(missing_ok=True)
            manifest.write_text('\n'.join(sorted(files))+'\n')
            print('Synchronized',len(files),'files, Git',source.pax_headers.get('comment'))
        return
    cfg.RUNS.mkdir(parents=True,exist_ok=True)
    os.environ['PYTHONPATH']=os.pathsep.join(map(str,(cfg.REPO,cfg.REPO/'vid_firstday',cfg.EVAL_DEPS)))
    os.environ['LD_LIBRARY_PATH']=str(cfg.CUDA_TOOLKIT/'lib64')+os.pathsep+os.environ.get('LD_LIBRARY_PATH','')
    os.environ['VID_RUN']=str(cfg.GATE)
    with (cfg.RUNS/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gate=cfg.GATE/'v6_v61_gate.json'
        passed=gate.exists() and json.loads(gate.read_text()).get('passed') is True
        if args.det_only:
            if not passed or not (cfg.TRAINING/'pretrain/COMPLETE.json').is_file():
                raise RuntimeError('--det-only requires the original passing gate and completed COCO run')
        else:
            compile_graph()
        library_sha=hashlib.sha256(cfg.GRAPH_LIBRARY.read_bytes()).hexdigest()
        os.environ.update(V61_CONDITIONAL_LIBRARY=str(cfg.GRAPH_LIBRARY),V61_CONDITIONAL_SHA256=library_sha)
        if passed and args.action=='train':
            digest=hashlib.sha256(gate.read_bytes()).hexdigest()
            cmd=['-m','vid_firstday.prod_chain','--architecture','v61','--gate',str(gate),'--gate-sha256',digest,
                 '--coco-root',str(cfg.COCO),'--teacher',str(cfg.TEACHER),'--det-root',str(cfg.DET),
                 '--vid-root',str(cfg.VID_VAL),'--run',str(cfg.TRAINING),'--video-gpu',str(args.gpu)]
            if args.det_only:
                cmd.append('--det-only')
        else:
            cmd=['-m','vid_firstday.v61_gate','--gpu',str(args.gpu),'--graph-library',str(cfg.GRAPH_LIBRARY)]
            if args.action=='train':
                cmd.extend(['--chain-run',str(cfg.TRAINING)])
        subprocess.run([sys.executable,*cmd],check=True,cwd=cfg.REPO)


if __name__=='__main__':
    main()
