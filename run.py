"""Run V6.1 or V6.2 using the project configuration."""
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


def check(device, architecture):
    import torch
    from v6_snn_backbone import finetune, pretrain, prod_video
    from v6_snn_backbone.v61_model import enable_deployment
    if architecture=='v62':
        from v6_snn_backbone.v62_model import Model
        from vid_firstday import v62_gate
    else:
        from v6_snn_backbone.v61_model import Model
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
    parser.add_argument('--architecture', choices=('v61','v62','v7'), default='v61')
    parser.add_argument('--code-greenlight', type=Path, help='Recorded Gemini review JSON for V6.2 training')
    parser.add_argument('--chain-sha256', help='Expected V6.2 chain identity SHA for workstation scoring')
    args=parser.parse_args()
    v62=args.architecture=='v62'
    v7 = args.architecture == 'v7'
    if v7 and (args.det_only or (args.action == 'train' and args.code_greenlight is None)):
        parser.error('V7 temporal training requires its code greenlight')
    if v7 and args.action == 'check':
        from v6_snn_backbone.v7_train import gradient_check
        from v6_snn_backbone.v62_check import stability
        from v6_snn_backbone.v7_model import Model
        from v6_snn_backbone.v7_train import load_initial
        from zipfile import ZipFile
        import torch
        torch.set_num_threads(4)
        m = Model().eval()
        load_initial(m, cfg.V7_INIT)
        gradients = gradient_check(cfg.V7_INIT,cfg.VID_TRAIN_ZIP,cfg.LOCAL_INBOX/'v6_v7_cpu_b2.json',(384,640))
        with ZipFile(cfg.VID_VAL_ZIP) as z, torch.inference_mode():
            stable = stability(m,z,(288,512),'cpu')
        result = dict(gradients=gradients,stability=stable,passed=gradients['passed'] and stable['passed'])
        (cfg.LOCAL_INBOX/'v6_v7_cpu.json').write_text(json.dumps(result,indent=2))
        if not result['passed']: raise RuntimeError('V7 CPU check failed')
        return
    if v62 and (args.det_only or (args.action=='train' and args.code_greenlight is None)):
        parser.error('V6.2 starts DET directly and requires --code-greenlight for train')
    if args.det_only and args.action!='train':
        parser.error('--det-only requires train')
    if args.action=='check':
        check(args.device,args.architecture)
        if v62 and args.device=='cpu' and cfg.REPO!=cfg.CLUSTER_CODE:
            from v6_snn_backbone.v62_check import run_cpu_check
            result=run_cpu_check()
            cfg.LOCAL_INBOX.mkdir(parents=True,exist_ok=True)
            receipt=cfg.LOCAL_INBOX/'v6_v62_cpu.json'
            receipt.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            print('V6.2 real B2 / 100 active frames:',result['passed'],receipt)
            if not result['passed']:
                raise SystemExit(2)
        return
    if args.action=='receive':
        os.execv(sys.executable,[sys.executable,'-m','vid_firstday.relay'])
    if args.action=='score':
        from vid_firstday.score_final import score, sha, wait_and_score
        if v62 or v7:
            identity=cfg.LOCAL_INBOX/f'v6_{args.architecture}_chain_identity.json'
            return wait_and_score(cfg.LOCAL_INBOX,cfg.RESULTS/f'{args.architecture}_vid_official.json',2,None,
                                  args.chain_sha256 or sha(identity),30,architecture=args.architecture)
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
            revision=source.pax_headers.get('comment','')
            if len(revision)!=40 or any(c not in '0123456789abcdef' for c in revision):
                raise ValueError('Synchronized source must have a Git archive revision')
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
            (cfg.REPO/'.deployed_revision').write_text(revision+'\n')
            print('Synchronized',len(files),'files, Git',revision)
        return
    cfg.RUNS.mkdir(parents=True,exist_ok=True)
    os.environ['PYTHONPATH']=os.pathsep.join(map(str,(cfg.REPO,cfg.REPO/'vid_firstday',cfg.EVAL_DEPS)))
    os.environ['LD_LIBRARY_PATH']=str(cfg.CUDA_TOOLKIT/'lib64')+os.pathsep+os.environ.get('LD_LIBRARY_PATH','')
    gate_root=cfg.V7_GATE if v7 else cfg.V62_GATE if v62 else cfg.GATE
    os.environ['VID_RUN']=str(gate_root)
    if v62:
        os.environ['V62_CODE_REVISION']=(cfg.REPO/'.deployed_revision').read_text().strip()
    with (cfg.RUNS/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        gate=gate_root/f'v6_{args.architecture}_gate.json'
        passed=gate.exists() and json.loads(gate.read_text()).get('passed') is True
        if args.det_only:
            if not passed or not (cfg.TRAINING/'pretrain/COMPLETE.json').is_file():
                raise RuntimeError('--det-only requires the original passing gate and completed COCO run')
        else:
            compile_graph()
        library_sha=hashlib.sha256(cfg.GRAPH_LIBRARY.read_bytes()).hexdigest()
        os.environ.update(V61_CONDITIONAL_LIBRARY=str(cfg.GRAPH_LIBRARY),V61_CONDITIONAL_SHA256=library_sha)
        if v7:
            cmd = (['-m','vid_firstday.v7_gate','--gpu',str(args.gpu),'--graph-library',str(cfg.GRAPH_LIBRARY)]
                   if args.action == 'gate' else ['-m','vid_firstday.v7_chain','--gpu',str(args.gpu),
                                                    '--code-greenlight',str(args.code_greenlight.resolve())])
            subprocess.run([sys.executable,*cmd],check=True,cwd=cfg.REPO)
            return
        if v62:
            if args.action=='train':
                if not passed:
                    raise RuntimeError('V6.2 requires a completed passing single-GPU gate')
                cmd=['-m','vid_firstday.prod_chain','--architecture','v62',
                     '--gate',str(gate),'--gate-sha256',hashlib.sha256(gate.read_bytes()).hexdigest(),
                     '--run',str(cfg.V62_TRAINING),'--video-gpu',str(args.gpu),
                     '--code-greenlight',str(args.code_greenlight.resolve())]
            else:
                cmd=['-m','vid_firstday.v62_gate','--gpu',str(args.gpu),'--graph-library',str(cfg.GRAPH_LIBRARY)]
            subprocess.run([sys.executable,*cmd],check=True,cwd=cfg.REPO)
            return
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
