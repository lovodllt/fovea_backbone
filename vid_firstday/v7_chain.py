"""Run the admitted four-rank VID/DET V7 schedule and evaluate its selected EMA."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import project_config as cfg
from v6_snn_backbone.modern_checkpoint import v7_sources, v61_library
from .prod_chain import atomic, check_probe, package_video, run_job, sha


def read(path):
    return json.loads(path.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gpu', required=True, type=int, choices=range(cfg.GPU_COUNT))
    p.add_argument('--code-greenlight', required=True, type=Path)
    p.add_argument('--parent-run',type=Path,default=os.getenv('V7_PARENT_RUN'),
                   help='Archive of the E1 B4 chain for epoch-boundary B2 recovery')
    args = p.parse_args()
    root = cfg.V7_TRAINING
    revision = (cfg.REPO / '.deployed_revision').read_text().strip()
    gate_file = cfg.V7_GATE / 'gate.json'
    gate = read(gate_file)
    review = read(args.code_greenlight)
    sources = v7_sources()
    library = sha(v61_library())
    if 'gemini_session' in review:
        reviewer = ('Gemini', review['gemini_session'])
        authorized = reviewer[1] == cfg.V62_GEMINI_SESSION
    else:
        reviewer = (review.get('reviewer_model'), review.get('reviewer_session'))
        authorized = reviewer == ('gpt-6.2-astra', '01a25c09-5052-7d22-9335-96e0021e8cbb')
    if not (gate['passed'] is True and gate['code_revision'] == review['code_revision'] == revision
            and gate['init_sha256'] == cfg.V7_INIT_SHA == sha(cfg.V7_INIT)
            and gate['graph_library_sha256'] == library and gate['v7_sources'] == sources
            and review['verdict'] == 'green' and authorized):
        raise ValueError('V7 requires matching numerical gate, initialization and authorized code review')
    identity = dict(code_revision=revision, init_sha256=cfg.V7_INIT_SHA, v7_sources=sources,
                    gate_sha256=sha(gate_file), code_greenlight_sha256=sha(args.code_greenlight),
                    reviewer_model=reviewer[0], reviewer_session=reviewer[1],
                    v7_graph_library_sha256=library, arguments={'architecture':'v7','gpu':args.gpu})
    cap_limits = expected_lineage = None
    parent = args.parent_run
    if parent:
        parent = parent.resolve(strict=True)
        parent_chain = sha(parent/'chain_identity.json')
        parent_checkpoint = sha(parent/'finetune/resume.pt')
        if (parent == root.resolve() or parent_chain != 'c1e45b56c9395a0e75f3f1cb97d7547dd36b175d79c4c209286f2a63cc9c8129'
            or parent_checkpoint != '957216cd02371548e4f92ea0c82e1da74d537e1b9af20212dda6c0fc7a280051'):
            raise ValueError('Wrong parent chain or E1 optimizer checkpoint')
        from v6_snn_backbone.v7_train import lineage_contract
        expected_lineage = lineage_contract() | {'parent_best_checkpoint_sha256':sha(parent/'finetune/best_ema.pt')}
        admission = read(parent/'jobs/finetune/admission.json')
        cap_limits = dict(zip(admission['uuids'],admission['caps'],strict=True))
        if len(cap_limits) != cfg.GPU_COUNT or not all(0 < cap <= .97 for cap in cap_limits.values()):
            raise ValueError('Invalid physical GPU limits in parent admission')
        identity['recovery'] = dict(parent_chain_sha256=parent_chain,parent_checkpoint_sha256=parent_checkpoint,
                                    cap_limits=cap_limits,committed_updates=200,old_rank_microbatch=4,new_rank_microbatch=2,effective_batch=16)
    chain = root / 'chain_identity.json'
    if chain.exists() and read(chain) != identity:
        raise ValueError('Existing V7 chain belongs to a different deployment')
    if not chain.exists():
        atomic(chain, identity)
    with (root / 'return_results.log').open('ab') as log:
        subprocess.Popen([sys.executable,'-m','vid_firstday.return_route_results',str(root),
                          sha(chain),'--prefix','v6_v7_','--parent-pid',str(os.getpid())],
                         stdout=log,stderr=log,start_new_session=True)
    ranks = list(range(cfg.GPU_COUNT))
    ddp = [sys.executable,'-m','torch.distributed.run','--standalone',f'--nproc_per_node={len(ranks)}',
           '-m','v6_snn_backbone.v7_train']
    env = {'CUBLAS_WORKSPACE_CONFIG':':4096:8','V7_CODE_REVISION':revision}
    for micro in ((2,) if parent else (4, 2, 1)):
        trial = root / f'probe_b{micro}'
        out = trial / 'finetune_probe'
        log = trial / 'jobs/finetune_probe/stdout.log'
        try:
            if not (out / 'probe.json').exists():
                probe_cmd = ddp+['--mode','probe','--out',str(out),'--microbatch',str(micro)]
                if parent: probe_cmd += ['--parent-run',str(parent)]
                run_job('finetune_probe',probe_cmd,ranks,False,trial,env,cap_limits=cap_limits)
            probe = check_probe(out / 'probe.json')
            if (probe['physical_batch'] != micro or probe['effective_batch'] != 16
                    or probe['identity']['code_revision'] != revision or probe['identity']['v7_sources'] != sources):
                raise ValueError('Probe configuration does not match the active deployment')
            if parent and (probe.get('lineage') != expected_lineage or probe['identity'].get('lineage') != expected_lineage
                           or probe['start_update'] != 200 or probe['updates'] < 300):
                raise ValueError('Probe has not crossed the failed parent group from E1')
            atomic(root / 'finetune_probe/probe.json',probe)
            break
        except RuntimeError:
            if parent or micro == 1 or not log.exists() or 'out of memory' not in log.read_text().lower(): raise
    fin = root / 'finetune'
    if not (fin / 'COMPLETE.json').exists():
        cmd = ddp+['--mode','train','--out',str(fin),'--microbatch',str(micro)]
        if (fin/'resume.pt').exists(): cmd.append('--resume')
        if parent: cmd += ['--parent-run',str(parent)]
        peak = probe['rank_peak_reserved_bytes']
        run_job('finetune', cmd, ranks, False, root, env, required_bytes=dict(zip(ranks,peak,strict=True)),cap_limits=cap_limits)
    done, best = read(fin/'COMPLETE.json'), read(fin/'best_ema.json')
    ck = fin / 'best_ema.pt'
    if (done['epoch'] != cfg.V7_EPOCHS or done['best'] != best or sha(ck) != best['checkpoint_sha256']
        or done['identity']['v7_sources'] != sources or done['identity']['initial_sha256'] != cfg.V7_INIT_SHA):
        raise ValueError('Temporal training completion and locked best EMA disagree')
    if parent and (done.get('lineage') != expected_lineage or done['identity'].get('lineage') != expected_lineage
                   or best.get('lineage') != expected_lineage or done['identity']['code_revision'] != revision
                   or done['identity']['rank_microbatch'] != 2 or done['identity']['effective_batch'] != 16):
        raise ValueError('Temporal completion or selected EMA is missing the recovery lineage')
    vid = root / 'video'
    if not vid.exists():
        cmd = [sys.executable,'-m','v6_snn_backbone.prod_video','--architecture','v7','--vid-root',str(cfg.VID_VAL),
               '--checkpoint',str(ck),'--checkpoint-meta',str(fin/'best_ema.json'),
               '--checkpoint-sha256',sha(ck),'--state-sha256',best['state_sha256'],'--output',str(vid),'--inference-only']
        run_job('video',cmd,[args.gpu],True,root,env)
    status = read(vid/'status.json')
    if (status['status'] != 'inference_complete' or status['architecture'] != 'v7'
        or status['checkpoint_sha256'] != sha(ck) or not read(root/'jobs/video/exclusive.json')['passed']):
        raise ValueError('Incomplete V7 dual-mode exclusive evaluation')
    if not (root/'awaiting_official_score.json').exists():
        package_video(root,vid,fin,best,'v7')


if __name__ == '__main__':
    main()
