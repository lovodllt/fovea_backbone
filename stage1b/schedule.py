"""Supervise only this run's Stage1B processes; no external GPU process is killed."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

ARMS = ('dense', 'cnn_only', 'static', 'continuous', 'event')
HERE = Path(__file__).resolve().parent


def atomic(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.flush()
        os.fsync(out.fileno())
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def gpu_snapshot():
    raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.free,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    result = {}
    for row in raw.splitlines():
        idx, uuid, used, free, total, util = [x.strip() for x in row.split(',')]
        result[uuid] = {'index':int(idx),'used':int(used),'free':int(free),'total':int(total),'util':int(util)}
    return result


def admission(samples):
    return bool(samples) and all(x['used'] / x['total'] < .5 for x in samples) and not all(x['util'] > 80 for x in samples)


def e3_decision(metrics, logs):
    if not math.isfinite(metrics['AP50']) or metrics['AP50'] < 5:
        return False, 'dense E3 AP50 below 5 or nonfinite'
    for arm in ('dense', 'cnn_only'):
        rows = logs[arm]
        if len(rows) < 3 or any(r['positive_points'] <= 0 or not math.isfinite(r['mean_loss']) or not math.isfinite(r['mean_gradient_norm']) or r['mean_gradient_norm'] <= 0 for r in rows[:3]):
            return False, f'{arm} missing positive supervision or finite gradients'
        values = [r.get('regressor_nonzero_gradient_steps') for r in rows[:3]]
        if any(v is None for v in values):
            return False, f'{arm} lacks per-epoch regressor gradient evidence'
        if any(not isinstance(v, int) or v <= 0 for v in values):
            return False, f'{arm} had an epoch with no regressor gradient'
    return True, 'E3 screen passed'


def convergence(curves, loss_rows, epoch):
    if epoch < 36 or epoch % 3:
        return {'status':'not_formal','epoch':epoch}
    detail = {}
    for arm in ARMS:
        c = curves[arm]
        recent = [e for e in c if e >= epoch-9 and e <= epoch]
        history = [e for e in c if e <= epoch-9]
        if len(recent) != 4 or not history or any(e not in loss_rows[arm] for e in range(epoch-5, epoch+1)):
            return {'status':'insufficient','arm':arm,'epoch':epoch}
        old = {k:max(c[e][k] for e in history) for k in ('AP','AP_small')}
        gains = {k:max(c[e][k] for e in recent)-old[k] for k in old}
        first = sum(loss_rows[arm][e] for e in range(epoch-5,epoch-2))/3
        last = sum(loss_rows[arm][e] for e in range(epoch-2,epoch+1))/3
        change = abs(last-first)/max(abs(first),1e-12)
        decline = {k: [c[e][k] for e in sorted(recent)[1:]] for k in old}
        sustained_decline = any(all(values[i] < values[i-1] for i in (1, 2)) and old[k] - values[-1] >= .5 for k, values in decline.items())
        detail[arm] = {'gains':gains,'mean_loss_previous3':first,'mean_loss_latest3':last,'loss_relative_change':change,
                       'recent_metric_values':decline, 'sustained_decline':sustained_decline,
                       'passes':all(v < .5 for v in gains.values()) and change <= .05 and not sustained_decline}
    status = 'sustained_decline_review' if any(x['sustained_decline'] for x in detail.values()) else ('converged' if all(x['passes'] for x in detail.values()) else 'requires_review')
    return {'status':status, 'epoch':epoch,'arms':detail}


def read_logs(root, arm):
    path = root / arm / 'epochs.jsonl'
    if not path.exists():
        return []
    lines = path.read_bytes().splitlines(keepends=True)
    if lines and not lines[-1].endswith(b'\n'):
        lines.pop()
    return [json.loads(line) for line in lines if line.strip()]


def terminate_owned(active):
    alive = [item['proc'] for item in active.values() if item['proc'].poll() is None]
    for proc in alive:
        proc.terminate()
    for proc in alive:
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def milestone(root, arm):
    rows = read_logs(root, arm)
    return rows[-1]['epoch'] if rows else 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--init', type=Path, required=True)
    p.add_argument('--python', type=Path, required=True)
    p.add_argument('--max-epoch', type=int, default=36)
    p.add_argument('--extension-approval', type=Path)
    args = p.parse_args()
    if args.max_epoch < 3 or args.max_epoch % 3:
        p.error('max-epoch must be a positive multiple of 3')
    approval = None
    if args.max_epoch > 36:
        if not args.extension_approval:
            p.error('extension beyond E36 requires explicit approval file')
        approval = json.loads(args.extension_approval.read_text())
        if approval.get('approved_max_epoch') != args.max_epoch or not approval.get('user_instruction') or not approval.get('review_evidence'):
            p.error('extension file requires approved_max_epoch, user_instruction and review_evidence')
    args.run_root.mkdir(parents=True, exist_ok=True)
    lock = (args.run_root / 'scheduler.lock').open('a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('scheduler already active for this run')
    root = args.run_root.resolve()
    stop_path = root / 'STOP.json'
    if stop_path.exists():
        previous_stop = json.loads(stop_path.read_text())
        if (approval is None or previous_stop.get('reason') not in
                ('convergence requires review', 'approved epoch limit reached; no further work authorized')):
            raise SystemExit('STOP.json exists; preserve and review before any new run')
        archive = root / ('STOP.reviewed.' + dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '.json')
        os.replace(stop_path, archive)
        atomic(root / 'extension_authorization.json', {'approval':approval, 'archived_stop':archive.name,
                    'approval_sha256':digest(args.extension_approval)})
    identity = {'data':str(args.data.resolve()),'init':str(args.init.resolve()),'init_sha256':digest(args.init),
                'python':str(args.python.resolve()),'schedule_sha256':digest(Path(__file__)),
                'runner_sha256':digest(HERE/'runner.py'),'gate_sha256':digest(HERE/'gate.py')}
    idfile = root/'identity.json'
    if idfile.exists() and json.loads(idfile.read_text()) != identity:
        raise SystemExit('run identity mismatch')
    atomic(idfile, identity)
    active = {}
    gate_path = root/'gate.json'
    # Running children survive scheduler disconnection; never launch duplicates after restart.
    childfile = root/'children.json'
    if childfile.exists():
        previous = json.loads(childfile.read_text())
        if any(Path('/proc') .joinpath(str(v['pid'])).exists() for v in previous.values()):
            raise SystemExit('previous run child PID still active; do not duplicate or kill')
    def stop(reason, detail=None):
        atomic(root/'STOP.json', {'reason':reason,'detail':detail,'active_children':{k:v['pid'] for k,v in active.items()},'time_utc':dt.datetime.now(dt.timezone.utc).isoformat()})
    def watch():
        for name, item in active.items():
            code = item['proc'].poll()
            if code is not None and code != 0:
                terminate_owned(active)
                stop('child failed', {'arm':name, 'exit_code':code, 'owned_siblings_terminated':True})
                raise RuntimeError('owned child failed; run stopped')
            for row in read_logs(root, name):
                if (row.get('positive_points', 0) <= 0 or not math.isfinite(row.get('mean_loss', float('nan')))
                        or not math.isfinite(row.get('mean_gradient_norm', float('nan')))
                        or row.get('regressor_nonzero_gradient_steps', 0) <= 0):
                    terminate_owned(active)
                    stop('child supervision or numeric failure', {'arm':name, 'epoch':row.get('epoch')})
                    raise RuntimeError('supervision or numeric failure; run stopped')
        dense_e3 = root / 'dense' / 'metrics_e003.json'
        if dense_e3.exists():
            metric = json.loads(dense_e3.read_text())
            if not math.isfinite(metric['AP50']) or metric['AP50'] < 5:
                terminate_owned(active)
                stop('dense E3 AP50 below 5 or nonfinite', {'AP50':metric['AP50']})
                raise RuntimeError('dense E3 failed; run stopped')

    def choose(occupied):
        series = {}
        for i in range(13):
            watch()
            snap = gpu_snapshot()
            with (root/'admission.jsonl').open('a') as log:
                log.write(json.dumps({'time_utc':dt.datetime.now(dt.timezone.utc).isoformat(), 'kind':'sample', 'gpus':snap})+'\n')
            for uuid, data in snap.items():
                series.setdefault(uuid, []).append(data)
            if i < 12: time.sleep(5)
        watch()
        latest = gpu_snapshot()
        with (root/'admission.jsonl').open('a') as log:
            log.write(json.dumps({'time_utc':dt.datetime.now(dt.timezone.utc).isoformat(), 'kind':'prelaunch', 'gpus':latest})+'\n')
        candidates = [(x[-1]['used']/x[-1]['total'], x[-1]['util'], uuid) for uuid,x in series.items()
                      if len(x)==13 and uuid in latest and uuid not in occupied and admission(x)
                      and admission([latest[uuid]])]
        return min(candidates)[2] if candidates else None
    def launch(name, uuid, target=None):
        env = os.environ.copy();env['CUDA_VISIBLE_DEVICES']=uuid;env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
        if name == 'gate':
            cmd = [str(args.python), str(HERE/'gate.py'), '--data',str(args.data), '--warm',str(args.init), '--output',str(gate_path),'--device','cuda:0']
        else:
            arm_dir=root/name;arm_dir.mkdir(exist_ok=True)
            cmd=[str(args.python),str(HERE/'runner.py'),'--arm',name,'--data',str(args.data),'--out',str(arm_dir),'--init',str(args.init),'--until',str(target),'--device','cuda:0']
            if (arm_dir/'last.pt').exists():cmd.append('--resume')
        output=(root/(name+'.process.log')).open('ab',buffering=0)
        child=subprocess.Popen(cmd,stdout=output,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        active[name]={'proc':child,'pid':child.pid,'uuid':uuid,'target':target,'log':str(output.name)}
        atomic(childfile,{k:{kk:vv for kk,vv in v.items() if kk!='proc'} for k,v in active.items()})
    if not gate_path.exists():
        uuid=choose(set())
        while uuid is None:
            uuid=choose(set())
        launch('gate',uuid)
        code=active['gate']['proc'].wait();active.clear();atomic(childfile,{})
        if code:stop('gate process failed',{'exit_code':code});return
    gate=json.loads(gate_path.read_text())
    if gate.get('status')!='PASS' or not gate.get('full_protocol_resolution') or gate.get('warm_sha256')!=identity['init_sha256'] or gate.get('train_manifest_sha256')!=digest(args.data/'train_manifest.json') or gate.get('script_sha256')!=identity['gate_sha256']:
        stop('gate receipt invalid or failed');return
    target=3
    sentinel_passed = (root/'E3_decision.json').exists() and json.loads((root/'E3_decision.json').read_text()).get('passed') is True
    while target<=args.max_epoch:
        required=('dense','cnn_only') if target==3 and not sentinel_passed else ARMS
        pending=[arm for arm in required if not (root/arm/f'metrics_e{target:03}.json').exists()]
        while pending or active:
            watch()
            done=[]
            for name, item in active.items():
                rows = read_logs(root, name)
                eta_path = root / name / 'eta_e001.json'
                if rows and not eta_path.exists():
                    first = rows[0]['elapsed_seconds']
                    remain = max(0, target - rows[-1]['epoch']) * first
                    now = dt.datetime.now(dt.timezone.utc)
                    beijing = dt.timezone(dt.timedelta(hours=8))
                    atomic(eta_path, {'arm':name,'target_epoch':target,'epoch1_seconds':first,
                                     'remaining_training_seconds_estimate':remain,
                                     'estimated_completion_beijing_excludes_evaluation_checkpoint_and_queue':
                                     (now + dt.timedelta(seconds=remain)).astimezone(beijing).isoformat(),
                                     'scope':'estimated from epoch 1 training elapsed; evaluation, checkpoint and queue excluded'})
                code=item['proc'].poll()
                if code is not None:
                    done.append(name)
                    if code!=0:
                        terminate_owned(active)
                        stop('child failed', {'arm':name,'exit_code':code});return
            for name in done:del active[name]
            atomic(childfile,{k:{kk:vv for kk,vv in v.items() if kk!='proc'} for k,v in active.items()})
            pending=[a for a in pending if a not in active and not (root/a/f'metrics_e{target:03}.json').exists()]
            if pending:
                uuid=choose({item['uuid'] for item in active.values()})
                if uuid is not None:
                    arm=pending.pop(0);launch(arm,uuid,target)
            if active:time.sleep(5)
        # Metrics must match the expected arm/milestone; epoch logs enforce supervision.
        for arm in required:
            m=json.loads((root/arm/f'metrics_e{target:03}.json').read_text())
            if m['arm']!=arm or m['epoch']!=target or m['images']!=548:
                stop('invalid milestone receipt',{'arm':arm,'epoch':target});return
        if target==3 and not sentinel_passed:
            ok,why=e3_decision(json.loads((root/'dense'/'metrics_e003.json').read_text()),{a:read_logs(root,a) for a in ('dense','cnn_only')})
            atomic(root/'E3_decision.json',{'passed':ok,'reason':why})
            if not ok:stop(why);return
            sentinel_passed = True
            continue
        if target>=36:
            curves={a:{e:json.loads((root/a/f'metrics_e{e:03}.json').read_text()) for e in range(3,target+1,3)} for a in ARMS}
            losses={a:{r['epoch']:r['mean_loss'] for r in read_logs(root,a)} for a in ARMS}
            result=convergence(curves,losses,target);atomic(root/f'convergence_e{target:03}.json',result)
            if result['status'] == 'converged':
                atomic(root/'COMPLETE.json',result);return
            if result['status'] in ('insufficient', 'sustained_decline_review') or target >= args.max_epoch or approval is None:
                stop('convergence requires review',result);return
            # Explicitly approved additional interval; preserve each intermediate assessment.

        target += 3
    stop('approved epoch limit reached; no further work authorized',{'max_epoch':args.max_epoch})


if __name__=='__main__':main()
