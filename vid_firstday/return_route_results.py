"""Return committed curves, progress and selected weights while one training chain runs."""
import argparse
import fcntl
import os
import hashlib
import json
import time
from pathlib import Path

if __package__:
    from .device_job import put
else:
    from device_job import put


def send_results(root, identity, prefix=None, parent_pid=None):
    if hashlib.sha256((root/'chain_identity.json').read_bytes()).hexdigest()!=identity:
        raise ValueError('training chain identity changed')
    sent={}
    prefix=prefix or f'v6_route_{identity[:12]}_'
    while True:
        files=[root/'chain_identity.json',root/'awaiting_official_score.json',root/'COMPLETE.json']
        for stage in ('pretrain_probe','pretrain','finetune_probe','finetune','video'):
            files.extend(root/'jobs'/stage/name for name in ('progress.json','exit.json'))
            files.extend(root/stage/name for name in ('probe.json','progress.json','curves.json','COMPLETE.json'))
        files.extend((root/'finetune').glob('metrics_e*.json'))
        for stage,weight in (('pretrain','best_backbone_ema.pt'),('finetune','best_ema.pt')):
            if (root/stage/'COMPLETE.json').is_file():
                files.extend((root/stage/weight,root/stage/'best_ema.json'))
        files.extend((root/'video/status.json',root/'jobs/video/exclusive.json'))
        for exit_file in (root/'jobs').glob('*/exit.json'):
            if json.loads(exit_file.read_text()).get('returncode') == 0:
                continue
            failure=exit_file.with_name('failure.json')
            if not failure.exists() or failure.stat().st_mtime_ns < exit_file.stat().st_mtime_ns:
                stdout=exit_file.with_name('stdout.log')
                tail=''
                if stdout.is_file():
                    with stdout.open('rb') as stream:
                        stream.seek(max(0,stdout.stat().st_size-4096))
                        tail=stream.read().decode(errors='replace')
                tmp=failure.with_suffix('.tmp')
                tmp.write_text(json.dumps({'stage':exit_file.parent.name,
                                           'exit':json.loads(exit_file.read_text()),
                                           'log_tail':tail},ensure_ascii=False))
                tmp.replace(failure)
            files.append(failure)
        for path in files:
            try:
                stamp=path.stat().st_mtime_ns
            except FileNotFoundError:
                continue
            if sent.get(path)==stamp:
                continue
            try:
                delivered = put(path,prefix+'_'.join(path.relative_to(root).parts))
            except (OSError,RuntimeError) as exc:
                print(f'{path.name}: {exc}',flush=True)
                continue
            if delivered:
                sent[path]=stamp
        terminal=(root/'awaiting_official_score.json',root/'COMPLETE.json')
        if prefix in ('v6_v62_', 'v6_v7_') and terminal[0].is_file():
            from .prod_chain import sha

            receipt=json.loads(terminal[0].read_text())
            archive=root/'video_predictions.tar.gz'
            name=receipt['remote_filename']
            if sent.get(archive) != receipt['archive_sha256']:
                if sha(archive) != receipt['archive_sha256']:
                    raise ValueError('Prediction archive differs from the transfer receipt')
                if not put(archive,name):
                    time.sleep(60)
                    continue
                sent[archive]=receipt['archive_sha256']
            if not put(terminal[0],name+'.json'):
                time.sleep(60)
                continue
        if parent_pid is not None and not any(path.is_file() for path in terminal):
            try:
                os.kill(parent_pid,0)
            except ProcessLookupError:
                return
        if any(path in sent for path in terminal) and all(
            sent.get(path)==path.stat().st_mtime_ns for path in files if path.is_file()
        ):
            return
        time.sleep(60)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('identity')
    parser.add_argument('--prefix', help='Receipt prefix, including the trailing underscore')
    parser.add_argument('--parent-pid', type=int, help='Stop after the producer exits and its final receipts are sent')
    args=parser.parse_args()
    root=args.run.resolve()
    with (root/'return_results.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        send_results(root,args.identity,args.prefix,args.parent_pid)
