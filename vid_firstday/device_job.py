"""Run one in-process CUDA task on an idle 5090 and report the process-table evidence."""
import argparse, json, os, runpy, subprocess, sys, time
from pathlib import Path
from threading import Event, Thread
from urllib.request import build_opener, ProxyHandler, Request
from project_config import CLUSTER_RESULTS, RELAY_HOST, RELAY_PORT

def put(path, name):
    """Persist the result on the data disk even if the workstation is offline."""
    import http.client
    import shutil
    path = Path(path)
    inbox = CLUSTER_RESULTS / 'incoming'
    inbox.mkdir(parents=True, exist_ok=True)
    dest = inbox / name
    if not dest.exists() or not path.samefile(dest):
        temp = dest.with_name('.' + name + '.incoming')
        temp.unlink(missing_ok=True)
        try:
            os.link(path, temp)
        except OSError:
            shutil.copyfile(path, temp)
        temp.replace(dest)
    conn = http.client.HTTPConnection(RELAY_HOST, RELAY_PORT, timeout=4)
    try:
        conn.connect()
        conn.sock.settimeout(90)
        with dest.open('rb') as f:
            conn.request('PUT', '/' + name, body=f, headers={'Content-Length':str(dest.stat().st_size)})
        response = conn.getresponse()
        response.read()
        if response.status != 200:
            print(f'Local transfer HTTP {response.status}; retained {dest}', flush=True)
            return False
        return True
    except OSError as exc:
        print(f'Local transfer unavailable ({exc}); retained {dest}', flush=True)
        return False
    finally:
        conn.close()

def sample(i):
    raw=subprocess.check_output(['nvidia-smi','-i',str(i),'--query-gpu=uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=3)
    u,m,v=map(str.strip,raw.split(','));return dict(uuid=u,used=int(m),util=int(v),monotonic=time.monotonic())
def main():
    p=argparse.ArgumentParser();p.add_argument('gpu',type=int);p.add_argument('name');p.add_argument('module');p.add_argument('rest',nargs=argparse.REMAINDER);a=p.parse_args()
    path=Path(os.environ['VID_RUN'])/(a.name+'_device.json')
    rows=[]; start=time.monotonic()
    for _ in range(13):
        if rows:time.sleep(5.02)
        rows.append(sample(a.gpu))
    if not all(r['used']<=128 and r['util']<=5 for r in rows):
        path.write_text(json.dumps({'status':'not_idle','samples':rows}));put(path,path.name);raise SystemExit('card not exclusive')
    u=rows[-1]['uuid'];os.environ['CUDA_VISIBLE_DEVICES']=u
    from v3.locked_speed import gpu_process_sample, local_pids, process_monitor,verify_exclusivity
    before=gpu_process_sample(u);begin=time.monotonic();obs=[];stop=Event();watch=Thread(target=process_monitor,args=(u,stop,obs),daemon=True);watch.start()
    error=None
    try:
        sys.argv=[a.module,*a.rest]
        runpy.run_module(a.module,run_name='__main__')
    except BaseException as exc:
        error=f'{type(exc).__name__}: {exc}';raise
    finally:
        end=time.monotonic();stop.set();watch.join()
        after=gpu_process_sample(u);adm={'gpu_uuid':u,'memory_fraction':.97,'samples':rows,'current':rows[-1]}
        verified,reasons=verify_exclusivity(adm,u,local_pids(),before,obs,after,[(begin,end)])
        result={'uuid':u,'index':a.gpu,'exclusive':verified,'reasons':reasons,'error':error,'seconds':end-begin,'admission_seconds':begin-start,'runtime_samples':len(obs),'before':before,'after':after}
        path.write_text(json.dumps(result));put(path,path.name)
if __name__=='__main__':main()
