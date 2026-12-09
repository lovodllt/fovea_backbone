"""Verify device-side bucket selection with captured PyTorch child graphs."""
import argparse,json
from pathlib import Path
import torch
from .v61_conditional import FrameGraph


def record(fn):
    graph=torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph):fn()
    return graph


def main():
    p=argparse.ArgumentParser();p.add_argument('--library',required=True,type=Path)
    p.add_argument('--switch',action='store_true')
    p.add_argument('--output',required=True,type=Path);p.add_argument('--device',default='cuda:0');a=p.parse_args()
    if not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable')
    dev=torch.device(a.device);torch.cuda.set_device(dev)
    source=torch.zeros(1,dtype=torch.int64,device=dev);count=torch.zeros_like(source)
    output=torch.zeros(1,dtype=torch.int64,device=dev)
    tag=torch.full((1,),-1,dtype=torch.int64,device=dev)
    # Persistent CUDA operands give each child its own address. No captured
    # Python scalar or transient host->device scalar is used in any child.
    increments=[torch.tensor([v],device=dev,dtype=torch.int64) for v in (1,10,100)]
    tags=[torch.tensor([v],device=dev,dtype=torch.int64) for v in (0,1,2)]
    def child_step(index):
        output.add_(increments[index]);tag.copy_(tags[index])
    with torch.inference_mode():
        route=record(lambda:count.copy_(source))
        children=[record(lambda index=index:child_step(index)) for index in range(3)]
        output.zero_();tag.fill_(-1);torch.cuda.synchronize(dev)
        cases=[]
        with FrameGraph(a.library,route,children,count,(0,1,4),
                        keepalive=(source,output,tag,*increments,*tags),trace_selector=True,use_switch=a.switch) as graph:
            for n,increment,expected_tag in ((0,1,0),(1,10,1),(3,100,2),(0,1,0),(4,100,2),
                                             (2,100,2),(5,0,-1),(1,10,1)):
                before=int(output.item())
                tag.fill_(-1); graph.selector_trace.fill_(-2); source.fill_(n)
                graph.replay();torch.cuda.synchronize(dev)
                expected=before+increment;actual=int(output.item())
                input_count=int(source.item());routed_count=int(count.item());branch=int(tag.item())
                selector = graph.selector_trace.tolist()
                selector_ok = selector == [[n,expected_tag]]*len(children)
                cases.append({'input_count':input_count,'route_count':routed_count,
                    'selector':selector,
                    'branch_tag':branch,'expected_tag':expected_tag,'before':before,
                    'expected':expected,'actual':actual,
                    'passed':selector_ok and actual==expected and input_count==n and routed_count==n and branch==expected_tag})
            launches=graph.launches
    result={'passed':all(c['passed'] for c in cases),'cases':cases,
            'parent_launches':launches,'host_graph_launches_per_replay':1,
            'torch':torch.__version__,'torch_cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(dev),'library':str(a.library)}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
