// CUDA 12.8+ one-hot IF graph builder for V61. No torch C++ ABI dependency.
#include <cuda_runtime.h>
#include <cstdint>
#include <new>
#include <vector>
struct V61Graph { cudaGraph_t graph{}; cudaGraphExec_t exec{}; };
__global__ void choose_if(cudaGraphConditionalHandle handle,const int64_t* count,
                          const int32_t* caps,int n,int branch,int64_t* debug) {
    if(threadIdx.x==0 && blockIdx.x==0){
        int64_t active=*count;int choice=-1;
        if(active>=0){
            for(int i=0;i<n;++i){if(active<=caps[i]){choice=i;break;}}
        }
        if(debug){
            int first=branch<0?0:branch;
            int end=branch<0?n:branch+1;
            for(int i=first;i<end;++i){
                debug[2*i]=active;
                debug[2*i+1]=choice;
            }
        }
        // A SWITCH value outside [0,n) executes no body.
        unsigned int value=branch<0?(choice<0?n:choice):(choice==branch);
        cudaGraphSetConditional(handle,value);
    }
}
static cudaError_t check_nodes(cudaGraph_t graph,int* bad){
    size_t count=0;cudaError_t e=cudaGraphGetNodes(graph,nullptr,&count);
    if(e!=cudaSuccess)return e;
    std::vector<cudaGraphNode_t> nodes(count);
    if(count){e=cudaGraphGetNodes(graph,nodes.data(),&count);if(e!=cudaSuccess)return e;}
    for(auto node:nodes){
        cudaGraphNodeType type{};e=cudaGraphNodeGetType(node,&type);if(e!=cudaSuccess)return e;
        if(type==cudaGraphNodeTypeGraph){cudaGraph_t child{};e=cudaGraphChildGraphNodeGetGraph(node,&child);
            if(e!=cudaSuccess)return e;e=check_nodes(child,bad);if(e!=cudaSuccess)return e;
        }else if(type!=cudaGraphNodeTypeKernel&&type!=cudaGraphNodeTypeMemcpy&&
                 type!=cudaGraphNodeTypeMemset&&type!=cudaGraphNodeTypeEmpty){
            *bad=(int)type;return cudaErrorNotSupported;
        }
    }
    return cudaSuccess;
}
extern "C" {
const char* v61_cg_error(int e){return cudaGetErrorString((cudaError_t)e);}
int v61_cg_check(uintptr_t graph,int* bad){*bad=-1;return (int)check_nodes((cudaGraph_t)graph,bad);}
static int build(void** out,uintptr_t route_ptr,const uintptr_t* bodies,
                 int n,uintptr_t count_ptr,uintptr_t caps_ptr,uintptr_t debug_ptr,bool use_switch){
    if(!out||!route_ptr||!bodies||n<1||!count_ptr||!caps_ptr)return (int)cudaErrorInvalidValue;
    V61Graph* g=new(std::nothrow) V61Graph();if(!g)return (int)cudaErrorMemoryAllocation;
    cudaError_t e=cudaGraphCreate(&g->graph,0);if(e!=cudaSuccess){delete g;return (int)e;}
    cudaGraphNode_t last{};
    e=cudaGraphAddChildGraphNode(&last,g->graph,nullptr,0,(cudaGraph_t)route_ptr);
    if(e!=cudaSuccess)goto fail;
    for(int node_index=0;node_index<(use_switch?1:n);++node_index){
        int branch=use_switch?-1:node_index;
        cudaGraphConditionalHandle handle{};
        e=cudaGraphConditionalHandleCreate(&handle,g->graph,0,cudaGraphCondAssignDefault);
        if(e!=cudaSuccess)goto fail;
        const int64_t* count=(const int64_t*)count_ptr;
        const int32_t* caps=(const int32_t*)caps_ptr;
        int64_t* debug=(int64_t*)debug_ptr;
        void* args[]={&handle,&count,&caps,&n,&branch,&debug};
        cudaKernelNodeParams kp{};kp.func=(void*)choose_if;kp.gridDim=dim3(1);kp.blockDim=dim3(1);kp.kernelParams=args;
        cudaGraphNode_t selector{};
        e=cudaGraphAddKernelNode(&selector,g->graph,&last,1,&kp);
        if(e!=cudaSuccess)goto fail;
        cudaGraphNodeParams params{};params.type=cudaGraphNodeTypeConditional;
        params.conditional.handle=handle;
        params.conditional.type=use_switch?cudaGraphCondTypeSwitch:cudaGraphCondTypeIf;
        params.conditional.size=use_switch?n:1;
        cudaGraphNode_t condition{};
#if CUDART_VERSION >= 13000
        e=cudaGraphAddNode(&condition,g->graph,&selector,nullptr,1,&params);
#else
        e=cudaGraphAddNode(&condition,g->graph,&selector,1,&params);
#endif
        if(e!=cudaSuccess)goto fail;
        for(unsigned i=0;i<params.conditional.size;++i){
            cudaGraphNode_t child{};
            e=cudaGraphAddChildGraphNode(&child,params.conditional.phGraph_out[i],nullptr,0,
                                         (cudaGraph_t)bodies[use_switch?i:node_index]);
            if(e!=cudaSuccess)goto fail;
        }
        last=condition;
    }
    e=cudaGraphInstantiateWithFlags(&g->exec,g->graph,0);
    if(e!=cudaSuccess)goto fail;
    *out=g;return 0;
fail:
    if(g->exec)cudaGraphExecDestroy(g->exec);
    if(g->graph)cudaGraphDestroy(g->graph);
    delete g;return (int)e;
}
int v61_cg_build(void** out,uintptr_t route,const uintptr_t* bodies,int n,
                 uintptr_t count,uintptr_t caps,uintptr_t debug){
    return build(out,route,bodies,n,count,caps,debug,false);
}
int v62_cg_build(void** out,uintptr_t route,const uintptr_t* bodies,int n,
                 uintptr_t count,uintptr_t caps,uintptr_t debug){
    return build(out,route,bodies,n,count,caps,debug,true);
}
int v61_cg_launch(void* opaque,uintptr_t stream){
    V61Graph* g=(V61Graph*)opaque;
    return g&&g->exec?(int)cudaGraphLaunch(g->exec,(cudaStream_t)stream):(int)cudaErrorInvalidValue;
}
int v61_cg_destroy(void* opaque){
    V61Graph* g=(V61Graph*)opaque;if(!g)return 0;
    cudaError_t a=g->exec?cudaGraphExecDestroy(g->exec):cudaSuccess;
    cudaError_t b=g->graph?cudaGraphDestroy(g->graph):cudaSuccess;
    delete g;return (int)(a!=cudaSuccess?a:b);
}
}
