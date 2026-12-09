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
            debug[2*branch]=active;
            debug[2*branch+1]=choice;
        }
        cudaGraphSetConditional(handle,choice==branch);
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
int v61_cg_build(void** out,uintptr_t route_ptr,const uintptr_t* bodies,
                 int n,uintptr_t count_ptr,uintptr_t caps_ptr,uintptr_t debug_ptr){
    if(!out||!route_ptr||!bodies||n<1||!count_ptr||!caps_ptr)return (int)cudaErrorInvalidValue;
    V61Graph* g=new(std::nothrow) V61Graph();if(!g)return (int)cudaErrorMemoryAllocation;
    cudaError_t e=cudaGraphCreate(&g->graph,0);if(e!=cudaSuccess){delete g;return (int)e;}
    cudaGraphNode_t last{};
    e=cudaGraphAddChildGraphNode(&last,g->graph,nullptr,0,(cudaGraph_t)route_ptr);
    if(e!=cudaSuccess)goto fail;
    for(int branch=0;branch<n;++branch){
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
        params.conditional.handle=handle;params.conditional.type=cudaGraphCondTypeIf;params.conditional.size=1;
        cudaGraphNode_t condition{};
#if CUDART_VERSION >= 13000
        e=cudaGraphAddNode(&condition,g->graph,&selector,nullptr,1,&params);
#else
        e=cudaGraphAddNode(&condition,g->graph,&selector,1,&params);
#endif
        if(e!=cudaSuccess)goto fail;
        {
            cudaGraphNode_t child{};
            e=cudaGraphAddChildGraphNode(&child,params.conditional.phGraph_out[0],nullptr,0,(cudaGraph_t)bodies[branch]);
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
