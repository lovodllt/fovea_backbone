"""Live-gated shared pointwise linear/GN inference; CPU and training use torch."""
import torch
try:
    import triton
    import triton.language as tl
except ImportError:
    triton=None
    tl=None

if triton is not None:
    @triton.jit
    def _linear(X,W,B,LIVE,NW,NB,OUT,
                BATCH:tl.constexpr,K:tl.constexpr,P:tl.constexpr,CIN:tl.constexpr,COUT:tl.constexpr,
                W0:tl.constexpr,W1:tl.constexpr,L0:tl.constexpr,L1:tl.constexpr,
                GN:tl.constexpr,RELU:tl.constexpr,BF16:tl.constexpr,CONV_ROUND:tl.constexpr,
                M:tl.constexpr=16,N:tl.constexpr=16,R:tl.constexpr=32):
        rowblock=tl.program_id(0);group=tl.program_id(1)
        rows=rowblock*M+tl.arange(0,M)
        batch=rows//(K*P);tile=(rows%(K*P))//P
        inbounds=rows<BATCH*K*P
        live=tl.load(LIVE+batch*L0+tile*L1,mask=inbounds,other=0)
        if tl.sum(live.to(tl.int32),0)==0:
            return
        outch=group*N+tl.arange(0,N)
        acc=tl.full((M,N),0,tl.float32)
        for j in range(tl.cdiv(CIN,R)):
            inch=j*R+tl.arange(0,R)
            x=tl.load(X+rows[:,None]*CIN+inch[None,:],mask=inbounds[:,None]&live[:,None]&(inch[None,:]<CIN),other=0)
            w=tl.load(W+outch[None,:]*W0+inch[:,None]*W1,mask=(outch[None,:]<COUT)&(inch[:,None]<CIN),other=0)
            if BF16:
                acc=tl.dot(x.to(tl.bfloat16),w.to(tl.bfloat16),acc)
            else:
                acc=tl.dot(x.to(tl.float32),w.to(tl.float32),acc,input_precision='ieee')
        bias=tl.load(B+outch,mask=outch<COUT,other=0)
        if BF16:
            bias=bias.to(tl.bfloat16).to(tl.float32)
            if CONV_ROUND:
                acc=acc.to(tl.bfloat16).to(tl.float32)
        acc=acc+bias[None,:]
        if BF16:acc=acc.to(tl.bfloat16).to(tl.float32)
        if GN:
            mean=tl.sum(acc,1)/16.
            delta=acc-mean[:,None]
            variance=tl.sum(delta*delta,1)/16.
            gamma=tl.load(NW+outch,mask=outch<COUT,other=0)
            beta=tl.load(NB+outch,mask=outch<COUT,other=0)
            acc=delta*tl.rsqrt(variance[:,None]+1.e-5)*gamma[None,:]+beta[None,:]
            if BF16:acc=acc.to(tl.bfloat16).to(tl.float32)
        if RELU:acc=tl.maximum(acc,0.)
        tl.store(OUT+rows[:,None]*COUT+outch[None,:],acc,
                 mask=inbounds[:,None]&live[:,None]&(outch[None,:]<COUT))



    @triton.jit
    def _write_points(DEST,INDEX,VALUE,LIVE,
                      BATCH:tl.constexpr,K:tl.constexpr,P:tl.constexpr,C:tl.constexpr,
                      D0:tl.constexpr,D1:tl.constexpr,D2:tl.constexpr,
                      I0:tl.constexpr,I1:tl.constexpr,L0:tl.constexpr,L1:tl.constexpr,
                      BLOCK:tl.constexpr):
        slot=tl.program_id(0);block=tl.program_id(1)
        b=slot//K;tile=slot%K
        valid=tl.load(LIVE+b*L0+tile*L1)
        if not valid:
            return
        linear=block*BLOCK+tl.arange(0,BLOCK)
        pt=linear//C;ch=linear%C
        idx=tl.load(INDEX+b*I0+(tile*P+pt)*I1,mask=linear<P*C,other=0)
        val=tl.load(VALUE+slot*P*C+linear,mask=linear<P*C,other=0)
        tl.store(DEST+b*D0+idx*D1+ch*D2,val,mask=linear<P*C)

def linear(points,weight,bias,live,norm=None,relu=False,conv_round=False):
    """points [B,K,P,C], returns matching [B,K,P,Cout]; dead rows unwritten."""
    if triton is None:raise RuntimeError('Triton unavailable')
    points=points.contiguous()
    b,k,p,cin=points.shape;cout=weight.shape[0]
    if norm is not None and cout != 128:raise ValueError('point GN requires 128 channels')
    bf16=torch.is_autocast_enabled('cuda')
    dtype=torch.bfloat16 if bf16 else points.dtype
    out=torch.empty((b,k,p,cout),device=points.device,dtype=dtype)
    norm_weight=weight if norm is None else norm.weight
    norm_bias=bias if norm is None else norm.bias
    _linear[(triton.cdiv(b*k*p,16),triton.cdiv(cout,16))](points,weight,bias,live,norm_weight,norm_bias,out,
        b,k,p,cin,cout,*weight.stride(),*live.stride(),norm is not None,relu,bf16,conv_round)
    return out


def write_points(destination,indices,values,live):
    """Explicitly mutate a BxNxC prediction cache at unique valid points."""
    if triton is None:raise RuntimeError('Triton unavailable')
    b,k,p,c=values.shape
    if indices.shape != (b,k*p) or destination.shape[0]!=b or destination.shape[2]!=c:
        raise ValueError('prediction cache/point shapes do not match')
    values=values.contiguous()
    _write_points[(b*k,triton.cdiv(p*c,256))](destination,indices,values,live,
        b,k,p,c,*destination.stride(),*indices.stride(),*live.stride(),256)
    return destination
