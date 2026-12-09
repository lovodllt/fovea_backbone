"""Optional inference-only sparse shallow gather/write kernels.

`enable_fast(model)` preserves the original module and state-dict structure.
CPU, training/grad, dense-reference and overflow K>512 dispatch to the original code.
CUDA inference uses a compact tile buffer and writes valid cores into the
stream owner's cache during an opted-in graph, or a fresh clone for eager use.
"""
import types
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

if triton is not None:
    @triton.jit
    def _read_kernel(src, ids, valid, out,
                     S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,S3:tl.constexpr,
                     I0:tl.constexpr,I1:tl.constexpr,V0:tl.constexpr,V1:tl.constexpr,
                     H:tl.constexpr,W:tl.constexpr,C:tl.constexpr,K:tl.constexpr,
                     TILE:tl.constexpr,BLOCK:tl.constexpr):
        slot=tl.program_id(0)
        blk=tl.program_id(1)
        b=slot//K
        j=slot%K
        idx=tl.load(ids+b*I0+j*I1)
        live=tl.load(valid+b*V0+j*V1)
        o=blk*BLOCK+tl.arange(0,BLOCK)
        edge=TILE+2
        total=C*edge*edge
        ch=o//(edge*edge)
        loc=o%(edge*edge)
        yy=(idx//(W//TILE))*TILE+loc//edge-1
        xx=(idx%(W//TILE))*TILE+loc%edge-1
        ok=(o<total)&live&(yy>=0)&(yy<H)&(xx>=0)&(xx<W)
        value=tl.load(src+b*S0+ch*S1+yy*S2+xx*S3,mask=ok,other=0)
        tl.store(out+slot*total+o,value,mask=o<total)

    @triton.jit
    def _write_kernel(updates,ids,valid,out,
                      S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,S3:tl.constexpr,
                      I0:tl.constexpr,I1:tl.constexpr,V0:tl.constexpr,V1:tl.constexpr,
                      W:tl.constexpr,C:tl.constexpr,K:tl.constexpr,
                      TILE:tl.constexpr,BLOCK:tl.constexpr):
        slot=tl.program_id(0)
        blk=tl.program_id(1)
        b=slot//K
        j=slot%K
        idx=tl.load(ids+b*I0+j*I1)
        live=tl.load(valid+b*V0+j*V1)
        o=blk*BLOCK+tl.arange(0,BLOCK)
        total=C*TILE*TILE
        ch=o//(TILE*TILE)
        loc=o%(TILE*TILE)
        yy=(idx//(W//TILE))*TILE+loc//TILE
        xx=(idx%(W//TILE))*TILE+loc%TILE
        ok=(o<total)&live
        value=tl.load(updates+slot*total+o,mask=o<total,other=0)
        tl.store(out+b*S0+ch*S1+yy*S2+xx*S3,value,mask=ok)


def _fast_stage(self, layers, field, old, ids, valid, tile, dense_reference):
    if (dense_reference or triton is None or field.device.type != 'cuda'
            or torch.is_grad_enabled() or (ids.shape[1] > 64 and ids.shape[1] not in (128, 256, 512))):
        return self._prod_fast_original_stage(layers, field, old, ids, valid, tile, dense_reference)
    b, _, h, w = field.shape
    k = ids.shape[1]
    if k == 0:
        return old
    self._prod_fast_calls += 1
    outputs = []
    for block, cached in zip(layers, old, strict=True):
        c = field.shape[1]
        patch = torch.empty((b*k,c,tile+2,tile+2),device=field.device,dtype=field.dtype)
        count=c*(tile+2)*(tile+2)
        _read_kernel[(b*k,triton.cdiv(count,256))](field,ids,valid,patch,
            *field.stride(),*ids.stride(),*valid.stride(),h,w,c,k,tile,256)
        update = block(patch).contiguous()
        # Clone preserves input cache and its memory format; Triton only writes
        # unique live tile cores and performs the destination dtype conversion.
        # A captured deployment step owns this stream's buffers. The patch
        # above already holds all input values needed for this layer.
        result = cached if getattr(self, '_direct_graph_write', False) else cached.clone(memory_format=torch.preserve_format)
        count = update.shape[1]*tile*tile
        _write_kernel[(b*k,triton.cdiv(count,256))](update,ids,valid,result,
            *result.stride(),*ids.stride(),*valid.stride(),w,update.shape[1],k,tile,256)
        field = result
        outputs.append(result)
    return tuple(outputs)


def enable_fast(model):
    """Enable optional fast path in place; idempotent, state keys unchanged."""
    shallow = model.shallow
    if not hasattr(shallow, '_prod_fast_original_stage'):
        shallow._prod_fast_original_stage = shallow._stage
        shallow._prod_fast_calls = 0
        shallow._stage = types.MethodType(_fast_stage, shallow)
    return model


def disable_fast(model):
    shallow = model.shallow
    if hasattr(shallow, '_prod_fast_original_stage'):
        shallow._stage = shallow._prod_fast_original_stage
        del shallow._prod_fast_original_stage
        del shallow._prod_fast_calls
    return model
