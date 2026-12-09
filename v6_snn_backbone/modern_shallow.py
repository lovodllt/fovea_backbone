"""Modern nonoverlapping stem and six exactly cached active-tile blocks."""
import torch
from torch import nn
from torch.nn import functional as F
from v4.detector import PointGroupNorm
from .prod_shallow import ProdShallow


class ModernBlock(nn.Module):
    """Depthwise halo convolution and per-point inverted residual."""
    def __init__(self,channels,expansion=3):
        super().__init__()
        self.dw=nn.Conv2d(channels,channels,3,groups=channels)
        self.norm=PointGroupNorm(channels)
        self.expand=nn.Conv2d(channels,channels*expansion,1)
        self.shrink=nn.Conv2d(channels*expansion,channels,1)
        self.gamma=nn.Parameter(torch.full((1,channels,1,1),.01))

    def forward(self,x,dense=False):
        core=x if dense else x[...,1:-1,1:-1]
        z=self.dw(F.pad(x,(1,1,1,1)) if dense else x)
        z=self.norm(z)
        z=self.shrink(F.gelu(self.expand(z)))
        return core+self.gamma*z


class ModernShallow(ProdShallow):
    """32px physical tiles; warm graph requires precompacted exact live IDs.

    Cache ABI includes stem/down and per-block tensors. Caller-supplied
    preview['exact_ids'] must be unique, in bounds and contain only active IDs.
    Dynamic eager fallback compacts activity and may synchronize the host.
    """
    def __init__(self,widths=(96,192),theta=.05,leak=.75,expansion=3,downsample=nn.Conv2d):
        # Use nn.Module init directly, avoid instantiating the legacy stem.
        nn.Module.__init__(self)
        if tuple(widths)!=(96,192):raise ValueError('modern widths fixed to (96,192)')
        if not 0 < theta or not 0 <= leak < 1:raise ValueError('invalid LIF constants')
        self.theta,self.leak=theta,leak
        self.stem=nn.Conv2d(3,96,4,stride=4)
        self.stem_norm=PointGroupNorm(96)
        self.down=downsample(96,192,2,stride=2)
        self.down_norm=PointGroupNorm(192)
        self.blocks2=nn.ModuleList([ModernBlock(96,expansion) for _ in range(3)])
        self.blocks3=nn.ModuleList([ModernBlock(192,expansion) for _ in range(3)])

    @staticmethod
    def _cores(field,ids,tile):
        b,c,h,w=field.shape;k=ids.shape[1]
        yy=(ids//(w//tile))*tile;xx=(ids%(w//tile))*tile
        d=torch.arange(tile,device=field.device)
        index=(yy[...,None,None]*w+xx[...,None,None]+d[None,None,:,None]*w+d[None,None,None,:]).reshape(b,k*tile*tile)
        patch=field.flatten(2).gather(2,index[:,None].expand(-1,c,-1))
        return patch.reshape(b,c,k,tile,tile).transpose(1,2).reshape(b*k,c,tile,tile)

    @staticmethod
    def _write_core(cache,updates,ids,valid,tile):
        b,c,h,w=cache.shape;k=ids.shape[1]
        yy=(ids//(w//tile))*tile;xx=(ids%(w//tile))*tile
        d=torch.arange(tile,device=cache.device)
        index=(yy[...,None,None]*w+xx[...,None,None]+d[None,None,:,None]*w+d[None,None,None,:]).reshape(b,k*tile*tile)
        mask=valid[...,None].expand(-1,-1,tile*tile).reshape(b,k*tile*tile)
        scratch=h*w+torch.arange(k*tile*tile,device=cache.device)[None,:]
        index=torch.where(mask,index,scratch.expand(b,-1))
        value=updates.reshape(b,k,c,tile*tile).transpose(1,2).reshape(b,c,-1).to(cache.dtype)
        return F.pad(cache.flatten(2),(0,k*tile*tile)).scatter(2,index[:,None].expand(-1,c,-1),value)[...,:h*w].reshape_as(cache)

    def forward(self,rgb,state=None,k=512,threshold=None,*,route_precomputed=None,
                host_capacity=None,route_hint=None,dense_reference=False):
        b,c,h,w=rgb.shape
        if c!=3 or h%32 or w%32 or (k is not None and k not in self.BUCKETS):
            raise ValueError('expected RGB with 32-aligned dimensions and supported bucket')
        n=(h//32)*(w//32)
        low=F.avg_pool2d(rgb if rgb.dtype==torch.float64 else rgb.float(),32)
        old_theta=low.new_full((b,n),self.theta) if state is None else state['threshold']
        next_theta=old_theta if threshold is None else torch.as_tensor(threshold,device=rgb.device,dtype=low.dtype).expand(b,n).clamp_min(torch.finfo(low.dtype).eps)
        if state is None:
            stem=self.stem_norm(self.stem(rgb))
            blocks2=self._dense_stage(self.blocks2,stem)
            down=self.down_norm(self.down(blocks2[-1]))
            blocks3=self._dense_stage(self.blocks3,down)
            ids=torch.arange(n,device=rgb.device).expand(b,-1)
            valid=active=torch.ones_like(ids,dtype=torch.bool)
            residual=spikes=low.new_zeros((b,n))
        else:
            if b!=1:raise ValueError('warm B>1 is handled per stream by modern_model')
            preview=self.route_preview(rgb,state,route_hint) if route_precomputed is None else route_precomputed
            active,membrane=preview['active'],preview['membrane']
            exact=preview.get('exact_ids')
            if k==0:
                ids=torch.empty((b,0),device=rgb.device,dtype=torch.long)
            elif exact is not None:
                if exact.ndim!=2 or exact.shape[0]!=1 or exact.dtype!=torch.long:
                    raise ValueError('preview exact_ids must be 1xK LongTensor')
                if host_capacity is not None and exact.shape[1]!=host_capacity:
                    raise ValueError('exact IDs and host capacity mismatch')
                ids=exact
            else:
                if rgb.is_cuda and torch.cuda.is_current_stream_capturing():
                    raise RuntimeError('warm graph needs preview exact_ids without padding')
                cap=n if k is None else min(k,n)
                ranked=torch.argsort(membrane.abs().masked_fill(~active,-torch.inf),dim=1,descending=True,stable=True)[:,:cap]
                ids=ranked[active.gather(1,ranked)].reshape(1,-1)
            valid=active.gather(1,ids)
            if exact is not None and rgb.is_cuda:
                torch._assert_async(valid.all(),'exact_ids contains inactive tile')
            transmitted=torch.zeros_like(active).scatter(1,ids,valid)
            spikes=torch.where(transmitted,membrane.sign(),0.)
            residual=membrane-spikes*old_theta
            if ids.shape[1]:
                stem_patch=self.stem_norm(self.stem(self._cores(rgb,ids,32)))
                stem=self._write_core(state['stem'],stem_patch,ids,valid,8)
                blocks2=self._stage(self.blocks2,stem,state['blocks2'],ids,valid,8,dense_reference)
                down_patch=self.down_norm(self.down(self._cores(blocks2[-1],ids,8)))
                down=self._write_core(state['down'],down_patch,ids,valid,4)
                blocks3=self._stage(self.blocks3,down,state['blocks3'],ids,valid,4,dense_reference)
            else:
                stem,down=state['stem'],state['down']
                blocks2,blocks3=state['blocks2'],state['blocks3']
        c2,c3=blocks2[-1],blocks3[-1]
        new={'stem':stem,'down':down,'blocks2':blocks2,'blocks3':blocks3,'c2':c2,'c3':c3,
             'previous':low,'residual':residual,'threshold':next_theta}
        dropped=active.sum(1)-valid.sum(1)
        info={'indices':ids,'valid':valid,'active':active,'spikes':spikes,'dropped':dropped,
              'overflow':dropped>0,'executed_slots':ids.shape[1],'exact_active_fallback':k is None,'cold':state is None}
        return c2,c3,new,info


Shallow=ModernShallow

# Selected non-overlapping core gather for graph-owned stem/down caches.
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None

if triton is not None:
    @triton.jit
    def _read_core_kernel(SRC,IDS,LIVE,OUT,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,S3:tl.constexpr,
                          I0:tl.constexpr,I1:tl.constexpr,V0:tl.constexpr,V1:tl.constexpr,W:tl.constexpr,C:tl.constexpr,K:tl.constexpr,
                          TILE:tl.constexpr,BLOCK:tl.constexpr):
        slot=tl.program_id(0);block=tl.program_id(1)
        batch=slot//K;j=slot%K
        ident=tl.load(IDS+batch*I0+j*I1)
        live=tl.load(LIVE+batch*V0+j*V1)
        o=block*BLOCK+tl.arange(0,BLOCK);total=C*TILE*TILE
        ch=o//(TILE*TILE);pos=o%(TILE*TILE)
        yy=(ident//(W//TILE))*TILE+pos//TILE
        xx=(ident%(W//TILE))*TILE+pos%TILE
        value=tl.load(SRC+batch*S0+ch*S1+yy*S2+xx*S3,mask=(o<total)&live,other=0)
        tl.store(OUT+slot*total+o,value,mask=o<total)



def read_masked_core(field,ids,valid,tile):
    """Read B1 static tile slots [K,C,tile,tile], zero invalid slots.

    A zero-length K returns an empty tensor without launching a kernel. IDs for
    live slots must be in range; invalid IDs may be arbitrary. Handles real
    input strides, including channels-last, without full-frame padding.
    """
    if field.ndim!=4 or field.shape[0]!=1 or ids.ndim!=2 or ids.shape[0]!=1:
        raise ValueError('expected B1 field and 1xK IDs')
    if ids.dtype!=torch.long or valid.dtype!=torch.bool or ids.shape!=valid.shape:
        raise ValueError('IDs/valid must be matching long/bool tensors')
    if tile<1 or field.shape[-2]%tile or field.shape[-1]%tile:
        raise ValueError('field dimensions must be divisible by tile')
    _,channels,_,width=field.shape
    k=ids.shape[1]
    if not k:return field.new_empty((0,channels,tile,tile))
    if field.is_cuda:
        if triton is None:raise RuntimeError('Triton required for CUDA masked gather')
        patch=torch.empty((k,channels,tile,tile),device=field.device,dtype=field.dtype)
        total=channels*tile*tile
        _read_core_kernel[(k,triton.cdiv(total,256))](field,ids,valid,patch,
            *field.stride(),*ids.stride(),*valid.stride(),width,channels,k,tile,256)
        return patch
    safe=torch.where(valid,ids,torch.zeros_like(ids))
    patch=ModernShallow._cores(field,safe,tile)
    return torch.where(valid.reshape(k,1,1,1),patch,torch.zeros_like(patch))

def _update_stage_masked(self,stage_index,image,SH,exact_ids,valid):
    """In-place single-stage exact-live update for stage-major graph replay.

    SH is `_decode_stream_tree(back['shallow'])`; exact_ids [1,K] contains
    unique, in-bounds, genuinely active IDs only. Call all chunks of stage i
    before any chunk of i+1. No LIF/route state or head is touched here.
    CUDA path uses Triton core/halo gather and direct valid writes; CPU path is
    solely a no-grad numerical reference.
    """
    if torch.is_grad_enabled():raise RuntimeError('update_stage is inference-only')
    if stage_index not in range(8):raise ValueError('stage index must be 0..7')
    if image.shape[0]!=1 or exact_ids.ndim!=2 or exact_ids.shape[0]!=1 or exact_ids.dtype!=torch.long:
        raise ValueError('expected B1 image and 1xK LongTensor IDs')
    if valid.shape!=exact_ids.shape or valid.dtype!=torch.bool:
        raise ValueError('valid must be a matching bool tensor')
    k=exact_ids.shape[1]
    if not k:return
    if stage_index==0:
        field=image;src_tile=32;dest_tile=8;dest=SH['stem'];op='stem'
    elif 1<=stage_index<=3:
        field=SH['stem'] if stage_index==1 else SH['blocks2'][stage_index-2]
        src_tile=dest_tile=8;dest=SH['blocks2'][stage_index-1];op='block2'
    elif stage_index==4:
        field=SH['blocks2'][-1];src_tile=8;dest_tile=4;dest=SH['down'];op='down'
    else:
        field=SH['down'] if stage_index==5 else SH['blocks3'][stage_index-6]
        src_tile=dest_tile=4;dest=SH['blocks3'][stage_index-5];op='block3'
    b,c,h,w=field.shape
    if field.is_cuda:
        if triton is None:raise RuntimeError('Triton required for direct graph update')
        from .prod_fast import _read_kernel,_write_kernel
        halo=op in ('block2','block3')
        side=src_tile+2 if halo else src_tile
        patch=torch.empty((k,c,side,side),device=field.device,dtype=field.dtype)
        total=c*side*side
        if halo:
            _read_kernel[(k,triton.cdiv(total,256))](field,exact_ids,valid,patch,
                *field.stride(),*exact_ids.stride(),*valid.stride(),h,w,c,k,src_tile,256)
        else:
            _read_core_kernel[(k,triton.cdiv(total,256))](field,exact_ids,valid,patch,
                *field.stride(),*exact_ids.stride(),*valid.stride(),w,c,k,src_tile,256)
    else:
        if op in ('block2','block3'):
            halo,inside,_=self._addresses(exact_ids,valid,h,w,src_tile)
            patch=field.flatten(2).gather(2,halo[:,None].expand(-1,c,-1))
            patch=torch.where(inside[:,None],patch,0).reshape(1,c,k,src_tile+2,src_tile+2).transpose(1,2).reshape(k,c,src_tile+2,src_tile+2)
        else:
            safe=torch.where(valid,exact_ids,torch.zeros_like(exact_ids))
            patch=self._cores(field,safe,src_tile)
            patch=torch.where(valid.reshape(k,1,1,1),patch,torch.zeros_like(patch))
    if op=='stem':update=self.stem_norm(self.stem(patch))
    elif op=='down':update=self.down_norm(self.down(patch))
    elif op=='block2':update=self.blocks2[stage_index-1](patch)
    else:update=self.blocks3[stage_index-5](patch)
    update=update.contiguous()
    if field.is_cuda:
        total=update.shape[1]*dest_tile*dest_tile
        _write_kernel[(k,triton.cdiv(total,256))](update,exact_ids,valid,dest,
            *dest.stride(),*exact_ids.stride(),*valid.stride(),dest.shape[-1],update.shape[1],k,dest_tile,256)
    else:
        dest.copy_(self._write_core(dest,update,exact_ids,valid,dest_tile))


def _update_stage(self,stage_index,image,SH,exact_ids):
    return _update_stage_masked(self,stage_index,image,SH,exact_ids,
                                torch.ones_like(exact_ids,dtype=torch.bool))


ModernShallow.update_stage = _update_stage
ModernShallow.update_stage_masked = _update_stage_masked
