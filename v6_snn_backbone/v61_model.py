"""V6.1: cached cross-tile C4/C5 residual hierarchies with spatial memory."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from v4.detector import PointGroupNorm
from .modern_model import Model as ModernModel
from .modern_shallow import ModernBlock,read_masked_core
from .prod_model import _decode_stream_tree,_encode_stream_tree
try:
    import triton
    import triton.language as tl
except ImportError:
    triton=None
    tl=None

if triton is not None:
    @triton.jit(do_not_specialize=['K'])
    def _v61_read(FIELD,IDS,VALID,OUT,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,S3:tl.constexpr,
                  I0:tl.constexpr,I1:tl.constexpr,V0:tl.constexpr,V1:tl.constexpr,
                  H:tl.constexpr,W:tl.constexpr,C:tl.constexpr,K,
                  TILE:tl.constexpr,HALO:tl.constexpr,BLOCK:tl.constexpr):
        slot=tl.program_id(0);block=tl.program_id(1);b=slot//K;j=slot%K
        ident=tl.load(IDS+b*I0+j*I1);live=tl.load(VALID+b*V0+j*V1)
        side=TILE+2*HALO;o=block*BLOCK+tl.arange(0,BLOCK);total=C*side*side
        ch=o//(side*side);pos=o%(side*side)
        yy=(ident//(W//TILE))*TILE+pos//side-HALO
        xx=(ident%(W//TILE))*TILE+pos%side-HALO
        inside=(o<total)&live&(yy>=0)&(yy<H)&(xx>=0)&(xx<W)
        value=tl.load(FIELD+b*S0+ch*S1+yy*S2+xx*S3,mask=inside,other=0)
        tl.store(OUT+slot*total+o,value,mask=o<total)

    @triton.jit(do_not_specialize=['K'])
    def _v61_write(DEST,IDS,VALID,UPDATE,S0:tl.constexpr,S1:tl.constexpr,S2:tl.constexpr,S3:tl.constexpr,
                   I0:tl.constexpr,I1:tl.constexpr,V0:tl.constexpr,V1:tl.constexpr,
                   W:tl.constexpr,C:tl.constexpr,K,TILE:tl.constexpr,BLOCK:tl.constexpr):
        slot=tl.program_id(0);block=tl.program_id(1);b=slot//K;j=slot%K
        ident=tl.load(IDS+b*I0+j*I1);live=tl.load(VALID+b*V0+j*V1)
        o=block*BLOCK+tl.arange(0,BLOCK);total=C*TILE*TILE
        ch=o//(TILE*TILE);pos=o%(TILE*TILE)
        yy=(ident//(W//TILE))*TILE+pos//TILE
        xx=(ident%(W//TILE))*TILE+pos%TILE
        value=tl.load(UPDATE+slot*total+o,mask=(o<total)&live,other=0)
        tl.store(DEST+b*S0+ch*S1+yy*S2+xx*S3,value,mask=(o<total)&live)


class V61Downsample(nn.Conv2d):
    def _conv_forward(self, x, weight, bias):
        if x.is_cuda and x.dtype==torch.float32 and not torch.is_autocast_enabled('cuda'):
            # Dense maps and compact tiles use the same FP32 cuDNN layout.
            x,weight=x.contiguous(),weight.contiguous()
        return super()._conv_forward(x,weight,bias)


class Model(ModernModel):
    def __init__(self,theta=.05,classes=10):
        super().__init__(theta=theta,classes=classes,expansion=3,downsample=V61Downsample)
        del self.in16,self.in32,self.stage16
        self.c4_down=V61Downsample(192,256,2,stride=2)
        self.c4_norm=PointGroupNorm(256)
        self.c4_blocks=nn.ModuleList([ModernBlock(256,3) for _ in range(4)])
        self.c5_down=V61Downsample(256,384,2,stride=2)
        self.c5_norm=PointGroupNorm(384)
        self.c5_blocks=nn.ModuleList([ModernBlock(384,3) for _ in range(2)])
        # self.stage32 retains two 384-channel, 8-head residual attention blocks.

    @staticmethod
    def _box_distances(logits,stride):
        if logits.dtype==torch.float32:
            # Evaluate softplus in FP32 without exp of a positive logit.
            return torch.logaddexp(logits,torch.zeros_like(logits))*stride
        return ModernModel._box_distances(logits,stride)

    @staticmethod
    def _sincos(y,x,dtype,height,width):
        frequency=torch.exp(torch.arange(96,device=y.device,dtype=torch.float32)*(-math.log(10000.)/96))
        # Absolute P5 cell-center coordinates: an adjacent cell has the same
        # phase increment for both training and deployment image sizes.
        ay=(y.float()+.5)[...,None]*frequency
        ax=(x.float()+.5)[...,None]*frequency
        return torch.cat((ay.sin(),ay.cos(),ax.sin(),ax.cos()),-1).to(dtype)

    def _memory_neighborhood(self,memory,ids,height,width,position_table=None):
        b,k=ids.shape;c=memory.shape[-1]
        y,x=ids//width,ids%width
        yy=y[...,None]+self.neighbor_dy
        xx=x[...,None]+self.neighbor_dx
        inside=(yy>=0)&(yy<height)&(xx>=0)&(xx<width)
        idx=yy.clamp(0,height-1)*width+xx.clamp(0,width-1)
        values=memory.gather(1,idx.flatten(1)[...,None].expand(-1,-1,c)).reshape(b,k,9,c)
        position=(self._sincos(yy,xx,values.dtype,height,width) if position_table is None
                  else position_table[idx])
        return values,position,inside

    def _attention(self,c5,old,ids,valid,height,width,*,direct=False,position_table=None):
        b,k=ids.shape
        query=self._gather(c5.flatten(2).transpose(1,2),ids)
        position=(self._sincos(ids//width,ids%width,query.dtype,height,width) if position_table is None
                  else position_table[ids])
        prior,prior_pos,inside=self._memory_neighborhood(old,ids,height,width,position_table)
        old_values=prior.reshape(b*k,9,384)
        old_keys=(prior+prior_pos).reshape(b*k,9,384)
        old_mask=(~inside).reshape(b*k,9)
        for block in self.stage32:
            q=block.norm_self(query)
            keys=torch.cat((q+position,q.new_zeros((b,1,384))),1)
            values=torch.cat((q,q.new_zeros((b,1,384))),1)
            mask=torch.cat((~valid,valid.any(1,keepdim=True)),1)
            query=query+block.self_attn(q+position,keys,values,key_padding_mask=mask,need_weights=False)[0]
            q=block.norm_cross(query)
            cross=block.cross_attn((q+position).reshape(b*k,1,384),old_keys,old_values,
                                   key_padding_mask=old_mask,need_weights=False)[0]
            query=query+cross.reshape(b,k,384)
            query=query+block.ff(block.norm_ff(query))
        if direct:
            grid=old.transpose(1,2).reshape(b,384,height,width)
            self._direct_write(grid,query.reshape(b*k,384,1,1),ids,valid,1)
            return old
        return self._write(old,ids,query,valid)

    @staticmethod
    def _direct_read(field,ids,valid,tile,halo):
        if triton is None:raise RuntimeError('Triton required for V61 direct inference')
        b,c,h,w=field.shape;k=ids.shape[1];side=tile+2*halo
        output=torch.empty((b*k,c,side,side),device=field.device,dtype=field.dtype)
        total=c*side*side
        if k:_v61_read[(b*k,triton.cdiv(total,256))](field,ids,valid,output,
            *field.stride(),*ids.stride(),*valid.stride(),h,w,c,k,tile,halo,256)
        return output

    @staticmethod
    def _direct_write(dest,update,ids,valid,tile):
        if triton is None:raise RuntimeError('Triton required for V61 direct inference')
        b,c,_,w=dest.shape;k=ids.shape[1];update=update.contiguous()
        total=c*tile*tile
        if k:_v61_write[(b*k,triton.cdiv(total,256))](dest,ids,valid,update,
            *dest.stride(),*ids.stride(),*valid.stride(),w,c,k,tile,256)
        return dest

    def _direct_stage(self,layers,field,old,ids,valid,tile):
        outputs=[]
        for block,cached in zip(layers,old,strict=True):
            patch=self._direct_read(field,ids,valid,tile,1)
            update=block(patch)
            field=self._direct_write(cached,update,ids,valid,tile)
            outputs.append(field)
        return tuple(outputs)

    def _read_patches(self,field,ids,valid,tile):
        # Training must retain gradients to the current C3/C4 feature maps;
        # the custom masked Triton read is inference-only.
        if torch.is_grad_enabled():
            safe=torch.where(valid,ids,torch.zeros_like(ids))
            patches=self.shallow._cores(field,safe,tile)
            return torch.where(valid.reshape(-1,1,1,1),patches,torch.zeros_like(patches))
        return read_masked_core(field,ids,valid,tile)

    def _spatial_deep(self,c3,back,ids,valid,cold):
        k=ids.shape[1]
        direct=(not cold and getattr(self,'_v61_direct',False) and c3.is_cuda and not torch.is_grad_enabled())
        if direct:self._v61_direct_calls+=1
        if cold:
            down4=self.c4_norm(self.c4_down(c3))
            blocks4=self.shallow._dense_stage(self.c4_blocks,down4)
            down5=self.c5_norm(self.c5_down(blocks4[-1]))
            blocks5=self.shallow._dense_stage(self.c5_blocks,down5)
        else:
            down4=back['c4_down'];blocks4=tuple(back['c4_blocks'][str(i)] for i in range(4))
            down5=back['c5_down'];blocks5=tuple(back['c5_blocks'][str(i)] for i in range(2))
            if k:
                patch=self._direct_read(c3,ids,valid,4,0) if direct else self._read_patches(c3,ids,valid,4)
                update=self.c4_norm(self.c4_down(patch))
                down4=self._direct_write(down4,update,ids,valid,2) if direct else self.shallow._write_core(down4,update,ids,valid,2)
                blocks4=(self._direct_stage(self.c4_blocks,down4,blocks4,ids,valid,2) if direct else
                         self.shallow._stage(self.c4_blocks,down4,blocks4,ids,valid,2,False))
                patch=self._direct_read(blocks4[-1],ids,valid,2,0) if direct else self._read_patches(blocks4[-1],ids,valid,2)
                update=self.c5_norm(self.c5_down(patch))
                down5=self._direct_write(down5,update,ids,valid,1) if direct else self.shallow._write_core(down5,update,ids,valid,1)
                blocks5=(self._direct_stage(self.c5_blocks,down5,blocks5,ids,valid,1) if direct else
                         self.shallow._stage(self.c5_blocks,down5,blocks5,ids,valid,1,False))
        return down4,blocks4,down5,blocks5,direct

    def _deep(self,c3,back,ids,valid,cold,*,position_table=None,motion=None):
        down4,blocks4,down5,blocks5,direct=self._spatial_deep(c3,back,ids,valid,cold)
        b,_,th,tw=down5.shape
        memory=blocks5[-1].flatten(2).transpose(1,2) if cold else back['memory32']
        if ids.shape[1]:memory=self._attention(blocks5[-1],memory,ids,valid,th,tw,direct=direct,
                                    position_table=position_table)
        c4=blocks4[-1]
        c5=memory.transpose(1,2).reshape(b,384,th,tw)
        caches={'c4_down':down4,'c4_blocks':{str(i):v for i,v in enumerate(blocks4)},
                'c5_down':down5,'c5_blocks':{str(i):v for i,v in enumerate(blocks5)},
                'memory32':memory}
        return (c3,c4,c5),caches

    def _features_one(self,image,state=None,bucket=512,preview=None,host_capacity=None):
        if bucket is not None and bucket not in self.BUCKETS:raise ValueError('unsupported bucket')
        preview=self.route_preview(image,state) if preview is None else preview
        cold=state is None
        sh=None if cold else _decode_stream_tree(state['shallow'])
        if not cold:sh['threshold']=preview['threshold']
        _,c3,sh,info=self.shallow(image,sh,k=bucket,threshold=None if cold else preview['threshold'],
            route_precomputed=None if cold else preview,host_capacity=host_capacity)
        features,caches=self._deep(c3,state,info['indices'],info['valid'],cold,motion=preview)
        back={'shallow':_encode_stream_tree(sh),'low':preview['low'],
              'heat':caches['memory32'].float().square().mean(-1).sqrt().clamp(0,1),**caches}
        out={'active':info['active'],'active_count':info['active'].sum(1),'indices':info['indices'],
             'valid':info['valid'],'spikes':info['spikes'],'dropped':info['dropped'],
             'overflow':info['dropped']>0,'executed_slots':info['executed_slots'],'bucket':bucket,
             'cold':cold,'shift_index':preview['shift_index'],'threshold_used':preview.get('threshold')}
        return features,back,out

    def deep_from_committed(self,image,back,preview,ids,valid,bucket,*,position_table=None):
        """Single full-bucket deep pass after the eight shallow graph barriers."""
        if image.shape[0]!=1 or ids.ndim!=2 or ids.shape!=valid.shape:
            raise ValueError('B1 and matching ids/valid required')
        sh=_decode_stream_tree(back['shallow']);c3=sh['blocks3'][-1]
        features,caches=self._deep(c3,back,ids,valid,False,position_table=position_table,motion=preview)
        b,_,h,w=image.shape;n=(h//32)*(w//32);k=ids.shape[1]
        scratch=n+torch.arange(k,device=image.device)[None,:]
        address=torch.where(valid,ids,scratch.expand(b,-1))
        transmitted=torch.zeros((b,n+k),device=image.device,dtype=torch.bool).scatter(1,address,valid)[:,:n]
        spikes=torch.where(transmitted,preview['membrane'].sign(),0.)
        sh=dict(sh);sh.update(c2=sh['blocks2'][-1],c3=c3,
            previous=F.avg_pool2d(image if image.dtype==torch.float64 else image.float(),32),
            residual=preview['membrane']-spikes*preview['threshold'],threshold=preview['threshold'])
        new={'shallow':_encode_stream_tree(sh),'low':preview['low'],
             'heat':caches['memory32'].float().square().mean(-1).sqrt().clamp(0,1),**caches}
        dropped=preview['active'].sum(1)-valid.sum(1)
        info={'active':preview['active'],'active_count':preview['active'].sum(1),'indices':ids,'valid':valid,
              'spikes':spikes,'dropped':dropped,'overflow':dropped>0,'executed_slots':k,
              'bucket':bucket,'cold':False,'shift_index':preview['shift_index'],'threshold_used':preview['threshold']}
        return features,new,info


def features_from_state(state,th,tw):
    """Read committed C3/C4/C5 from an outer or bare V61 stream state."""
    back=state.get('backbone',state)
    sh=_decode_stream_tree(back['shallow'])
    b=back['memory32'].shape[0]
    return (sh['c3'],back['c4_blocks']['3'],
            back['memory32'].transpose(1,2).reshape(b,384,th,tw))


def enable_deployment(model,*,mutable_cache=False):
    from .zero_model import enable_deployment as enable_zero
    enable_zero(model,mutable_cache=mutable_cache)
    model._v61_direct=True
    model._v61_direct_calls=0
    if hasattr(model,'enable_inference_kernels'):
        model.enable_inference_kernels()
    return model


ProdModel=Model
V61Model=Model
