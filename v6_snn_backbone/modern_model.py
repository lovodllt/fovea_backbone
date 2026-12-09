"""Modern shallow architecture over the native exact-live zero-head backbone."""
from .zero_model import Model as ZeroModel
from .modern_shallow import ModernShallow
from .prod_model import _decode_stream_tree, _encode_stream_tree
import torch
from torch.nn import functional as F


class Model(ZeroModel):
    def __init__(self,theta=.05,classes=10,expansion=3,downsample=torch.nn.Conv2d):
        super().__init__(theta=theta,classes=classes)
        self.shallow=ModernShallow(theta=theta,expansion=expansion,downsample=downsample)

    def feature_update(self,image,backbone_state,preview,exact_ids):
        """One exact-K warm backbone step; graph caller supplies all live IDs."""
        if exact_ids.ndim!=2 or exact_ids.shape[0]!=1:
            raise ValueError('exact_ids must have shape [1,K]')
        route=dict(preview)
        route['exact_ids']=exact_ids
        k=exact_ids.shape[1]
        return super().forward_features(image,backbone_state,0 if k==0 else None,route,k if k else None)

    def deep_from_committed(self,image,back,preview,ids,valid,bucket):
        """One full-set deep update after all eight shallow stage barriers.

        `back` owns graph-stable shallow caches already updated in place;
        `ids,valid` cover the complete static bucket. P5 attention is called
        once per layer over the entire bucket with padded keys masked.
        Returns (C3/C4/C5, next_back, info); caller commits next_back to graph
        state. No shallow convolution or per-chunk deep computation occurs.
        """
        if image.shape[0]!=1 or ids.ndim!=2 or ids.shape[0]!=1 or ids.shape!=valid.shape:
            raise ValueError('expected B1, ids/valid [1,K]')
        if valid.dtype!=torch.bool or ids.dtype!=torch.long:
            raise ValueError('ids LongTensor and valid bool required')
        b,_,h,w=image.shape;th,tw=h//32,w//32;h16,w16=h//16,w//16
        sh=_decode_stream_tree(back['shallow'])
        # Use terminal per-block caches explicitly; caller need not rely on
        # Python aliasing between convenience c2/c3 and block entries.
        c3=sh['blocks3'][-1];mem16=back['memory16'];mem32=back['memory32']
        k=ids.shape[1]
        if k:
            yy,xx=ids//tw,ids%tw
            base=yy*2*w16+xx*2
            offsets=torch.stack((self.tile_xy[0],self.tile_xy[1],self.tile_xy[0]+w16,self.tile_xy[1]+w16))
            ids16=(base[...,None]+offsets).reshape(b,k*4)
            valid16=valid[...,None].expand(-1,-1,4).reshape(b,k*4)
            y3=yy[...,None,None]*4+self.tile_xy[None,None,:,None]
            x3=xx[...,None,None]*4+self.tile_xy[None,None,None,:]
            ids3=(y3*(w//8)+x3).reshape(b,k*16)
            patch=self._gather(c3.flatten(2).transpose(1,2),ids3)
            patch=patch.reshape(b*k,4,4,192).permute(0,3,1,2)
            current16=self.in16(F.avg_pool2d(patch,2).flatten(2).transpose(1,2))
            prior16=self._gather(mem16,ids16).reshape(b*k,4,256)
            for block in self.stage16:
                current16=block(current16,prior16)
            mem16=self._write(mem16,ids16,current16.reshape(b,k*4,256),valid16)
            current32=self.in32(current16.mean(1)).reshape(b,k,384)
            old32=self._neighbors(mem32,ids,th,tw).reshape(b*k,9,384)
            for block in self.stage32:
                q=block.norm_self(current32)
                keys=torch.cat((q,q.new_zeros((b,1,384))),1)
                mask=torch.cat((~valid,valid.any(1,keepdim=True)),1)
                current32=current32+block.self_attn(q,keys,keys,key_padding_mask=mask,need_weights=False)[0]
                q=block.norm_cross(current32).reshape(b*k,1,384)
                current32=current32+block.cross_attn(q,old32,old32,need_weights=False)[0].reshape(b,k,384)
                current32=current32+block.ff(block.norm_ff(current32))
            mem32=self._write(mem32,ids,current32,valid)
        active=preview['active'];membrane=preview['membrane'];n=th*tw
        transmitted=torch.zeros((b,n+k),device=image.device,dtype=torch.bool)
        scratch=n+torch.arange(k,device=image.device)[None,:]
        address=torch.where(valid,ids,scratch.expand(b,-1))
        transmitted=transmitted.scatter(1,address,valid)[:,:n]
        spikes=torch.where(transmitted,membrane.sign(),0.)
        residual=membrane-spikes*preview['threshold']
        sh=dict(sh)
        sh.update(c2=sh['blocks2'][-1],c3=c3,
                  previous=F.avg_pool2d(image if image.dtype==torch.float64 else image.float(),32),
                  residual=residual,threshold=preview['threshold'])
        features=(c3,mem16.transpose(1,2).reshape(b,256,h16,w16),
                  mem32.transpose(1,2).reshape(b,384,th,tw))
        next_back={'shallow':_encode_stream_tree(sh),'low':preview['low'],
                   'heat':mem32.float().square().mean(-1).sqrt().clamp(0,1),
                   'memory16':mem16,'memory32':mem32}
        dropped=active.sum(1)-valid.sum(1)
        info={'active':active,'active_count':active.sum(1),'indices':ids,'valid':valid,
              'spikes':spikes,'dropped':dropped,'overflow':dropped>0,
              'executed_slots':k,'bucket':bucket,'cold':False,
              'shift_index':preview['shift_index'],'threshold_used':preview['threshold']}
        return features,next_back,info

    def step_exact(self,image,state,preview,exact_ids,*,valid_rects=None,mutable_cache=True):
        """Warm exact-K graph entry. K0 bypasses all shallow/deep/head convs."""
        if state is None:raise ValueError('cold frame must use step')
        features,back,info=self.feature_update(image,state['backbone'],preview,exact_ids)
        k=exact_ids.shape[1]
        preds=state['preds']
        if k>512:
            dense=self.dense_predictions(features)
            logits,indices=self._gather_dense_predictions(dense,features,exact_ids)
            live=info['valid']
            preds=self._update_preds(preds,indices,live,logits,mutable_override=mutable_cache)
        elif k:
            preds=self.native_update(features,preds,exact_ids,mutable_cache=mutable_cache)
        if valid_rects is None:
            h,w=image.shape[-2:]
            import torch
            valid_rects=torch.empty((1,4),device=image.device,dtype=torch.float32)
            valid_rects[:,:2].zero_();valid_rects[:,2].fill_(w);valid_rects[:,3].fill_(h)
        return self._raw(preds,features,valid_rects),{'backbone':back,'preds':preds},info


def enable_deployment(model,*,mutable_cache=False):
    """Reuse validated shallow tile gather/write; native point head unchanged."""
    from .zero_model import enable_deployment as enable_zero
    return enable_zero(model,mutable_cache=mutable_cache)


ProdModel=Model
ModernModel=Model
