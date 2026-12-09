"""Pointwise V6 detector: no FPN smoothing, persistent per-point predictions."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from v4.detector import DetectionHead, PointGroupNorm
from .prod_model import Model as Base, _slice_tree, _merge_tree
from .wide_route import fast_step as wide_fast_step


class PointTower(nn.Module):
    def __init__(self,width=128):
        super().__init__()
        self.convs=nn.ModuleList([nn.Linear(width,width) for _ in range(4)])
        self.norms=nn.ModuleList([PointGroupNorm(width) for _ in range(4)])

    def forward(self,x,live=None):
        for layer,norm in zip(self.convs,self.norms,strict=True):
            x=layer(x)
            x=F.relu(norm(x.transpose(1,2).unsqueeze(-1)).squeeze(-1).transpose(1,2))
        return x


class PointHead(DetectionHead):
    def __init__(self):
        super().__init__(128,sparse=False)
        self.cls_tower=PointTower();self.box_tower=PointTower()
        self.classifier=nn.Linear(128,10);self.regressor=nn.Linear(128,4);self.centerness=nn.Linear(128,1)
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.normal_(m.weight,std=.01);nn.init.zeros_(m.bias)
        nn.init.constant_(self.classifier.bias,-math.log(99))
        nn.init.constant_(self.regressor.bias,math.log(math.expm1(2)))

    def raw_logits(self,points,live=None):
        cls=self.cls_tower(points,live);box=self.box_tower(points,live)
        return {'cls':self.classifier(cls),'box_logits':self.regressor(box),'ctr':self.centerness(box)}


class Model(Base):
    """Three-level point head; raw box logits persist alongside decoded distances."""
    def __init__(self,theta=.05,classes=10):
        super().__init__(theta,classes)
        del self.smooth3,self.smooth4,self.smooth5
        self.head=PointHead()
        self._fpn_accumulation = "native_dtype"
        self._zero_native_calls = 0
        self._zero_native_rows = 0

    def fast_step(self,image,state=None):
        return wide_fast_step(self,image,None if state is None else state.get('backbone',state))

    def route_preview(self,image,state=None,fast=None):
        return super().route_preview(image,None if state is None else state.get('backbone',state),fast)

    @staticmethod
    def _selected(field,ids,tile):
        b,c,h,w=field.shape;k=ids.shape[1]
        yy=(ids//(w//tile))*tile;xx=(ids%(w//tile))*tile
        d=torch.arange(tile,device=ids.device)
        idx=(yy[...,None,None]*w+xx[...,None,None]+d[None,None,:,None]*w+d[None,None,None,:]).reshape(b,k*tile*tile)
        points=field.flatten(2).transpose(1,2).gather(1,idx[...,None].expand(-1,-1,c))
        return points.reshape(b,k,tile*tile,c),idx

    def _linear(self,points,layer,valid):
        if getattr(self,'_zero_fast',False) and points.is_cuda and not torch.is_grad_enabled() and points.dtype != torch.float64:
            from .zero_ops import linear
            self._zero_fast_calls += 1
            return linear(points,layer.weight[:,:,0,0],layer.bias,valid,conv_round=True)
        return F.linear(points,layer.weight.flatten(1),layer.bias)

    def _head_points(self,points,valid):
        if not (getattr(self,'_zero_fast',False) and points.is_cuda and not torch.is_grad_enabled() and points.dtype != torch.float64):
            b,k,p,c=points.shape
            return {key:value.reshape(b,k,p,-1) for key,value in self.head.raw_logits(points.reshape(b,k*p,c),valid).items()}
        from .zero_ops import linear
        result={}
        for name,tower in (('cls',self.head.cls_tower),('box',self.head.box_tower)):
            x=points
            for layer,norm in zip(tower.convs,tower.norms,strict=True):
                x=linear(x,layer.weight,layer.bias,valid,norm=norm,relu=True)
            if name=='cls': result['cls']=linear(x,self.head.classifier.weight,self.head.classifier.bias,valid)
            else:
                result['box_logits']=linear(x,self.head.regressor.weight,self.head.regressor.bias,valid)
                result['ctr']=linear(x,self.head.centerness.weight,self.head.centerness.bias,valid)
        self._zero_fast_calls += 1
        return result

    def set_fpn_accumulation(self,mode):
        """Diagnostic candidate, never alters the independent native gold."""
        if mode not in ('native_dtype','fp32_sum','fp32_sum_then_cast'):
            raise ValueError('unknown FPN accumulation mode')
        self._fpn_accumulation=mode
        return self

    def _fpn_add(self,left,right):
        mode=self._fpn_accumulation
        if mode=='native_dtype':
            # CUDA autocast promotes native nearest-neighbor upsampling to FP32.
            # Preserve its promotion at both top-down additions; P5 stays BF16
            # until concatenation, and the first Linear receives autocast BF16.
            if left.is_cuda and torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') == torch.bfloat16:
                return left.float()+right.float()
            return left+right
        if left.dtype==torch.float64 or right.dtype==torch.float64:return left+right
        value=left.float()+right.float()
        return value if mode=='fp32_sum' else value.to(left.dtype)

    def _points(self,features,ids,valid):
        c3,c4,c5=features
        p3,i3=self._selected(c3,ids,4);p4,i4=self._selected(c4,ids,2);p5,i5=self._selected(c5,ids,1)
        z5=self._linear(p5,self.lateral5,valid)
        z4=self._fpn_add(self._linear(p4,self.lateral4,valid),z5)
        # Tile-major 2x2 c4 cells map to their 4x4 c3 nearest children.
        z4grid=z4.reshape(*z4.shape[:2],2,2,128)
        up4=z4grid.repeat_interleave(2,2).repeat_interleave(2,3).reshape(*z4.shape[:2],16,128)
        z3=self._fpn_add(self._linear(p3,self.lateral3,valid),up4)
        return torch.cat((z3,z4,z5),2),(i3,i4,i5)

    def dense_predictions(self,features):
        """Native full-grid oracle-compatible cold/overflow computation.

        Three real 1x1 Conv2d laterals are followed by nearest top-down and
        per-scale BxHWxC native Linear+PointGroupNorm. This is also the cold
        training path; it intentionally does not call the packed Triton head.
        """
        c3,c4,c5=features
        p5=self.lateral5(c5)
        p4=self.lateral4(c4)+F.interpolate(p5,size=c4.shape[-2:],mode='nearest')
        p3=self.lateral3(c3)+F.interpolate(p4,size=c3.shape[-2:],mode='nearest')
        result={}
        for level,(feature,stride) in enumerate(zip((p3,p4,p5),(8,16,32),strict=True)):
            logits=self.head.raw_logits(feature.flatten(2).transpose(1,2))
            box=logits['box_logits']
            result[str(level)]={**logits,'box':self._box_distances(box,stride)}
        return result

    @staticmethod
    def _box_distances(logits,stride):
        return F.softplus(logits if logits.dtype==torch.float64 else logits.float())*stride

    def _gather_dense_predictions(self,dense,features,ids):
        """Pack only candidate rows from native maps for active-only commit."""
        b,k=ids.shape
        packed={'cls':[],'box_logits':[],'ctr':[]}
        indices=[]
        for level,(feature,tile) in enumerate(zip(features,(4,2,1),strict=True)):
            h,w=feature.shape[-2:]
            _,idx=self._selected(feature,ids,tile)
            indices.append(idx)
            for key in packed:
                value=dense[str(level)][key]
                c=value.shape[-1]
                selected=value.gather(1,idx[...,None].expand(-1,-1,c))
                packed[key].append(selected.reshape(b,k,tile*tile,c))
        return {key:torch.cat(value,2) for key,value in packed.items()},indices

    def native_points(self,features,exact_ids,*,sample=None):
        """Exact-live packed cuDNN laterals/top-down; IDs [1,K], no padding."""
        if exact_ids.ndim != 2 or exact_ids.shape[0] != 1 or exact_ids.dtype != torch.long:
            raise ValueError('exact_ids must be a 1xK LongTensor')
        b,k=exact_ids.shape
        if not k:
            raise ValueError('native_points requires K>0; K0 bypasses all operators')
        c3,c4,c5=features
        gather = self._selected if sample is None else sample
        p3,i3=gather(c3,exact_ids,4)
        p4,i4=gather(c4,exact_ids,2)
        p5,i5=gather(c5,exact_ids,1)
        def packed_conv(points,layer,tile):
            x=points.reshape(b*k,tile,tile,points.shape[-1]).permute(0,3,1,2)
            x=x.contiguous(memory_format=torch.channels_last)
            y=F.conv2d(x,layer.weight,layer.bias)
            return y.permute(0,2,3,1).reshape(b,k,tile*tile,128)
        z5=packed_conv(p5,self.lateral5,1)
        z4=packed_conv(p4,self.lateral4,2)+F.interpolate(
            z5.reshape(b*k,1,1,128).permute(0,3,1,2),size=(2,2),mode='nearest'
        ).permute(0,2,3,1).reshape(b,k,4,128)
        z3=packed_conv(p3,self.lateral3,4)+F.interpolate(
            z4.reshape(b*k,2,2,128).permute(0,3,1,2),size=(4,4),mode='nearest'
        ).permute(0,2,3,1).reshape(b,k,16,128)
        return torch.cat((z3,z4,z5),2),(i3,i4,i5)

    def native_head(self,points):
        """Joint native Linear/point-GN head; points [1,K,21,128]."""
        if points.ndim != 4 or points.shape[0] != 1 or points.shape[2:] != (21,128):
            raise ValueError('points must have shape [1,K,21,128]')
        b,k,_,_=points.shape
        logits=self.head.raw_logits(points.reshape(b,k*21,128))
        return {name:value.reshape(b,k,21,-1) for name,value in logits.items()}

    def native_update(self,features,preds,exact_ids,*,mutable_cache=True):
        """Compute and commit unique, unpadded IDs; default CUDA inference mutates preds.

        CPU/training or mutable_cache=False stays functional. K0 returns preds
        without invoking FPN/head. IDs have fixed K in a CUDA Graph.
        """
        if exact_ids.ndim != 2 or exact_ids.shape[0] != 1 or exact_ids.dtype != torch.long:
            raise ValueError('exact_ids must be a 1xK LongTensor')
        _,k=exact_ids.shape
        if not k:return preds
        self._zero_native_calls += 1
        self._zero_native_rows += k*21
        points,indices=self.native_points(features,exact_ids)
        logits=self.native_head(points)
        live=torch.ones_like(exact_ids,dtype=torch.bool)
        return self._update_preds(preds,indices,live,logits,mutable_override=mutable_cache)

    @staticmethod
    def _empty_preds(b,features):
        result={}
        for i,f in enumerate(features):
            h,w=f.shape[-2:]
            dtype=torch.bfloat16 if f.is_cuda and torch.is_autocast_enabled('cuda') else f.dtype
            def base(shape): return torch.zeros(shape,device=f.device,dtype=dtype)
            distance_dtype=torch.float64 if f.dtype==torch.float64 else torch.float32
            result[str(i)]={'cls':base((b,h*w,10)),'box_logits':base((b,h*w,4)),
                            'box':torch.zeros((b,h*w,4),device=f.device,dtype=distance_dtype),
                            'ctr':base((b,h*w,1))}
        return result

    def _update_preds(self,preds,indices,live,outputs,mutable_override=None):
        b,k=live.shape
        slices=((0,16,8),(16,20,16),(20,21,32))
        result={}
        for level,(start,end,stride) in enumerate(slices):
            size=end-start; idx=indices[level]; validity=live[...,None].expand(-1,-1,size).reshape(b,k*size)
            result[str(level)]={}
            requested=(getattr(self,'_zero_mutable_cache',False) if mutable_override is None else mutable_override)
            mutable=(requested and live.is_cuda and not torch.is_grad_enabled())
            for name in ('cls','box_logits','ctr'):
                value=outputs[name][:,:,start:end].reshape(b,k*size,-1)
                if mutable:
                    from .zero_ops import write_points
                    result[str(level)][name]=write_points(preds[str(level)][name],idx,
                        value.reshape(b,k,size,-1),live)
                else:
                    result[str(level)][name]=self._write(preds[str(level)][name],idx,value,validity)
            raw=outputs['box_logits'][:,:,start:end].reshape(b,k*size,4)
            dist=self._box_distances(raw,stride)
            if mutable:
                result[str(level)]['box']=write_points(preds[str(level)]['box'],idx,
                    dist.reshape(b,k,size,4),live)
            else:
                result[str(level)]['box']=self._write(preds[str(level)]['box'],idx,dist,validity)
        return result

    def _raw(self,preds,features,rect):
        out=[]
        for i,(f,stride) in enumerate(zip(features,(8,16,32),strict=True)):
            p=preds[str(i)];b,_,h,w=f.shape
            maps={'cls':p['cls'].transpose(1,2).reshape(b,10,h,w),
                  'box':p['box'].transpose(1,2).reshape(b,4,h,w),
                  'centerness':p['ctr'].transpose(1,2).reshape(b,1,h,w)}
            out.append(self.head._level(maps,(h,w),stride,rect))
            out[-1]['box_logits']=p['box_logits']
        return out

    def step(self,image,state=None,bucket=512,preview=None,*,return_features=False,host_capacity=None,valid_rects=None):
        if state is not None and image.shape[0] > 1:
            batch=image.shape[0]
            if host_capacity is not None:
                raise ValueError('warm B>1 uses independent per-sample capacity')
            rows=[]
            for i in range(batch):
                sample_preview=None if preview is None else _slice_tree(preview,i,batch)
                sample_rect=None if valid_rects is None else valid_rects[i:i+1]
                rows.append(self.step(image[i:i+1],_slice_tree(state,i,batch),bucket,
                    sample_preview,return_features=return_features,valid_rects=sample_rect))
            output=tuple(_merge_tree([row[0][j] for row in rows]) for j in range(3))
            return output,_merge_tree([row[1] for row in rows]),[row[2] for row in rows]
        back=None if state is None else state['backbone']
        features,new_back,info=super().forward_features(image,back,bucket,preview,host_capacity)
        if return_features:return features,new_back,info
        b,_,h,w=image.shape
        if valid_rects is None:
            valid_rects=torch.empty((b,4),device=image.device,dtype=torch.float32)
            valid_rects[:,:2].zero_();valid_rects[:,2].fill_(w);valid_rects[:,3].fill_(h)
        ids,live=info['indices'],info['valid'];k=ids.shape[1]
        if state is None:
            # True native dense first frame, not a packed-all-tiles surrogate.
            preds=self.dense_predictions(features)
        else:
            preds=state['preds']
            if k and bucket is None and k>512:
                # Native full-grid overflow; only the actual active slots are
                # committed. Inactive BF16 prediction cache remains bitwise.
                dense=self.dense_predictions(features)
                logits,indices=self._gather_dense_predictions(dense,features,ids)
                preds=self._update_preds(preds,indices,live,logits)
            elif k:
                if image.is_cuda and torch.cuda.is_current_stream_capturing():
                    raise RuntimeError('dynamic live compaction is not capturable; use native_update with exact-count IDs')
                exact_ids=ids[live].reshape(1,-1)
                preds=self.native_update(features,preds,exact_ids,
                    mutable_cache=getattr(self,'_zero_mutable_cache',False))
        info=dict(info)
        info['prediction_cache_mutable'] = bool(getattr(self,'_zero_mutable_cache',False) and image.is_cuda and not torch.is_grad_enabled())
        return self._raw(preds,features,valid_rects),{'backbone':new_back,'preds':preds},info

    def forward(self,image,valid_rects=None,state=None,bucket=512,return_state=False):
        raw,next_state,info=self.step(image,state,bucket,valid_rects=valid_rects)
        return (raw,next_state,info) if return_state else (raw,info)


ProdModel=Model
ZeroModel=Model


def enable_deployment(model, *, mutable_cache=False):
    """Enable shallow and point-head fast inference without changing weights."""
    from .prod_fast import enable_fast
    from .zero_ops import triton
    if triton is None:raise RuntimeError('Triton unavailable')
    enable_fast(model)
    model._zero_fast=True
    model._zero_mutable_cache=bool(mutable_cache)
    model._zero_fast_calls=0
    return model
