"""Frozen CMAP state summaries and the G-to-update-only intervention."""

from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .joint_model import JointBlock, STRIDES, core_labels, neighbour_views

POINT_GROUPS=("core","background","ambiguous")
EDGE_GROUPS=("legal","same_gt_core","different_gt_core")
ROUNDS=dict(zip(STRIDES,(6,6,6,4),strict=True))
POINT_COLUMNS=("retention","mass","raw_mass","foreground_in","p","unknown","explicit_support",
               "kappa","inherited_unknown_mass","dropped_mass","inherited_unknown_fraction",
               "dropped_fraction","birth_fraction","H_support_area","H_low_support_fallback",
               "H_channel_rms","G_channel_rms","old_h_channel_rms","evidence_channel_rms",
               "aggregate_mass_fraction","zero_ownership_denominator")


@torch.no_grad()
def diagnostic_strata(head,images,rects,targets):
    """Derive the exact loss masks without needing classifier values."""
    if images.ndim!=4 or len(targets)!=len(images) or rects.shape!=(len(images),4):
        raise ValueError("One target and valid rectangle are required per image")
    h,w=images.shape[-2:]
    if h%32 or w%32:
        raise ValueError("CMAP requires network dimensions divisible by 32")
    mock=[dict(cls=images.new_empty((len(images),1,h//stride,w//stride))) for stride in STRIDES]
    all_points=[head._points(level,stride) for level,stride in zip(mock,STRIDES,strict=True)]
    points=torch.cat(all_points)
    strides=torch.cat([p.new_full((len(p),),s) for p,s in zip(all_points,STRIDES,strict=True)])
    splits=[len(p) for p in all_points]
    masks=[]
    for target,rect in zip(targets,rects,strict=True):
        matched,_usable,fallback=head.assign_all(mock,target,rect,points,strides)
        pos=matched>=0
        outside=fallback.clone()
        outside[pos]&=~head._inside(points[pos],target["boxes"][matched[pos]])
        masks.append(torch.stack((pos,fallback,outside)))
    masks=torch.stack(masks).split(splits,dim=2)
    by_level={}
    for stride,points,rows in zip(STRIDES,all_points,masks,strict=True):
        valid=head._inside(points[None],rects[:,None]).reshape(len(images),1,h//stride,w//stride)
        grid=points.T.reshape(1,2,h//stride,w//stride)
        positive,fallback,outside=rows.reshape(len(images),3,h//stride,w//stride).split(1,dim=1)
        labels=core_labels(grid,valid,targets,outside_fallback=outside)
        legal_masks={"core":labels>0,"background":labels==0,"ambiguous":valid&(labels<0)}
        by_level[stride]=dict(valid=valid,labels=labels,groups=legal_masks,positive=positive,
                              fallback=fallback,outside_fallback=outside)
    return by_level


def scalar_statistics(values):
    # Quantiles cover all pooled points/edges at their actual FP32 values.
    keep=values[np.isfinite(values)]
    if not len(keep):
        return dict(count=0,mean=None,p10=None,p50=None,p90=None)
    avg=float(keep.mean(dtype=np.float64))
    quantiles=np.quantile(keep,(.1,.5,.9),overwrite_input=True).tolist()
    return dict(count=len(keep),mean=avg,p10=quantiles[0],p50=quantiles[1],p90=quantiles[2])


class StateByRound:
    """Spool temporary detached scalar samples for exact pooled quantiles."""

    def __init__(self,model,*,scratch_dir=None):
        self.model=model
        if scratch_dir is not None:
            scratch_dir=Path(scratch_dir)
            scratch_dir.mkdir(parents=True,exist_ok=True)
        self.scratch=TemporaryDirectory(prefix="cmap_state_",dir=scratch_dir)
        self.root=Path(self.scratch.name)
        self.ledger={}
        self.image_count=0
        self._writing=False

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.scratch.cleanup()

    def _store(self,key,values,rollback):
        if not values.size:
            return
        path=self.root/(".".join(map(str,key))+".f32")
        if path not in rollback:
            rollback[path]=path.stat().st_size if path.exists() else 0
        with path.open("ab") as out:
            values.tofile(out)

    @torch.no_grad()
    def _record(self,stride,index,old,new,evidence,valid,detail,layout,rollback,image_ledger,cache):
        if (not torch.equal(valid,layout["valid"])
                or bool(detail["first_round"])!=(index==1)):
            raise ValueError(f"Model and diagnostic layouts or lifecycle differ at S{stride}/R{index}")
        epsilon_den=detail["mass_denominator"]
        denominator=detail["denominator"]
        positive=denominator>0
        safe=torch.where(positive,denominator,torch.ones_like(denominator))
        def fraction(value):
            return (value/safe).masked_fill(~positive,float("nan"))
        def rms(value,axis):
            return value.float().square().mean(axis,keepdim=True).sqrt()
        if stride not in cache:
            cache[stride]=rms(evidence,1)
        region=detail["region"]
        h_rms=rms(detail["H"],-1).reshape_as(valid)
        metrics=(detail["retention"],new.m,detail["raw_mass"],detail["foreground_in"],
                 new.p,new.unknown,new.p*(1-new.unknown),detail["new_kappa"],
                 detail["unknown_in"],detail["dropped"],fraction(detail["unknown_in"]),
                 fraction(detail["dropped"]),fraction(detail["birth"]),
                 region["area"].reshape_as(valid),(~region["active"]).reshape_as(valid).float(),
                 h_rms,rms(detail["G"],1),rms(old.h,1),cache[stride],
                 detail["raw_mass"]/epsilon_den,(~positive).float())
        masks=layout["groups"]
        pooled=torch.cat(metrics,1).permute(0,2,3,1)
        for key in POINT_GROUPS:
            values=pooled[masks[key][:,0]].cpu().numpy()
            required=np.r_[0:10,13:len(POINT_COLUMNS)]
            positive_rows=values[:,-1]==0
            if not np.isfinite(values[:,required]).all() or not np.isfinite(values[positive_rows,10:13]).all():
                raise ValueError(f"Nonfinite node statistic at S{stride}/R{index}/{key}")
            self._store((stride,index,"point",key),values,rollback)
        labels=layout["labels"]
        legal=detail["legal"]
        neighbors=torch.cat(neighbour_views(labels),dim=1)
        nonself=torch.ones_like(legal)
        nonself[:,0]=False
        core_edges=legal&nonself&(labels>0)&(neighbors>0)
        modes=(legal,core_edges&(labels==neighbors),core_edges&(labels!=neighbors))
        for group,mask in zip(EDGE_GROUPS,modes,strict=True):
            valu=detail["rho"][mask].cpu().numpy()
            if not np.isfinite(valu).all():
                raise ValueError(f"Nonfinite edge affinity at S{stride}/R{index}/{group}")
            self._store((stride,index,"edge",group),valu,rollback)
        before,source,retained,incoming,published=(
            x.flatten(1).sum(1,dtype=torch.float64).cpu().numpy() for x in
            (old.m,detail["source_mass"],detail["source_mass"]*detail["retention"],
             detail["raw_mass"],new.m))
        residual=np.abs(retained-incoming)
        image_ledger[stride,index]=dict(images=len(before),old_mass=float(before.sum()),
            source_mass=float(source.sum()),retained_source_mass=float(retained.sum()),
            raw_arrival_mass=float(incoming.sum()),published_mass=float(published.sum()),
            max_abs_per_image_flow_residual=float(residual.max(initial=0)))

    @contextmanager
    def capture(self,images,rects,targets):
        """Collect one normal eval forward while preserving its original output."""
        if self._writing or self.model.training:
            raise ValueError("State capture expects one non-nested eval forward")
        layout=diagnostic_strata(self.model.head,images,rects,targets)
        counts=defaultdict(int)
        rollback={}
        image_ledger={}
        cache={}
        self._writing=True
        try:
            with ExitStack() as stack:
                def collect(_block,args,output):
                    old,evidence,_semantic,valid,_grid,stride=args
                    new,detail=output
                    counts[stride]+=1
                    self._record(stride,counts[stride],old,new,evidence,valid,detail,
                                 layout[stride],rollback,image_ledger,cache)
                for block in self.model.modules():
                    if isinstance(block,JointBlock):
                        stack.enter_context(block.register_forward_hook(collect))
                yield layout
            if counts!=ROUNDS:
                raise ValueError(f"Expected one complete 22-round forward, observed {dict(counts)}")
        except BaseException:
            for path,length in rollback.items():
                with path.open("ab") as out:
                    out.truncate(length)
            raise
        finally:
            self._writing=False
        for key,observed in image_ledger.items():
            acc=self.ledger.setdefault(key,defaultdict(float))
            for field,value in observed.items():
                if field=="max_abs_per_image_flow_residual":
                    acc[field]=max(acc[field],value)
                else:
                    acc[field]+=value
        self.image_count+=len(images)

    def summary(self):
        if self._writing:
            raise RuntimeError("Complete the current forward before reading statistics")
        scales={}
        for (stride,index),ledger in sorted(self.ledger.items()):
            group_stats={}
            for label in POINT_GROUPS:
                path=self.root/f"{stride}.{index}.point.{label}.f32"
                matrix=np.fromfile(path,dtype=np.float32).reshape(-1,len(POINT_COLUMNS)) if path.exists() else np.empty((0,len(POINT_COLUMNS)))
                group_stats[label]=dict(points=len(matrix),zero_ownership_denominator_points=int(matrix[:,-1].sum()),
                    H_low_support_roots=int(matrix[:,14].sum()),metrics={metric:scalar_statistics(matrix[:,col])
                                           for col,metric in enumerate(POINT_COLUMNS)})
            edges={}
            for label in EDGE_GROUPS:
                path=self.root/f"{stride}.{index}.edge.{label}.f32"
                edges[label]=scalar_statistics(np.fromfile(path,dtype=np.float32) if path.exists() else np.empty(0))
            scales.setdefault(str(stride),{})[str(index)]=dict(strata=group_stats,rho_by_edge=edges,
                                                              mass_ledger=dict(ledger))
        return dict(images=self.image_count,scales=scales,
            quantiles="Exact pooled quantiles of detached float32 points or edges. Missing values are N/A.",
            ownership_ratios="Use actual foreground+birth denominator, only wherever positive; zero denominator count is separate.",
            support="A and fallback use the valid root located at each lattice point; G/h/e RMS is sqrt(mean channel square) per point.",
            rho="Legal includes self; same/different GT categories exclude self and require unambiguous core at both endpoints.",
            state_strata="Exact detector assignment fallback mask and existing core_labels. Ambiguous includes valid ignore and ambiguous overlaps.")


@contextmanager
def zero_g_update(model):
    """Zero G only in a new updater input; retain all other channels and H/G math."""
    if model.training:
        raise ValueError("G intervention is for the frozen eval path")
    record=dict(calls=0,channels=[-36,-4],per_block={})
    with ExitStack() as stack:
        blocks={name:layer for name,layer in model.named_modules() if isinstance(layer,JointBlock)}
        if len(blocks)!=11:
            raise ValueError(f"G intervention expected 11 joint blocks, saw {len(blocks)}")
        def hook(_module,args,name):
            combined,=args
            width=blocks[name].center_head.in_channels
            if combined.shape[1]!=6*width+36:
                raise ValueError("G intervention received a changed updater port layout")
            masked=combined.clone()
            masked[:,-36:-4]=0
            record["calls"]+=1
            record["per_block"][name]=record["per_block"].get(name,0)+1
            return (masked,)
        for name,block in blocks.items():
            stack.enter_context(block.update.register_forward_pre_hook(lambda module,args,key=name:hook(module,args,key)))
        yield record
    if record["calls"]!=22 or set(record["per_block"].values())!={2}:
        raise ValueError(f"Expected one complete G intervention with 22 calls, saw {record['calls']}")
