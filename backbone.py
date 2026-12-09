"""Stage-0 fixed-capacity foveated backbone; random weights, B=1."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from deterministic_pool import pool4


class BoundedAttention(nn.Module):
    """SDPA with a dedicated per-head validity coordinate, no dynamic mask."""
    def __init__(self,width,heads):
        super().__init__()
        if width%heads:raise ValueError('width must be divisible by heads')
        self.heads=heads
        self.dim=width//heads
        if self.dim<2:raise ValueError('one head coordinate is reserved')
        self.q=nn.Linear(width,heads*(self.dim-1))
        self.k=nn.Linear(width,heads*(self.dim-1))
        self.v=nn.Linear(width,width)
        self.out=nn.Linear(width,width)

    def forward(self,x,valid):
        b,n,_=x.shape
        q=torch.tanh(self.q(x).reshape(b,n,self.heads,self.dim-1).transpose(1,2))
        k=torch.tanh(self.k(x).reshape(b,n,self.heads,self.dim-1).transpose(1,2))
        v=self.v(x).reshape(b,n,self.heads,self.dim).transpose(1,2)
        q=torch.cat((q,torch.full_like(q[...,:1],math.sqrt(self.dim))),dim=-1)
        bias=torch.where(valid,torch.zeros_like(valid,dtype=x.dtype),torch.full_like(valid,-10000,dtype=x.dtype))
        k=torch.cat((k,bias[:,None,:,None].expand(b,self.heads,n,1)),dim=-1)
        output=F.scaled_dot_product_attention(q,k,v,dropout_p=0.)
        return self.out(output.transpose(1,2).reshape(b,n,-1))


class GlobalBlock(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        self.norm1=nn.LayerNorm(width)
        self.attn=BoundedAttention(width,heads)
        self.norm2=nn.LayerNorm(width)
        self.mlp=nn.Sequential(nn.Linear(width,4*width),nn.GELU(),nn.Linear(4*width,width))

    def forward(self,x,valid):
        x=x+self.attn(self.norm1(x),valid)
        return x+self.mlp(self.norm2(x))


class FoveaBackbone(nn.Module):
    def __init__(self,depth=6,width=192,heads=3):
        super().__init__()
        if depth<1 or width%4 or width%heads:raise ValueError('invalid depth/width/heads')
        self.width=width
        self.stem=nn.Sequential(nn.Conv2d(3,32,3,2,1),nn.GELU(),nn.Conv2d(32,48,3,2,1),nn.GELU(),nn.Conv2d(48,64,3,2,1),nn.GELU())
        self.tile=nn.Conv2d(64,width,3,2,1)
        self.token_norm=nn.LayerNorm(width)
        self.event1=nn.Linear(width,width,bias=False)
        self.event2=nn.Linear(width,width,bias=False)
        self.blocks=nn.ModuleList(GlobalBlock(width,heads) for _ in range(depth))
        self.feedback_head=nn.Linear(width,width)
        self.sub_projection=nn.Linear(64,width,bias=False)
        self.sub_mix=nn.Linear(4*width,width,bias=False)
        self.p3_fusion=nn.Conv2d(width,64,1)
        self.p4_fusion=nn.Conv2d(width,128,1)
        self.p5=nn.Conv2d(128,192,3,2,1)
        self.leak=.75
        self.theta_base=.05
        self.theta_min=.005
        self.theta_max=.2

    def _position(self,h,w,device,dtype):
        quarter=self.width//4
        freq=torch.exp(-math.log(10000.)*torch.arange(quarter,device=device,dtype=torch.float32)/max(quarter-1,1))
        y=(torch.arange(h,device=device,dtype=torch.float32)+.5)/h
        x=(torch.arange(w,device=device,dtype=torch.float32)+.5)/w
        yy,xx=torch.meshgrid(y,x,indexing='ij')
        return torch.cat((torch.sin(xx[...,None]*freq),torch.cos(xx[...,None]*freq),torch.sin(yy[...,None]*freq),torch.cos(yy[...,None]*freq)),dim=-1).reshape(1,h*w,self.width).to(dtype)

    def encode_local(self,image):
        if image.ndim!=4 or image.shape[0]!=1 or image.shape[1]!=3:raise ValueError('image must be [1,3,H,W]')
        h,w=image.shape[-2:]
        if h<1 or w<1:raise ValueError('empty image')
        padded=F.pad(image,(0,(-w)%16,0,(-h)%16))
        local8=self.stem(padded)
        grid=self.tile(local8)
        gh,gw=grid.shape[-2:]
        tokens=self.token_norm(grid.flatten(2).transpose(1,2))
        coarse=F.avg_pool2d(tokens.transpose(1,2).reshape(1,self.width,gh,gw),3,1,1).flatten(2).transpose(1,2)
        detail=tokens-coarse
        return {'local8':local8,'coarse':coarse,'detail':detail,'grid_hw':(gh,gw),'image_hw':(h,w)}

    def integrate(self,coarse,detail,state):
        if state is None:
            prev_c=torch.zeros_like(coarse);prev_d=torch.zeros_like(detail);residual=torch.zeros_like(coarse);feedback=torch.zeros_like(coarse)
        else:
            prev_c=state['prev_coarse'];prev_d=state['prev_detail'];residual=state['residual'];feedback=state['feedback']
            if prev_c.shape!=coarse.shape:raise ValueError('state grid shape mismatch')
        theta=(self.theta_base+.04*torch.tanh(feedback)).clamp(self.theta_min,self.theta_max)
        u1=self.leak*residual+(coarse-prev_c)
        y1=F.relu(u1-theta)-F.relu(-u1-theta)
        r1=u1-y1
        u2=self.leak*r1+(detail-prev_d)
        y2=F.relu(u2-theta)-F.relu(-u2-theta)
        residual=u2-y2
        return {'events_step1':y1,'events_step2':y2,'residual':residual,'theta':theta,'previous_feedback':feedback}

    def select_tokens(self,local,events,k,mode):
        y1,y2=events['events_step1'],events['events_step2']
        n=y1.shape[1]
        if not isinstance(k,int) or k<1 or k>n:raise ValueError('k must be integer within [1,num_tiles]')
        energy=y1.abs().sum(-1)+y2.abs().sum(-1)
        active=energy>0
        if mode=='dense':
            indices=torch.arange(n,device=y1.device).unsqueeze(0)
            valid=torch.ones_like(indices,dtype=torch.bool)
        elif mode=='static':
            gh,gw=local['grid_hw']
            rows=min(gh,max(1,round(math.sqrt(k*gh/gw))))
            cols=min(gw,math.ceil(k/rows))
            rows=math.ceil(k/cols)
            slots=torch.arange(k,device=y1.device)
            ys=((2*(slots//cols)+1)*gh)//(2*rows)
            xs=((2*(slots%cols)+1)*gw)//(2*cols)
            indices=(ys*gw+xs).unsqueeze(0)
            valid=torch.ones_like(indices,dtype=torch.bool)
        elif mode=='event':
            indices=torch.argsort(energy,dim=1,descending=True,stable=True)[:,:k]
            valid=active.gather(1,indices)
        else:raise ValueError('mode must be dense, static, or event')
        take=indices.unsqueeze(-1).expand(-1,-1,self.width)
        c=local['coarse'].gather(1,take);d=local['detail'].gather(1,take)
        selected1=y1.gather(1,take);selected2=y2.gather(1,take)
        position=self._position(*local['grid_hw'],y1.device,y1.dtype).gather(1,take)
        tokens=c+d+position+self.event1(selected1)+self.event2(selected2)
        tokens=torch.where(valid.unsqueeze(-1),tokens,torch.zeros_like(tokens))
        return {'indices':indices,'valid':valid,'active':active,'energy':energy,'tokens':tokens,'selected_events':(selected1,selected2)}

    def make_overview(self,local):
        gh,gw=local['grid_hw']
        coarse=local['coarse']
        grid=coarse.transpose(1,2).reshape(1,self.width,gh,gw)
        overview=(pool4(grid) if torch.is_grad_enabled() and grid.requires_grad else F.adaptive_avg_pool2d(grid,(4,4))).flatten(2).transpose(1,2)
        return overview+self._position(4,4,coarse.device,coarse.dtype)

    def global_stack(self,tokens,valid,overview):
        whole=torch.cat((overview,tokens),dim=1)
        key_valid=torch.cat((torch.ones((1,16),device=valid.device,dtype=torch.bool),valid),dim=1)
        for block in self.blocks:whole=block(whole,key_valid)
        return whole[:,:16],whole[:,16:]

    def writeback(self,state,selected,updated,overview,proposed_feedback=None):
        indices=selected['indices'];valid=selected['valid'];take=indices.unsqueeze(-1).expand(-1,-1,self.width)
        previous=state['cache'].gather(1,take)
        written=torch.where(valid.unsqueeze(-1),updated,previous)
        cache=state['cache'].scatter(1,take,written)
        old_feedback=state['feedback'].gather(1,take)
        if proposed_feedback is None: proposed_feedback=self.feedback_head(updated)
        new_feedback=torch.where(valid.unsqueeze(-1),proposed_feedback,old_feedback)
        feedback=state['feedback'].scatter(1,take,new_feedback)
        has_event=valid.any(dim=1,keepdim=True).unsqueeze(-1)
        overview=torch.where(has_event,overview,state['overview'])
        return cache,feedback,overview

    def detail_refine(self,local,state,selected,updated,proposed_feedback,enabled=True):
        """Compare four actual stride-8 subcells at the same selected addresses.

        The full-grid history stores raw 64-channel subcells only where valid;
        projection and third-level arithmetic run on the K selected slots.
        """
        gh,gw=local['grid_hw']
        n=gh*gw
        sub=local['local8'].reshape(1,64,gh,2,gw,2).permute(0,2,4,3,5,1).reshape(1,n,4,64)
        ids=selected['indices']
        take_sub=ids[:,:,None,None].expand(-1,-1,4,64)
        take_residual=ids[:,:,None,None].expand(-1,-1,4,self.width)
        current=sub.gather(1,take_sub)
        previous=state['prev_sub'].gather(1,take_sub)
        residual=state['residual3'].gather(1,take_residual)
        current_contrast=self.sub_projection(current-current.mean(dim=2,keepdim=True))
        previous_contrast=self.sub_projection(previous-previous.mean(dim=2,keepdim=True))
        theta=(self.theta_base+.04*torch.tanh(proposed_feedback)).clamp(self.theta_min,self.theta_max).unsqueeze(2)
        u=self.leak*residual+(current_contrast-previous_contrast)
        y=F.relu(u-theta)-F.relu(-u-theta)
        valid=selected['valid'][:,:,None,None]
        if not enabled: y=torch.zeros_like(y)
        y=torch.where(valid,y,torch.zeros_like(y))
        residual_new=torch.where(valid,u-y,residual) if enabled else residual
        prev_new=torch.where(valid,current,previous)
        full_prev=state['prev_sub'].scatter(1,take_sub,prev_new)
        full_residual=state['residual3'].scatter(1,take_residual,residual_new)
        correction=self.sub_mix(y.reshape(1,ids.shape[1],4*self.width))
        return updated+correction,full_prev,full_residual,{'events_step3':y,'theta_step3':theta,'subcell_innovation':current_contrast-previous_contrast}

    def make_pyramid(self,local,cache):
        h,w=local['image_hw'];gh,gw=local['grid_hw']
        # The current dense CNN feature remains available at every tile,
        # including unselected tiles; cache contains only last exact updates.
        grid=(cache+local['coarse']+local['detail']).transpose(1,2).reshape(1,self.width,gh,gw)
        p3=(local['local8']+F.interpolate(self.p3_fusion(grid),size=local['local8'].shape[-2:],mode='bilinear',align_corners=False))[...,:math.ceil(h/8),:math.ceil(w/8)]
        p4=self.p4_fusion(grid)[...,:math.ceil(h/16),:math.ceil(w/16)]
        p5=self.p5(p4)[...,:math.ceil(h/32),:math.ceil(w/32)]
        return (p3,p4,p5)

    def forward(self,image,state=None,k=256,mode='event',trace=False,detail3=True):
        local=self.encode_local(image)
        events=self.integrate(local['coarse'],local['detail'],state)
        selected=self.select_tokens(local,events,k,mode)
        gh,gw=local['grid_hw']
        base=local['coarse']+local['detail']
        current_overview=self.make_overview(local)
        if state is None:
            state={'cache':torch.zeros_like(base),'feedback':torch.zeros_like(base),'overview':current_overview,
                   'prev_sub':local['local8'].new_zeros((1,gh*gw,4,64)),
                   'residual3':base.new_zeros((1,gh*gw,4,self.width))}
        updated_overview,updated=self.global_stack(selected['tokens'],selected['valid'],current_overview)
        proposed_feedback=self.feedback_head(updated)
        refined,prev_sub,residual3,detail_info=self.detail_refine(local,state,selected,updated,proposed_feedback,enabled=detail3)
        cache,feedback,overview=self.writeback(state,selected,refined,updated_overview,proposed_feedback)
        new_state={'prev_coarse':local['coarse'],'prev_detail':local['detail'],'residual':events['residual'],'cache':cache,'feedback':feedback,'overview':overview,'prev_sub':prev_sub,'residual3':residual3}
        pyramids=self.make_pyramid(local,cache)
        diagnostics={'events_step1':events['events_step1'],'events_step2':events['events_step2'],'theta':events['theta'],'active':selected['active'],'indices':selected['indices'],'valid':selected['valid'],'energy':selected['energy'],'dropped_count':(selected['active'].sum()-selected['valid'].sum()).clamp_min(0) if mode=='event' else selected['active'].sum()*0,'selected_events':selected['selected_events'],'selected_tokens':selected['tokens'],'updated_tokens':updated,'refined_tokens':refined,'overview':overview,'current_overview':current_overview,'feedback':feedback,'proposed_feedback':proposed_feedback,'events_step3':detail_info['events_step3'],'theta_step3':detail_info['theta_step3'],'subcell_innovation':detail_info['subcell_innovation'],'grid_hw':local['grid_hw']}
        return pyramids,new_state,diagnostics
