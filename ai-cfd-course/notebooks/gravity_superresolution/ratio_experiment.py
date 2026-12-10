"""Spatial super-resolution ratios on native 200x200 self-gravitating flows.

Run: python ratio_experiment.py
Each factor uses the same reference trajectories, fixed architecture and training.
"""
from pathlib import Path
import argparse,copy,hashlib,json,math,time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader,TensorDataset

L=2*np.pi
CS,KAPPA,RHO0=.30,4.,1.
N=200
DT=.002
LABEL_TIMES=np.array([0.,.24,.48,.72])
TRAIN_IDS=tuple(range(100,112))
VAL_IDS=(200,201,202)
TEST_IDS=(300,301,302,303)
RATIOS=(2,4,10,20,50,100)
SEED=2026
WIDTH=8
EPOCHS=50
BATCH=4
LR=.001


class EulerPoisson2D:
    def __init__(self,n=N):
        self.n,self.dx=n,L/n
        kx=2*np.pi*np.fft.rfftfreq(n,d=self.dx)
        ky=2*np.pi*np.fft.fftfreq(n,d=self.dx)
        lap=(2*np.sin(kx[None,:]*self.dx/2)/self.dx)**2+(2*np.sin(ky[:,None]*self.dx/2)/self.dx)**2
        self.inv=np.divide(1.,lap,out=np.zeros_like(lap),where=lap>0)
        self.gx=np.sin(kx[None,:]*self.dx)/self.dx
        self.gy=np.sin(ky[:,None]*self.dx)/self.dx
        self.gx[0,-1]=0.;self.gy[n//2,0]=0.
    def force(self,rho):
        ph=-KAPPA*np.fft.rfft2(rho-rho.mean(axis=(-2,-1),keepdims=True))*self.inv
        return (np.fft.irfft2(-1j*self.gx*ph,s=(self.n,self.n)),
                np.fft.irfft2(-1j*self.gy*ph,s=(self.n,self.n)))
    def rhs(self,q):
        rho,mx,my=q[...,0,:,:],q[...,1,:,:],q[...,2,:,:]
        if rho.min()<=0 or not np.isfinite(q).all():raise FloatingPointError('Use positive finite states')
        u,v=mx/rho,my/rho
        result=np.zeros_like(q)
        for axis,velocity,flux in [(-1,u,np.stack((mx,mx*u+CS**2*rho,my*u),axis=-3)),
                                   (-2,v,np.stack((my,mx*v,my*v+CS**2*rho),axis=-3))]:
            speed=np.maximum(abs(velocity)+CS,np.roll(abs(velocity)+CS,-1,axis))
            face=.5*(flux+np.roll(flux,-1,axis))-.5*speed[...,None,:,:]*(np.roll(q,-1,axis)-q)
            result-=(face-np.roll(face,1,axis))/self.dx
        gx,gy=self.force(rho)
        result[...,1,:,:]+=rho*gx;result[...,2,:,:]+=rho*gy
        return result
    def step(self,q,dt=DT):
        stage=q+dt*self.rhs(q)
        return .5*q+.5*(stage+dt*self.rhs(stage))


def initial_state(seed,n=N):
    rng=np.random.default_rng(seed);x=(np.arange(n)+.5)*L/n;xx,yy=np.meshgrid(x,x)
    rho=np.ones((n,n))
    for _ in range(4):
        cx,cy=rng.uniform(0,L,2);width=rng.uniform(.25,.45);amp=rng.uniform(.10,.24)
        dx=(xx-cx+L/2)%L-L/2;dy=(yy-cy+L/2)%L-L/2
        rho+=amp*np.exp(-(dx*dx+dy*dy)/(2*width**2))
    for kx,ky in [(1,1),(2,1),(1,2)]:rho+=.015*np.cos(kx*xx+ky*yy+rng.uniform(0,2*np.pi))
    rho*=RHO0/rho.mean()
    return np.stack((rho,np.zeros_like(rho),np.zeros_like(rho)))


def simulate(seed):
    solver=EulerPoisson2D();q=initial_state(seed);frames=[];max_cfl=0.;min_jeans=float('inf')
    save_steps=np.rint(LABEL_TIMES/DT).astype(int)
    for step in range(int(save_steps[-1])+1):
        cfl=DT*np.max((abs(q[1])+abs(q[2]))/q[0]+2*CS)/solver.dx
        jeans=2*np.pi*CS/np.sqrt(KAPPA*q[0].max())/solver.dx
        max_cfl=max(max_cfl,cfl);min_jeans=min(min_jeans,jeans)
        if cfl>.35 or jeans<6:raise RuntimeError('Refine the reference grid or reduce the time step')
        if step in save_steps:frames.append(q.astype(np.float32))
        if step<save_steps[-1]:q=solver.step(q)
    return np.stack(frames),max_cfl,min_jeans


def make_dataset(out):
    path=out/'native200_dataset.npz'
    configuration={'n':N,'dt':DT,'times':LABEL_TIMES.tolist(),'cs':CS,'kappa':KAPPA,
                   'train_ids':list(TRAIN_IDS),'validation_ids':list(VAL_IDS),'test_ids':list(TEST_IDS)}
    signature=hashlib.sha256(json.dumps(configuration,sort_keys=True).encode()).hexdigest()
    if path.exists():
        with np.load(path) as data:
            if str(data['signature'])!=signature:raise ValueError('Choose a separate result directory for these settings')
            arrays={key:data[key].copy() for key in ['train','validation','test']}
            diagnostics=json.loads(str(data['diagnostics']))
        return arrays,diagnostics
    start=time.perf_counter();arrays={};diagnostics={}
    for split,ids in [('train',TRAIN_IDS),('validation',VAL_IDS),('test',TEST_IDS)]:
        runs=[simulate(seed) for seed in ids]
        arrays[split]=np.stack([v[0] for v in runs])
        diagnostics[split]={'maximum_cfl':max(v[1] for v in runs),'minimum_jeans_cells':min(v[2] for v in runs)}
        print(split,arrays[split].shape,diagnostics[split],flush=True)
    diagnostics['generation_seconds']=time.perf_counter()-start
    np.savez_compressed(path,**arrays,signature=signature,diagnostics=json.dumps(diagnostics))
    return arrays,diagnostics


def restrict(q,factor):
    h,w=q.shape[-2:]
    if h%factor or w%factor:raise ValueError('Use a factor dividing both fine dimensions')
    return q.reshape(*q.shape[:-2],h//factor,factor,w//factor,factor).mean(dim=(-3,-1))


def prolong(y,factor):return y.repeat_interleave(factor,-2).repeat_interleave(factor,-1)


def periodic_cubic(y,factor):
    h,w=y.shape[-2:];pad=2
    # Periodic indices also support a 2x2 input with a two-cell cubic halo.
    iy=torch.arange(-pad,h+pad,device=y.device)%h
    ix=torch.arange(-pad,w+pad,device=y.device)%w
    padded=y.index_select(-2,iy).index_select(-1,ix)
    result=F.interpolate(padded,size=((h+4)*factor,(w+4)*factor),mode='bicubic',align_corners=False)
    cut=pad*factor
    return result[...,cut:cut+h*factor,cut:cut+w*factor]


def baseline(y,factor):
    q=periodic_cubic(y,factor)
    rho=q[:,0].clamp_min(1e-5)
    rho=rho*prolong(y[:,0]/restrict(rho,factor),factor)
    m=q[:,1:]+prolong(y[:,1:]-restrict(q[:,1:],factor),factor)
    return torch.cat((rho[:,None],m),1)


class ResidualCNN(nn.Module):
    """Fixed-width spatial CNN applied to the target-grid interpolation."""
    def __init__(self,scale,factor,width=WIDTH):
        super().__init__();self.factor=int(factor)
        self.register_buffer('scale',scale.reshape(1,3,1,1).clone())
        self.net=nn.Sequential(nn.Conv2d(3,width,3,padding=1,padding_mode='circular'),nn.GELU(),
                               nn.Conv2d(width,width,3,padding=1,padding_mode='circular'),nn.GELU(),
                               nn.Conv2d(width,3,3,padding=1,padding_mode='circular'))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def forward(self,base,coarse):
        z=(base-base.new_tensor([1.,0.,0.]).reshape(1,3,1,1))/self.scale
        raw=self.net(z);b,_,h,w=base.shape;r=self.factor;hc,wc=h//r,w//r
        logits=torch.log(base[:,0])+self.scale[0,0,0,0]*raw[:,0]
        blocks=logits.reshape(b,hc,r,wc,r).permute(0,1,3,2,4).flatten(-2)
        weights=torch.softmax(blocks,-1).reshape(b,hc,wc,r,r)
        rho=(r*r*coarse[:,0,...,None,None]*weights).permute(0,1,3,2,4).reshape(b,h,w)
        momentum=base[:,1:]+self.scale[:,1:]*(raw[:,1:]-prolong(restrict(raw[:,1:],r),r))
        return torch.cat((rho[:,None],momentum),1)


def fit_model(train_fine,validation_fine,scale,factor,epochs=EPOCHS):
    train_y=restrict(train_fine,factor);val_y=restrict(validation_fine,factor)
    train_base=baseline(train_y,factor);val_base=baseline(val_y,factor)
    torch.manual_seed(SEED);model=ResidualCNN(scale,factor)
    optimizer=torch.optim.Adam(model.parameters(),lr=LR)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,epochs,eta_min=1e-5)
    loader=DataLoader(TensorDataset(train_base,train_y,train_fine),batch_size=BATCH,shuffle=True,
                      generator=torch.Generator().manual_seed(SEED))
    normalizer=scale.reshape(1,3,1,1)
    initial=float(((val_base-validation_fine)/normalizer).square().mean())
    best,selected,weights=initial,0,copy.deepcopy(model.state_dict());history=[];start=time.perf_counter()
    for epoch in range(1,epochs+1):
        model.train();train_sum,count=0.,0
        for base,coarse,target in loader:
            optimizer.zero_grad(set_to_none=True)
            q=model(base,coarse)
            loss=((q-target)/normalizer).square().mean()
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            train_sum+=float(loss.detach())*len(base);count+=len(base)
        model.eval()
        with torch.no_grad():value=float(((model(val_base,val_y)-validation_fine)/normalizer).square().mean())
        history.append({'epoch':epoch,'train_mse':train_sum/count,'validation_mse':value})
        if value<best:best,selected,weights=value,epoch,copy.deepcopy(model.state_dict())
        scheduler.step()
        if epoch==1 or epoch%10==0:print(f'x{factor} epoch {epoch}: validation={value:.6f}',flush=True)
    model.load_state_dict(weights);model.eval()
    return model,{'selected_epoch':selected,'validation_mse':best,'history':history,
                  'seconds':time.perf_counter()-start,'parameters':sum(p.numel() for p in model.parameters())}


def metrics(q,reference,observed,factor,scale):
    p=q.numpy().astype(np.float64);r=reference.numpy().astype(np.float64)
    scaled=(p-r)/scale.numpy().reshape(1,3,1,1)
    rho_rel=np.sqrt(np.mean((p[:,0]-r[:,0])**2,axis=(-2,-1))/np.mean((r[:,0]-1)**2,axis=(-2,-1)))
    solver=EulerPoisson2D();gx,gy=solver.force(p[:,0]);rx,ry=solver.force(r[:,0])
    force=np.sqrt(np.mean((gx-rx)**2+(gy-ry)**2))/np.sqrt(np.mean(rx*rx+ry*ry))
    return {'state_rmse_scaled':float(np.sqrt(np.mean(scaled**2))),
            'density_contrast_relative_l2':float(rho_rel.mean()),'gravity_relative_l2':float(force),
            'coarse_max_error':float((restrict(q,factor)-observed).abs().max()),'minimum_density':float(q[:,0].min()),
            'per_run_state_rmse':np.sqrt(np.mean(scaled.reshape(len(TEST_IDS),len(LABEL_TIMES),3,N,N)**2,axis=(1,2,3,4))).tolist()}


def run(out=Path('ratio_outputs'),ratios=RATIOS,epochs=EPOCHS):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    arrays,diagnostics=make_dataset(out)
    fine={key:torch.from_numpy(v.reshape(-1,3,N,N).copy()) for key,v in arrays.items()}
    labels=fine['train']
    scale=torch.stack(((labels[:,0]-1).square().mean().sqrt(),labels[:,1].square().mean().sqrt(),labels[:,2].square().mean().sqrt())).clamp_min(.005)
    results=[];saved={'reference':arrays['test'],'times':LABEL_TIMES}
    for factor in ratios:
        if N%factor:raise ValueError('Choose a factor dividing the native reference size')
        print(f'\nSpatial ratio x{factor}: {N//factor}x{N//factor} -> {N}x{N}',flush=True)
        model,selection=fit_model(fine['train'],fine['validation'],scale,factor,epochs)
        y=restrict(fine['test'],factor);base=baseline(y,factor)
        with torch.no_grad():prediction=model(base,y)
        values={'factor':factor,'coarse_size':N//factor,'fine_size':N,'cell_multiplier':factor**2,
                'selection':selection,'interpolation':metrics(base,fine['test'],y,factor,scale),
                'cnn':metrics(prediction,fine['test'],y,factor,scale)}
        assert values['cnn']['minimum_density']>0 and values['cnn']['coarse_max_error']<5e-6
        assert np.allclose(restrict(prediction,factor).numpy(),y.numpy(),atol=5e-6)
        torch.save({'state_dict':model.state_dict(),'factor':factor,'scale':scale,'selection':selection},out/f'cnn_x{factor}.pt')
        saved[f'coarse_x{factor}']=y.reshape(len(TEST_IDS),len(LABEL_TIMES),3,N//factor,N//factor).numpy()
        saved[f'interpolation_x{factor}']=base.reshape(len(TEST_IDS),len(LABEL_TIMES),3,N,N).numpy()
        saved[f'cnn_x{factor}']=prediction.reshape(len(TEST_IDS),len(LABEL_TIMES),3,N,N).numpy()
        print(json.dumps({k:v for k,v in values.items() if k!='selection'},indent=2),flush=True)
        results.append(values)
        report={'configuration':{'native_fine_size':N,'ratios':list(ratios),'times':LABEL_TIMES.tolist(),
                                'train_ids':list(TRAIN_IDS),'validation_ids':list(VAL_IDS),'test_ids':list(TEST_IDS),
                                'width':WIDTH,'epochs':epochs,'batch_size':BATCH,'learning_rate':LR,'seed':SEED,
                                'length':L,'cs':CS,'kappa':KAPPA,'dt':DT,'scale':scale.tolist(),
                                'task':'single-frame spatial reconstruction','target_origin':'native finite-volume simulation'},
                'solver_diagnostics':diagnostics,'results':results}
        (out/'results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    np.savez_compressed(out/'test_reconstructions.npz',**saved)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=Path('ratio_outputs'))
    parser.add_argument('--epochs',type=int,default=EPOCHS)
    parser.add_argument('--ratios',type=int,nargs='+',default=list(RATIOS))
    args=parser.parse_args()
    run(args.out,tuple(args.ratios),args.epochs)
