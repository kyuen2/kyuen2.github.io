"""二维自引力流场超分辨率。运行：python gravity_sr_2d.py"""
# %% setup
from pathlib import Path
import copy, json, random, time
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SEED = 2026
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
N, FACTOR, NC = 64, 4, 16
L, CS, KAPPA, RHO0 = 2*np.pi, .30, 4., 1.
DT, SAVE_EVERY, NT = .002, 30, 13
TIMES = np.arange(NT)*DT*SAVE_EVERY
OBS = np.arange(0, NT, 2)
MISSING = np.arange(1, NT, 2)
LABELS = np.arange(0, NT, 4)
TRAIN_IDS = tuple(range(100,112))
VAL_IDS, TEST_IDS = (200,201,202), (300,301,302,303)
WIDTH, EPOCHS, BATCH = 16, 90, 2
LR, LAMBDA, WARMUP = .001, .03, 15
DEVICE = torch.device('cpu')
OUT = Path('results_2d'); OUT.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi':110,'savefig.dpi':150,'font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False})
print(f'{len(OBS)} coarse frames {NC}x{NC} -> {NT} fine frames {N}x{N}')
print('fine labels:',LABELS.tolist(),'missing times:',np.round(TIMES[MISSING],2).tolist())

# %% solver
class EulerPoisson2D:
    """Cell averages q=[rho,mx,my], periodic Rusanov flux and SSP-RK2."""
    def __init__(self,n=N,gravity=KAPPA):
        self.n,self.dx,self.gravity=n,L/n,float(gravity)
        kx=2*np.pi*np.fft.rfftfreq(n,d=self.dx)
        ky=2*np.pi*np.fft.fftfreq(n,d=self.dx)
        lap=(2*np.sin(kx[None,:]*self.dx/2)/self.dx)**2+(2*np.sin(ky[:,None]*self.dx/2)/self.dx)**2
        self.inv=np.divide(1.,lap,out=np.zeros_like(lap),where=lap>0)
        self.gx=np.sin(kx[None,:]*self.dx)/self.dx
        self.gy=np.sin(ky[:,None]*self.dx)/self.dx
        self.gx[0,-1]=0.;self.gy[n//2,0]=0.
    def force(self,rho):
        d=rho-rho.mean(axis=(-2,-1),keepdims=True)
        ph=-self.gravity*np.fft.rfft2(d)*self.inv
        phi=np.fft.irfft2(ph,s=(self.n,self.n))
        gx=np.fft.irfft2(-1j*self.gx*ph,s=(self.n,self.n))
        gy=np.fft.irfft2(-1j*self.gy*ph,s=(self.n,self.n))
        return phi,gx,gy
    def rhs(self,q):
        rho,mx,my=q[...,0,:,:],q[...,1,:,:],q[...,2,:,:]
        if np.min(rho)<=0 or not np.isfinite(q).all():raise FloatingPointError('Invalid density')
        u,v=mx/rho,my/rho
        result=np.zeros_like(q)
        for axis,vel,flux in [(-1,u,np.stack((mx,mx*u+CS**2*rho,my*u),axis=-3)),
                              (-2,v,np.stack((my,mx*v,my*v+CS**2*rho),axis=-3))]:
            speed=np.maximum(np.abs(vel)+CS,np.roll(np.abs(vel)+CS,-1,axis))
            face=.5*(flux+np.roll(flux,-1,axis))-.5*speed[...,None,:,:]*(np.roll(q,-1,axis)-q)
            result-=(face-np.roll(face,1,axis))/self.dx
        _,gx,gy=self.force(rho)
        result[...,1,:,:]+=rho*gx;result[...,2,:,:]+=rho*gy
        return result
    def step(self,q,dt=DT):
        stage=q+dt*self.rhs(q)
        return .5*q+.5*(stage+dt*self.rhs(stage))


def initial_state(n,seed):
    rng=np.random.default_rng(seed)
    x=(np.arange(n)+.5)*L/n;xx,yy=np.meshgrid(x,x)
    rho=np.ones((n,n))
    for _ in range(4):
        cx,cy=rng.uniform(0,L,2);width=rng.uniform(.25,.45);amp=rng.uniform(.10,.24)
        dx=(xx-cx+L/2)%L-L/2;dy=(yy-cy+L/2)%L-L/2
        rho+=amp*np.exp(-(dx*dx+dy*dy)/(2*width**2))
    for kx,ky in [(1,1),(2,1),(1,2)]:
        rho+=.015*np.cos(kx*xx+ky*yy+rng.uniform(0,2*np.pi))
    rho*=RHO0/rho.mean()
    return np.stack((rho,np.zeros_like(rho),np.zeros_like(rho)))


def simulate(seed,gravity=KAPPA):
    solver=EulerPoisson2D(gravity=gravity);q=initial_state(N,seed)
    frames=[];max_cfl=0.
    for step in range((NT-1)*SAVE_EVERY+1):
        cfl=DT*np.max((np.abs(q[1])+np.abs(q[2]))/q[0]+2*CS)/solver.dx
        local_jeans=2*np.pi*CS/np.sqrt(KAPPA*np.max(q[0]))/solver.dx
        if local_jeans<6:raise RuntimeError('Refine the reference grid for this density')
        max_cfl=max(cfl,max_cfl)
        if cfl>.35:raise RuntimeError('Reduce DT')
        if step%SAVE_EVERY==0:frames.append(q.astype(np.float32))
        if step<(NT-1)*SAVE_EVERY:q=solver.step(q)
    return np.stack(frames),max_cfl

# %% data
start=time.perf_counter();arrays={};cfl={}
for name,ids in [('train',TRAIN_IDS),('validation',VAL_IDS),('test',TEST_IDS)]:
    runs=[simulate(seed) for seed in ids]
    arrays[name]=np.stack([run[0] for run in runs]);cfl[name]=max(run[1] for run in runs)
    print(name,arrays[name].shape)
data_seconds=time.perf_counter()-start
train_max=float(arrays['train'][:,:,0].max())
jeans_cells=2*np.pi*CS/np.sqrt(KAPPA*train_max)/(L/N)
print(f'data {data_seconds:.1f}s; CFL {max(cfl.values()):.3f}; minimum training Jeans length {jeans_cells:.1f} fine cells')
if jeans_cells<6:raise RuntimeError('Shorten the simulation or refine N')
np.savez_compressed(OUT/'dataset.npz',**arrays,times=TIMES)

# %% observation
def restrict(q):
    b=q.shape[:-2];h,w=q.shape[-2:]
    if h%FACTOR or w%FACTOR:raise ValueError('Use grid sizes that are multiples of FACTOR')
    return q.reshape(*b,h//FACTOR,FACTOR,w//FACTOR,FACTOR).mean(dim=(-3,-1))


def prolong(y):return y.repeat_interleave(FACTOR,-2).repeat_interleave(FACTOR,-1)


def time_interpolate(y):
    if y.shape[1]!=len(OBS):raise ValueError('Wrong observation times')
    pairs=torch.stack((y[:,:-1],.5*(y[:,:-1]+y[:,1:])),dim=2).flatten(1,2)
    return torch.cat((pairs,y[:,-1:]),dim=1)


def cubic(y):
    shape=y.shape;h,w=shape[-2:]
    padded=F.pad(y.reshape(-1,3,h,w),(2,2,2,2),mode='circular')
    q=F.interpolate(padded,size=((h+4)*FACTOR,(w+4)*FACTOR),mode='bicubic',align_corners=False)
    pad=2*FACTOR
    return q[...,pad:pad+h*FACTOR,pad:pad+w*FACTOR].reshape(*shape[:-2],h*FACTOR,w*FACTOR)


def spatial_baseline(y):
    q=cubic(y)
    rho=q[:,:,0].clamp_min(1e-5)
    rho*=prolong(y[:,:,0]/restrict(rho))
    m=q[:,:,1:]+prolong(y[:,:,1:]-restrict(q[:,:,1:]))
    return torch.cat((rho.unsqueeze(2),m),dim=2)

fine={key:torch.from_numpy(value) for key,value in arrays.items()}
coarse_truth={key:restrict(value) for key,value in fine.items()}
observed={key:value[:,OBS] for key,value in coarse_truth.items()}
interpolated={key:time_interpolate(value) for key,value in observed.items()}
bases={key:spatial_baseline(value) for key,value in interpolated.items()}
labels=fine['train'][:,LABELS]
scale=torch.stack(((labels[:,:,0]-RHO0).square().mean().sqrt(),
                    labels[:,:,1].square().mean().sqrt(),labels[:,:,2].square().mean().sqrt())).clamp_min(.005)
state_scale=scale.view(1,1,3,1,1)
print('input',tuple(observed['train'].shape),'labels',tuple(labels.shape),'scales',scale.tolist())

# %% physics
class Gravity2D(nn.Module):
    def __init__(self,gravity=KAPPA):
        super().__init__();source=EulerPoisson2D(gravity=gravity);self.gravity=gravity;self.dx=L/N
        for name,value in [('inv',source.inv),('gx_symbol',source.gx),('gy_symbol',source.gy)]:
            self.register_buffer(name,torch.tensor(value,dtype=torch.float32))
    def force(self,rho):
        ph=-self.gravity*torch.fft.rfft2(rho-rho.mean(dim=(-2,-1),keepdim=True))*self.inv
        phi=torch.fft.irfft2(ph,s=(N,N))
        gx=torch.fft.irfft2(-1j*self.gx_symbol*ph,s=(N,N))
        gy=torch.fft.irfft2(-1j*self.gy_symbol*ph,s=(N,N))
        return phi,gx,gy
    def forward(self,q):
        rho,mx,my=q[...,0,:,:],q[...,1,:,:],q[...,2,:,:]
        u,v=mx/rho,my/rho
        result=torch.zeros_like(q)
        for axis,vel,flux in [(-1,u,torch.stack((mx,mx*u+CS**2*rho,my*u),dim=-3)),
                              (-2,v,torch.stack((my,mx*v,my*v+CS**2*rho),dim=-3))]:
            speed=torch.maximum(vel.abs()+CS,torch.roll(vel.abs()+CS,-1,axis))
            face=.5*(flux+torch.roll(flux,-1,axis))-.5*speed.unsqueeze(-3)*(torch.roll(q,-1,axis)-q)
            result=result-(face-torch.roll(face,1,axis))/self.dx
        _,gx,gy=self.force(rho)
        return result+torch.stack((torch.zeros_like(rho),rho*gx,rho*gy),dim=-3)

physics=Gravity2D()
DYNAMIC_SCALE=state_scale*np.sqrt(KAPPA*RHO0)
FRAME_DT=float(TIMES[1]-TIMES[0])

def residual(q,operator=physics):
    rhs=operator(q)
    return ((q[:,1:]-q[:,:-1])/FRAME_DT-.5*(rhs[:,1:]+rhs[:,:-1]))/DYNAMIC_SCALE

# %% model
class SpaceTimeCNN(nn.Module):
    def __init__(self):
        super().__init__();self.register_buffer('scale',state_scale.clone())
        self.spatial=nn.Sequential(nn.Conv2d(3,WIDTH,3,padding=1,padding_mode='circular'),nn.GELU(),
                                   nn.Conv2d(WIDTH,WIDTH,3,padding=1,padding_mode='circular'),nn.GELU())
        self.temporal=nn.Conv1d(WIDTH,WIDTH,3,padding=1,padding_mode='replicate')
        self.output=nn.Conv2d(WIDTH,3,3,padding=1,padding_mode='circular')
        nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)
    def forward(self,y):
        parents=time_interpolate(y);base=spatial_baseline(parents)
        b,t,c,h,w=base.shape
        z=(base-base.new_tensor([RHO0,0.,0.]).view(1,1,3,1,1))/self.scale
        features=self.spatial(z.reshape(b*t,c,h,w)).reshape(b,t,WIDTH,h,w)
        timeline=features.permute(0,3,4,2,1).reshape(b*h*w,WIDTH,t)
        timeline=F.gelu(self.temporal(timeline))
        features=timeline.reshape(b,h,w,WIDTH,t).permute(0,4,3,1,2).reshape(b*t,WIDTH,h,w)
        raw=self.output(features).reshape(b,t,3,h,w)
        parent_raw=restrict(raw)
        # At observed times retain measured parent values. At missing times
        # local parent values can change; the global integrals remain fixed.
        log_parent=torch.log(parents[:,:,0])+self.scale[0,0,0,0,0]*parent_raw[:,:,0]
        target_rho=NC**2*parents[:,:,0].mean(dim=(-2,-1),keepdim=True)*torch.softmax(log_parent.flatten(-2),dim=-1).reshape(b,t,NC,NC)
        parent_m=parents[:,:,1:]+self.scale[:,:,1:]*(parent_raw[:,:,1:]-parent_raw[:,:,1:].mean(dim=(-2,-1),keepdim=True))
        mask=(torch.arange(t,device=y.device)%2==0).view(1,t,1,1)
        target_rho=torch.where(mask,parents[:,:,0],target_rho)
        parent_m=torch.where(mask.unsqueeze(2),parents[:,:,1:],parent_m)
        logits=torch.log(base[:,:,0])+self.scale[0,0,0,0,0]*raw[:,:,0]
        logits=logits.reshape(b,t,NC,FACTOR,NC,FACTOR).permute(0,1,2,4,3,5).flatten(-2)
        weights=torch.softmax(logits,dim=-1).reshape(b,t,NC,NC,FACTOR,FACTOR)
        rho=(FACTOR**2*target_rho[...,None,None]*weights).permute(0,1,2,4,3,5).reshape(b,t,N,N)
        m=base[:,:,1:]+self.scale[:,:,1:]*(raw[:,:,1:]-prolong(restrict(raw[:,:,1:])))+prolong(parent_m-parents[:,:,1:])
        return torch.cat((rho.unsqueeze(2),m),dim=2)

torch.manual_seed(SEED)
prototype=SpaceTimeCNN();initial_weights=copy.deepcopy(prototype.state_dict())
with torch.no_grad():assert torch.allclose(prototype(observed['validation'][:1]),bases['validation'][:1],atol=1e-6)
print('parameters',sum(p.numel() for p in prototype.parameters()))

# %% training
def train_model(use_physics):
    model=SpaceTimeCNN();model.load_state_dict(initial_weights)
    loader=DataLoader(TensorDataset(observed['train'],fine['train'][:,LABELS]),batch_size=BATCH,
                      shuffle=True,generator=torch.Generator().manual_seed(SEED))
    optimizer=torch.optim.Adam(model.parameters(),lr=LR)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,EPOCHS,eta_min=2e-5)
    best=float('inf');best_epoch=0;best_weights=copy.deepcopy(model.state_dict());history=[]
    start=time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        weight=LAMBDA*min(1.,max(0.,(epoch-WARMUP)/WARMUP)) if use_physics else 0.
        data_total,phys_total=0.,0.
        model.train()
        for y,target in loader:
            optimizer.zero_grad(set_to_none=True)
            q=model(y)
            data_loss=((q[:,LABELS]-target)/state_scale).square().mean()
            pde=residual(q).square().mean() if weight else q.new_zeros(())
            (data_loss+weight*pde).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            data_total+=float(data_loss.detach())*len(y);phys_total+=float(pde.detach())*len(y)
        model.eval()
        with torch.no_grad():
            qv=model(observed['validation'])
            val=float(((qv[:,LABELS]-fine['validation'][:,LABELS])/state_scale).square().mean())
            pv=float(residual(qv).square().mean())
        history.append({'epoch':epoch,'data':data_total/len(TRAIN_IDS),'physics':phys_total/len(TRAIN_IDS),'weight':weight,'validation':val,'validation_physics':pv})
        if (not use_physics or weight>0) and val<best:
            best,best_epoch,best_weights=val,epoch,copy.deepcopy(model.state_dict())
        scheduler.step()
        if epoch==1 or epoch%15==0:print(('Physics' if use_physics else 'CNN'),epoch,'validation',round(val,6),'PDE',round(pv,5),flush=True)
    model.load_state_dict(best_weights);model.eval()
    elapsed=time.perf_counter()-start
    print('selected',best_epoch,'seconds',round(elapsed,1),flush=True)
    return model,history,{'epoch':best_epoch,'validation':best,'seconds':elapsed}

supervised,history_cnn,selection_cnn=train_model(False)
physics_model,history_pi,selection_pi=train_model(True)

# %% evaluation
with torch.no_grad():
    predictions={'Interpolation':bases['test'],'CNN':supervised(observed['test']),
                 'Physics-informed CNN':physics_model(observed['test'])}
truth=fine['test']

def metrics(q):
    sq=((q-truth)/state_scale).square()
    dr=q[:,:,0]-truth[:,:,0]
    delta=((dr.square().mean((-2,-1))/(truth[:,:,0]-RHO0).square().mean((-2,-1))).sqrt()).mean()
    _,gx,gy=physics.force(q[:,:,0]);_,tx,ty=physics.force(truth[:,:,0])
    force=((gx-tx).square()+(gy-ty).square()).mean().sqrt()/(tx.square()+ty.square()).mean().sqrt()
    return {'state_rmse':float(sq.mean().sqrt()),'missing_time_rmse':float(sq[:,MISSING].mean().sqrt()),
            'density_contrast_rel_l2':float(delta),'force_rel_l2':float(force),
            'pde_rms':float(residual(q).square().mean().sqrt()),
            'coarse_max_error':float((restrict(q)[:,OBS]-observed['test']).abs().max()),
            'minimum_density':float(q[:,:,0].min()),
            'per_run_rmse':sq.mean((1,2,3,4)).sqrt().tolist()}

with torch.no_grad():
    scores={name:metrics(q) for name,q in predictions.items()}
    reference_residual=float(residual(truth).square().mean().sqrt())
for name,s in scores.items():print(name,{k:round(v,6) for k,v in s.items() if isinstance(v,float)})
print('reference saved-time residual',reference_residual)
np.savez_compressed(OUT/'predictions.npz',reference=truth.numpy(),coarse=observed['test'].numpy(),
                    interpolation=predictions['Interpolation'].numpy(),cnn=predictions['CNN'].numpy(),
                    physics=predictions['Physics-informed CNN'].numpy(),times=TIMES)

# %% evolution
reference_solver=EulerPoisson2D()
example=arrays['test'][0]
initial_rho=example[0,0]
_,gx,gy=reference_solver.force(initial_rho)
pgx=-CS**2*(np.roll(np.log(initial_rho),-1,-1)-np.roll(np.log(initial_rho),1,-1))/(2*L/N)
pgy=-CS**2*(np.roll(np.log(initial_rho),-1,-2)-np.roll(np.log(initial_rho),1,-2))/(2*L/N)
gravity_pressure_ratio=float(np.sqrt(np.mean(gx*gx+gy*gy))/np.sqrt(np.mean(pgx*pgx+pgy*pgy)))
no_gravity,_=simulate(TEST_IDS[0],gravity=0.)
fig,axes=plt.subplots(1,4,figsize=(12,3.3),constrained_layout=True)
vmax=float(example[:,0].max());vmin=float(example[:,0].min())
for ax,idx in zip(axes[:3],[0,NT//2,NT-1]):
    im=ax.imshow(example[idx,0],origin='lower',cmap='magma',vmin=vmin,vmax=vmax,extent=(0,L,0,L))
    ax.set_title(f't = {TIMES[idx]:.2f}');ax.set_xticks([]);ax.set_yticks([])
fig.colorbar(im,ax=axes[:3].tolist(),label='Density',shrink=.75)
axes[3].plot(TIMES,np.std(example[:,0],axis=(-2,-1)),label='kappa = 4')
axes[3].plot(TIMES,np.std(no_gravity[:,0],axis=(-2,-1)),label='kappa = 0')
axes[3].set(xlabel='Time',ylabel='Density contrast RMS');axes[3].legend(fontsize=8)
fig.savefig(OUT/'evolution.png',bbox_inches='tight');plt.show()
print('Initial RMS gravity / pressure acceleration:',round(gravity_pressure_ratio,2))
assert gravity_pressure_ratio>1

# %% plots
# Fixed example: first test trajectory, the final missing time.
frame=int(MISSING[-1]);r=truth[0,frame,0].numpy()
fig,axes=plt.subplots(2,4,figsize=(12,6),constrained_layout=True)
fields={'Reference':truth,**predictions}
vmin=min(float(q[0,frame,0].min()) for q in fields.values());vmax=max(float(q[0,frame,0].max()) for q in fields.values())
errmax=max(float((q[0,frame,0]-truth[0,frame,0]).abs().max()) for q in predictions.values())
for j,(name,q) in enumerate(fields.items()):
    im=axes[0,j].imshow(q[0,frame,0],origin='lower',extent=(0,L,0,L),cmap='magma',vmin=vmin,vmax=vmax,interpolation='nearest')
    er=axes[1,j].imshow(q[0,frame,0]-truth[0,frame,0],origin='lower',extent=(0,L,0,L),cmap='RdBu_r',vmin=-errmax,vmax=errmax,interpolation='nearest')
    axes[0,j].set_title(name,fontsize=9)
    for ax in axes[:,j]:ax.set_xticks([]);ax.set_yticks([])
fig.colorbar(im,ax=axes[0,:].tolist(),label='Density',shrink=.8)
fig.colorbar(er,ax=axes[1,:].tolist(),label='Density error',shrink=.8)
fig.suptitle(f'Test seed {TEST_IDS[0]}, missing time t={TIMES[frame]:.2f}')
fig.savefig(OUT/'comparison.png',bbox_inches='tight');plt.show()
fig,axes=plt.subplots(1,2,figsize=(9,3.5),constrained_layout=True)
for name,h in [('CNN',history_cnn),('Physics-informed CNN',history_pi)]:
    axes[0].semilogy([x['epoch'] for x in h],[x['validation'] for x in h],label=name)
for name,q in predictions.items():
    bytime=((q-truth)/state_scale).square().mean((0,2,3,4)).sqrt()
    axes[1].plot(TIMES,bytime,label=name)
axes[0].set(xlabel='Epoch',ylabel='Validation MSE');axes[1].set(xlabel='Time',ylabel='State RMSE')
for ax in axes:ax.legend(fontsize=8)
fig.savefig(OUT/'errors.png',bbox_inches='tight');plt.show()

# %% checks
s=EulerPoisson2D();q=initial_state(N,TRAIN_IDS[0]);phi,gx,gy=s.force(q[0])
lap=(np.roll(phi,1,0)+np.roll(phi,-1,0)+np.roll(phi,1,1)+np.roll(phi,-1,1)-4*phi)/s.dx**2
assert np.max(np.abs(lap-KAPPA*(q[0]-q[0].mean())))<1e-9
assert abs(np.mean(q[0]*gx))+abs(np.mean(q[0]*gy))<1e-10
assert np.allclose(physics(torch.tensor(q,dtype=torch.float32)).detach(),s.rhs(q),rtol=1e-3,atol=3e-6)
assert np.max(np.abs(s.rhs(q).mean((-2,-1))))<1e-10
assert torch.allclose(restrict(prolong(observed['train'][:1])),observed['train'][:1],atol=3e-7)
assert all(v['coarse_max_error']<3e-6 and v['minimum_density']>0 for v in scores.values())
probe=SpaceTimeCNN();out=probe(observed['train'][:1]);residual(out).square().mean().backward()
assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in probe.parameters())
assert sum(float(p.grad.abs().sum()) for p in probe.parameters())>0
assert set(TRAIN_IDS).isdisjoint(VAL_IDS+TEST_IDS)
assert set(VAL_IDS).isdisjoint(TEST_IDS)
assert set(MISSING).isdisjoint(LABELS)
print('2D solver, gradients, positive density and observed block averages: passed')

# %% save
config={'seed':SEED,'fine':N,'coarse':NC,'factor':FACTOR,'frames':NT,'times':TIMES.tolist(),
        'observed':OBS.tolist(),'missing':MISSING.tolist(),'labels':LABELS.tolist(),
        'train_ids':list(TRAIN_IDS),'val_ids':list(VAL_IDS),'test_ids':list(TEST_IDS),
        'length':L,'sound_speed':CS,'gravity':KAPPA,'dt':DT,'save_every':SAVE_EVERY,
        'width':WIDTH,'epochs':EPOCHS,'lambda':LAMBDA,'warmup':WARMUP,'scale':scale.tolist()}
report={'config':config,'scores':scores,'selection_cnn':selection_cnn,'selection_physics':selection_pi,
        'reference_residual':reference_residual,'training_jeans_cells_min':jeans_cells,
        'gravity_pressure_ratio':gravity_pressure_ratio,
        'history_cnn':history_cnn,'history_physics':history_pi,'data_seconds':data_seconds}
(OUT/'results.json').write_text(json.dumps(report,indent=2))
for name,model in [('cnn',supervised),('physics',physics_model)]:
    torch.save({'state_dict':model.state_dict(),'config':config},OUT/(name+'.pt'))
