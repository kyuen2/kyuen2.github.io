"""Shared, reproducible training and evaluation for DeepONet, FNO and PINO.

All methods use identical run-level splits and a train-only normalizer. PINO is
an FNO trained with an additional conservative, time-integrated Euler defect.
The defect is a coarse discrete regularizer, not Athena's numerical scheme.
"""
from __future__ import annotations
import argparse
from copy import deepcopy
import json
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from .data import FramePairs, StateNormalizer, DEFAULT_SPLIT, validate_split
from .models import DeepONet2D, FNO2D
from .physics import integral_euler_residual, pressure

DEFAULTS={
    "model":"fno", "epochs":60, "batch_size":4, "learning_rate":0.001,
    "seed":2026, "threads":2, "device":"auto", "pair_stride":1,
    "max_pairs_per_run":None, "width":24, "modes":8, "depth":3,
    "sensors":8, "latent":32, "hidden":64, "gradient_clip":1.0,
    "physics_weight":0.01, "conservation_weight":0.01,
    "physics_warmup_epochs":5, "physics_intervals":2,
    "rollout_steps":5, "split":DEFAULT_SPLIT,
}


def resolve_config(config:dict) -> dict:
    cfg=deepcopy(DEFAULTS);cfg.update(config)
    cfg["model"]=cfg["model"].lower()
    if cfg["model"] not in {"deeponet","fno","pino"}:raise ValueError("Unknown model")
    for key in ["epochs","batch_size","threads","physics_intervals"]:
        if int(cfg[key])<1:raise ValueError(f"{key} must be positive")
    if cfg["learning_rate"]<=0 or cfg["physics_weight"]<0 or cfg["conservation_weight"]<0:
        raise ValueError("Invalid loss weight or learning rate")
    if cfg["physics_warmup_epochs"] < 0:
        raise ValueError("physics_warmup_epochs must be nonnegative")
    if cfg["model"] == "pino" and (cfg["epochs"] <= cfg["physics_warmup_epochs"] or cfg["physics_weight"] <= 0):
        raise ValueError("PINO requires positive physics_weight and epochs greater than physics_warmup_epochs; use model=fno for data-only training")
    for key in ["cache_dir","output_dir"]:
        if key not in cfg:raise ValueError(f"Configuration requires {key}")
        cfg[key]=str(Path(cfg[key]).expanduser().resolve())
    if cfg["cache_dir"]==cfg["output_dir"]:raise ValueError("Cache and output folders must differ")
    return cfg


def choose_device(name:str) -> torch.device:
    if name=="auto":return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device=torch.device(name)
    if device.type=="cuda" and not torch.cuda.is_available():raise ValueError("CUDA requested but unavailable")
    return device


def construct_model(cfg):
    if cfg["model"]=="deeponet":
        return DeepONet2D(channels=5,sensors=cfg["sensors"],latent=cfg["latent"],hidden=cfg["hidden"])
    return FNO2D(channels=5,width=cfg["width"],modes=cfg["modes"],depth=cfg["depth"])


def balance_regularizer(model,z0,u0,dt,normalizer,dataset,intervals):
    """Interval-wise FV balance on intermediate neural predictions.

    No explicit FV step uses the sparse saved-frame interval. The neural map is
    queried at intermediate times and trapezoidal flux quadrature is used.
    Temporal quadrature and unresolved-scale errors remain; this is not a
    substitute for a CFL-controlled CFD solver.
    """
    fractions=torch.linspace(0,1,intervals+1,device=u0.device,dtype=u0.dtype)
    states=[u0]
    for fraction in fractions[1:]:
        states.append(normalizer.decode(model(z0,dt*fraction)))
    states=torch.stack(states,dim=1)
    times=dt[:,None]*fractions[None,:]
    residual=integral_euler_residual(states,times,dataset.gamma,dataset.dx,dataset.dy)
    sub_dt=(times[:,1:]-times[:,:-1])[:,:,None,None,None]
    standardized=residual/normalizer.u_scale[:,None]/(sub_dt/0.1)
    physics=F.smooth_l1_loss(standardized,torch.zeros_like(standardized))
    drift=(states[:,-1].mean(dim=(-2,-1))-u0.mean(dim=(-2,-1)))/normalizer.u_scale.flatten()
    conservation=drift.square().mean()
    return physics,conservation


@torch.no_grad()
def validation_loss(model,loader,normalizer,device):
    model.eval();total=0.;count=0
    for batch in loader:
        a,b,dt=[batch[k].to(device) for k in ("u0","u1","dt")]
        pred=model(normalizer.encode(a),dt)
        loss=F.mse_loss(pred,normalizer.encode(b))
        if not torch.isfinite(loss):raise FloatingPointError("Nonfinite validation loss")
        total+=float(loss)*len(a);count+=len(a)
    return total/count


def atomic_json(path:Path,data:dict|list):
    # No delete/rename of raw data; the caller owns the generated output path.
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")


@torch.no_grad()
def evaluate(model,dataset,normalizer,device,output:Path,rollout_steps=5,training_run_ids=None):
    model.eval()
    grouped={rid:[] for rid in dataset.run_ids}
    predictions={rid:[] for rid in dataset.run_ids}
    for i in range(len(dataset)):
        b=dataset[i];rid=b["run_id"]
        u0,u1=b["u0"][None].to(device),b["u1"][None].to(device)
        dt=b["dt"][None].to(device)
        z0=normalizer.encode(u0);z1=normalizer.encode(u1)
        zh=model(z0,dt);pred=normalizer.decode(zh)
        if not torch.isfinite(pred).all():raise FloatingPointError(f"Nonfinite prediction on {rid}")
        scale=normalizer.u_scale
        standardized_rmse=((pred-u1)/scale).square().mean(dim=(0,2,3)).sqrt()
        relative_l2=(pred-u1).square().sum(dim=(0,2,3)).sqrt()/u1.square().sum(dim=(0,2,3)).sqrt().clamp_min(1e-8)
        persistence=((u0-u1)/scale).square().mean(dim=(0,2,3)).sqrt()
        mean_drift=(pred.mean(dim=(2,3))-u0.mean(dim=(2,3)))/scale.flatten()
        ref_drift=(u1.mean(dim=(2,3))-u0.mean(dim=(2,3)))/scale.flatten()
        times=torch.stack([torch.zeros_like(dt),dt],dim=1)
        # Endpoint-only diagnostic: the same operator/quadrature on prediction and reference.
        def endpoint_defect(end):
            res=integral_euler_residual(torch.stack([u0,end],dim=1),times,dataset.gamma,dataset.dx,dataset.dy)
            return float((res[:,0]/scale/(dt[:,None,None,None]/.1)).square().mean().sqrt())
        q=zh*normalizer.std+normalizer.mean
        clamped=((q[:,0].abs()>18)|(q[:,4].abs()>18)).float().mean()
        record={"frame":b["frame"],"dt":float(dt[0]),"normalized_q_mse":float(F.mse_loss(zh,z1)),
                "scaled_conservative_rmse":standardized_rmse.cpu().tolist(),
                "relative_conservative_l2":relative_l2.cpu().tolist(),
                "persistence_scaled_rmse":persistence.cpu().tolist(),
                "scaled_integral_drift":mean_drift[0].cpu().tolist(),
                "reference_scaled_integral_drift":ref_drift[0].cpu().tolist(),
                "endpoint_euler_defect":endpoint_defect(pred),"reference_endpoint_euler_defect":endpoint_defect(u1),
                "min_density":float(pred[:,0].min()),"min_pressure":float(pressure(pred,dataset.gamma).min()),
                "log_guard_fraction":float(clamped)}
        grouped[rid].append(record)
        if not predictions[rid]:predictions[rid].append((u0.cpu().numpy()[0],u1.cpu().numpy()[0],pred.cpu().numpy()[0],b["frame"]))
    summary={}
    training_amplitudes = [dataset.index["runs"][r]["dedt"] for r in (training_run_ids or [])]
    for rid,records in grouped.items():
        amplitude = dataset.index["runs"][rid]["dedt"]
        role = "held_out" if not training_amplitudes else (
            "interpolation" if min(training_amplitudes) <= amplitude <= max(training_amplitudes) else "extrapolation"
        )
        summary[rid]={"pairs":len(records),"q_mse":float(np.mean([r["normalized_q_mse"] for r in records])),
                      "scaled_rmse":np.mean([r["scaled_conservative_rmse"] for r in records],axis=0).tolist(),
                      "persistence_scaled_rmse":np.mean([r["persistence_scaled_rmse"] for r in records],axis=0).tolist(),
                      "endpoint_euler_defect":float(np.mean([r["endpoint_euler_defect"] for r in records])),
                      "reference_endpoint_euler_defect":float(np.mean([r["reference_endpoint_euler_defect"] for r in records])),
                      "amplitude_role":role}
        a,b,c,frame=predictions[rid][0]
        np.savez_compressed(output/f"prediction_{rid}.npz",input=a,reference=b,prediction=c,frame=frame,gamma=dataset.gamma,box=dataset.box)
    rollouts={}
    for rid in dataset.run_ids:
        trajectory=dataset.states[rid]
        times=dataset.times[rid]
        n=min(int(rollout_steps),len(times)-1)
        current=trajectory[0:1].to(device)
        records=[];preds=[current.cpu().numpy()[0]]
        for j in range(n):
            dt=torch.tensor([times[j+1]-times[j]],dtype=current.dtype,device=device)
            current=normalizer.decode(model(normalizer.encode(current),dt))
            ref=trajectory[j+1:j+2].to(device)
            err=float(((current-ref)/normalizer.u_scale).square().mean().sqrt())
            if not np.isfinite(err):raise FloatingPointError(f"Nonfinite rollout on {rid}")
            records.append({"frame":j+1,"time":float(times[j+1]),"scaled_rmse":err,
                            "min_pressure":float(pressure(current,dataset.gamma).min()),"min_density":float(current[:,0].min())})
            preds.append(current.cpu().numpy()[0])
        rollouts[rid]=records
        np.savez_compressed(output/f"rollout_{rid}.npz",prediction=np.stack(preds),reference=trajectory[:n+1].numpy(),times=times[:n+1],gamma=dataset.gamma,box=dataset.box)
    result={"channels":["rho","mx","my","mz","E"],"by_run":summary,"one_step":grouped,"rollout":rollouts,
            "interpretation":"Held-out amplitude runs share initial Fourier phases. Coarse Rusanov residuals reflect both numerical discretization and the unresolved fluxes introduced by spatial averaging."}
    atomic_json(output/"metrics.json",result)
    return result


def train_experiment(config:dict) -> dict:
    cfg=resolve_config(config);output=Path(cfg["output_dir"])
    output.mkdir(parents=True,exist_ok=True)
    if (output/"checkpoint.pt").exists():
        raise FileExistsError(f"Output already contains a checkpoint: {output}. Choose a fresh output_dir.")
    torch.set_num_threads(int(cfg["threads"]))
    random.seed(cfg["seed"]);np.random.seed(cfg["seed"]);torch.manual_seed(cfg["seed"])
    if torch.cuda.is_available():torch.cuda.manual_seed_all(cfg["seed"])
    device=choose_device(cfg["device"])
    index=json.loads((Path(cfg["cache_dir"])/"index.json").read_text())
    validate_split(cfg["split"],set(index["runs"]))
    kwargs=dict(pair_stride=cfg["pair_stride"],max_pairs_per_run=cfg["max_pairs_per_run"])
    train=FramePairs(cfg["cache_dir"],cfg["split"]["train"],**kwargs)
    valid=FramePairs(cfg["cache_dir"],cfg["split"]["validation"],**kwargs)
    test=FramePairs(cfg["cache_dir"],cfg["split"]["test"],**kwargs)
    if any(d.gamma != train.gamma or d.box != train.box or d.index["size"] != train.index["size"] for d in (valid,test)):
        raise ValueError("Training, validation and test must share gamma, domain and resolution")
    norm=StateNormalizer.fit(train).to(device)
    model=construct_model(cfg).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=cfg["learning_rate"])
    gen=torch.Generator().manual_seed(cfg["seed"])
    loader=DataLoader(train,batch_size=cfg["batch_size"],shuffle=True,generator=gen,num_workers=0)
    val_loader=DataLoader(valid,batch_size=cfg["batch_size"],shuffle=False,num_workers=0)
    atomic_json(output/"config.json",cfg);atomic_json(output/"normalizer.json",norm.state_dict())
    start=time.perf_counter();history=[];best=float("inf");best_state=None;best_epoch=None
    physics_steps=0;selected_physics_steps=0
    for epoch in range(1,cfg["epochs"]+1):
        model.train();totals=np.zeros(4);count=0
        active=cfg["model"]=="pino" and epoch>cfg["physics_warmup_epochs"]
        for batch in loader:
            u0,u1,dt=[batch[k].to(device) for k in ("u0","u1","dt")]
            z0,z1=norm.encode(u0),norm.encode(u1)
            optimizer.zero_grad(set_to_none=True)
            pred=model(z0,dt)
            data_loss=F.mse_loss(pred,z1)
            physical=data_loss.new_zeros(());conservation=data_loss.new_zeros(())
            if active:
                physical,conservation=balance_regularizer(model,z0,u0,dt,norm,train,cfg["physics_intervals"])
            loss=data_loss+cfg["physics_weight"]*physical+cfg["conservation_weight"]*conservation
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite loss; reduce learning rate/physics weight")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),cfg["gradient_clip"],error_if_nonfinite=True)
            optimizer.step()
            if active:physics_steps+=1
            totals+=np.array([float(loss.detach()),float(data_loss.detach()),float(physical.detach()),float(conservation.detach())])*len(u0)
            count+=len(u0)
        val=validation_loss(model,val_loader,norm,device)
        row=dict(epoch=epoch,train_total=totals[0]/count,train_data=totals[1]/count,train_physics=totals[2]/count,
                 train_conservation=totals[3]/count,validation_data=val,physics_active=bool(active))
        history.append(row)
        eligible = cfg["model"] != "pino" or active
        if eligible and val<best:
            best=val;best_epoch=epoch;selected_physics_steps=physics_steps
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(f"{cfg['model']} epoch {epoch:03d}: data={row['train_data']:.5g} physics={row['train_physics']:.5g} validation={val:.5g}",flush=True)
        atomic_json(output/"history.json",history)
    if best_state is None:raise RuntimeError("No eligible finite validation checkpoint was produced")
    model.load_state_dict(best_state)
    checkpoint={"model_state":best_state,"config":cfg,"normalizer":norm.state_dict(),"best_epoch":best_epoch,
                "gamma":train.gamma,"box":train.box,"resolution":index["size"],"torch_version":str(torch.__version__),
                "selected_checkpoint_physics_steps":selected_physics_steps}
    torch.save(checkpoint,output/"checkpoint.pt")
    metrics=evaluate(model,test,norm,device,output,cfg["rollout_steps"],cfg["split"]["train"])
    result={"model":cfg["model"],"output_dir":str(output),"best_epoch":best_epoch,"best_validation_mse":best,
            "training_seconds":time.perf_counter()-start,"device":str(device),"train_pairs":len(train),"validation_pairs":len(valid),
            "test_pairs":len(test),"physics_epochs_executed":sum(h["physics_active"] for h in history),
            "physics_steps_executed":physics_steps,"selected_checkpoint_physics_steps":selected_physics_steps,"metrics":metrics["by_run"]}
    atomic_json(output/"summary.json",result)
    from .plotting import save_training_figures
    save_training_figures(output)
    return result


def load_experiment(checkpoint_path,device="cpu"):
    """Load a checkpoint created by this project (never load untrusted pickle files)."""
    dev=choose_device(device)
    checkpoint=torch.load(checkpoint_path,map_location="cpu",weights_only=True)
    model=construct_model(checkpoint["config"]).to(dev)
    model.load_state_dict(checkpoint["model_state"]);model.eval()
    norm=StateNormalizer.from_state_dict(checkpoint["normalizer"]).to(dev)
    return model,norm,checkpoint


def main(default_model=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=None)
    parser.add_argument("--model",choices=["deeponet","fno","pino"],default=default_model)
    parser.add_argument("--cache-dir",type=Path)
    parser.add_argument("--output-dir",type=Path)
    parser.add_argument("--epochs",type=int)
    parser.add_argument("--device")
    args=parser.parse_args();config={}
    if args.config:
        config=json.loads(args.config.read_text(encoding="utf-8"))
        # Config-relative paths refer to the project root, not caller's cwd.
        project=args.config.resolve().parent.parent
        for key in ("cache_dir","output_dir"):
            if key in config and not Path(config[key]).is_absolute():config[key]=str(project/config[key])
    for key in ("model","cache_dir","output_dir","epochs","device"):
        value=getattr(args,key)
        if value is not None:config[key]=str(value) if isinstance(value,Path) else value
    result=train_experiment(config)
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
