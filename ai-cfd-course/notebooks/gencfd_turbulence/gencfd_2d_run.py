"""Laptop-runnable 2D GenCFD example using official v1.0.0 modules.

Includes GenCFD's core components adapted for laptop CPU/GPU execution:
- All-to-all temporal pair training across trajectory snapshots (SI Eq. 16)
- Official PreconditionedDenoiser (U-ViT with attention, position encoding, QK norm)
- Exponential VE diffusion, log-uniform noise sampling, EDM weighting, and
  second-moment variance-capturing consistency loss (DenoisingModel.loss_fn)
- Warmup + cosine LR schedule, gradient clipping, EMA tracking, and multi-noise eval_fn
- Official SdeSampler + EulerMaruyama + edm_noise_decay (rho=7) reverse SDE sampling
- GenCFD statistical metrics: relative mean/std L2 errors, 1D Wasserstein-1 distance,
  kinetic energy spectrum, ensemble spread, and Helmholtz projection divergence.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

COMMIT = '2b3fadff5c2ed81b2623bed0b61d5478364001e0'
VERSION = 'v1.0.0'
HERE = Path(__file__).resolve().parent
for _root in (HERE.parent, HERE.parent / '_revision_w14_frisch' / 'gencfd_illustrated'):
    _candidate = _root / 'upstream' / f'GenCFD-{COMMIT}'
    if (_candidate / 'GenCFD' / '__init__.py').is_file():
        sys.path.insert(0, str(_candidate))
        break

from GenCFD.diffusion import diffusion
from GenCFD.diffusion.samplers import SdeSampler
from GenCFD.diffusion.schedulers import edm_noise_decay
from GenCFD.model import PreconditionedDenoiser
from GenCFD.model.probabilistic_diffusion.denoising_model import DenoisingModel
from GenCFD.solvers.sde import EulerMaruyama
from physics import FourierGrid

SIGMA_DATA = 0.5
SIGMA_MAX = 8.0
SIGMA_END = 0.001
RHO = 7
CONSISTENT_WEIGHT = 0.2
TRAIN_TIMES = (1.0, 2.0, 3.0, 4.0)
EVAL_TIMES = (1.0, 2.0, 4.0)


def select_device(choice: str, threads: int) -> torch.device:
    torch.set_num_threads(threads)
    if choice == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(choice)


def scheme_for_class(device: torch.device = torch.device('cpu')) -> diffusion.Diffusion:
    """GenCFD variance-exploding exponential noise schedule."""
    return diffusion.Diffusion.create_variance_exploding(
        sigma=diffusion.exponential_noise_schedule(
            clip_max=SIGMA_MAX / SIGMA_DATA, device=device
        ),
        data_std=SIGMA_DATA,
        device=device,
    )


def condition_channels(condition: torch.Tensor, lead: torch.Tensor, max_lead: float = 4.0) -> torch.Tensor:
    """Concatenate normalized initial velocity (2 ch) with a scaled lead-time channel."""
    lead_map = (lead / max_lead)[:, None, None, None].expand_as(condition[:, :1])
    return torch.cat((condition, lead_map), dim=1)


def model_for_class(
    res: int, device: torch.device = torch.device('cpu'), config: dict | None = None
) -> PreconditionedDenoiser:
    """Official GenCFD 2D U-ViT denoiser sized for laptop execution."""
    cfg = config or dict(
        in_channels=5,
        out_channels=2,
        spatial_resolution=(res, res),
        time_cond=False,
        num_channels=(24, 48),
        downsample_ratio=(2, 2),
        num_blocks=2,
        noise_embed_dim=64,
        input_proj_channels=24,
        output_proj_channels=24,
        padding_method='circular',
        use_attention=True,
        num_heads=4,
        use_position_encoding=True,
        normalize_qk=True,
        sigma_data=SIGMA_DATA,
    )
    return PreconditionedDenoiser(**cfg, device=device)


class AllToAllFlowDataset(Dataset):
    """All-to-all trajectory pair dataset (GenCFD SI Eq. 16).

    For each simulated trajectory with unperturbed start t=0 and snapshots
    t_1 < ... < t_K, yields every ordered pair (t_a, t_b) with Δt = t_b - t_a > 0.
    """

    def __init__(self, conditions: torch.Tensor, targets: torch.Tensor, times: torch.Tensor, scale: float):
        self.conditions = conditions / scale
        self.targets = targets / scale
        self.times = times
        self.groups, self.members, self.n_times = targets.shape[:3]
        self.max_lead = float(times[-1])
        # Build all ordered index pairs (a, b) with 0 <= a < b <= n_times
        # where index 0 refers to the unperturbed condition at t=0.
        self.pairs = [
            (a, b) for a in range(self.n_times) for b in range(a + 1, self.n_times + 1)
        ]

    def __len__(self) -> int:
        return self.groups * self.members * len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        n_pairs = len(self.pairs)
        gm, p_idx = divmod(idx, n_pairs)
        g, m = divmod(gm, self.members)
        a, b = self.pairs[p_idx]
        if a == 0:
            x_start = self.conditions[g]
            t_start = 0.0
        else:
            x_start = self.targets[g, m, a - 1]
            t_start = float(self.times[a - 1])
        x_end = self.targets[g, m, b - 1]
        dt = torch.tensor(float(self.times[b - 1]) - t_start, dtype=torch.float32)
        cond = torch.cat((x_start, (dt / self.max_lead).expand_as(x_start[:1])), dim=0)
        return dict(initial_cond=cond, target_cond=x_end, lead_time=dt)


def wasserstein_1d(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Exact 1D Wasserstein-1 distance matching GenCFD/eval/metrics/wasserstein.py."""
    u_sorted = torch.sort(u).values
    v_sorted = torch.sort(v).values
    grid = torch.sort(torch.cat((u_sorted, v_sorted))).values
    deltas = torch.diff(grid)
    u_cdf = torch.searchsorted(u_sorted, grid[:-1], right=True).float() / u.numel()
    v_cdf = torch.searchsorted(v_sorted, grid[:-1], right=True).float() / v.numel()
    return torch.sum(torch.abs(u_cdf - v_cdf) * deltas)


@torch.no_grad()
def gencfd_metrics(grid: FourierGrid, reference: torch.Tensor, generated: torch.Tensor) -> dict:
    """Compute GenCFD statistical metrics for one conditional ensemble."""
    def summary(fields: torch.Tensor) -> dict:
        div, _ = grid.derivatives(fields)
        energy = 0.5 * fields.square().sum(1).mean((-2, -1))
        spread = fields.std(0, unbiased=False).square().mean().sqrt().item()
        return dict(
            energy=energy.mean().item(),
            energy_std=energy.std(unbiased=False).item(),
            spread=spread,
            max_div=div.abs().max().item(),
        )

    ref_mean, gen_mean = reference.mean(0), generated.mean(0)
    ref_std, gen_std = reference.std(0, unbiased=False), generated.std(0, unbiased=False)
    mean_rmse = (ref_mean - gen_mean).square().mean().sqrt().item()
    mean_rel_l2 = (
        (gen_mean - ref_mean).norm() / ref_mean.norm().clamp_min(1e-12)
    ).item()
    std_rel_l2 = (
        (gen_std - ref_std).norm() / ref_std.norm().clamp_min(1e-12)
    ).item()

    # Pointwise 1D Wasserstein-1 averaged over 64 fixed spatial probes and 2 velocity components.
    n = reference.shape[-1]
    stride = max(1, n // 8)
    ref_pts = reference[:, :, ::stride, ::stride].reshape(len(reference), 2, -1)
    gen_pts = generated[:, :, ::stride, ::stride].reshape(len(generated), 2, -1)
    w1_vals = [
        wasserstein_1d(gen_pts[:, ch, pt], ref_pts[:, ch, pt]).item()
        for ch in range(2)
        for pt in range(ref_pts.shape[-1])
    ]
    return dict(
        reference=summary(reference),
        generated=summary(generated),
        mean_rmse=mean_rmse,
        mean_rel_l2=mean_rel_l2,
        std_rel_l2=std_rel_l2,
        wasserstein_1=float(np.mean(w1_vals)),
    )


def make_lr_schedule(optimizer: torch.optim.Optimizer, steps: int, warmup: int) -> torch.optim.lr_scheduler.LambdaLR:
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train(
    data: Path,
    out: Path,
    steps: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    consistent_weight: float = CONSISTENT_WEIGHT,
    peak_lr: float = 5e-4,
    ema_decay: float = 0.995,
) -> tuple[PreconditionedDenoiser, float, float, dict]:
    torch.manual_seed(seed)
    with np.load(data / 'train.npz', allow_pickle=False) as tr, \
         np.load(data / 'test.npz', allow_pickle=False) as te:
        c_tr, u_tr, t_tr = (torch.from_numpy(tr[k]) for k in ('conditions', 'targets', 'times'))
        c_te, u_te, t_te = (torch.from_numpy(te[k]) for k in ('conditions', 'targets', 'times'))

    res = u_tr.shape[-1]
    scale = (u_tr.square().mean().sqrt() / SIGMA_DATA).item()
    train_ds = AllToAllFlowDataset(c_tr, u_tr, t_tr, scale)
    val_ds = AllToAllFlowDataset(c_te, u_te, t_te, scale)
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)

    model_cfg = dict(
        in_channels=5,
        out_channels=2,
        spatial_resolution=(res, res),
        time_cond=False,
        num_channels=(24, 48),
        downsample_ratio=(2, 2),
        num_blocks=2,
        noise_embed_dim=64,
        input_proj_channels=24,
        output_proj_channels=24,
        padding_method='circular',
        use_attention=True,
        num_heads=4,
        use_position_encoding=True,
        normalize_qk=True,
        sigma_data=SIGMA_DATA,
    )
    model = model_for_class(res, device=device, config=model_cfg)
    ema = deepcopy(model).eval().requires_grad_(False)
    dfn = scheme_for_class(device=device)
    denoising = DenoisingModel(
        spatial_resolution=(res, res),
        denoiser=model,
        time_cond=False,
        device=device,
        noise_sampling=diffusion.log_uniform_sampling(dfn, clip_min=1e-4, uniform_grid=True, device=device),
        noise_weighting=diffusion.edm_weighting(data_std=SIGMA_DATA, device=device),
        consistent_weight=consistent_weight,
        num_eval_noise_levels=5,
        min_eval_noise_lvl=1e-2,
        max_eval_noise_lvl=SIGMA_MAX,
    )
    eval_model = DenoisingModel(
        spatial_resolution=(res, res),
        denoiser=ema,
        time_cond=False,
        device=device,
        noise_sampling=denoising.noise_sampling,
        noise_weighting=denoising.noise_weighting,
        consistent_weight=consistent_weight,
        num_eval_noise_levels=5,
        min_eval_noise_lvl=1e-2,
        max_eval_noise_lvl=SIGMA_MAX,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, weight_decay=1e-2)
    scheduler = make_lr_schedule(optimizer, steps=steps, warmup=min(100, steps // 10))
    val_batch = {
        k: torch.stack([val_ds[i][k] for i in range(min(32, len(val_ds)))]).to(device)
        for k in ('initial_cond', 'target_cond')
    }

    batch_iter = iter(loader)
    losses, eval_history = [], []
    tic = perf_counter()
    for step in range(1, steps + 1):
        try:
            batch = next(batch_iter)
        except StopIteration:
            batch_iter = iter(loader)
            batch = next(batch_iter)
        pair = {k: batch[k].to(device) for k in ('initial_cond', 'target_cond')}
        loss, _ = denoising.loss_fn(pair)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'non-finite loss at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        alpha = max(1.0 - ema_decay, 1.0 / step)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), alpha)
        losses.append(loss.item())
        if step in (1, steps) or step % 300 == 0:
            with torch.no_grad():
                val_levels = eval_model.eval_fn(val_batch)
            eval_history.append(dict(step=step, mean_val_mse=float(np.mean(list(val_levels.values()))), **val_levels))
            print(
                f'step {step:4d}/{steps}  loss {np.mean(losses[-100:]):.4f}  '
                f'val_mse {eval_history[-1]["mean_val_mse"]:.4f}  '
                f'lr {scheduler.get_last_lr()[0]:.2e}  {perf_counter() - tic:.1f}s',
                flush=True,
            )

    dt = perf_counter() - tic
    ema_cpu = ema.to('cpu').eval().requires_grad_(False)
    torch.save(
        dict(
            model=ema_cpu.state_dict(),
            model_config=model_cfg,
            scale=scale,
            res=res,
            steps=steps,
            consistent_weight=consistent_weight,
            all_to_all=True,
            upstream=COMMIT,
            train_seconds=dt,
        ),
        out / 'final.pt',
    )
    summary = dict(
        first_100_loss=float(np.mean(losses[:100])),
        last_100_loss=float(np.mean(losses[-100:])),
        eval_history=eval_history,
        all_to_all_pairs=len(train_ds.pairs),
        total_train_pairs=len(train_ds),
    )
    return ema_cpu, scale, dt, summary


def make_sampler(
    model: PreconditionedDenoiser,
    res: int,
    updates: int,
    trace: bool = False,
    device: torch.device = torch.device('cpu'),
) -> SdeSampler:
    dfn = scheme_for_class(device=device)
    tspan = edm_noise_decay(
        dfn, rho=RHO, num_steps=updates + 1,
        end_sigma=torch.tensor(SIGMA_END, device=device), device=device,
    )
    denoise_fn = DenoisingModel.inference_fn(model, lead_time=False)
    return SdeSampler(
        input_shape=(2, res, res),
        scheme=dfn,
        denoise_fn=torch.no_grad()(denoise_fn),
        tspan=tspan,
        integrator=EulerMaruyama(terminal_only=not trace),
        apply_denoise_at_end=True,
        return_full_paths=trace,
        device=device,
    )


def draw(sampler: SdeSampler, condition: torch.Tensor, lead: torch.Tensor, scale: float) -> torch.Tensor:
    # Keep autograd enabled for the official noise-schedule derivative;
    # the denoiser itself runs inside torch.no_grad().
    with torch.enable_grad():
        y = condition_channels(condition / scale, lead)
        return sampler.generate(len(condition), y=y).detach()


def evaluate(
    data: Path,
    model: PreconditionedDenoiser,
    scale: float,
    out: Path,
    count: int,
    updates: int,
    seed: int,
    train_steps: int,
    train_seconds: float,
    train_summary: dict,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    with np.load(data / 'test.npz', allow_pickle=False) as ds:
        c, u, t = (torch.from_numpy(ds[k]) for k in ('conditions', 'targets', 'times'))

    # Evaluate on the canonical lead times [1, 2, 4] (or all available times if custom).
    keep_idx = [i for i, val in enumerate(t.tolist()) if any(abs(val - e) < 1e-5 for e in EVAL_TIMES)]
    if not keep_idx:
        keep_idx = list(range(len(t)))
    u_eval = u[:, :, keep_idx]
    t_eval = t[keep_idx]

    res = c.shape[-1]
    model = model.to(device).eval().requires_grad_(False)
    grid = FourierGrid(res)
    gd = FourierGrid(res, dtype=torch.float64)
    sampler = make_sampler(model, res, updates, device=device)
    trace_sampler = make_sampler(model, res, updates, trace=True, device=device)
    sigmas = trace_sampler.scheme.sigma(trace_sampler.tspan).detach().cpu()

    dest = out / 'results'
    dest.mkdir(exist_ok=True)
    generated = torch.empty((len(c), count, len(t_eval), 2, res, res))
    raw = torch.empty_like(generated)
    rows = []
    start = perf_counter()
    for k, field in enumerate(c):
        for j, lead in enumerate(t_eval):
            for lo in range(0, count, 8):
                hi = min(lo + 8, count)
                b = hi - lo
                traces = (k == 0 and j == len(t_eval) - 1 and lo == 0)
                x = draw(
                    trace_sampler if traces else sampler,
                    field.to(device).expand(b, -1, -1, -1),
                    lead.to(device).expand(b),
                    scale,
                ).cpu()
                if traces:
                    trace = x[:, 0].clone()
                    x = x[-1]
                raw[k, lo:hi, j] = x * scale
                generated[k, lo:hi, j] = grid.project(x * scale)
            row = gencfd_metrics(gd, u_eval[k, :, j].double(), generated[k, :, j].double())
            row['raw_generated'] = gencfd_metrics(gd, u_eval[k, :, j].double(), raw[k, :, j].double())['generated']
            row.update(condition=k + 1, lead=lead.item())
            rows.append(row)

    if not torch.isfinite(raw).all() or not torch.isfinite(generated).all():
        raise FloatingPointError('non-finite samples')
    torch.testing.assert_close(trace[-1] * scale, raw[0, 0, -1])
    np.savez_compressed(
        dest / 'generated.npz',
        conditions=c.numpy(),
        targets=generated.numpy(),
        raw_targets=raw.numpy(),
        times=t_eval.numpy(),
    )
    np.savez_compressed(
        dest / 'trace.npz',
        states=trace.numpy(),
        sigmas=torch.cat((sigmas, torch.zeros(1))).numpy(),
        condition=c[0].numpy(),
        lead=t_eval[-1].item(),
        scale=scale,
        first_sample=raw[0, 0, -1].numpy(),
    )
    report = dict(
        upstream=COMMIT,
        version=VERSION,
        model=type(model).__name__,
        params=sum(p.numel() for p in model.parameters()),
        loss='DenoisingModel.loss_fn',
        consistent_weight=CONSISTENT_WEIGHT,
        all_to_all=True,
        sampler='SdeSampler / EulerMaruyama',
        rho=RHO,
        sigma_max=SIGMA_MAX,
        sigma_end=SIGMA_END,
        steps=updates,
        grid_points=updates + 1,
        final_projection=True,
        train_steps=train_steps,
        train_seconds=train_seconds,
        evaluation_seconds=perf_counter() - start,
        samples=count,
        seed=seed,
        device=str(device),
        train_summary=train_summary,
        rows=rows,
    )
    (dest / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data', type=Path, help='optional existing data directory')
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--updates', type=int, default=48)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    args = parser.parse_args()
    if min(args.steps, args.batch, args.samples, args.threads, args.updates) < 2:
        parser.error('steps, batch, samples, threads and updates must be at least two')
    device = select_device(args.device, args.threads)
    args.out.mkdir(parents=True, exist_ok=False)

    data = args.data or args.out / 'data'
    if args.data is None:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name('data_gen.py')),
                '--out', str(data),
                '--times', *[str(t) for t in TRAIN_TIMES],
            ],
            check=True,
        )
    else:
        shutil.copytree(data, args.out / 'data')
        data = args.out / 'data'

    model, scale, dt, train_summary = train(data, args.out, args.steps, args.batch, args.seed, device)
    report = evaluate(
        data, model, scale, args.out, args.samples, args.updates,
        args.seed + 12, args.steps, dt, train_summary, device,
    )
    c1_t4 = next(r for r in report['rows'] if r['condition'] == 1 and abs(r['lead'] - 4.0) < 1e-5)
    print(
        f'{report["model"]} ({report["params"]:,} params): '
        f'train {dt:.1f}s, sample {report["evaluation_seconds"]:.1f}s | '
        f'T=4 spread ref {c1_t4["reference"]["spread"]:.3f} / gen {c1_t4["generated"]["spread"]:.3f} | '
        f'mean rel L2 {c1_t4["mean_rel_l2"]:.3f} | W1 {c1_t4["wasserstein_1"]:.4f}',
        flush=True,
    )
    from figures import render
    render(args.out, args.out / 'figures')


if __name__ == '__main__':
    main()
