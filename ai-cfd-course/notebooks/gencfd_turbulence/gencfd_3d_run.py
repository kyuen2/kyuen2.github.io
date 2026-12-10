"""Laptop-runnable 3D GenCFD example using official v1.0.0 modules.

Includes GenCFD's core 3D components adapted for laptop CPU/GPU execution:
- All-to-all temporal pair training across 3D Navier-Stokes trajectory snapshots
- Official PreconditionedDenoiser3D with native Fourier lead-time embedding
  (time_cond=True), 3D axial spatial attention at the bottleneck, sinusoidal
  position encoding, and QK normalization
- Exponential VE diffusion, log-uniform stratified noise sampling, EDM weighting,
  and second-moment variance-capturing consistency loss (consistent_weight=0.2)
- Warmup + cosine LR schedule, gradient clipping, EMA tracking, and eval_fn
- Official SdeSampler + EulerMaruyama + edm_noise_decay (rho=7) reverse SDE
- GenCFD statistical evaluation: mean/std relative L2 errors, 1D Wasserstein-1
  distance, kinetic energy, vorticity RMS, and Helmholtz projection divergence.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from io import StringIO
import json
import math
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from demo import Grid, N, NU, T, Solver, metrics

HERE = Path(__file__).resolve().parent
VERSION = 'v1.0.0'
COMMIT = '2b3fadff5c2ed81b2623bed0b61d5478364001e0'
RHO = 7
SIGMA_DATA = 0.5
SIGMA_MAX = 4.0
SIGMA_MIN = 0.002
CONSISTENT_WEIGHT = 0.2
SNAPSHOT_TIMES = (0.5, 1.0)


def add_bundled_upstream() -> None:
    """Prefer the packaged pinned source; otherwise accept an explicit PYTHONPATH."""
    relative = Path('upstream') / f'GenCFD-{COMMIT}'
    for root in (HERE.parent, HERE.parent / '_revision_w14_frisch' / 'gencfd_illustrated'):
        candidate = root / relative
        if (candidate / 'GenCFD' / '__init__.py').is_file():
            sys.path.insert(0, str(candidate))
            break


add_bundled_upstream()
try:
    from GenCFD.diffusion.diffusion import (
        create_variance_exploding_scheme,
        edm_weighting,
        exponential_noise_schedule,
        log_uniform_sampling,
    )
    from GenCFD.diffusion.samplers import SdeSampler
    from GenCFD.diffusion.schedulers import edm_noise_decay
    from GenCFD.model.building_blocks.unets.unets3d import PreconditionedDenoiser3D
    from GenCFD.model.probabilistic_diffusion.denoising_model import DenoisingModel
    from GenCFD.solvers.sde import EulerMaruyama
except ModuleNotFoundError as exc:
    if exc.name == 'GenCFD':
        raise SystemExit(f'Add the extracted GenCFD {VERSION} source root to PYTHONPATH.') from exc
    raise


MODEL_CONFIG = dict(
    in_channels=6,
    out_channels=3,
    spatial_resolution=(N,) * 3,
    time_cond=True,
    num_channels=(16, 24),
    downsample_ratio=(2, 2),
    num_blocks=1,
    noise_embed_dim=32,
    input_proj_channels=16,
    output_proj_channels=16,
    padding_method='circular',
    use_spatial_attention=(False, True),
    use_position_encoding=True,
    num_heads=4,
    normalize_qk=True,
    sigma_data=SIGMA_DATA,
)
DIFFUSION_CONFIG = dict(
    schedule='exponential_noise_schedule',
    sigma_min=SIGMA_MIN,
    sigma_max=SIGMA_MAX,
    sigma_data=SIGMA_DATA,
    consistent_weight=CONSISTENT_WEIGHT,
)


def select_device(choice: str, threads: int) -> torch.device:
    torch.set_num_threads(threads)
    if choice == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(choice)


def make_scheme(config: dict, device: torch.device = torch.device('cpu')):
    """GenCFD variance-exploding exponential noise schedule."""
    sigma_data = config.get('sigma_data', SIGMA_DATA)
    return create_variance_exploding_scheme(
        exponential_noise_schedule(clip_max=config['sigma_max'] / sigma_data, device=device),
        data_std=sigma_data,
        device=device,
    )


def solve_multitime(solver: Solver, a: np.ndarray, times: tuple[float, ...] = SNAPSHOT_TIMES) -> np.ndarray:
    """Integrate 3D periodic Navier-Stokes with RK4 and record snapshots at each t in times."""
    sub_steps = 8  # 8 RK4 steps per 0.5 time unit -> dt = 0.0625 (same step size as demo.py)
    results = []
    for p in np.array_split(a, max(1, math.ceil(len(a) / 20))):
        snaps = []
        t_cur = 0.0
        for t_target in times:
            n_steps = max(1, round((t_target - t_cur) / (0.5 / sub_steps)))
            h = (t_target - t_cur) / n_steps
            for _ in range(n_steps):
                k1 = solver.rhs(p)
                k2 = solver.rhs(p + 0.5 * h * k1)
                k3 = solver.rhs(p + 0.5 * h * k2)
                k4 = solver.rhs(p + h * k3)
                p = solver.project(p + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0)
            t_cur = t_target
            snaps.append(solver.ifft(p).astype('float32'))
        results.append(np.stack(snaps, axis=1))
    return np.concatenate(results, axis=0)


def make_data_multitime(out: Path, groups: int, test_groups: int, members: int, test_members: int, seed: int) -> dict:
    """Generate multi-time 3D periodic Navier-Stokes trajectories for all-to-all training."""
    rng = np.random.default_rng(seed)
    solver = Solver()
    d = {'times': np.asarray(SNAPSHOT_TIMES, dtype=np.float32)}
    for split, g, m in [('train', groups, members), ('test', test_groups, test_members)]:
        c = 0.32 * solver.random(rng, g, 1.7)
        z = 0.095 * solver.random(rng, g * m, 2.8).reshape(g, m, 3, N, N, N // 2 + 1)
        snaps = solve_multitime(solver, (c[:, None] + z).reshape(g * m, 3, N, N, N // 2 + 1))
        snaps = snaps.reshape(g, m, len(SNAPSHOT_TIMES), 3, N, N, N)
        d[f'{split}_conditions'] = solver.ifft(c).astype('float32')
        d[f'{split}_trajectories'] = snaps
        d[f'{split}_targets'] = snaps[:, :, -1]  # T = 1.0 endpoint for direct compatibility
    np.savez_compressed(out / 'data.npz', **d)
    return d


class AllToAll3DDataset(Dataset):
    """All-to-all 3D trajectory pair dataset (GenCFD SI Eq. 16)."""

    def __init__(self, conditions: torch.Tensor, trajectories: torch.Tensor, times: torch.Tensor, scale: float):
        self.conditions = conditions / scale
        self.trajectories = trajectories / scale
        self.times = times
        self.groups, self.members, self.n_times = trajectories.shape[:3]
        self.pairs = [
            (a, b) for a in range(self.n_times) for b in range(a + 1, self.n_times + 1)
        ]

    def __len__(self) -> int:
        return self.groups * self.members * len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        gm, p_idx = divmod(idx, len(self.pairs))
        g, m = divmod(gm, self.members)
        a, b = self.pairs[p_idx]
        if a == 0:
            x_start = self.conditions[g]
            t_start = 0.0
        else:
            x_start = self.trajectories[g, m, a - 1]
            t_start = float(self.times[a - 1])
        x_end = self.trajectories[g, m, b - 1]
        dt = torch.tensor(float(self.times[b - 1]) - t_start, dtype=torch.float32)
        return dict(initial_cond=x_start, target_cond=x_end, lead_time=dt)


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
def gencfd_3d_metrics(grid: Grid, reference: torch.Tensor, generated: torch.Tensor) -> dict:
    row = metrics(grid, reference, generated)
    ref_mean, gen_mean = reference.mean(0), generated.mean(0)
    ref_std, gen_std = reference.std(0, unbiased=False), generated.std(0, unbiased=False)
    row['mean_rel_l2'] = ((gen_mean - ref_mean).norm() / ref_mean.norm().clamp_min(1e-12)).item()
    row['std_rel_l2'] = ((gen_std - ref_std).norm() / ref_std.norm().clamp_min(1e-12)).item()
    # Pointwise 1D Wasserstein-1 over 64 fixed spatial probes (4x4x4 grid) and 3 components.
    ref_pts = reference[:, :, ::4, ::4, ::4].reshape(len(reference), 3, -1)
    gen_pts = generated[:, :, ::4, ::4, ::4].reshape(len(generated), 3, -1)
    w1 = [
        wasserstein_1d(gen_pts[:, ch, pt], ref_pts[:, ch, pt]).item()
        for ch in range(3)
        for pt in range(ref_pts.shape[-1])
    ]
    row['wasserstein_1'] = float(np.mean(w1))
    return row


def make_lr_schedule(optimizer: torch.optim.Optimizer, steps: int, warmup: int) -> torch.optim.lr_scheduler.LambdaLR:
    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train(data: dict, settings, out: Path, device: torch.device):
    torch.manual_seed(settings.seed + 1)
    model = PreconditionedDenoiser3D(**MODEL_CONFIG, device=device)
    ema = deepcopy(model).eval().requires_grad_(False)
    scheme = make_scheme(DIFFUSION_CONFIG, device=device)
    sigma_data = MODEL_CONFIG['sigma_data']
    objective = DenoisingModel(
        spatial_resolution=(N,) * 3,
        denoiser=model,
        noise_sampling=log_uniform_sampling(scheme, clip_min=1e-4, uniform_grid=True, device=device),
        noise_weighting=edm_weighting(data_std=sigma_data, device=device),
        consistent_weight=CONSISTENT_WEIGHT,
        device=device,
        time_cond=True,
        num_eval_noise_levels=5,
        min_eval_noise_lvl=1e-2,
        max_eval_noise_lvl=SIGMA_MAX,
    )
    eval_objective = DenoisingModel(
        spatial_resolution=(N,) * 3,
        denoiser=ema,
        noise_sampling=objective.noise_sampling,
        noise_weighting=objective.noise_weighting,
        consistent_weight=CONSISTENT_WEIGHT,
        device=device,
        time_cond=True,
        num_eval_noise_levels=5,
        min_eval_noise_lvl=1e-2,
        max_eval_noise_lvl=SIGMA_MAX,
    )

    tr_cond = torch.from_numpy(data['train_conditions'])
    tr_traj = torch.from_numpy(data['train_trajectories'])
    te_cond = torch.from_numpy(data['test_conditions'])
    te_traj = torch.from_numpy(data['test_trajectories'])
    times = torch.from_numpy(data['times'])

    scale = tr_traj.square().mean().sqrt().item() / sigma_data
    train_ds = AllToAll3DDataset(tr_cond, tr_traj, times, scale)
    val_ds = AllToAll3DDataset(te_cond, te_traj, times, scale)
    loader = DataLoader(train_ds, batch_size=settings.batch, shuffle=True, drop_last=True)
    val_batch = {
        k: torch.stack([val_ds[i][k] for i in range(min(16, len(val_ds)))]).to(device)
        for k in ('initial_cond', 'target_cond', 'lead_time')
    }

    optimizer = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-2)
    scheduler = make_lr_schedule(optimizer, steps=settings.steps, warmup=min(100, settings.steps // 10))
    batch_iter = iter(loader)
    loss_log, eval_history = [], []
    start = perf_counter()
    for step in range(1, settings.steps + 1):
        try:
            batch = next(batch_iter)
        except StopIteration:
            batch_iter = iter(loader)
            batch = next(batch_iter)
        batch = {k: v.to(device) for k, v in batch.items()}
        loss, scalars = objective.loss_fn(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError('non-finite denoising loss')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        alpha = max(0.005, 1.0 / step)
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), alpha)
        loss_log.append(scalars['loss'])
        if step in (1, settings.steps) or step % 300 == 0:
            with torch.no_grad():
                val_levels = eval_objective.eval_fn(val_batch)
            eval_history.append(dict(step=step, mean_val_mse=float(np.mean(list(val_levels.values()))), **val_levels))
            print(
                f'update {step:4d}/{settings.steps}  loss {np.mean(loss_log[-100:]):.4f}  '
                f'val_mse {eval_history[-1]["mean_val_mse"]:.4f}  '
                f'lr {scheduler.get_last_lr()[0]:.2e}  {perf_counter() - start:.1f}s',
                flush=True,
            )

    seconds = perf_counter() - start
    ema_cpu = ema.to('cpu').eval().requires_grad_(False)
    checkpoint = dict(
        model=ema_cpu.state_dict(),
        network_config=MODEL_CONFIG,
        diffusion_config=DIFFUSION_CONFIG,
        scale=scale,
        steps=settings.steps,
        batch=settings.batch,
        seed=settings.seed,
        lead=T,
        snapshot_times=list(SNAPSHOT_TIMES),
        all_to_all=True,
        upstream_version=VERSION,
        upstream_commit=COMMIT,
    )
    torch.save(checkpoint, out / 'model.pt')
    return ema_cpu, seconds, dict(
        first_100=float(np.mean(loss_log[:100])),
        last_100=float(np.mean(loss_log[-100:])),
        eval_history=eval_history,
        all_to_all_pairs=len(train_ds.pairs),
        total_train_pairs=len(train_ds),
    )


def load_model(checkpoint: dict, device: torch.device = torch.device('cpu')) -> PreconditionedDenoiser3D:
    if (checkpoint['upstream_version'], checkpoint['upstream_commit']) != (VERSION, COMMIT):
        raise ValueError('checkpoint is not for this pinned GenCFD version')
    model = PreconditionedDenoiser3D(**checkpoint['network_config'], device=device)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.eval().requires_grad_(False)


def generate(
    model: PreconditionedDenoiser3D,
    conditions: torch.Tensor,
    scale: float,
    config: dict,
    count: int,
    reverse_steps: int,
    seed: int,
    lead_time: float = T,
    device: torch.device = torch.device('cpu'),
):
    scheme = make_scheme(config, device=device)
    tspan = edm_noise_decay(
        scheme,
        rho=RHO,
        num_steps=reverse_steps + 1,
        end_sigma=torch.tensor(config['sigma_min'], device=device),
        device=device,
    )
    denoise = DenoisingModel.inference_fn(denoiser=model, lead_time=True)
    sampler = SdeSampler(
        input_shape=(3, N, N, N),
        scheme=scheme,
        denoise_fn=torch.no_grad()(denoise),
        tspan=tspan,
        integrator=EulerMaruyama(terminal_only=True),
        apply_denoise_at_end=True,
        return_full_paths=False,
        device=device,
    )
    rows = []
    with torch.enable_grad():
        for i, c in enumerate(conditions):
            torch.manual_seed(seed + i)
            c_dev = c.to(device)
            rows.append(
                torch.cat([
                    sampler.generate(
                        b,
                        y=(c_dev[None] / scale).expand(b, -1, -1, -1, -1),
                        lead_time=torch.full((b,), float(lead_time), device=device),
                    ).detach().cpu() * scale
                    for b in [min(8, count - j) for j in range(0, count, 8)]
                ])
            )
    return torch.stack(rows), scheme.sigma(tspan).detach().cpu().numpy()


def export_vti_text(field: np.ndarray) -> str:
    """Export one 3D velocity field (3, N, N, N) with vorticity magnitude as VTK ImageData."""
    _, n, m, l = field.shape
    assert n == m == l
    k = np.fft.fftfreq(n, d=1 / n)
    kk = np.stack(np.meshgrid(k, k, k, indexing='ij'))
    kk[:, n // 2, :, :] = 0
    kk[:, :, n // 2, :] = 0
    kk[:, :, :, n // 2] = 0
    uhat = np.fft.fftn(field, axes=(-3, -2, -1))
    w = np.fft.ifftn(1j * np.cross(kk, uhat, axis=0), axes=(-3, -2, -1)).real
    data = np.moveaxis(field, 0, -1).transpose(2, 1, 0, 3).reshape(-1, 3)
    mag = np.linalg.norm(w, axis=0).transpose(2, 1, 0).reshape(-1, 1)
    size = ' '.join([f'0 {n - 1}'] * 3)
    h = 2 * np.pi / n
    buf = StringIO()
    buf.write(
        f'<?xml version="1.0"?>\n<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian">\n'
        f'<ImageData WholeExtent="{size}" Origin="0 0 0" Spacing="{h} {h} {h}">\n'
        f'<Piece Extent="{size}">\n<PointData Scalars="vorticity_magnitude" Vectors="velocity">\n'
    )
    for name, nc, vals in [('velocity', 3, data), ('vorticity_magnitude', 1, mag)]:
        buf.write(f'<DataArray Name="{name}" type="Float32" NumberOfComponents="{nc}" format="ascii">\n')
        np.savetxt(buf, vals, fmt='%.8g')
        buf.write('</DataArray>\n')
    buf.write('</PointData>\n<CellData/>\n</Piece>\n</ImageData>\n</VTKFile>\n')
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=HERE / 'runs' / 'upstream')
    p.add_argument('--reuse-checkpoint', action='store_true', help='use existing model.pt and data.npz in --out')
    p.add_argument('--no-terminal-projection', action='store_true', help='keep raw unprojected SDE outputs as generated')
    p.add_argument('--steps', type=int, default=1500)
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--groups', type=int, default=24)
    p.add_argument('--members', type=int, default=5)
    p.add_argument('--test-groups', type=int, default=3)
    p.add_argument('--test-members', type=int, default=16)
    p.add_argument('--samples', type=int, default=16)
    p.add_argument('--reverse-steps', type=int, default=48)
    p.add_argument('--seed', type=int, default=12)
    p.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'mps'], default='auto')
    a = p.parse_args()
    if min(a.steps, a.batch, a.threads, a.groups, a.members, a.test_groups, a.test_members, a.samples, a.reverse_steps) < 1:
        p.error('steps, counts and threads must be positive')
    device = select_device(a.device, a.threads)
    a.out.mkdir(parents=True, exist_ok=True)

    start = perf_counter()
    if a.reuse_checkpoint:
        with np.load(a.out / 'data.npz', allow_pickle=False) as archive:
            data = dict(archive)
    else:
        data = make_data_multitime(a.out, a.groups, a.test_groups, a.members, a.test_members, a.seed)
    data_seconds = perf_counter() - start
    print(f'data {data_seconds:.1f}s', flush=True)

    if a.reuse_checkpoint:
        loss_summary, train_seconds = None, None
    else:
        _, train_seconds, loss_summary = train(data, a, a.out, device)

    checkpoint = torch.load(a.out / 'model.pt', map_location=device, weights_only=True)
    model = load_model(checkpoint, device=device)
    condition = torch.from_numpy(data['test_conditions'])
    ref_traj = torch.from_numpy(data['test_trajectories'])
    times = [float(x) for x in data['times']]
    grid = Grid(torch.float64)
    solver = Solver()
    base_snaps = solve_multitime(solver, np.fft.rfftn(condition.numpy(), axes=(-3, -2, -1)), tuple(times))

    start = perf_counter()
    sample_seed = checkpoint['seed'] + 2
    rows_by_time = {}
    for t_idx, lead_t in enumerate(times):
        t_seed = sample_seed + (0 if abs(lead_t - T) < 1e-6 else 100 * (t_idx + 1))
        raw_t, sigma = generate(
            model, condition, checkpoint['scale'], checkpoint['diffusion_config'],
            a.samples, a.reverse_steps, t_seed, lead_time=lead_t, device=device,
        )
        proj_t = grid.project(raw_t.reshape(-1, 3, N, N, N).double()).reshape_as(raw_t).float()
        gen_t = raw_t if a.no_terminal_projection else proj_t
        if not torch.isfinite(raw_t).all() or not torch.isfinite(proj_t).all():
            raise FloatingPointError('non-finite generated samples')
        t_rows = []
        for r, g, g_raw, g_proj, b in zip(ref_traj[:, :, t_idx], gen_t, raw_t, proj_t, base_snaps[:, t_idx]):
            row = gencfd_3d_metrics(grid, r.double(), g.double())
            ref_mean = r.double().mean(0)
            row.update(
                lead=lead_t,
                generated_before_projection=gencfd_3d_metrics(grid, r.double(), g_raw.double())['generated'],
                generated_after_projection=gencfd_3d_metrics(grid, r.double(), g_proj.double())['generated'],
                nominal_solver_mean_rmse=(ref_mean - torch.from_numpy(b).double()).square().mean().sqrt().item(),
            )
            t_rows.append(row)
        rows_by_time[f'T={lead_t:g}'] = t_rows
        if abs(lead_t - T) < 1e-6:
            raw, projected, generated, rows, reference, base = raw_t, proj_t, gen_t, t_rows, ref_traj[:, :, t_idx], base_snaps[:, t_idx]
    sampling_seconds = perf_counter() - start

    np.savez_compressed(
        a.out / 'samples.npz',
        conditions=condition.numpy(),
        reference=reference.numpy(),
        generated=generated.numpy(),
        generated_raw=raw.numpy(),
        generated_projected=projected.numpy(),
        lead=np.float64(T),
        sigma_schedule=sigma,
        nominal_solver=base,
    )
    (a.out / 'reference.vti').write_text(export_vti_text(reference[0, 0].numpy()), encoding='utf-8')
    (a.out / 'generated.vti').write_text(export_vti_text(generated[0, 0].numpy()), encoding='utf-8')

    info = dict(
        upstream=dict(
            version=VERSION,
            commit=COMMIT,
            denoiser=type(model).__name__,
            loss='DenoisingModel.loss_fn',
            consistent_weight=CONSISTENT_WEIGHT,
            all_to_all=True,
            sampler='SdeSampler',
            integrator='EulerMaruyama',
            scheduler='edm_noise_decay',
            rho=RHO,
        ),
        grid=N,
        nu=NU,
        lead=T,
        snapshot_times=times,
        target='direct normalized velocity (all-to-all)',
        train_groups=len(data['train_conditions']),
        train_members=data['train_trajectories'].shape[1],
        test_groups=len(condition),
        reference_members=reference.shape[1],
        generated_members=a.samples,
        train_steps=checkpoint['steps'],
        train_batch=checkpoint['batch'],
        reverse_steps=a.reverse_steps,
        threads=a.threads,
        device=str(device),
        seed=checkpoint['seed'],
        sampling_seed_first=sample_seed,
        params=sum(v.numel() for v in model.parameters()),
        scale=checkpoint['scale'],
        network_config=checkpoint['network_config'],
        diffusion_config=checkpoint['diffusion_config'],
        terminal_projection=not a.no_terminal_projection,
        torch_version=torch.__version__,
        numpy_version=np.__version__,
        data_seconds=data_seconds,
        train_seconds=train_seconds,
        sampling_seconds=sampling_seconds,
        train_loss=loss_summary,
        rows=rows,
        rows_by_time=rows_by_time,
    )
    (a.out / 'metrics.json').write_text(json.dumps(info, indent=2) + '\n', encoding='utf-8')
    from figures import make_figures
    make_figures(a.out)
    r0 = rows[0]
    print(
        f'{type(model).__name__} ({info["params"]:,} params): '
        f'T=1 spread ref {r0["reference"]["spread"]:.3f} / gen {r0["generated"]["spread"]:.3f} | '
        f'mean rel L2 {r0["mean_rel_l2"]:.3f} | W1 {r0["wasserstein_1"]:.4f}',
        flush=True,
    )


if __name__ == '__main__':
    main()
