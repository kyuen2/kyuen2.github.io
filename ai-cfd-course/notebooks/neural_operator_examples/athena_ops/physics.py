"""Differentiable periodic, unforced Cartesian 2D3V adiabatic Euler helpers.

The conservative state is ``U = (rho, mx, my, mz, E)`` and the primitive
coordinates are ``q = (log(rho), vx, vy, vz, log(p))``. All three velocity
components contribute to kinetic energy, even though spatial variation is
only in x and y. Tensors use ``(batch, channel, y, x)`` layout. There is no
incompressibility constraint or incompressible residual here. The Athena
examples use gamma=1.01; gamma remains an explicit argument throughout.

``rusanov_rhs`` is a coarse-grid finite-volume Rusanov discretization, NOT
Athena's HLLC solver. ``integral_euler_residual`` combines it with trapezoidal
time quadrature at actual physical times. This is not an exact filtered Euler
closure: unresolved stresses/fluxes, numerical viscosity, quadrature error,
and especially shocks can produce nonzero residuals even for reference data.
Use it as a modest physical regularizer, with intermediate model predictions
and train-only conservative scales; also evaluate it on references as a
diagnostic. No saved-frame interval is used as an explicit Euler time step.

Conversions use exact exponentiation without logarithm bounds. The training
normalizer bounds log density and log pressure before conversion to reduce
overflow risk. Very large kinetic energy relative to thermal energy can still
cause cancellation when recovering pressure; the caller checks the recovered
state and reports an error if it is outside the numerical range.
"""

from __future__ import annotations

import math
import numbers

import torch
from torch import Tensor

__all__ = [
    "pressure",
    "conservative_to_logprimitive",
    "logprimitive_to_conservative",
    "euler_flux",
    "rusanov_rhs",
    "integral_euler_residual",
    "conservation_loss",
]


def _positive_scalar(value: float, name: str, *, lower: float = 0.0) -> float:
    """Validate fixed physical parameters (not learned tensors)."""
    if not isinstance(value, numbers.Real) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite real scalar greater than {lower}")
    result = float(value)
    if not math.isfinite(result) or result <= lower:
        raise ValueError(f"{name} must be a finite real scalar greater than {lower}")
    return result


def _validate_state_shape(state: Tensor, name: str) -> None:
    if not isinstance(state, Tensor):
        raise ValueError(f"{name} must be a torch tensor with shape (B, 5, H, W)")
    if state.ndim != 4 or state.shape[1] != 5 or any(n < 1 for n in state.shape):
        raise ValueError(f"{name} must have nonempty shape (B, 5, H, W)")
    if not state.is_floating_point():
        raise ValueError(f"{name} must have a floating-point dtype")


def _pressure_unchecked(U: Tensor, gamma: float) -> Tensor:
    rho = U[:, 0]
    kinetic_energy = 0.5 * U[:, 1:4].square().sum(dim=1) / rho
    return (gamma - 1.0) * (U[:, 4] - kinetic_energy)


def _primitive_fields(
    U: Tensor, gamma: float, *, check: bool
) -> tuple[Tensor, Tensor, Tensor]:
    """Return density, three velocities, pressure without detaching outputs."""
    if check:
        if not bool(torch.isfinite(U).all()):
            raise ValueError("U must contain only finite conservative values")
        if not bool((U[:, 0] > 0).all()):
            raise ValueError("density rho must be strictly positive")
    rho = U[:, 0]
    velocity = U[:, 1:4] / rho.unsqueeze(1)
    p = _pressure_unchecked(U, gamma)
    if check and not bool((torch.isfinite(p) & (p > 0)).all()):
        raise ValueError("pressure p must be finite and strictly positive")
    return rho, velocity, p


def pressure(U: Tensor, gamma: float, *, check: bool = True) -> Tensor:
    """Return thermal pressure with shape ``(B, H, W)``.

    ``p = (gamma - 1) * (E - (mx**2 + my**2 + mz**2) / (2*rho))``.
    The default checks require finite U, rho > 0 and p > 0. ``check=False``
    skips physical-state checks, not shape/dtype/gamma validation; it does
    not repair invalid states. Both modes preserve autograd on valid states.
    """
    _validate_state_shape(U, "U")
    gamma = _positive_scalar(gamma, "gamma", lower=1.0)
    return _primitive_fields(U, gamma, check=check)[2]


def conservative_to_logprimitive(
    U: Tensor, gamma: float, *, check: bool = True
) -> Tensor:
    """Convert ``(rho, mx, my, mz, E)`` to ``(log rho, vx, vy, vz, log p)``.

    Input and output have shape ``(B, 5, H, W)``. By default nonfinite U,
    nonpositive density, or nonpositive/nonfinite pressure raise ValueError.
    ``check=False`` avoids physical-state validation/synchronization for a
    differentiable training path, but may return NaN/Inf on invalid inputs.
    Validation does not detach the returned tensor in either mode.
    """
    _validate_state_shape(U, "U")
    gamma = _positive_scalar(gamma, "gamma", lower=1.0)
    rho, velocity, p = _primitive_fields(U, gamma, check=check)
    return torch.cat((rho.log().unsqueeze(1), velocity, p.log().unsqueeze(1)), dim=1)


def logprimitive_to_conservative(q: Tensor, gamma: float) -> Tensor:
    """Convert ``(log rho, vx, vy, vz, log p)`` to the five conserved fields.

    Input and output have shape ``(B, 5, H, W)``. Uses exact ``torch.exp``
    without clipping or floors. In particular, E includes kinetic energy in
    vz as well as vx and vy. A trainer needing bounds must explicitly clamp
    log rho and/or log p *before* this call and document those bounds.
    """
    _validate_state_shape(q, "q")
    gamma = _positive_scalar(gamma, "gamma", lower=1.0)
    rho = q[:, 0].exp()
    p = q[:, 4].exp()
    velocity = q[:, 1:4]
    momentum = rho.unsqueeze(1) * velocity
    energy = p / (gamma - 1.0) + 0.5 * rho * velocity.square().sum(dim=1)
    return torch.cat((rho.unsqueeze(1), momentum, energy.unsqueeze(1)), dim=1)


def _axis_index(axis: str | int) -> int:
    if isinstance(axis, str):
        if axis == "x":
            return 0
        if axis == "y":
            return 1
    elif isinstance(axis, numbers.Integral) and not isinstance(axis, bool):
        if axis in (0, 1):
            return int(axis)
    raise ValueError("axis must be 'x' or 0, or 'y' or 1")


def _flux_from_primitives(U: Tensor, velocity: Tensor, p: Tensor, axis: int) -> Tensor:
    normal_velocity = velocity[:, axis]
    zero = torch.zeros_like(p)
    momentum_flux = U[:, 1:4] * normal_velocity.unsqueeze(1)
    pressure_flux = torch.stack((p, zero, zero) if axis == 0 else (zero, p, zero), dim=1)
    energy_flux = (U[:, 4] + p) * normal_velocity
    return torch.cat(
        (
            U[:, axis + 1 : axis + 2],
            momentum_flux + pressure_flux,
            energy_flux.unsqueeze(1),
        ),
        dim=1,
    )


def euler_flux(U: Tensor, gamma: float, axis: str | int) -> Tensor:
    """Return physical Euler flux with the same ``(B, 5, H, W)`` shape as U.

    ``axis='x'`` (or 0) gives
    ``(mx, mx*vx+p, my*vx, mz*vx, (E+p)*vx)``; ``axis='y'`` (or 1)
    gives ``(my, mx*vy, my*vy+p, mz*vy, (E+p)*vy)``. Axis indices name
    physical directions, not tensor dimensions: W is x and H is y.
    Invalid physical states raise ValueError.
    """
    _validate_state_shape(U, "U")
    gamma = _positive_scalar(gamma, "gamma", lower=1.0)
    axis = _axis_index(axis)
    _, velocity, p = _primitive_fields(U, gamma, check=True)
    return _flux_from_primitives(U, velocity, p, axis)


def rusanov_rhs(U: Tensor, gamma: float, dx: float, dy: float) -> Tensor:
    """Return a differentiable, conservative periodic Euler RHS in 2D3V.

    U has shape ``(B, 5, H, W)``, with positive physical cell widths dx, dy.
    At each right/top face the Rusanov flux is
    ``0.5*(F_L + F_R) - 0.5*alpha*(U_R - U_L)``, where
    ``alpha = max(abs(v_L) + c_L, abs(v_R) + c_R)`` uses the normal velocity
    and ``c = sqrt(gamma*p/rho)``. Periodic face differences via torch.roll
    telescope, conserving the spatial mean of every channel up to roundoff.

    No time stepping is performed. This coarse discretization is neither
    Athena HLLC nor an exact closure after filtering; shocks accentuate that
    distinction. All flux and wave-speed calculations remain in autograd.
    """
    _validate_state_shape(U, "U")
    gamma = _positive_scalar(gamma, "gamma", lower=1.0)
    dx = _positive_scalar(dx, "dx")
    dy = _positive_scalar(dy, "dy")
    rho, velocity, p = _primitive_fields(U, gamma, check=True)
    sound_speed = torch.sqrt(gamma * p / rho)
    rhs = torch.zeros_like(U)
    for axis, dimension, spacing in ((0, -1, dx), (1, -2, dy)):
        physical_flux = _flux_from_primitives(U, velocity, p, axis)
        right_state = torch.roll(U, shifts=-1, dims=dimension)
        right_flux = torch.roll(physical_flux, shifts=-1, dims=dimension)
        speed = velocity[:, axis].abs() + sound_speed
        alpha = torch.maximum(speed, torch.roll(speed, shifts=-1, dims=dimension))
        face_flux = 0.5 * (physical_flux + right_flux) - 0.5 * alpha.unsqueeze(1) * (
            right_state - U
        )
        rhs = rhs - (face_flux - torch.roll(face_flux, shifts=1, dims=dimension)) / spacing
    return rhs


def integral_euler_residual(
    states: Tensor, times: Tensor, gamma: float, dx: float, dy: float
) -> Tensor:
    """Return per-interval trapezoidal balance defects, not explicit steps.

    ``states`` has shape ``(B, T, 5, H, W)``, T >= 2. ``times`` is a
    floating-point tensor of strictly increasing finite *actual physical
    times*, either shared ``(T,)`` or per-example ``(B, T)``. Irregular
    spacings and different batch clocks are supported; normalized fractions
    are not substituted for physical dt.
    The output has shape ``(B, T-1, 5, H, W)`` and is exactly

    ``R_j = U[j+1] - U[j] - (dt_j/2) * (rhs(U[j]) + rhs(U[j+1]))``.

    There is no division by dt or hidden normalization. The caller should
    query the model at intermediate fractions of each saved-frame interval,
    convert those fractions to actual physical times, and normalize R with
    train-only conservative scales. Trapezoidal quadrature error, unresolved
    filtered fluxes, and shocks make R nonzero on reference solutions too;
    evaluate that diagnostic rather than treating R=0 as an exact data law.
    """
    if not isinstance(states, Tensor) or states.ndim != 5:
        raise ValueError("states must have shape (B, T, 5, H, W)")
    batch, count, channels, height, width = states.shape
    if count < 2 or channels != 5 or min(batch, height, width) < 1:
        raise ValueError("states must have nonempty shape (B, T, 5, H, W) with T >= 2")
    if not states.is_floating_point():
        raise ValueError("states must have a floating-point dtype")
    if not isinstance(times, Tensor) or not times.is_floating_point():
        raise ValueError("times must be a floating-point tensor with shape (T,) or (B, T)")
    if times.ndim == 1 and times.shape[0] == count:
        time_grid = times.unsqueeze(0).expand(batch, -1)
    elif times.ndim == 2 and times.shape == (batch, count):
        time_grid = times
    else:
        raise ValueError("times must have shape (T,) or (B, T) matching states")
    if not bool(torch.isfinite(time_grid).all()):
        raise ValueError("times must be finite actual physical times")
    # Subtract before casting: retain small intervals on a float64 physical
    # clock even when states/model outputs use float32.
    dt = time_grid[:, 1:] - time_grid[:, :-1]
    if not bool((torch.isfinite(dt) & (dt > 0)).all()):
        raise ValueError("times must be strictly increasing with finite intervals")
    dt = dt.to(device=states.device, dtype=states.dtype)
    if not bool((torch.isfinite(dt) & (dt > 0)).all()):
        raise ValueError("physical time intervals must be representable in the state dtype")
    rhs = rusanov_rhs(states.reshape(batch * count, 5, height, width), gamma, dx, dy)
    rhs = rhs.reshape(batch, count, 5, height, width)
    return states[:, 1:] - states[:, :-1] - 0.5 * dt[:, :, None, None, None] * (
        rhs[:, :-1] + rhs[:, 1:]
    )


def conservation_loss(initial: Tensor, pred: Tensor, scales: Tensor) -> Tensor:
    """Mean-square standardized per-channel domain-mean drift.

    ``initial`` and ``pred`` have matching shape ``(B, 5, H, W)``. ``scales``
    contains exactly five finite positive conservative scales, ordinarily
    estimated only from training data. Singleton dimensions are accepted,
    e.g. ``(5,)`` or ``(1, 5, 1, 1)``. The result is averaged over batches
    and all five channels; this is not a pointwise reconstruction penalty.
    """
    _validate_state_shape(initial, "initial")
    _validate_state_shape(pred, "pred")
    if initial.shape != pred.shape:
        raise ValueError("initial and pred must have matching shapes")
    if initial.device != pred.device or initial.dtype != pred.dtype:
        raise ValueError("initial and pred must have matching device and dtype")
    scales = torch.as_tensor(scales, device=pred.device, dtype=pred.dtype)
    if scales.numel() != 5 or tuple(n for n in scales.shape if n != 1) != (5,):
        raise ValueError("scales must contain five per-channel values with only singleton padding")
    scales = scales.reshape(1, 5)
    if not bool((torch.isfinite(scales) & (scales > 0)).all()):
        raise ValueError("scales must be finite and strictly positive")
    drift = (pred - initial).mean(dim=(-2, -1))
    return (drift / scales).square().mean()
