"""Periodic neural operators on normalized log-primitive fields.

Both examples add a learned correction multiplied by elapsed time / 0.1 to
the input. This residual parameterization starts near persistence and gives
an exact zero-time identity. The correction is learned from training data;
it is distinct from applying a numerical time step to the Euler equations.
PINO reuses FNO2D; its distinguishing physics loss belongs in the trainer.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


_TIME_SCALE = 0.1


def _positive_integer(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _time_column(x: torch.Tensor, dt: torch.Tensor, channels: int) -> torch.Tensor:
    """Validate B,C,H,W input and return nondimensional B,1 elapsed time."""
    if x.ndim != 4 or x.shape[1] != channels:
        raise ValueError(f"x must have shape (B, {channels}, H, W)")
    if min(x.shape) < 1 or not x.is_floating_point():
        raise ValueError("x must be a nonempty floating-point tensor")
    dt = torch.as_tensor(dt, dtype=x.dtype, device=x.device)
    if dt.shape == (x.shape[0],):
        dt = dt[:, None]
    elif dt.shape != (x.shape[0], 1):
        raise ValueError("dt must have shape (B,) or (B, 1)")
    if not bool(torch.isfinite(dt).all()) or not bool((dt >= 0).all()):
        raise ValueError("dt must be finite and nonnegative")
    return dt / _TIME_SCALE


def periodic_features(coordinates: torch.Tensor) -> torch.Tensor:
    """Map (...,2) unit-domain (x,y) coordinates to periodic (...,4) features."""
    x, y = coordinates.unbind(dim=-1)
    return torch.stack(
        (torch.sin(2 * math.pi * x), torch.cos(2 * math.pi * x),
         torch.sin(2 * math.pi * y), torch.cos(2 * math.pi * y)),
        dim=-1,
    )


def _cell_centers(height: int, width: int, *, device, dtype) -> torch.Tensor:
    """Return H,W,2 unit-domain cell centers, with x along the last grid axis."""
    y = (torch.arange(height, device=device, dtype=dtype) + 0.5) / height
    x = (torch.arange(width, device=device, dtype=dtype) + 0.5) / width
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


class DeepONet2D(nn.Module):
    """Jointly trained branch/trunk operator on periodic B,C,H,W fields.

    ``sensors`` is the number of fixed uniform sensor locations *per axis*,
    giving sensors**2 locations regardless of the input/query resolution.
    The branch sees all sampled channels and dt/0.1; the trunk independently
    sees periodic coordinate features at the H*W query cell centers. Their
    paired latent products produce B,C,H,W corrections. Inputs normally have
    C=5 channels: normalized (log rho, vx, vy, vz, log p).
    """

    def __init__(self, channels: int = 5, sensors: int = 8,
                 latent: int = 32, hidden: int = 64):
        super().__init__()
        self.channels = _positive_integer("channels", channels)
        self.sensors = _positive_integer("sensors", sensors)
        self.latent = _positive_integer("latent", latent)
        _positive_integer("hidden", hidden)
        self.register_buffer(
            "sensor_coordinates",
            _cell_centers(sensors, sensors, device=None, dtype=torch.float32)[None],
        )
        self.branch = nn.Sequential(
            nn.Linear(channels * sensors * sensors + 1, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, channels * latent),
        )
        self.trunk = nn.Sequential(
            nn.Linear(4, hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.GELU(),
            nn.Linear(hidden, latent),
        )
        # Small, nonzero output maps let both networks learn from the first step.
        for final in (self.branch[-1], self.trunk[-1]):
            nn.init.normal_(final.weight, std=0.02 / math.sqrt(hidden))
            nn.init.zeros_(final.bias)

    def sample_sensors(self, x: torch.Tensor) -> torch.Tensor:
        """Bilinearly sample x at fixed locations, returning B,C,sensors,sensors.

        A one-cell periodic halo gives correct interpolation across the seam;
        it does not alter the physical sensor coordinates or average patches.
        """
        height, width = x.shape[-2:]
        coordinates = self.sensor_coordinates.to(device=x.device, dtype=x.dtype)
        # In the halo, original-domain coordinate s maps to index s*N + 1/2.
        # align_corners=False maps index i to 2*(i+1/2)/(N+2)-1.
        scale = x.new_tensor((width, height))
        grid = 2 * (coordinates * scale + 1) / (scale + 2) - 1
        return F.grid_sample(
            F.pad(x, (1, 1, 1, 1), mode="circular"),
            grid.expand(x.shape[0], -1, -1, -1),
            mode="bilinear", padding_mode="border", align_corners=False,
        )

    def forward(self, x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Predict B,C,H,W state; dt is actual elapsed time with shape B or B,1."""
        time = _time_column(x, dt, self.channels)
        batch, _, height, width = x.shape
        branch_input = torch.cat((self.sample_sensors(x).flatten(1), time), dim=1)
        branch = self.branch(branch_input).reshape(batch, self.channels, self.latent)
        coordinates = _cell_centers(height, width, device=x.device, dtype=x.dtype)
        trunk = self.trunk(periodic_features(coordinates.reshape(-1, 2)))
        correction = torch.einsum("bcl,nl->bcn", branch, trunk)
        correction = correction.reshape(batch, self.channels, height, width)
        return x + time[:, :, None, None] * correction


class SpectralConv2d(nn.Module):
    """Low-mode Fourier convolution without padding on periodic B,C,H,W fields.

    rfft2 stores both signed y frequencies but only nonnegative x frequencies.
    Independent complex weights act on positive/zero y and negative y bands;
    the negative x half is supplied by irfft2, not by extra learned weights.
    On small grids the two y bands are clipped so they never overlap, and the
    y Nyquist row (when present) belongs only to the negative band.
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int = 8):
        super().__init__()
        self.in_channels = _positive_integer("in_channels", in_channels)
        self.out_channels = _positive_integer("out_channels", out_channels)
        self.modes = _positive_integer("modes", modes)
        # Fan-in scaling controls channel summation; randn(cfloat) has unit
        # expected squared magnitude, shared equally by real and imaginary parts.
        scale = 1 / math.sqrt(in_channels)
        shape = (in_channels, out_channels, modes, modes)
        self.weight_positive = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))
        self.weight_negative = nn.Parameter(scale * torch.randn(*shape, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Map B,in_channels,H,W real fields to B,out_channels,H,W real fields."""
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"x must have shape (B, {self.in_channels}, H, W)")
        batch, _, height, width = x.shape
        spectrum = torch.fft.rfft2(x, norm="ortho")
        output = spectrum.new_zeros(batch, self.out_channels, height, width // 2 + 1)
        nx = min(self.modes, width // 2 + 1)
        ny_positive = min(self.modes, (height + 1) // 2)
        ny_negative = min(self.modes, height // 2)
        positive = self.weight_positive[:, :, :ny_positive, :nx].to(spectrum.dtype)
        output[:, :, :ny_positive, :nx] = torch.einsum(
            "bihw,iohw->bohw", spectrum[:, :, :ny_positive, :nx], positive,
        )
        if ny_negative:
            # Use the trailing weights when clipped: index -1 always means ky=-1.
            negative = self.weight_negative[:, :, -ny_negative:, :nx].to(spectrum.dtype)
            output[:, :, -ny_negative:, :nx] = torch.einsum(
                "bihw,iohw->bohw", spectrum[:, :, -ny_negative:, :nx], negative,
            )
        return torch.fft.irfft2(output, s=(height, width), norm="ortho")


class _FourierBlock(nn.Module):
    """Parallel low-mode and pointwise channel mixing followed by GELU."""

    def __init__(self, width: int, modes: int):
        super().__init__()
        self.spectral = SpectralConv2d(width, width, modes)
        self.pointwise = nn.Conv2d(width, width, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.spectral(x) + self.pointwise(x))


class FNO2D(nn.Module):
    """Periodic residual FNO; also the network used for physics-informed PINO.

    Lift C field channels plus one broadcast dt/0.1 channel, apply parallel
    Fourier/pointwise blocks, then project to C correction channels. No spatial
    normalization removes mean/conservation-scale modes, and no padding changes
    the periodic domain. Inputs/outputs are normalized log-primitive B,C,H,W.
    """

    def __init__(self, channels: int = 5, width: int = 24,
                 modes: int = 8, depth: int = 3):
        super().__init__()
        self.channels = _positive_integer("channels", channels)
        _positive_integer("width", width)
        _positive_integer("modes", modes)
        _positive_integer("depth", depth)
        self.lift = nn.Conv2d(channels + 1, width, 1)
        self.blocks = nn.ModuleList(_FourierBlock(width, modes) for _ in range(depth))
        self.project = nn.Sequential(
            nn.Conv2d(width, 2 * width, 1), nn.GELU(),
            nn.Conv2d(2 * width, channels, 1),
        )
        nn.init.normal_(self.project[-1].weight, std=0.01 / math.sqrt(2 * width))
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, x: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """Predict B,C,H,W state; dt is actual elapsed time with shape B or B,1."""
        time = _time_column(x, dt, self.channels)
        time_field = time[:, :, None, None].expand(-1, -1, x.shape[-2], x.shape[-1])
        features = self.lift(torch.cat((x, time_field), dim=1))
        for block in self.blocks:
            features = block(features)
        correction = self.project(features)
        return x + time[:, :, None, None] * correction


def build_model(name: str, **kwargs) -> nn.Module:
    """Build 'deeponet', 'fno', or 'pino'; PINO's physics loss is external."""
    key = name.lower()
    if key in ("deeponet", "deeponet2d"):
        return DeepONet2D(**kwargs)
    if key in ("fno", "fno2d", "pino"):
        return FNO2D(**kwargs)
    raise ValueError(f"unknown model {name!r}; choose 'deeponet', 'fno', or 'pino'")
