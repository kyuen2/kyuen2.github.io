"""Coordinate-based Athena VTK assembly and conservative training data.

Only the periodic, Cartesian, non-AMR 2D3V ``mach2d`` family is accepted.
Raw outputs are opened read-only. A cache is written only to the caller's
explicit output directory. Five conserved channels retain transverse momentum.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch.utils.data import Dataset

CHANNELS = ("rho", "mx", "my", "mz", "E")
Q_CHANNELS = ("log_rho", "vx", "vy", "vz", "log_p")
DEFAULT_SPLIT = {
    "train": ["M1", "M2", "M4", "M5", "M7", "M8", "M10", "M11", "M14"],
    "validation": ["M3", "M9", "M13"],
    "test": ["M6", "M12", "M15"],
}
FRAME_RE = re.compile(r"\.block(\d+)\.out2\.(\d+)\.vtk$")


def read_athinput(path: str | Path) -> dict[str, dict[str, str]]:
    """Parse the small section/key format without evaluating its contents."""
    sections: dict[str, dict[str, str]] = {}
    current = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("<") and line.endswith(">"):
            current = line[1:-1]
            sections.setdefault(current, {})
        elif "=" in line and current is not None:
            key, value = line.split("=", 1)
            sections[current][key.strip()] = value.strip()
    return sections


def read_vtk_block(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict, float]:
    """Read Athena++ legacy binary rectilinear VTK (big-endian float32).

    Coordinates are faces. Field arrays are [z,y,x] or [z,y,x,3].
    Parsing uses variable-length ASCII headers, not fixed byte offsets.
    """
    path = Path(path)
    with path.open("rb") as f:
        first = f.readline().decode("ascii").strip()
        title = f.readline().decode("ascii").strip()
        if not first.startswith("# vtk DataFile Version"):
            raise ValueError(f"Not a legacy VTK file: {path}")
        match = re.search(r"time=([+\-0-9.eE]+)", title)
        if match is None:
            raise ValueError(f"Missing physical timestamp: {path}")
        time = float(match.group(1))
        if f.readline().strip() != b"BINARY":
            raise ValueError("Only binary VTK is supported")
        if f.readline().strip() != b"DATASET RECTILINEAR_GRID":
            raise ValueError("Only RECTILINEAR_GRID is supported")
        words = f.readline().decode("ascii").split()
        if words[0] != "DIMENSIONS" or len(words) != 4:
            raise ValueError(f"Malformed dimensions: {path}")
        dims = tuple(map(int, words[1:]))
        if any(n < 1 for n in dims):
            raise ValueError("Nonpositive grid dimension")

        def payload(n: int, dtype: str) -> np.ndarray:
            dt = {"float": ">f4", "double": ">f8"}.get(dtype)
            if dt is None:
                raise ValueError(f"Unsupported VTK scalar type {dtype}")
            nbytes = n * np.dtype(dt).itemsize
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise ValueError(f"Truncated VTK payload: {path}")
            newline = f.read(1)
            if newline == b"\r":
                newline = f.read(1)
            if newline not in (b"\n", b""):
                raise ValueError(f"Malformed binary-array terminator: {path}")
            return np.frombuffer(raw, dtype=dt).astype(np.float64)

        faces = []
        for axis, n in zip("XYZ", dims):
            words = f.readline().decode("ascii").split()
            if len(words) != 3 or words[0] != f"{axis}_COORDINATES" or int(words[1]) != n:
                raise ValueError(f"Malformed coordinate header: {path}")
            faces.append(payload(n, words[2]))
        shape = tuple(max(n - 1, 1) for n in reversed(dims))
        ncells = math.prod(shape)
        words = f.readline().decode("ascii").split()
        if words != ["CELL_DATA", str(ncells)]:
            raise ValueError(f"Malformed CELL_DATA: {path}")
        fields = {}
        while True:
            line = f.readline()
            if not line:
                break
            words = line.decode("ascii").split()
            if not words:
                continue
            if words[0] == "SCALARS":
                if len(words) not in (3, 4) or (len(words) == 4 and words[3] != "1"):
                    raise ValueError("Only scalar SCALARS fields are supported")
                name, dtype = words[1:3]
                if f.readline().strip() != b"LOOKUP_TABLE default":
                    raise ValueError("Missing lookup-table header")
                arr = payload(ncells, dtype).reshape(shape)
            elif words[0] == "VECTORS" and len(words) == 3:
                name, dtype = words[1:3]
                arr = payload(ncells * 3, dtype).reshape(*shape, 3)
            else:
                raise ValueError(f"Unsupported field header {words}: {path}")
            if name in fields:
                raise ValueError(f"Duplicate field {name}: {path}")
            if not np.isfinite(arr).all():
                raise ValueError(f"Nonfinite field {name}: {path}")
            fields[name] = arr
    return *faces, fields, time


def primitive_to_conservative(rho, vel, pressure, gamma: float) -> np.ndarray:
    if gamma <= 1 or np.any(rho <= 0) or np.any(pressure <= 0):
        raise ValueError("Adiabatic gamma>1 and positive density/pressure required")
    momentum = rho[..., None] * vel
    energy = pressure / (gamma - 1) + 0.5 * rho * np.sum(vel**2, axis=-1)
    return np.concatenate([rho[..., None], momentum, energy[..., None]], axis=-1).transpose(2, 0, 1)


def conservative_restrict(u: np.ndarray, size: int) -> np.ndarray:
    """Uniform finite-volume area means; conversion to U occurs before this call."""
    c, ny, nx = u.shape
    if size <= 0 or ny % size or nx % size:
        raise ValueError(f"Resolution {size} must divide grid {ny}x{nx}")
    return u.reshape(c, size, ny // size, size, nx // size).mean(axis=(2, 4), dtype=np.float64)


def run_metadata(run: Path) -> dict[str, Any]:
    inputs = sorted(run.glob("athinput.*"))
    if len(inputs) != 1:
        raise ValueError(f"Expected one athinput file in {run}, got {len(inputs)}")
    cfg = read_athinput(inputs[0])
    m = cfg["mesh"]
    nx, ny, nz = [int(m[f"nx{k}"]) for k in (1, 2, 3)]
    if nz != 1 or nx < 2 or ny < 2:
        raise ValueError("Only 2D spatial data are supported; decay64 must remain a separate 3D task")
    if m.get("refinement", "none") != "none":
        raise ValueError("AMR is not supported")
    for bc in ("ix1_bc", "ox1_bc", "ix2_bc", "ox2_bc"):
        if m[bc] != "periodic":
            raise ValueError(f"Periodic boundary required: {bc}={m[bc]}")
    if int(cfg["problem"]["turb_flag"]) != 1:
        raise ValueError("Only unforced decaying turbulence is supported")
    gamma = float(cfg["hydro"]["gamma"])
    box = [float(m[k]) for k in ("x1min", "x1max", "x2min", "x2max")]
    mb = cfg["meshblock"]
    bx, by = int(mb["nx1"]), int(mb["nx2"])
    if nx % bx or ny % by:
        raise ValueError("Uniform complete meshblocks required")
    return dict(run_id=run.name, nx=nx, ny=ny, gamma=gamma, box=box,
                expected_blocks=(nx // bx) * (ny // by), block_shape=[by, bx],
                seed=int(cfg["turbulence"]["rseed"]), dedt=float(cfg["turbulence"]["dedt"]),
                athinput=str(inputs[0].resolve()), athinput_sha256=hashlib.sha256(inputs[0].read_bytes()).hexdigest())


def discover_frames(run: Path) -> dict[int, list[Path]]:
    groups: dict[int, list[Path]] = {}
    ids = set()
    for p in sorted(run.glob("*.block*.out2.*.vtk")):
        match = FRAME_RE.search(p.name)
        if not match:
            continue
        block, frame = map(int, match.groups())
        if (block, frame) in ids:
            raise ValueError(f"Duplicate block/frame pair in {run}")
        ids.add((block, frame))
        groups.setdefault(frame, []).append(p)
    if not groups:
        raise FileNotFoundError(f"No Athena out2 VTK files in {run}")
    return groups


def assemble_frame(files: list[Path], meta: dict, size: int) -> tuple[np.ndarray, float, dict]:
    if len(files) != meta["expected_blocks"]:
        raise ValueError(f"Incomplete frame: {len(files)} blocks, expected {meta['expected_blocks']}")
    nx, ny, gamma = meta["nx"], meta["ny"], meta["gamma"]
    xmin, xmax, ymin, ymax = meta["box"]
    dx, dy = (xmax - xmin) / nx, (ymax - ymin) / ny
    full = np.empty((5, ny, nx), dtype=np.float64)
    covered = np.zeros((ny, nx), dtype=np.uint8)
    time = None
    sums = dict(mass=0., kinetic=0., pressure=0., sound_mass=0., min_rho=np.inf, min_p=np.inf)
    for p in files:
        x, y, z, fields, t = read_vtk_block(p)
        if time is None:
            time = t
        if not np.isclose(t, time, rtol=0, atol=1e-10):
            raise ValueError("Mixed block timestamps")
        if not {"rho", "press", "vel"}.issubset(fields):
            raise ValueError("Required primitive fields rho, press and vel are absent")
        rho, pressure, vel = fields["rho"], fields["press"], fields["vel"]
        if rho.ndim != 3 or rho.shape[0] != 1 or vel.shape != (*rho.shape, 3) or pressure.shape != rho.shape:
            raise ValueError("Expected 2D3V primitive field shapes")
        by, bx = rho.shape[-2:]
        if [by, bx] != meta["block_shape"] or len(x) != bx+1 or len(y) != by+1 or len(z) != 1:
            raise ValueError("Unexpected block geometry")
        ix = int(round((x[0] - xmin) / dx)); iy = int(round((y[0] - ymin) / dy))
        if ix < 0 or iy < 0 or ix+bx > nx or iy+by > ny:
            raise ValueError("Block outside configured domain")
        if not np.allclose(x, xmin + dx*np.arange(ix, ix+bx+1), atol=dx*1e-5, rtol=0):
            raise ValueError("Nonuniform or misaligned x faces")
        if not np.allclose(y, ymin + dy*np.arange(iy, iy+by+1), atol=dy*1e-5, rtol=0):
            raise ValueError("Nonuniform or misaligned y faces")
        sl = np.s_[iy:iy+by, ix:ix+bx]
        if np.any(covered[sl]):
            raise ValueError("Overlapping VTK blocks")
        r, pgas, v = rho[0], pressure[0], vel[0]
        full[:, sl[0], sl[1]] = primitive_to_conservative(r, v, pgas, gamma)
        covered[sl] = 1
        sums["mass"] += float(r.sum())
        sums["kinetic"] += float((.5*r*np.sum(v*v, axis=-1)).sum())
        sums["pressure"] += float(pgas.sum())
        sums["sound_mass"] += float((gamma*pgas).sum())
        sums["min_rho"] = min(sums["min_rho"], float(r.min()))
        sums["min_p"] = min(sums["min_p"], float(pgas.min()))
    if not np.all(covered == 1):
        raise ValueError("Missing cells in assembled frame")
    coarse = conservative_restrict(full, size).astype(np.float32)
    diagnostics = {"time":time, "mean_conservative":full.mean(axis=(1,2)).tolist(),
                   "fine_min_density":sums["min_rho"], "fine_min_pressure":sums["min_p"],
                   "fine_mean_pressure":sums["pressure"]/(nx*ny),
                   "mass_weighted_rms_speed":math.sqrt(2*sums["kinetic"]/sums["mass"]),
                   "mass_weighted_rms_sound_speed":math.sqrt(sums["sound_mass"]/sums["mass"])}
    diagnostics["rms_mach_ratio"] = diagnostics["mass_weighted_rms_speed"]/diagnostics["mass_weighted_rms_sound_speed"]
    return coarse, float(time), diagnostics


def build_cache(runs_root: str | Path, cache_dir: str | Path, size=64, run_ids=None, frame_stride=1) -> Path:
    runs_root, cache_dir = Path(runs_root).expanduser().resolve(), Path(cache_dir).expanduser().resolve()
    if frame_stride != 1:
        raise ValueError("Keep consecutive frames; select pair_stride in training instead")
    run_ids = run_ids or [f"M{i}" for i in range(1,16)]
    if len(set(run_ids)) != len(run_ids) or any(not re.fullmatch(r"M(?:[1-9]|1[0-5])", r) for r in run_ids):
        raise ValueError("Unique run IDs M1 through M15 required")
    cache_dir.mkdir(parents=True, exist_ok=True)
    index = dict(format_version=1, size=size, channels=CHANNELS, runs_root=str(runs_root), runs={})
    for rid in run_ids:
        run = runs_root/"mach2d"/rid
        meta = run_metadata(run)
        groups = discover_frames(run)
        frame_ids = sorted(groups)
        if frame_ids != list(range(frame_ids[0], frame_ids[-1]+1)):
            raise ValueError(f"Missing frame numbers in {rid}; pairing across gaps is prohibited")
        signature_data = [(p.name,p.stat().st_size,p.stat().st_mtime_ns) for i in frame_ids for p in groups[i]]
        signature = hashlib.sha256(json.dumps([meta,signature_data,size],sort_keys=True).encode()).hexdigest()
        out = cache_dir/f"{rid}.npz"
        meta_out = cache_dir/f"{rid}.json"
        reused = False
        if out.exists() and meta_out.exists():
            old=json.loads(meta_out.read_text(encoding="utf-8"))
            if old.get("source_signature")==signature:
                record=old;reused=True
        if not reused:
            states=[];times=[];diagnostics=[]
            for frame in frame_ids:
                state,t,diag=assemble_frame(groups[frame],meta,size)
                states.append(state);times.append(t);diagnostics.append(diag)
            if np.any(np.diff(times)<=0):raise ValueError(f"Non-increasing frame times in {rid}")
            np.savez_compressed(out, U=np.stack(states), times=np.asarray(times,dtype=np.float64), frame_ids=np.asarray(frame_ids))
            record={**meta,"source_signature":signature,"frame_ids":frame_ids,"times":times,"size":size,"diagnostics":diagnostics,"cache_file":out.name}
            meta_out.write_text(json.dumps(record,indent=2),encoding="utf-8")
        index["runs"][rid] = record
        print(f"{rid}: {'reused' if reused else 'assembled'} {len(frame_ids)} frames at {size}x{size}",flush=True)
    target=cache_dir/"index.json"
    target.write_text(json.dumps(index,indent=2),encoding="utf-8")
    return target


class FramePairs(Dataset):
    """Run-disjoint adjacent state pairs. Dataset has no normalization side effects."""
    def __init__(self, cache_dir: str | Path, run_ids: list[str], pair_stride=1, max_pairs_per_run=None):
        self.cache_dir=Path(cache_dir)
        self.index=json.loads((self.cache_dir/"index.json").read_text(encoding="utf-8"))
        if pair_stride<1:raise ValueError("pair_stride must be positive")
        self.states={};self.times={};self.pairs=[]
        meta=[]
        for rid in run_ids:
            if rid not in self.index["runs"]:raise ValueError(f"Run {rid} missing from cache")
            record=self.index["runs"][rid];meta.append(record)
            with np.load(self.cache_dir/record["cache_file"],allow_pickle=False) as z:
                self.states[rid]=torch.from_numpy(z["U"].copy())
                self.times[rid]=z["times"].copy()
                ids=z["frame_ids"].copy()
            n = self.index["size"]
            u = self.states[rid]
            times = self.times[rid]
            if ids.ndim != 1 or len(ids) < 2 or not np.issubdtype(ids.dtype, np.integer):
                raise ValueError(f"Invalid frame IDs in cache {rid}")
            if u.shape != (len(ids), 5, n, n) or record.get("size") != n:
                raise ValueError(f"Cached state shape/resolution mismatch in {rid}")
            if times.shape != (len(ids),) or not np.isfinite(times).all() or not np.all(np.diff(times) > 0):
                raise ValueError(f"Cache timestamps must be finite and strictly increasing: {rid}")
            if record.get("frame_ids") != ids.tolist() or not np.array_equal(np.asarray(record.get("times")), times):
                raise ValueError(f"Cache metadata and arrays disagree: {rid}")
            gamma = float(record["gamma"])
            box = np.asarray(record["box"], dtype=float)
            if not np.isfinite(gamma) or gamma <= 1 or box.shape != (4,) or not np.isfinite(box).all() or box[1] <= box[0] or box[3] <= box[2]:
                raise ValueError(f"Invalid EOS/domain metadata: {rid}")
            from .physics import pressure
            pressure(u, gamma)  # finite, positive rho and recovered pressure
            if not np.all(np.diff(ids)==1):raise ValueError("Frame cache has gaps")
            selected=list(range(0,len(ids)-1,pair_stride))
            if max_pairs_per_run is not None:selected=selected[:max_pairs_per_run]
            self.pairs.extend((rid,i) for i in selected)
        if not self.pairs:raise ValueError("No training pairs selected")
        if len({m["gamma"] for m in meta})!=1 or len({tuple(m["box"]) for m in meta})!=1:
            raise ValueError("Do not mix equations or domains in this example")
        self.gamma=meta[0]["gamma"];self.box=meta[0]["box"]
        n=self.index["size"]
        self.dx=(self.box[1]-self.box[0])/n;self.dy=(self.box[3]-self.box[2])/n
        self.run_ids=list(run_ids)

    def __len__(self):return len(self.pairs)

    def __getitem__(self,index):
        rid,i=self.pairs[index]
        return {"u0":self.states[rid][i],"u1":self.states[rid][i+1],
                "dt":torch.tensor(self.times[rid][i+1]-self.times[rid][i],dtype=torch.float32),
                "run_id":rid,"frame":i}


class StateNormalizer:
    """Training-only statistics for log primitives and conserved residual scaling."""
    def __init__(self,mean:torch.Tensor,std:torch.Tensor,u_scale:torch.Tensor,gamma:float):
        self.mean=mean.reshape(1,5,1,1);self.std=std.reshape(1,5,1,1)
        self.u_scale=u_scale.reshape(1,5,1,1);self.gamma=gamma

    @classmethod
    def fit(cls,dataset:FramePairs):
        from .physics import conservative_to_logprimitive
        # Only unique frames that are actually in selected training pairs.
        selected={}
        for rid,i in dataset.pairs:selected.setdefault(rid,set()).update([i,i+1])
        qs=[];us=[]
        for rid,indices in selected.items():
            u=dataset.states[rid][sorted(indices)].double()
            qs.append(conservative_to_logprimitive(u,dataset.gamma));us.append(u)
        q=torch.cat(qs);u=torch.cat(us)
        mean=q.mean(dim=(0,2,3));std=q.std(dim=(0,2,3),unbiased=False).clamp_min(1e-3)
        scale=u.square().mean(dim=(0,2,3)).sqrt().clamp_min(1e-3)
        return cls(mean.float(),std.float(),scale.float(),dataset.gamma)

    def to(self,device):
        self.mean=self.mean.to(device);self.std=self.std.to(device);self.u_scale=self.u_scale.to(device);return self

    def encode(self,u):
        from .physics import conservative_to_logprimitive
        return (conservative_to_logprimitive(u,self.gamma)-self.mean)/self.std

    def decode(self,z):
        from .physics import logprimitive_to_conservative
        q=z*self.std+self.mean
        # Explicit broad numerical guard, not a physical floor calibration.
        # Only log(rho) and log(p) are bounded to avoid exponential overflow.
        q=torch.cat([q[:,0:1].clamp(-18,18),q[:,1:4],q[:,4:5].clamp(-18,18)],dim=1)
        u = logprimitive_to_conservative(q,self.gamma)
        from .physics import pressure
        try:
            pressure(u,self.gamma)
        except ValueError as exc:
            raise FloatingPointError(
                "Decoded prediction is outside the numerically admissible state range. "
                "Finite-precision E minus kinetic energy can lose positive pressure even "
                "with bounded logarithms. Reduce the learning rate/rollout horizon or "
                "use a consistently higher-precision model; no hidden pressure floor was applied."
            ) from exc
        return u

    def state_dict(self):
        return {"mean":self.mean.cpu().flatten().tolist(),"std":self.std.cpu().flatten().tolist(),
                "u_scale":self.u_scale.cpu().flatten().tolist(),"gamma":self.gamma}

    @classmethod
    def from_state_dict(cls,d):return cls(torch.tensor(d["mean"]),torch.tensor(d["std"]),torch.tensor(d["u_scale"]),d["gamma"])


def validate_split(split:dict,available:set[str]):
    if set(split)!={"train","validation","test"}:raise ValueError("Split needs train, validation, test")
    seen=set()
    for key,runs in split.items():
        if not runs or len(set(runs))!=len(runs):raise ValueError(f"Empty/duplicate split {key}")
        if not set(runs)<=available:raise ValueError(f"Unavailable runs in {key}")
        if set(runs)&seen:raise ValueError("Entire runs must be disjoint between splits")
        seen.update(runs)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs-root",type=Path,default=Path(__file__).resolve().parents[2])
    p.add_argument("--cache-dir",type=Path,default=Path(__file__).resolve().parents[1]/"cache"/"r64")
    p.add_argument("--resolution",type=int,default=64)
    p.add_argument("--runs",nargs="+",default=None)
    args=p.parse_args()
    build_cache(args.runs_root,args.cache_dir,args.resolution,args.runs)

if __name__=="__main__":main()
