//========================================================================================
// Athena++ astrophysical MHD code - Course Exercise Problem Generator
// 2D Isothermal Driven MHD Turbulence (Incompressible/Subsonic vs Compressible/Supersonic)
//
// Zero external dependencies (no FFTW required): uses a finite shell of 2D Fourier modes
// with Ornstein-Uhlenbeck temporal correlation and exact Helmholtz decomposition into
// solenoidal (div f = 0) and compressive (curl f = 0) forcing components.
//
// Configure:
//   python3 configure.py --prob=mhd_turb -b --eos=isothermal --flux=hlld -omp \
//       --cflag="-include limits"
//========================================================================================

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

#if !MAGNETIC_FIELDS_ENABLED
#error "mhd_turb requires magnetic fields (-b)"
#endif

namespace {

struct FourierMode {
  Real kx, ky;
  Real ex_sol, ey_sol;
  Real ex_comp, ey_comp;
  Real a_sol_c, a_sol_s;
  Real a_comp_c, a_comp_s;
};

std::vector<FourierMode> modes;
std::mt19937_64 rng;
std::normal_distribution<Real> gauss(0.0, 1.0);

Real f_amp = 1.8;       // RMS acceleration amplitude
Real f_comp = 0.0;      // Compressive forcing fraction in [0, 1] (0 = purely solenoidal)
Real t_corr = 0.25;     // OU correlation time
Real dt_drive = 0.005;  // Fixed physical interval between forcing kicks
Real next_drive_time = 0.0;
Real b0x_init = 0.35;   // Mean in-plane magnetic field B_x0
Real b0z_init = 0.0;    // Mean out-of-plane guide field B_z0

}  // namespace

//========================================================================================
//! \fn void Mesh::InitUserMeshData(ParameterInput *pin)
//========================================================================================
void Mesh::InitUserMeshData(ParameterInput *pin) {
  f_amp    = pin->GetOrAddReal("problem", "f_amp", 1.8);
  f_comp   = pin->GetOrAddReal("problem", "f_comp", 0.0);
  t_corr   = pin->GetOrAddReal("problem", "t_corr", 0.25);
  dt_drive = pin->GetOrAddReal("problem", "dt_drive", 0.005);
  b0x_init = pin->GetOrAddReal("problem", "b0x", 0.35);
  b0z_init = pin->GetOrAddReal("problem", "b0z", 0.0);
  Real k_max_mode = pin->GetOrAddReal("problem", "k_max_mode", 2.5);
  int seed = pin->GetOrAddInteger("problem", "rseed", 2026);

  rng.seed(static_cast<std::uint64_t>(seed));
  modes.clear();
  next_drive_time = 0.0;

  Real Lx = mesh_size.x1max - mesh_size.x1min;
  Real Ly = mesh_size.x2max - mesh_size.x2min;
  int mmax = static_cast<int>(std::ceil(k_max_mode));

  for (int mx = 0; mx <= mmax; ++mx) {
    for (int my = -mmax; my <= mmax; ++my) {
      if (mx == 0 && my <= 0) continue;  // Keep unique half-plane modes
      Real m2 = static_cast<Real>(mx * mx + my * my);
      if (m2 < 1.0 || m2 > k_max_mode * k_max_mode) continue;

      FourierMode fm;
      fm.kx = TWO_PI * static_cast<Real>(mx) / Lx;
      fm.ky = TWO_PI * static_cast<Real>(my) / Ly;
      Real kmag = std::sqrt(fm.kx * fm.kx + fm.ky * fm.ky);
      fm.ex_comp = fm.kx / kmag;
      fm.ey_comp = fm.ky / kmag;
      fm.ex_sol  = -fm.ky / kmag;
      fm.ey_sol  =  fm.kx / kmag;

      fm.a_sol_c  = gauss(rng);
      fm.a_sol_s  = gauss(rng);
      fm.a_comp_c = gauss(rng);
      fm.a_comp_s = gauss(rng);
      modes.push_back(fm);
    }
  }

  std::cout << "[mhd_turb] Initialized " << modes.size()
            << " forcing modes (f_amp=" << f_amp
            << ", f_comp=" << f_comp
            << ", B0x=" << b0x_init
            << ", B0z=" << b0z_init << ")" << std::endl;
}

//========================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//========================================================================================
void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  Real rho0 = pin->GetOrAddReal("problem", "rho0", 1.0);
  Real b0x  = pin->GetOrAddReal("problem", "b0x", 0.35);
  Real b0z  = pin->GetOrAddReal("problem", "b0z", 0.0);

  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie; ++i) {
        phydro->u(IDN, k, j, i) = rho0;
        phydro->u(IM1, k, j, i) = 0.0;
        phydro->u(IM2, k, j, i) = 0.0;
        phydro->u(IM3, k, j, i) = 0.0;
      }
    }
  }

  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie + 1; ++i) {
        pfield->b.x1f(k, j, i) = b0x;
      }
    }
  }
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je + 1; ++j) {
      for (int i = is; i <= ie; ++i) {
        pfield->b.x2f(k, j, i) = 0.0;
      }
    }
  }
  for (int k = ks; k <= ke + 1; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie; ++i) {
        pfield->b.x3f(k, j, i) = b0z;
      }
    }
  }
}

//========================================================================================
//! \fn void Mesh::UserWorkInLoop()
//  \brief Apply Ornstein-Uhlenbeck Helmholtz-controlled forcing on fixed physical dt_drive
//========================================================================================
void Mesh::UserWorkInLoop() {
  if (f_amp <= 0.0 || modes.empty()) return;
  if (time + dt < next_drive_time) return;

  Real impulse_dt = dt_drive;
  while (next_drive_time <= time + dt) {
    next_drive_time += dt_drive;
  }

  // Exact OU update for each Fourier mode
  Real alpha = std::exp(-impulse_dt / t_corr);
  Real sigma = std::sqrt(std::max(0.0, 1.0 - alpha * alpha));
  for (std::size_t m = 0; m < modes.size(); ++m) {
    modes[m].a_sol_c  = alpha * modes[m].a_sol_c  + sigma * gauss(rng);
    modes[m].a_sol_s  = alpha * modes[m].a_sol_s  + sigma * gauss(rng);
    modes[m].a_comp_c = alpha * modes[m].a_comp_c + sigma * gauss(rng);
    modes[m].a_comp_s = alpha * modes[m].a_comp_s + sigma * gauss(rng);
  }

  Real w_sol  = std::sqrt(std::max(0.0, 1.0 - f_comp));
  Real w_comp = std::sqrt(std::max(0.0, std::min(1.0, f_comp)));

  // First pass: evaluate raw forcing, compute RMS and mass-weighted mean
  Real sum_mass = 0.0, sum_rfx = 0.0, sum_rfy = 0.0, sum_f2 = 0.0;
  std::int64_t ntot = 0;

  std::vector<std::vector<Real>> fx_blocks(nblocal), fy_blocks(nblocal);

  for (int b = 0; b < nblocal; ++b) {
    MeshBlock *pmb = my_blocks(b);
    int ni = pmb->ie - pmb->is + 1;
    int nj = pmb->je - pmb->js + 1;
    int nk = pmb->ke - pmb->ks + 1;
    fx_blocks[b].assign(ni * nj * nk, 0.0);
    fy_blocks[b].assign(ni * nj * nk, 0.0);

    for (int k = pmb->ks; k <= pmb->ke; ++k) {
      for (int j = pmb->js; j <= pmb->je; ++j) {
        Real y = pmb->pcoord->x2v(j);
        for (int i = pmb->is; i <= pmb->ie; ++i) {
          Real x = pmb->pcoord->x1v(i);
          Real fx = 0.0, fy = 0.0;
          for (std::size_t m = 0; m < modes.size(); ++m) {
            const FourierMode &fm = modes[m];
            Real ph = fm.kx * x + fm.ky * y;
            Real c = std::cos(ph);
            Real s = std::sin(ph);
            Real amp_s = w_sol  * (fm.a_sol_c  * c + fm.a_sol_s  * s);
            Real amp_c = w_comp * (fm.a_comp_c * c + fm.a_comp_s * s);
            fx += amp_s * fm.ex_sol  + amp_c * fm.ex_comp;
            fy += amp_s * fm.ey_sol  + amp_c * fm.ey_comp;
          }
          int idx = ((k - pmb->ks) * nj + (j - pmb->js)) * ni + (i - pmb->is);
          fx_blocks[b][idx] = fx;
          fy_blocks[b][idx] = fy;

          Real rho = pmb->phydro->u(IDN, k, j, i);
          sum_mass += rho;
          sum_rfx  += rho * fx;
          sum_rfy  += rho * fy;
          sum_f2   += fx * fx + fy * fy;
          ntot += 1;
        }
      }
    }
  }

  Real mean_fx = sum_rfx / std::max(sum_mass, 1.0e-30);
  Real mean_fy = sum_rfy / std::max(sum_mass, 1.0e-30);
  Real rms_f   = std::sqrt(sum_f2 / std::max<Real>(static_cast<Real>(ntot), 1.0));
  Real scale   = (rms_f > 1.0e-12) ? (f_amp / rms_f) : 0.0;

  // Second pass: inject zero-net-momentum forcing and sync primitive velocities
  for (int b = 0; b < nblocal; ++b) {
    MeshBlock *pmb = my_blocks(b);
    int ni = pmb->ie - pmb->is + 1;
    int nj = pmb->je - pmb->js + 1;
    for (int k = pmb->ks; k <= pmb->ke; ++k) {
      for (int j = pmb->js; j <= pmb->je; ++j) {
        for (int i = pmb->is; i <= pmb->ie; ++i) {
          int idx = ((k - pmb->ks) * nj + (j - pmb->js)) * ni + (i - pmb->is);
          Real fx = scale * (fx_blocks[b][idx] - mean_fx);
          Real fy = scale * (fy_blocks[b][idx] - mean_fy);
          Real rho = pmb->phydro->u(IDN, k, j, i);
          pmb->phydro->u(IM1, k, j, i) += rho * impulse_dt * fx;
          pmb->phydro->u(IM2, k, j, i) += rho * impulse_dt * fy;
          pmb->phydro->w(IVX, k, j, i)  = pmb->phydro->u(IM1, k, j, i) / rho;
          pmb->phydro->w(IVY, k, j, i)  = pmb->phydro->u(IM2, k, j, i) / rho;
        }
      }
    }
  }
}
