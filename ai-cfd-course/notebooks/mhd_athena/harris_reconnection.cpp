//========================================================================================
// Athena++ astrophysical MHD code - Course Exercise Problem Generator
// 2D Periodic Double Harris Current Sheet (Resistive Reconnection & Plasmoid Instability)
//
// Initializes two antiparallel Harris current sheets in magnetohydrostatic equilibrium
// via exact corner-centered vector potential A_z (discrete div(B) = 0 to machine
// precision) with Athena++ native Ohmic resistivity (eta_ohm).
//
// Configure:
//   python3 configure.py --prob=harris_reconnection -b --eos=adiabatic --flux=hlld \
//       -omp --cflag="-include limits"
//========================================================================================

#include <cmath>
#include <iostream>

#include "../athena.hpp"
#include "../athena_arrays.hpp"
#include "../coordinates/coordinates.hpp"
#include "../eos/eos.hpp"
#include "../field/field.hpp"
#include "../hydro/hydro.hpp"
#include "../mesh/mesh.hpp"
#include "../parameter_input.hpp"

#if !MAGNETIC_FIELDS_ENABLED
#error "harris_reconnection requires magnetic fields (-b)"
#endif

namespace {

inline Real ln_cosh(Real z) {
  Real az = std::abs(z);
  return az + std::log(0.5 * (1.0 + std::exp(-2.0 * az)));
}

}  // namespace

//========================================================================================
//! \fn void MeshBlock::ProblemGenerator(ParameterInput *pin)
//========================================================================================
void MeshBlock::ProblemGenerator(ParameterInput *pin) {
  Real gm1 = peos->GetGamma() - 1.0;

  Real b0        = pin->GetOrAddReal("problem", "b0", 1.0);
  Real rho0      = pin->GetOrAddReal("problem", "rho0", 1.0);
  Real beta_inf  = pin->GetOrAddReal("problem", "beta", 0.5);
  Real sheet_a   = pin->GetOrAddReal("problem", "sheet_width", 0.025);
  Real psi0      = pin->GetOrAddReal("problem", "psi0", 0.015);
  Real pert_w    = pin->GetOrAddReal("problem", "pert_width", 0.08);
  Real eps_tear  = pin->GetOrAddReal("problem", "eps_tear", 0.0012);
  Real bguide    = pin->GetOrAddReal("problem", "bguide", 0.0);

  Real Lx = pmy_mesh->mesh_size.x1max - pmy_mesh->mesh_size.x1min;
  Real Ly = pmy_mesh->mesh_size.x2max - pmy_mesh->mesh_size.x2min;
  Real y_mid = 0.5 * (pmy_mesh->mesh_size.x2min + pmy_mesh->mesh_size.x2max);
  Real y1 = y_mid - 0.25 * Ly;
  Real y2 = y_mid + 0.25 * Ly;

  // Compute corner-centered vector potential A_z so B = curl(A_z zhat) is strictly div-free
  AthenaArray<Real> az;
  az.NewAthenaArray(ncells2 + 1, ncells1 + 1);

  const Real phases[7] = {0.31, 1.47, 2.63, 0.89, 2.15, 1.02, 2.84};

  for (int j = js; j <= je + 1; ++j) {
    Real y = pcoord->x2f(j);
    // Periodically extended double Harris sheet vector potential (exact to 1e-16 at y=+/-Ly/2)
    Real az_eq = -b0 * (y - y_mid);
    for (int img = -1; img <= 1; ++img) {
      Real shift = static_cast<Real>(img) * Ly;
      az_eq += b0 * sheet_a * (ln_cosh((y - y1 + shift) / sheet_a)
                             - ln_cosh((y - y2 + shift) / sheet_a));
    }
    // Strictly periodic y-envelopes peaking (+1 at y1, -1 at y2) and vanishing at y=0, +/-Ly/2
    Real s_y = -std::sin(TWO_PI * (y - y_mid) / Ly);
    Real env_xpt  = s_y * s_y * s_y;            // Localized around y1, y2; exact periodic
    Real env_tear = s_y * std::pow(s_y * s_y, 4);  // Tightly localized on current sheets

    for (int i = is; i <= ie + 1; ++i) {
      Real x = pcoord->x1f(i);
      Real az_xpt = psi0 * std::cos(TWO_PI * x / Lx) * env_xpt;

      // Small multi-mode symmetry-breaking perturbation along the current sheet
      Real az_tear = 0.0;
      for (int m = 2; m <= 8; ++m) {
        Real km = TWO_PI * static_cast<Real>(m) / Lx;
        az_tear += (eps_tear / static_cast<Real>(m))
                   * std::cos(km * x + phases[m - 2]) * env_tear;
      }

      az(j, i) = az_eq + az_xpt + az_tear;
    }
  }

  // Face-centered magnetic fields from discrete curl of A_z
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie + 1; ++i) {
        pfield->b.x1f(k, j, i) = (az(j + 1, i) - az(j, i)) / pcoord->dx2f(j);
      }
    }
  }
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je + 1; ++j) {
      for (int i = is; i <= ie; ++i) {
        pfield->b.x2f(k, j, i) = -(az(j, i + 1) - az(j, i)) / pcoord->dx1f(i);
      }
    }
  }
  for (int k = ks; k <= ke + 1; ++k) {
    for (int j = js; j <= je; ++j) {
      for (int i = is; i <= ie; ++i) {
        pfield->b.x3f(k, j, i) = bguide;
      }
    }
  }

  // Uniform density, zero initial velocity, exact total pressure balance p + B^2/2 = const
  Real p_inf = 0.5 * beta_inf * b0 * b0;
  for (int k = ks; k <= ke; ++k) {
    for (int j = js; j <= je; ++j) {
      Real y = pcoord->x2v(j);
      Real bx_eq = b0 * (std::tanh((y - y1) / sheet_a)
                       - std::tanh((y - y2) / sheet_a) - 1.0);
      Real p_eq = p_inf + 0.5 * (b0 * b0 - bx_eq * bx_eq);

      for (int i = is; i <= ie; ++i) {
        phydro->u(IDN, k, j, i) = rho0;
        phydro->u(IM1, k, j, i) = 0.0;
        phydro->u(IM2, k, j, i) = 0.0;
        phydro->u(IM3, k, j, i) = 0.0;

        if (NON_BAROTROPIC_EOS) {
          Real bcc1 = 0.5 * (pfield->b.x1f(k, j, i) + pfield->b.x1f(k, j, i + 1));
          Real bcc2 = 0.5 * (pfield->b.x2f(k, j, i) + pfield->b.x2f(k, j + 1, i));
          Real bcc3 = 0.5 * (pfield->b.x3f(k, j, i) + pfield->b.x3f(k + 1, j, i));
          phydro->u(IEN, k, j, i) = p_eq / gm1 + 0.5 * (SQR(bcc1) + SQR(bcc2) + SQR(bcc3));
        }
      }
    }
  }
}
