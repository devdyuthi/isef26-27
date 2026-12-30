from typing import Any, Dict, Optional, Tuple

import autograd.numpy as npa
import ceviche
import numpy as np
from ceviche_challenges.beam_splitter.model import BeamSplitterModel
from ceviche_challenges.scattering import calculate_amplitudes
from scipy.sparse import coo_matrix
from scipy.sparse import linalg as splinalg

import constants as const


class SplitterOpticalModel:

    def __init__(self, params: Any, spec: Any):
        self.params = params
        self.spec = spec
        self.model = BeamSplitterModel(params, spec)
        self.dl = float(params.resolution.to_value("m"))
        self.shape = tuple(int(s) for s in self.model.shape)
        self.pml_width = int(self.model.pml_width)
        self.omega = 2 * np.pi * const.C0 / const.WAVELENGTH
        x0, y0, x1, y1 = (int(c) for c in self.model.design_region_coords)
        self.design_region = (x0, y0, x1, y1)
        self.design_bounds = np.zeros(self.shape, dtype=bool)
        self.design_bounds[x0:x1, y0:y1] = True
        self.density_bg = np.array(self.model.density_bg, dtype=float)
        self.base_density = self.density_bg.copy()
        self.base_density[self.design_bounds] = 0.5
        self.eps_bg = self.epsilon_r(self.density_bg)
        self.sim = ceviche.fdfd_ez(self.omega, self.dl, self.eps_bg, [self.pml_width] * 2)
        self.source = self.model.ports[0].source_fdfd(self.omega, self.dl, self.eps_bg)

    def assemble_density(self, design_vars: npa.ndarray) -> npa.ndarray:
        rho_full = npa.array(self.base_density)
        mask = self.design_bounds.astype(float)
        return rho_full * (1.0 - mask) + design_vars * mask

    def epsilon_r(self, rho_bar: npa.ndarray,
                  delta_T_map: Optional[npa.ndarray] = None) -> npa.ndarray:
        n0 = const.N_CLAD + rho_bar * (const.N_SI - const.N_CLAD)
        if delta_T_map is None:
            return n0 ** 2
        dn_dT = const.DN_DT_CLAD + rho_bar * (const.DN_DT_SI - const.DN_DT_CLAD)
        return (n0 + dn_dT * delta_T_map) ** 2

    def simulate(self, rho_bar: npa.ndarray,
                 delta_T_map: Optional[npa.ndarray] = None) -> Tuple[npa.ndarray, Dict[str, Any]]:
        eps_eff = self.epsilon_r(rho_bar, delta_T_map)
        self.sim.eps_r = eps_eff
        hx, hy, Ez = self.sim.solve(self.source)

        P_in, P_reflect, P_through, P_cross, phase_mismatch = self._measure_ports(Ez, hx, hy)
        info = {
            "P_in": P_in,
            "P_reflect": P_reflect,
            "P_through": P_through,
            "P_cross": P_cross,
            "phase_mismatch": phase_mismatch,
            "eps": eps_eff,
        }
        return Ez, info
    
    def _measure_ports(self, Ez, hx, hy):
        amps = [calculate_amplitudes(self.omega, self.dl, port, Ez, hy, hx, self.eps_bg)
                for port in self.model.ports]
        a_in = amps[0][0]
        S = [b_j / a_in for (_, b_j) in amps]
        P_reflect, P_through, P_cross = (npa.abs(S[k]) ** 2 for k in (0, 1, 2))       
        phase_mismatch = npa.angle(S[1] * npa.conj(S[2]))
        return 1.0, P_reflect, P_through, P_cross, phase_mismatch


class BrinkmanCarrierTransportSolver:
    def __init__(self, shape: Tuple[int, int], dl: float,
                 mu_e: float = const.MU_E,                     
                 n0: float = 1.0e22,
                 viscosity: Optional[float] = None,
                 v_sat: float = const.V_SAT,
                 alpha_abs: float = 0.0):
        self.Nx, self.Ny = shape
        self.dl = dl
        self.mu_e = mu_e
        self.n0 = n0
        if viscosity is None:
            D = mu_e * const.K_B * const.T_AMB / const.Q_E
            viscosity = n0 * const.M_EFF_SI * D
        self.viscosity = viscosity
        self.v_sat = v_sat
        self.alpha_abs = alpha_abs  

    def solve_carrier_heat(self, density_map: np.ndarray, potential_voltage: float = 4.2,
                           Ez: Optional[np.ndarray] = None, omega: float = 0.0,
                           Ez_scale: float = 1.0) -> np.ndarray:
        nx, ny = self.Nx, self.Ny

        n_c = self.n0 * density_map + 1.0e16
        sigma = const.Q_E * self.mu_e * n_c

        s_px = 0.5 * (sigma[1:, :] + sigma[:-1, :])
        s_py = 0.5 * (sigma[:, 1:] + sigma[:, :-1])

        diag_main = np.zeros((nx, ny), dtype=np.float64)
        diag_main[:-1, :] -= s_px
        diag_main[1:, :] -= s_px
        diag_main[:, :-1] -= s_py
        diag_main[:, 1:] -= s_py

        diag_main[0, :] = 1.0    
        diag_main[-1, :] = 1.0
        idx = np.arange(nx * ny).reshape((nx, ny))
        rows = [idx.ravel(), idx[1:-1, :].ravel(), idx[1:-1, :].ravel(),
                idx[1:-1, :-1].ravel(), idx[1:-1, 1:].ravel()]
        cols = [idx.ravel(), idx[2:, :].ravel(), idx[:-2, :].ravel(),
                idx[1:-1, 1:].ravel(), idx[1:-1, :-1].ravel()]
        vals = [diag_main.ravel(), s_px[1:, :].ravel(), s_px[:-1, :].ravel(),
                s_py[1:-1, :].ravel(), s_py[1:-1, :].ravel()]     

        A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(nx * ny, nx * ny)).tocsc()
        b = np.zeros((nx, ny), dtype=np.float64)
        b[0, :] = potential_voltage

        phi = splinalg.spsolve(A, b.ravel()).reshape((nx, ny))
        Ex, Ey = np.gradient(-phi, self.dl)
        E_mag = np.hypot(Ex, Ey)

        sat = 1.0 / (1.0 + self.mu_e * E_mag / self.v_sat)
        v_dx = self.mu_e * Ex * sat
        v_dy = self.mu_e * Ey * sat

        dvx_dx, dvx_dy = np.gradient(v_dx, self.dl)
        dvy_dx, dvy_dy = np.gradient(v_dy, self.dl)
        div_v = dvx_dx + dvy_dy

        Q_joule = const.Q_E * n_c * np.hypot(v_dx, v_dy) * E_mag
        Q_viscous = self.viscosity * (n_c / self.n0) * (
            dvx_dx ** 2 + dvx_dy ** 2 + dvy_dx ** 2 + dvy_dy ** 2 + (1.0 / 3.0) * div_v ** 2)
        Q_carrier = Q_joule + Q_viscous

        if self.alpha_abs > 0.0 and Ez is not None and omega > 0.0:
            Ez_val = np.asarray(Ez._value if hasattr(Ez, "_value") else Ez)
            Q_opt = 0.5 * omega * const.EPS_0 * self.alpha_abs * density_map * Ez_scale * np.abs(Ez_val) ** 2
            Q_carrier = Q_carrier + Q_opt

        return Q_carrier
