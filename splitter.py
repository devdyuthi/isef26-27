from typing import Any, Dict, Optional, Tuple
import autograd.numpy as npa
from ceviche_challenges.beam_splitter.model import BeamSplitterModel
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse import linalg as splinalg

import constants as const


class SplitterOpticalModel:

    def __init__(self, params: Any, spec: Any):
        self.params = params
        self.spec = spec
        self.model = BeamSplitterModel(params, spec)
        self.dl = float(params.resolution.to_value("m"))
        self.shape = self.model.shape  

  
        self.design_bounds = np.zeros(self.shape, dtype=bool)
        nx, ny = self.shape
        x_start = spec.pml_width + int(round(spec.wg_length / params.resolution))
        x_end = x_start + int(round(spec.variable_region_size[0] / params.resolution))

        var_ny = int(round(spec.variable_region_size[1] / params.resolution))
        y_center = ny // 2
        y_start = y_center - var_ny // 2
        y_end = y_start + var_ny
        self.design_bounds[x_start:x_end, y_start:y_end] = True

        self.base_density = self._build_initial_density()

    def _build_initial_density(self) -> np.ndarray:
        eps_init = self.model.epsilon_r(np.zeros(self.shape))
        eps_min = const.N_CLAD**2
        eps_max = const.N_SI**2
        rho_init = np.clip((eps_init - eps_min) / (eps_max - eps_min), 0.0, 1.0)
        rho_init[self.design_bounds] = 0.5
        return rho_init

    def assemble_density(self, design_vars: npa.ndarray) -> npa.ndarray:
        rho_full = npa.array(self.base_density)
        mask = self.design_bounds.astype(float)
        return rho_full * (1.0 - mask) + design_vars * mask

    def epsilon_r(
        self, rho_bar: npa.ndarray, delta_T_map: Optional[npa.ndarray] = None
    ) -> npa.ndarray:
        n0 = const.N_CLAD + rho_bar * (const.N_SI - const.N_CLAD)
        if delta_T_map is None:
            return n0**2

        dn_dT = const.DN_DT_CLAD + rho_bar * (const.DN_DT_SI - const.DN_DT_CLAD)
        n_eff = n0 + dn_dT * delta_T_map
        return n_eff**2

    def simulate(
        self, rho_bar: npa.ndarray, delta_T_map: Optional[npa.ndarray] = None
    ) -> Tuple[npa.ndarray, Dict[str, Any]]:
        eps_eff = self.epsilon_r(rho_bar, delta_T_map)
        self.model.simulation.eps_r = eps_eff
        _, _, Ez = self.model.simulation.solve(self.model.source)
        P_in, P_through, P_cross, phi_through, phi_cross = self._measure_ports(Ez)
        phase_mismatch = phi_through - phi_cross

        info = {
            "P_in": P_in,
            "P_through": P_through,
            "P_cross": P_cross,
            "phase_mismatch": phase_mismatch,
            "eps": eps_eff,
        }
        return Ez, info

    def _measure_ports(
        self, Ez: npa.ndarray
    ) -> Tuple[Any, Any, Any, Any, Any]:
        """Measures modal power and complex phase directly from Ez at input/output ports."""

        in_port, through_port, cross_port = self.model.ports

        def port_metrics(port):

            ez_slice = Ez[port.x, port.y]
            mode_overlap = npa.sum(npa.conj(port.mode_profile) * ez_slice) * self.dl
            power = npa.abs(mode_overlap) ** 2
            phase = npa.angle(mode_overlap)
            return power, phase

        P_in, _ = port_metrics(in_port)
        P_through, phi_through = port_metrics(through_port)
        P_cross, phi_cross = port_metrics(cross_port)
        return P_in, P_through, P_cross, phi_through, phi_cross


class BrinkmanCarrierTransportSolver:
    """Vectorized compressible Brinkman carrier momentum + electrostatic continuity solver."""

    def __init__(
        self,
        shape: Tuple[int, int],
        dl: float,
        mu_e: float = 0.14,
        n0: float = 1.0e22,
        viscosity: float = 1.0e-4,
        alpha_abs: float = 0.0,
    ):
        self.Nx, self.Ny = shape
        self.dl = dl
        self.mu_e = mu_e
        self.n0 = n0
        self.viscosity = viscosity
        self.alpha_abs = alpha_abs  

    def solve_carrier_heat(
        self,
        density_map: np.ndarray,
        potential_voltage: float = 4.2,
        Ez: Optional[np.ndarray] = None,
        omega: float = 0.0,
    ) -> np.ndarray:
        nx, ny = self.Nx, self.Ny
        dl2 = self.dl**2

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
        s_px[0, :] = 0.0
        s_py[0, :] = 0.0
        s_py[-1, :] = 0.0

        idx = np.arange(nx * ny).reshape((nx, ny))

        rows = [
            idx.ravel(),
            idx[1:-1, :].ravel(),
            idx[1:-1, :].ravel(),
            idx[1:-1, :-1].ravel(),
            idx[1:-1, 1:].ravel(),
        ]
        cols = [
            idx.ravel(),
            idx[2:, :].ravel(),
            idx[:-2, :].ravel(),
            idx[1:-1, 1:].ravel(),
            idx[1:-1, :-1].ravel(),
        ]
        vals = [
            diag_main.ravel(),
            s_px[1:, :].ravel(),
            s_px[:-1, :].ravel(),
            s_py[1:-1, :].ravel(),
            s_py[1:-1, :-1].ravel(),
        ]

        A = coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(nx * ny, nx * ny),
        ).tocsc()

        b = np.zeros((nx, ny), dtype=np.float64)
        b[0, :] = potential_voltage

        phi = splinalg.spsolve(A, b.ravel()).reshape((nx, ny))
        Ex, Ey = np.gradient(-phi, self.dl)

        v_dx = self.mu_e * Ex
        v_dy = self.mu_e * Ey

        dvx_dx, dvx_dy = np.gradient(v_dx, self.dl)
        dvy_dx, dvy_dy = np.gradient(v_dy, self.dl)
        div_v = dvx_dx + dvy_dy

        Q_joule = sigma * (Ex**2 + Ey**2)
        Q_viscous = self.viscosity * (
            dvx_dx**2 + dvx_dy**2 + dvy_dx**2 + dvy_dy**2 + (1.0 / 3.0) * div_v**2
        )
        Q_carrier = Q_joule + Q_viscous


        if self.alpha_abs > 0.0 and Ez is not None and omega > 0.0:
            Ez_val = np.asarray(Ez._value if hasattr(Ez, "_value") else Ez)
            Q_opt = 0.5 * omega * const.EPS_0 * self.alpha_abs * density_map * (np.abs(Ez_val) ** 2)
            Q_carrier = Q_carrier + Q_opt

        return Q_carrier