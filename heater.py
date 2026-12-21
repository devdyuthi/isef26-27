from typing import Dict, Optional, Sequence, Tuple

import autograd.numpy as npa
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from autograd import grad
from autograd.extend import defvjp, primitive

import constants as const


class HeatSolver:
    def __init__(self, shape: Tuple[int, int], dl: float,
                 k_si: float = const.K_SI, k_clad: float = const.K_CLAD,
                 t_si: float = const.T_SI, h_top: float = const.H_TOP,
                 k_box: float = const.K_BOX, t_box: float = const.T_BOX,
                 margin: int = 0):
        self.out_shape = (int(shape[0]), int(shape[1]))
        self.margin = int(margin)
        self.nx = self.out_shape[0] + 2 * self.margin
        self.ny = self.out_shape[1] + 2 * self.margin
        self.dl = float(dl)
        self.k_si, self.k_clad = k_si, k_clad
        self.g_vert = h_top + k_box / t_box                  # W/m^2/K
        self.sink = self.g_vert / t_si                        # W/m^3/K
        self.t_si = t_si
        self.idx = np.arange(self.nx * self.ny).reshape(self.nx, self.ny)
        self._solve = self._make_primitive()


    @property
    def spreading_length(self) -> float:
        return float(np.sqrt(self.k_si * self.t_si / self.g_vert))

    def conductivity(self, density):
        return self.k_clad + density * (self.k_si - self.k_clad)


    def _faces(self, K: np.ndarray):
        dl2 = self.dl ** 2
        Kx = 2.0 * K[1:, :] * K[:-1, :] / (K[1:, :] + K[:-1, :]) / dl2    # (nx-1, ny)
        Ky = 2.0 * K[:, 1:] * K[:, :-1] / (K[:, 1:] + K[:, :-1]) / dl2    # (nx, ny-1)
        wall = np.zeros_like(K)                                           # Dirichlet faces
        wall[0, :] += 2.0 * K[0, :] / dl2
        wall[-1, :] += 2.0 * K[-1, :] / dl2
        wall[:, 0] += 2.0 * K[:, 0] / dl2
        wall[:, -1] += 2.0 * K[:, -1] / dl2
        return Kx, Ky, wall

    def _matrix(self, K: np.ndarray) -> sp.csc_matrix:
        Kx, Ky, wall = self._faces(K)
        idx = self.idx
        diag = np.full(K.shape, self.sink) + wall
        diag[1:, :] += Kx
        diag[:-1, :] += Kx
        diag[:, 1:] += Ky
        diag[:, :-1] += Ky
        rows = [idx.ravel(), idx[1:, :].ravel(), idx[:-1, :].ravel(),
                idx[:, 1:].ravel(), idx[:, :-1].ravel()]
        cols = [idx.ravel(), idx[:-1, :].ravel(), idx[1:, :].ravel(),
                idx[:, :-1].ravel(), idx[:, 1:].ravel()]
        vals = [diag.ravel(), -Kx.ravel(), -Kx.ravel(), -Ky.ravel(), -Ky.ravel()]
        n = self.nx * self.ny
        return sp.coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(n, n)).tocsc()

    def _make_primitive(self):
        solver = self

        @primitive
        def solve_dT(K, Q):
            # K and Q are on the (possibly padded) solver grid
            A = solver._matrix(K)
            return spla.spsolve(A, Q.ravel()).reshape(K.shape)

        def vjp_K(dT, K, Q):
            def back(g):
                A = solver._matrix(K)
                lam = spla.spsolve(A, np.asarray(g).ravel()).reshape(K.shape)
                dl2 = solver.dl ** 2
                gK = np.zeros_like(K)
                Ki, Kj = K[:-1, :], K[1:, :]
                prod = (lam[:-1, :] - lam[1:, :]) * (dT[:-1, :] - dT[1:, :])
                s2 = (Ki + Kj) ** 2 * dl2
                gK[:-1, :] -= prod * 2.0 * Kj ** 2 / s2
                gK[1:, :] -= prod * 2.0 * Ki ** 2 / s2
                Ki, Kj = K[:, :-1], K[:, 1:]
                prod = (lam[:, :-1] - lam[:, 1:]) * (dT[:, :-1] - dT[:, 1:])
                s2 = (Ki + Kj) ** 2 * dl2
                gK[:, :-1] -= prod * 2.0 * Kj ** 2 / s2
                gK[:, 1:] -= prod * 2.0 * Ki ** 2 / s2
                # Dirichlet wall faces: c = 2 K / dl^2
                lt = lam * dT * 2.0 / dl2
                gK[0, :] -= lt[0, :]
                gK[-1, :] -= lt[-1, :]
                gK[:, 0] -= lt[:, 0]
                gK[:, -1] -= lt[:, -1]
                return gK
            return back

        def vjp_Q(dT, K, Q):
            def back(g):
                A = solver._matrix(K)
                return spla.spsolve(A, np.asarray(g).ravel()).reshape(K.shape)
            return back

        defvjp(solve_dT, vjp_K, vjp_Q)
        return solve_dT

    def solve(self, density, Q):
        K = self.conductivity(density)
        m = self.margin
        if m == 0:
            return self._solve(K, Q)
        # pad: K by repeating edge values (waveguides continue), Q with zeros
        K = npa.concatenate([K[:1, :]] * m + [K] + [K[-1:, :]] * m, axis=0)
        K = npa.concatenate([npa.full((K.shape[0], m), self.k_clad), K,
                             npa.full((K.shape[0], m), self.k_clad)], axis=1)
        Z = npa.zeros((m, Q.shape[1]))
        Q = npa.concatenate([Z, Q, Z], axis=0)
        Z = npa.zeros((Q.shape[0], m))
        Q = npa.concatenate([Z, Q, Z], axis=1)
        dT = self._solve(K, Q)
        return dT[m:m + self.out_shape[0], m:m + self.out_shape[1]]


def make_hotspot(shape, dl, xh, yh, power_w, sigma=300e-9, t_si=const.T_SI):
    nx, ny = shape
    x = (np.arange(nx) + 0.5) * dl
    y = (np.arange(ny) + 0.5) * dl
    X, Y = np.meshgrid(x, y, indexing="ij")
    g = np.exp(-((X - xh) ** 2 + (Y - yh) ** 2) / (2 * sigma ** 2))
    g /= g.sum() * dl * dl * t_si         
    return power_w * g


def heater_bounds_mask(shape, rects_cells: Sequence[Tuple[int, int, int, int]]):
    m = np.zeros(shape, dtype=bool)
    for x0, x1, y0, y1 in rects_cells:
        m[x0:x1, y0:y1] = True
    return m


def heater_power_density(h, mask, q_max):
    return h * mask * q_max


def total_power(Q, dl, t_si=const.T_SI):
    return npa.sum(Q) * dl * dl * t_si


def arm_masks(density_bg, x_range, y_split):
    si = np.asarray(density_bg) > 0.5
    m = np.zeros_like(si)
    m[x_range[0]:x_range[1], :] = True
    ys = np.arange(si.shape[1])[None, :]
    lower = si & m & (ys < y_split)
    upper = si & m & (ys >= y_split)
    return lower, upper


def thermal_phases(dT, lower, upper, dl,
                   dn_dT=const.DN_DT_SI, wavelength=const.WAVELENGTH):
    k = 2 * np.pi / wavelength * dn_dT * dl

    def phi(mask):
        width = np.maximum(mask.sum(axis=1), 1)          
        cols = mask.any(axis=1)
        per_x = npa.sum(dT * mask, axis=1) / width
        return k * npa.sum(per_x * cols)

    return phi(lower), phi(upper)


def pnorm_peak(dT, p=8):
    return npa.mean(npa.maximum(dT, 0.0) ** p + 1e-30) ** (1.0 / p)


def heater_objective(h, solver, density, Q_fixed, mask, q_max, lower, upper,
                     phase_tol=1e-3, w_peak=1e-3, dT_ref=10.0, w_power=1e-2, power_ref=1e-3):
    Q = Q_fixed + heater_power_density(h, mask, q_max)
    dT = solver.solve(density, Q)
    phi_l, phi_u = thermal_phases(dT, lower, upper, solver.dl)
    P_heater = total_power(heater_power_density(h, mask, q_max), solver.dl)
    return (((phi_l - phi_u) / phase_tol) ** 2
            + w_peak * pnorm_peak(dT) / dT_ref
            + w_power * P_heater / power_ref)


def optimize_heater(solver, density, Q_fixed, mask, q_max, lower, upper,
                    steps=150, lr=0.05, h0=None, verbose=True, **weights):
    h = np.zeros(density.shape) if h0 is None else np.array(h0, dtype=float)
    f = lambda hh: heater_objective(hh, solver, density, Q_fixed, mask, q_max,
                                    lower, upper, **weights)
    df = grad(f)
    m = np.zeros_like(h)
    v = np.zeros_like(h)
    b1, b2, eps = 0.9, 0.999, 1e-8
    history = []
    for k in range(1, steps + 1):
        g = df(h) * mask
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g ** 2
        h = np.clip(h - lr * (m / (1 - b1 ** k)) / (np.sqrt(v / (1 - b2 ** k)) + eps), 0.0, 1.0)
        history.append(float(f(h)))
        if verbose and (k == 1 or k % 25 == 0 or k == steps):
            print(f"  heater step {k:4d}/{steps} | objective = {history[-1]:.6e}")
    return h, history



def check_gradient(f, x0, mask=None, n_checks=5, eps=None, seed=0, label=""):
    g = grad(f)(x0)
    candidates = np.flatnonzero(np.ones(x0.shape, bool) if mask is None else mask)
    rng = np.random.default_rng(seed)
    picks = rng.choice(candidates, size=min(n_checks, len(candidates)), replace=False)
    eps = eps if eps is not None else 1e-4 * max(1.0, float(np.abs(x0).max()))
    worst = 0.0
    print(f"Gradient check {label}(autograd vs finite difference):")
    for i in picks:
        xp, xm = x0.copy(), x0.copy()
        xp.flat[i] += eps
        xm.flat[i] -= eps
        fd = (f(xp) - f(xm)) / (2 * eps)
        ag = g.flat[i]
        err = abs(fd - ag) / max(abs(fd), abs(ag), 1e-30)
        worst = max(worst, err)
        print(f"  pixel {i:6d}: autograd {ag: .5e}  finite-diff {fd: .5e}  rel err {err:.1e}")
    print(f"  -> {'PASS' if worst < 1e-3 else 'WARNING: mismatch'} (max rel err {worst:.1e})\n")
    return worst



def benchmark_radial_decay(n=401, dl=200e-9, power_w=1e-4):
    from scipy.special import k0
    s = HeatSolver((n, n), dl)
    L = s.spreading_length
    rho = np.ones((n, n))
    Q = np.zeros((n, n))
    c = n // 2
    Q[c, c] = power_w / (dl * dl * const.T_SI)
    dT = s.solve(rho, Q)
    r = np.arange(3, n // 2) * dl
    exact = power_w / (2 * np.pi * const.K_SI * const.T_SI) * k0(r / L)
    num = dT[c + np.arange(3, n // 2), c]
    sel = r < 2 * L
    err = np.max(np.abs(num[sel] - exact[sel]) / exact[sel])
    return err, L, r, num, exact



if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from ceviche_challenges import units as u
    from ceviche_challenges.beam_splitter import prefabs
    from ceviche_challenges.beam_splitter.model import BeamSplitterModel

   
    params = prefabs.pico_splitter_sim_params(resolution=const.DL * 1e9 * u.nm)
    spec = prefabs.pico_splitter_spec(cladding_permittivity=const.N_CLAD ** 2,
                                      slab_permittivity=const.N_SI ** 2)
    dev = BeamSplitterModel(params, spec)
    nx, ny = (int(s) for s in dev.shape)
    dl = float(dev.dl)
    density_bg = np.array(dev.density_bg, dtype=float)
    density = density_bg.copy()                        
    x0, y0, x1, y1 = (int(c) for c in dev.design_region_coords)
    density[x0:x1, y0:y1] = 0.5                        
    pml = int(dev.pml_width)
    y_mid = ny // 2
    print(f"Grid {nx} x {ny}, dl = {dl*1e9:.0f} nm, domain {nx*dl*1e6:.2f} x {ny*dl*1e6:.2f} um")

    solver = HeatSolver((nx, ny), dl)
    print(f"Heat spreading length L = {solver.spreading_length*1e6:.2f} um "
          f"(compare with the domain size above)")

   
    err, L, *_ = benchmark_radial_decay()
    print(f"Benchmark vs analytical K0 decay: max rel error {100*err:.2f}% (r < 2L)\n")


    lower, upper = arm_masks(density_bg, (pml, nx - pml), y_mid)

 
    arm_y = (np.mean(np.nonzero(lower)[1]) + 0.5) * dl
    Q_fixed = make_hotspot((nx, ny), dl, xh=nx * dl / 2, yh=arm_y,
                           power_w=0.5e-3, sigma=200e-9)

  
    pad = int(round(200e-9 / dl))
    ys_l = np.nonzero(lower.any(axis=0))[0]
    ys_u = np.nonzero(upper.any(axis=0))[0]
    mask = heater_bounds_mask((nx, ny), [
        (pml, nx - pml, ys_l.min() - pad, ys_l.max() + pad + 1),
        (pml, nx - pml, ys_u.min() - pad, ys_u.max() + pad + 1),
    ])
    q_max = 5e-3 / (mask.sum() * dl * dl * const.T_SI)  # all pixels at 1 -> 5 mW total


    h_test = np.random.default_rng(1).uniform(0.2, 0.8, (nx, ny)) * mask
    f_h = lambda hh: heater_objective(hh, solver, density, Q_fixed, mask, q_max, lower, upper)
    check_gradient(f_h, h_test, mask=mask, eps=1e-5, label="w.r.t. heater ")
    f_rho = lambda rr: heater_objective(h_test, solver, rr, Q_fixed, mask, q_max, lower, upper)
    dmask = np.zeros((nx, ny), bool)
    dmask[x0:x1, y0:y1] = True
    check_gradient(f_rho, density, mask=dmask, eps=1e-5, label="w.r.t. density ")

   
    dT_off = solver.solve(density, Q_fixed)
    pl, pu = thermal_phases(dT_off, lower, upper, dl)
    print(f"Heaters OFF: peak T = {const.T_AMB + dT_off.max():.2f} K, "
          f"phase mismatch = {pl - pu:+.4f} rad")

    h, hist = optimize_heater(solver, density, Q_fixed, mask, q_max, lower, upper, steps=150)
    Q_heater = heater_power_density(h, mask, q_max)
    dT_on = solver.solve(density, Q_fixed + Q_heater)
    pl, pu = thermal_phases(dT_on, lower, upper, dl)
    print(f"Heaters ON : peak T = {const.T_AMB + dT_on.max():.2f} K, "
          f"phase mismatch = {pl - pu:+.4f} rad, heater power = "
          f"{1e3*total_power(Q_heater, dl):.3f} mW")


    ext = [0, nx * dl * 1e6, 0, ny * dl * 1e6]
    vmax = const.T_AMB + max(dT_off.max(), dT_on.max())
    fig, ax = plt.subplots(2, 2, figsize=(12, 9))
    for a, dT, title in [(ax[0, 0], dT_off, "Temperature: hotspot only (K)"),
                         (ax[1, 0], dT_on, "Temperature: hotspot + heater (K)")]:
        im = a.imshow((const.T_AMB + dT).T, origin="lower", cmap="inferno", extent=ext,
                      vmin=const.T_AMB, vmax=vmax)
        a.contour(density.T > 0.5, levels=[0.5], colors="cyan", linewidths=0.6, extent=ext)
        a.set_title(title); a.set_xlabel("x (um)"); a.set_ylabel("y (um)")
        fig.colorbar(im, ax=a, label="T (K)")
    im = ax[0, 1].imshow((Q_heater * dl * dl * const.T_SI * 1e6).T, origin="lower",
                         cmap="viridis", extent=ext)
    ax[0, 1].set_title("Optimised heater power per cell (uW)")
    fig.colorbar(im, ax=ax[0, 1])
    ax[1, 1].semilogy(hist)
    ax[1, 1].set_title("Heater optimisation"); ax[1, 1].set_xlabel("Adam step")
    ax[1, 1].set_ylabel("Objective")
    fig.tight_layout()
    fig.savefig("heater_demo.png", dpi=150)
    print("Saved heater_demo.png")
    plt.show()
