import autograd.numpy as npa
import numpy as np
from ceviche_challenges import units as u
from ceviche_challenges.beam_splitter import prefabs
from scipy import ndimage

import constants as const
import heater
from splitter import BrinkmanCarrierTransportSolver, SplitterOpticalModel


def projection_filter(design_grid, beta=8.0, eta=0.5):
    numerator = npa.tanh(beta * eta) + npa.tanh(beta * (design_grid - eta))
    denominator = npa.tanh(beta * eta) + npa.tanh(beta * (1.0 - eta))
    return numerator / denominator


def gaussian_kernel_2d(sigma_cells, truncate=2.0):
    r = max(1, int(truncate * sigma_cells + 0.5))
    coords = np.arange(-r, r + 1)
    k1 = np.exp(-(coords ** 2) / (2 * sigma_cells ** 2))
    k1 /= k1.sum()
    return np.outer(k1, k1)


def moulding_filter(design_variable, kernel):
    r_x, r_y = kernel.shape[0] // 2, kernel.shape[1] // 2
    rows = npa.concatenate([design_variable[:1, :]] * r_x + [design_variable]
                           + [design_variable[-1:, :]] * r_x, axis=0)
    padded = npa.concatenate([rows[:, :1]] * r_y + [rows] + [rows[:, -1:]] * r_y, axis=1)
    out = 0.0
    for i in range(kernel.shape[0]):
        for j in range(kernel.shape[1]):
            out = out + kernel[i, j] * padded[i: i + design_variable.shape[0],
                                              j: j + design_variable.shape[1]]
    return out


class Room:

    def __init__(self, dl=const.DL, thermal_margin_cells=0, heater_strip_pad=200e-9,
                 min_feature=const.MIN_FEATURE):
        params = prefabs.pico_splitter_sim_params(resolution=dl * 1e9 * u.nm)
        spec = prefabs.pico_splitter_spec(cladding_permittivity=const.N_CLAD ** 2,
                                          slab_permittivity=const.N_SI ** 2)
        self.optics = SplitterOpticalModel(params, spec)
        self.shape = self.optics.shape
        self.nx, self.ny = self.shape
        self.dl = self.optics.dl
        self.pml = self.optics.pml_width
        self.design_region = self.optics.design_region          
        x0, y0, x1, y1 = self.design_region
        self.design_shape = (x1 - x0, y1 - y0)
        self.density_bg = self.optics.density_bg

      
        self.heat = heater.HeatSolver(self.shape, self.dl, margin=thermal_margin_cells)
        self.carriers = BrinkmanCarrierTransportSolver(self.shape, self.dl)

      
        self.arm_lower, self.arm_upper = heater.arm_masks(
            self.density_bg, (self.pml, self.nx - self.pml), self.ny // 2)

       
        pad = int(round(heater_strip_pad / self.dl))
        yl = np.nonzero(self.arm_lower.any(axis=0))[0]
        yu = np.nonzero(self.arm_upper.any(axis=0))[0]
        self.heater_mask = heater.heater_bounds_mask(self.shape, [
            (self.pml, self.nx - self.pml, yl.min() - pad, yl.max() + pad + 1),
            (self.pml, self.nx - self.pml, yu.min() - pad, yu.max() + pad + 1),
        ])

      
        self.min_feature = min_feature
        self.filter_sigma_cells = min_feature / self.dl / 2.0
        self.kernel = gaussian_kernel_2d(self.filter_sigma_cells)

   
    def design_to_density(self, design, beta):
        x0, y0, x1, y1 = self.design_region
        rho_bar = projection_filter(moulding_filter(design, self.kernel), beta=beta)
        full = npa.pad(rho_bar, ((x0, self.nx - x1), (y0, self.ny - y1)), mode="constant")
        return self.optics.assemble_density(full)

    def binarize(self, density):
        return (np.asarray(density) > 0.5).astype(float)

    def carrier_heat(self, density, voltage):
        if voltage <= 0:
            return np.zeros(self.shape)
        return self.carriers.solve_carrier_heat(np.asarray(density), potential_voltage=voltage)

    def hotspot(self, xh, yh, power_w, sigma=200e-9):
        return heater.make_hotspot(self.shape, self.dl, xh, yh, power_w, sigma)

    def heater_q(self, h, total_power_w):
        q_max = total_power_w / (self.heater_mask.sum() * self.dl ** 2 * const.T_SI)
        return heater.heater_power_density(h, self.heater_mask, q_max)

    def arm_center_y(self, which="lower"):
        m = self.arm_lower if which == "lower" else self.arm_upper
        return (np.mean(np.nonzero(m)[1]) + 0.5) * self.dl

  
    def fabrication_report(self, density):
        x0, y0, x1, y1 = self.design_region
        d = np.asarray(density)
        grey = np.mean((d[x0:x1, y0:y1] > 0.05) & (d[x0:x1, y0:y1] < 0.95))

        si = d > 0.5
        labels, n = ndimage.label(si)
        connected = set(np.unique(labels[self.density_bg > 0.5])) - {0}
        floating = n - len(connected)

        r = max(1, int(round(self.min_feature / self.dl / 2)))
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        disk = xx ** 2 + yy ** 2 <= r ** 2
        region = si[x0:x1, y0:y1]
        cleaned = ndimage.binary_closing(ndimage.binary_opening(region, disk), disk)
        compliance = np.mean(cleaned == region)

        return dict(grey_pct=100 * grey, floating_islands=int(floating),
                    compliance_pct=100 * compliance)
