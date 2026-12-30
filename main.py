import time
from pathlib import Path

import autograd.numpy as npa
import matplotlib.pyplot as plt
import numpy as np
from autograd import grad

import constants as const
import heater
from room import Room


ITERATIONS = 60
LEARNING_RATE = 0.05
BETA_MAX = 32.0

HOTSPOT_POWER_W = 0.5e-3
HOTSPOT_SIGMA = 200e-9
CARRIER_VOLTAGE = 4.2
HEATER_MAX_POWER_W = 1e-3
THERMAL_MARGIN_CELLS = 0

# set higher weights to peak & power to test for thermo-optimization as well!
WEIGHTS = dict(
    w_tx=1.0,
    w_bal=1.0,
    w_phase=1.0,
    phase_tol=0.02,
    w_peak=0.2,          
    dT_ref=10.0,
    w_power=0.05,       
)
OUT_DIR = Path(__file__).resolve().parent / "images"
ROOT_DIR = Path(__file__).resolve().parent
UM = "\u00b5m"


def wrap(a):
    return npa.arctan2(npa.sin(a), npa.cos(a))


def forward(room, density, Q_fixed, Q_heater):
    dT = room.heat.solve(density, Q_fixed + Q_heater)
    Ez, info = room.optics.simulate(density, dT)
    return dT, Ez, info


def loss_fn(room, design, h, beta, Q_fixed, w, thermal):
    density = room.design_to_density(design, beta)
    if not thermal:
        _, info = room.optics.simulate(density, None)
        return (w["w_tx"] * (1 - info["P_through"] - info["P_cross"])
                + w["w_bal"] * (info["P_through"] - info["P_cross"]) ** 2)

    Q_heater = room.heater_q(h, HEATER_MAX_POWER_W)
    dT, _, hot = forward(room, density, Q_fixed, Q_heater)
    _, cold = room.optics.simulate(density, None)
    phase_err = wrap(hot["phase_mismatch"] - cold["phase_mismatch"])
    return (w["w_tx"] * (1 - hot["P_through"] - hot["P_cross"])
            + w["w_bal"] * (hot["P_through"] - hot["P_cross"]) ** 2
            + w["w_phase"] * (phase_err / w["phase_tol"]) ** 2
            + w["w_peak"] * heater.pnorm_peak(dT, p=8) / w["dT_ref"]
            + w["w_power"] * heater.total_power(Q_heater, room.dl) / 1e-3)


def _val(x):
    while hasattr(x, "_value"):
        x = x._value
    return x


def optimise(room, Q_hotspot, thermal, label):
    print(f"\n=== Optimising: {label} ===")
    design = np.full(room.design_shape, 0.5)
    h = np.zeros(room.shape)
    state = {k: [np.zeros_like(design), np.zeros_like(h)] for k in ("m", "v")}
    b1, b2, eps = 0.9, 0.999, 1e-8
    history = []
    t0 = time.time()

    for step in range(ITERATIONS):
        beta = 1.0 + (BETA_MAX - 1.0) * step / max(1, ITERATIONS - 1)

        if thermal:
            dens_now = _val(room.design_to_density(design, beta))
            Q_fixed = Q_hotspot + room.carrier_heat(dens_now, CARRIER_VOLTAGE)
        else:
            Q_fixed = None

        f = lambda v: loss_fn(room, v[0], v[1], beta, Q_fixed, WEIGHTS, thermal)
        loss = float(f((design, h)))
        g_design, g_h = grad(f)((design, h))
        history.append(loss)

        pairs = [(0, design, g_design)] + ([(1, h, g_h * room.heater_mask)] if thermal else [])
        for k, x, g in pairs:
            state["m"][k] = b1 * state["m"][k] + (1 - b1) * g
            state["v"][k] = b2 * state["v"][k] + (1 - b2) * g ** 2
            step_ = LEARNING_RATE * (state["m"][k] / (1 - b1 ** (step + 1))) / (
                np.sqrt(state["v"][k] / (1 - b2 ** (step + 1))) + eps)
            if k == 0:
                design = np.clip(x - step_, 0.0, 1.0)
            else:
                h = np.clip(x - step_, 0.0, 1.0)

        if step % 10 == 0 or step == ITERATIONS - 1:
            print(f"  iter {step + 1:3d}/{ITERATIONS} | loss {loss:.5f} | beta {beta:5.1f} | "
                  f"{time.time() - t0:5.0f} s")

    density = np.asarray(_val(room.design_to_density(design, BETA_MAX)))
    return dict(label=label, design=design, h=h, density=density, history=history)


def evaluate(room, run, Q_hotspot, use_heater):
    out = {}
    Q_heater = room.heater_q(run["h"], HEATER_MAX_POWER_W) if use_heater else np.zeros(room.shape)
    for version, dens in (("optimised", run["density"]),
                          ("fabricated", room.binarize(run["density"]))):
        Q_fixed = Q_hotspot + room.carrier_heat(dens, CARRIER_VOLTAGE)
        dT, Ez, hot = forward(room, dens, Q_fixed, Q_heater)
        _, cold = room.optics.simulate(dens, None)
        P_t, P_c = float(hot["P_through"]), float(hot["P_cross"])
        P_out = P_t + P_c
        out[version] = dict(
            density=dens, dT=np.asarray(dT), Ez=np.asarray(Ez),
            P_through=P_t, P_cross=P_c, P_reflect=float(hot["P_reflect"]),
            cold_through=float(cold["P_through"]), cold_cross=float(cold["P_cross"]),
            peak_T=const.T_AMB + float(np.max(dT)),
            insertion_loss_db=-10 * np.log10(max(P_out, 1e-12)),
            split_error_pct=100 * abs(P_t / max(P_out, 1e-12) - 0.5),
            thermal_phase_rad=float(wrap(hot["phase_mismatch"] - cold["phase_mismatch"])),
            heater_mw=1e3 * float(heater.total_power(Q_heater, room.dl)),
            **room.fabrication_report(dens),
        )
    return out


def print_table(results):
    rows = [("Peak temperature (K)", "peak_T", "{:.1f}"),
            ("Through / cross (hot)", None, None),
            ("Through / cross (cold)", None, None),
            ("Reflection", "P_reflect", "{:.4f}"),
            ("Insertion loss (dB)", "insertion_loss_db", "{:.3f}"),
            ("Split ratio error (%)", "split_error_pct", "{:.2f}"),
            ("Heat-induced phase (rad)", "thermal_phase_rad", "{:+.4f}"),
            ("Heater power (mW)", "heater_mw", "{:.3f}"),
            ("Grey pixels (%)", "grey_pct", "{:.1f}"),
            ("Floating Si islands", "floating_islands", "{:d}"),
            ("Min-feature compliance (%)", "compliance_pct", "{:.1f}")]
    cols = [(name, ver) for name in results for ver in ("optimised", "fabricated")]
    print("\n" + " " * 28 + "".join(f"{n[:13] + ' ' + v[:3]:>19s}" for n, v in cols))
    for title, key, fmt in rows:
        cells = []
        for name, ver in cols:
            r = results[name][ver]
            if title.startswith("Through / cross (hot)"):
                cells.append(f"{r['P_through']:.3f}/{r['P_cross']:.3f}")
            elif title.startswith("Through / cross (cold)"):
                cells.append(f"{r['cold_through']:.3f}/{r['cold_cross']:.3f}")
            else:
                cells.append(fmt.format(r[key]))
        print(f"  {title:26s}" + "".join(f"{c:>19s}" for c in cells))


def plot(room, results, runs):
    OUT_DIR.mkdir(exist_ok=True)
    n = max([int(p.stem.rsplit("_", 1)[1]) for p in OUT_DIR.glob("main_trial_*.png")
             if p.stem.rsplit("_", 1)[1].isdigit()], default=0) + 1
    ext = [0, room.nx * room.dl * 1e6, 0, room.ny * room.dl * 1e6]
    x0, y0, x1, y1 = room.design_region
    names = list(results)
    vmax = max(results[k]["fabricated"]["peak_T"] for k in names)

    fig, ax = plt.subplots(len(names), 4, figsize=(20, 5 * len(names)))
    for i, name in enumerate(names):
        r = results[name]["fabricated"]
        a = ax[i, 0]
        a.imshow(r["density"].T, origin="lower", cmap="binary", vmin=0, vmax=1, extent=ext)
        a.add_patch(plt.Rectangle((x0 * room.dl * 1e6, y0 * room.dl * 1e6),
                                  (x1 - x0) * room.dl * 1e6, (y1 - y0) * room.dl * 1e6,
                                  fill=False, ec="tab:blue", ls=":"))
        a.set_title(f"{name}: fabricated geometry\n(black = Si, white = SiO2, "
                    f"{r['floating_islands']} floating islands)")
        a = ax[i, 1]
        im = a.imshow(r["dT"].T + const.T_AMB, origin="lower", cmap="inferno", extent=ext,
                      vmin=const.T_AMB, vmax=vmax)
        a.contour(r["density"].T, levels=[0.5], colors="cyan", linewidths=0.5, extent=ext)
        a.set_title(f"Temperature on hot chip (peak {r['peak_T']:.0f} K)")
        fig.colorbar(im, ax=a, label="T (K)")
        a = ax[i, 2]
        a.imshow(np.abs(r["Ez"]).T, origin="lower", cmap="magma", extent=ext)
        a.set_title(f"|Ez| light field, hot: through {r['P_through']:.3f}, "
                    f"cross {r['P_cross']:.3f}")
        for a in ax[i, :3]:
            a.set_xlabel(f"x ({UM})")
            a.set_ylabel(f"y ({UM})")
        ax[i, 3].plot(runs[name]["history"], "o-", ms=3)
        ax[i, 3].set_title("Optimisation convergence")
        ax[i, 3].set_xlabel("Iteration")
        ax[i, 3].set_ylabel("Loss")
    fig.suptitle(f"Main trial {n}: baseline vs thermal-aware (fabricated designs on the hot chip)")
    fig.tight_layout()
    path = OUT_DIR / f"main_trial_{n}.png"
    fig.savefig(path, dpi=150)

    fig2, ax2 = plt.subplots(1, 4, figsize=(16, 4))
    metrics = [("peak_T", "Peak temperature (K)"), ("insertion_loss_db", "Insertion loss (dB)"),
               ("split_error_pct", "Split ratio error (%)"),
               ("compliance_pct", "Min-feature compliance (%)")]
    for a, (key, title) in zip(ax2, metrics):
        a.bar(names, [results[k]["fabricated"][key] for k in names],
              color=["tab:gray", "tab:orange"][:len(names)])
        a.set_title(title)
    fig2.suptitle(f"Main trial {n}: metrics (fabricated designs, hot chip)")
    fig2.tight_layout()
    path2 = OUT_DIR / f"main_trial_{n}_metrics.png"
    fig2.savefig(path2, dpi=150)
    print(f"\nSaved {path.name} and {path2.name} in {OUT_DIR}")
    return n


def main():
    t_start = time.time()
    room = Room(thermal_margin_cells=THERMAL_MARGIN_CELLS)
    print(f"Room: {room.nx} x {room.ny} cells of {room.dl * 1e9:.0f} nm "
          f"({room.nx * room.dl * 1e6:.2f} x {room.ny * room.dl * 1e6:.2f} {UM}); "
          f"design region {room.design_shape} cells; "
          f"filter min feature {room.min_feature * 1e9:.0f} nm")

    Q_hot = room.hotspot(xh=room.nx * room.dl / 2, yh=room.arm_center_y("lower"),
                         power_w=HOTSPOT_POWER_W, sigma=HOTSPOT_SIGMA)

    runs = {
        "Baseline": optimise(room, Q_hot, thermal=False,
                             label="Baseline (cold, heat-unaware)"),
        "Thermal-aware": optimise(room, Q_hot, thermal=True,
                                  label="Thermal-aware (hot chip + heater)"),
    }
    results = {
        "Baseline": evaluate(room, runs["Baseline"], Q_hot, use_heater=False),
        "Thermal-aware": evaluate(room, runs["Thermal-aware"], Q_hot, use_heater=True),
    }

    print_table(results)
    n = plot(room, results, runs)

    # Save archived bundle
    np.savez(OUT_DIR / f"main_trial_{n}_results.npz",
             **{f"{k}_{v}_density": results[k][v]["density"] for k in results
                for v in ("optimised", "fabricated")},
             thermal_heater_h=runs["Thermal-aware"]["h"])

    # Save the 3 .npy arrays directly for evaluate.py
    np.save(ROOT_DIR / "rho_baseline.npy", results["Baseline"]["fabricated"]["density"])
    np.save(ROOT_DIR / "rho_manufacturable.npy", results["Thermal-aware"]["fabricated"]["density"])
    np.save(ROOT_DIR / "rho_unconstrained.npy", results["Thermal-aware"]["optimised"]["density"])
    print("Saved rho_baseline.npy, rho_manufacturable.npy, and rho_unconstrained.npy")

    print(f"Total runtime {time.time() - t_start:.0f} s")
    plt.show()


if __name__ == "__main__":
    main()