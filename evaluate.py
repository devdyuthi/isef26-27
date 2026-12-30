import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import constants as const
from room import Room


PROJECT_DIR = Path(__file__).resolve().parent
METRICS = (
    "peak_T_K",
    "insertion_loss_dB",
    "split_error_pct",
    "compliance_pct",
)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Evaluate three frozen beam-splitter density arrays."
    )
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline density array")
    parser.add_argument(
        "--manufacturable", type=Path, required=True,
        help="Manufacturable design density array",
    )
    parser.add_argument(
        "--unconstrained", type=Path, required=True,
        help="Unconstrained design density array",
    )
    return parser.parse_args()


def generate_scenarios(room: Room, n_trials: int = 60, seed: int = 42):
    """Step 4: Fixed-seed randomized thermal hotspot & power scenarios."""
    if n_trials < 1:
        raise ValueError("n_trials must be at least 1")

    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = room.design_region
    dl = room.dl

    scenarios = []
    for i in range(n_trials):
        xh = rng.uniform(x0 * dl, x1 * dl)
        yh = rng.uniform(y0 * dl, y1 * dl)
        p_hotspot = rng.uniform(0.1e-3, 1.5e-3)
        voltage = rng.uniform(0.0, 5.0)
        scenarios.append({
            "trial": i,
            "xh": xh,
            "yh": yh,
            "p_hotspot_w": p_hotspot,
            "voltage": voltage,
        })
    return scenarios


def evaluate_architecture_worker(args):
    """Worker function executed in its own CPU process."""
    name, npy_path, scenarios = args

    room = Room(dl=const.DL)
    density = np.load(npy_path, allow_pickle=False)
    if density.shape != room.shape:
        raise ValueError(
            f"{npy_path}: expected density shape {room.shape}, got {density.shape}"
        )
    if not np.isfinite(density).all() or np.any((density < 0.0) | (density > 1.0)):
        raise ValueError(f"{npy_path}: density values must be finite and in [0, 1]")

    fab = room.fabrication_report(density)
    compliance_pct = fab["compliance_pct"]

    rows = []
    for sc in scenarios:
        Q_carrier = room.carrier_heat(density, voltage=sc["voltage"])
        Q_hotspot = room.hotspot(sc["xh"], sc["yh"], sc["p_hotspot_w"])
        Q_total = Q_carrier + Q_hotspot

        dT = np.asarray(room.heat.solve(density, Q_total))
        peak_T_K = const.T_AMB + float(np.max(dT))

        _, info = room.optics.simulate(density, delta_T_map=dT)
        p_through = float(np.asarray(info["P_through"]))
        p_cross = float(np.asarray(info["P_cross"]))
        p_out = p_through + p_cross
        if not np.isfinite(p_out) or p_out <= 0.0:
            raise ValueError(
                f"{name} trial {sc['trial']}: optical output power must be positive and finite"
            )

        insertion_loss_dB = -10.0 * np.log10(p_out)
        split_ratio = p_through / p_out
        split_error_pct = abs(split_ratio - 0.5) * 100.0

        rows.append({
            "architecture": name,
            "trial": sc["trial"],
            "peak_T_K": peak_T_K,
            "insertion_loss_dB": insertion_loss_dB,
            "split_error_pct": split_error_pct,
            "compliance_pct": compliance_pct,
        })

        if (sc["trial"] + 1) % 10 == 0 or sc["trial"] == 0:
            print(f"[{name}] trial {sc['trial'] + 1:2d}/{len(scenarios)} | "
                  f"T_peak={peak_T_K:.2f} K  IL={insertion_loss_dB:.3f} dB  "
                  f"split_err={split_error_pct:.2f}%", flush=True)

    return pd.DataFrame(rows)


def run_statistics(df: pd.DataFrame, metrics, alpha: float = 0.05):
    """Step 7: Summary stats (mean, SD, IQR) and paired two-tailed t-tests."""
    architectures = ("Baseline", "Manufacturable", "Unconstrained")
    required_columns = {"architecture", "trial", *metrics}
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(f"Results are missing columns: {sorted(missing_columns)}")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between 0 and 1")

    data = df[df["architecture"].isin(architectures)]
    if data["architecture"].nunique() != len(architectures):
        raise ValueError("Results must include Baseline, Manufacturable, and Unconstrained")
    if data.duplicated(["architecture", "trial"]).any():
        raise ValueError("Results contain duplicate architecture/trial rows")
    trial_sets = {
        arch: set(data.loc[data["architecture"] == arch, "trial"])
        for arch in architectures
    }
    if not trial_sets["Baseline"] or any(
        trial_sets[arch] != trial_sets["Baseline"] for arch in architectures[1:]
    ):
        raise ValueError("Each architecture must have results for the same non-empty trials")
    metric_values = data[list(metrics)].to_numpy(dtype=float)
    if not np.isfinite(metric_values).all():
        raise ValueError("Metric results must contain only finite values")

    print(f"\n=== DISTRIBUTION SUMMARY (N = {len(trial_sets['Baseline'])}) ===")
    for m in metrics:
        print(f"\nMetric: {m}")
        for arch in architectures:
            grp = data[data["architecture"] == arch]
            vals = grp[m].values
            q75, q25 = np.percentile(vals, [75, 25])
            iqr = q75 - q25
            print(f"  {arch:16s} | mean={vals.mean():.4f}  sd={vals.std(ddof=1):.4f}  IQR={iqr:.4f}")

    print(f"\n=== PAIRED TWO-TAILED T-TESTS (alpha = {alpha}) ===")
    pairs = [
        ("Manufacturable", "Baseline"),
        ("Manufacturable", "Unconstrained"),
        ("Unconstrained", "Baseline"),
    ]
    for a, b in pairs:
        da = data[data["architecture"] == a].set_index("trial").sort_index()
        db = data[data["architecture"] == b].set_index("trial").sort_index()
        print(f"\n{a} vs. {b}:")
        for m in metrics:
            diff = da[m].values - db[m].values
            if np.allclose(diff, diff[0], rtol=1e-12, atol=1e-12):
                print(f"  {m:18s} | constant difference ({diff.mean():+.4f}) [N/A]")
                continue
            t_stat, p_val = stats.ttest_rel(da[m].values, db[m].values)
            sig = "SIGNIFICANT" if p_val < alpha else "not significant"
            print(f"  {m:18s} | t={t_stat:+.3f}  p={p_val:.3e}  [{sig}]")


if __name__ == "__main__":
    args = parse_arguments()
    tasks = [
        ("Baseline", args.baseline.expanduser().resolve()),
        ("Manufacturable", args.manufacturable.expanduser().resolve()),
        ("Unconstrained", args.unconstrained.expanduser().resolve()),
    ]
    missing_files = [str(path) for _, path in tasks if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Frozen architecture density arrays are required. Missing: "
            + ", ".join(missing_files)
        )

    base_room = Room(dl=const.DL)
    scenarios = generate_scenarios(base_room, n_trials=60, seed=42)
    tasks = [(name, path, scenarios) for name, path in tasks]

    print("Launching 3 parallel worker processes...")
    with ProcessPoolExecutor(max_workers=3) as executor:
        dfs = list(executor.map(evaluate_architecture_worker, tasks))

    results = pd.concat(dfs, ignore_index=True)
    results_path = PROJECT_DIR / "trials_n60_results.csv"
    results.to_csv(results_path, index=False)
    print(f"\nSaved trial results to {results_path}")
    run_statistics(results, METRICS)