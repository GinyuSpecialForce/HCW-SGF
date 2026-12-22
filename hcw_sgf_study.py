#!/usr/bin/env python3
"""Reproducible HCW relative-orbit SGF safety-filter study.

The study simulates a deputy spacecraft relative to a chief spacecraft on a
circular Earth orbit. An energy-based second-order gradient controller
supplies a nominal acceleration command. A minimum-change quadratic program
modifies that command only as much as needed to satisfy relative-degree-two
barrier inequalities for a radial corridor and a spherical keep-out zone.

This is an idealized HCW model. It omits orbital perturbations, actuator lag,
attitude dynamics, navigation error, and external disturbances. The control
input is acceleration in the deputy's local-vertical/local-horizontal frame.

Dependencies: numpy, scipy, matplotlib.
Run from this directory, for example:
  python hcw_sgf_study.py --outdir results_energy
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Earth and reference-orbit parameters (SI units).
MU_EARTH = 3.986004418e14       # m^3/s^2
R_EARTH = 6_378_137.0           # m, equatorial reference radius
ORBIT_ALTITUDE = 550_000.0      # m
A_CHIEF = R_EARTH + ORBIT_ALTITUDE
N_MEAN = math.sqrt(MU_EARTH / A_CHIEF**3)  # rad/s
ORBIT_PERIOD = 2.0 * math.pi / N_MEAN

# Deputy initial and desired relative states in the rotating Hill frame.
Q_INITIAL = np.array([20.0, -120.0, 5.0])   # m: radial, along-track, cross-track
V_INITIAL = np.zeros(3)                    # m/s
Q_DESIRED = np.array([20.0, 120.0, 5.0])    # m
V_DESIRED = np.zeros(3)                    # m/s

# Safe set: radial corridor and spherical keep-out around the chief.
X_MIN = -32.0  # m
X_MAX = 32.0   # m
D_MIN = 30.0   # m

# Energy-based second-order gradient controller parameters.
# f(q) = 0.5 * K_P * ||q-Q_DESIRED||^2 is the formation-tracking potential.
# DAMPING_K is the viscous damping coefficient in u_nom = -F(q,v)-grad(f)-DAMPING_K*v.
K_P = 1.0e-6     # s^-2, positive-definite isotropic objective Hessian
DAMPING_K = 2.0e-3     # s^-1, damping coefficient

# Exponential high-order barrier parameters, lambda_1=lambda_2.
LAMBDA_1 = 3.0e-3  # s^-1
LAMBDA_2 = 3.0e-3  # s^-1
KAPPA_1 = LAMBDA_1 + LAMBDA_2
KAPPA_0 = LAMBDA_1 * LAMBDA_2

# An engineering reference bound for interpreting the computed commands.
# It is checked after the run, not imposed as a hard QP constraint.
ACCELERATION_CAP = 5.0e-4  # m/s^2


def hcw_drift(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Uncontrolled HCW acceleration F(q,v), with q=(x,y,z)."""
    x, _y, z = q
    vx, vy, _vz = v
    n = N_MEAN
    return np.array([
        3.0 * n * n * x + 2.0 * n * vy,
        -2.0 * n * vx,
        -n * n * z,
    ])


def tracking_potential(q: np.ndarray) -> float:
    """Formation objective f(q)=0.5*K_P*||q-Q_DESIRED||^2 (per unit mass)."""
    error = q - Q_DESIRED
    return 0.5 * K_P * float(error @ error)


def tracking_potential_gradient(q: np.ndarray) -> np.ndarray:
    """Gradient of the quadratic formation objective."""
    return K_P * (q - Q_DESIRED)


def total_energy(q: np.ndarray, v: np.ndarray) -> float:
    """Energy per unit mass: kinetic energy plus the formation objective."""
    return 0.5 * float(v @ v) + tracking_potential(q)


def nominal_acceleration(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Model-compensated second-order gradient controller.

    The HCW dynamics are q_ddot = F(q,v) + u_T. The nominal thrust command
    cancels the known HCW drift and applies -grad(f)-DAMPING_K*v. Hence the nominal
    closed loop is q_ddot = -grad(f)-DAMPING_K*v and E_dot = -DAMPING_K*||v||^2 <= 0.
    """
    return -hcw_drift(q, v) - tracking_potential_gradient(q) - DAMPING_K * v


def barrier_inequalities(q: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Return A,b for A u <= b and the g, gdot values for three constraints.

    Sign convention: safe states satisfy g_i(q) <= 0.
    Constraints are upper radial, lower radial, and keep-out sphere.
    The relative-degree-two condition is
       gddot_i + kappa_1*gdot_i + kappa_0*g_i <= 0.
    """
    F = hcw_drift(q, v)
    ex = np.array([1.0, 0.0, 0.0])

    g_upper = q[0] - X_MAX
    g_lower = X_MIN - q[0]
    g_collision = D_MIN**2 - float(q @ q)

    gdot_upper = v[0]
    gdot_lower = -v[0]
    gdot_collision = -2.0 * float(q @ v)

    # General formula: grad(g)^T u <= -v^T Hess(g) v
    #   - grad(g)^T F - kappa_1 grad(g)^T v - kappa_0 g.
    # Upper/lower radial constraints have zero Hessian.
    A = np.vstack([
        ex,
        -ex,
        -2.0 * q,
    ])
    b = np.array([
        -F[0] - KAPPA_1 * gdot_upper - KAPPA_0 * g_upper,
        F[0] - KAPPA_1 * gdot_lower - KAPPA_0 * g_lower,
        2.0 * float(v @ v) + 2.0 * float(q @ F)
        + 2.0 * KAPPA_1 * float(q @ v)
        + KAPPA_0 * (float(q @ q) - D_MIN**2),
    ])
    names = ["upper_radial", "lower_radial", "keep_out"]
    g = np.array([g_upper, g_lower, g_collision], dtype=float)
    gdot = np.array([gdot_upper, gdot_lower, gdot_collision], dtype=float)
    return A, b, names, g, gdot


def project_qp_active_set(u_nom: np.ndarray, A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, tuple[int, ...], float]:
    """Project u_nom onto {u: A u <= b} by enumerating independent active sets.

    The objective is 0.5*||u-u_nom||^2. In three input dimensions, an
    optimizer of this strictly convex projection problem has a representation
    with at most three linearly independent active inequalities.
    """
    # Normalize each inequality by a positive row norm. This improves numerical
    # conditioning without changing the feasible set or the optimizer.
    row_norms = np.linalg.norm(A, axis=1)
    if np.any(row_norms <= 1e-12):
        raise RuntimeError("A barrier gradient is too small for this formulation.")
    An = A / row_norms[:, None]
    bn = b / row_norms
    m, dimension = An.shape
    best: tuple[float, np.ndarray, tuple[int, ...], float] | None = None
    feas_tol = 2e-9
    dual_tol = 2e-9

    for size in range(0, min(dimension, m) + 1):
        for active in itertools.combinations(range(m), size):
            if size == 0:
                u = u_nom.copy()
                multipliers = np.empty(0)
            else:
                AI = An[list(active), :]
                gram = AI @ AI.T
                try:
                    multipliers = np.linalg.solve(gram, AI @ u_nom - bn[list(active)])
                except np.linalg.LinAlgError:
                    continue
                if np.min(multipliers) < -dual_tol:
                    continue
                u = u_nom - AI.T @ multipliers
            slack = bn - An @ u
            if not np.all(np.isfinite(u)) or np.min(slack) < -feas_tol:
                continue
            objective = 0.5 * float((u - u_nom) @ (u - u_nom))
            if best is None or objective < best[0]:
                best = (objective, u, tuple(active), float(np.min(slack)))

    if best is None:
        raise RuntimeError("The barrier QP is infeasible at this state.")
    return best[1], best[2], best[3]


def safety_filter(q: np.ndarray, v: np.ndarray):
    u_nom = nominal_acceleration(q, v)
    A, b, names, g, gdot = barrier_inequalities(q, v)
    u, active, min_normalized_slack = project_qp_active_set(u_nom, A, b)
    return u, u_nom, A, b, names, g, gdot, active, min_normalized_slack


def rhs_safe(_t: float, state: np.ndarray) -> np.ndarray:
    q, v = state[:3], state[3:]
    u, *_ = safety_filter(q, v)
    return np.concatenate([v, hcw_drift(q, v) + u])


def rhs_nominal(_t: float, state: np.ndarray) -> np.ndarray:
    q, v = state[:3], state[3:]
    u = nominal_acceleration(q, v)
    return np.concatenate([v, hcw_drift(q, v) + u])


def solve_qp_slsqp(u_nom: np.ndarray, A: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, bool, str]:
    """Independent numerical solution of the same three-dimensional QP."""
    res = minimize(
        fun=lambda u: 0.5 * float((u-u_nom) @ (u-u_nom)),
        x0=u_nom.copy(),
        jac=lambda u: u-u_nom,
        method="SLSQP",
        constraints=[{"type": "ineq", "fun": lambda u: b-A@u,
                      "jac": lambda u: -A}],
        options={"ftol": 1e-12, "maxiter": 500, "disp": False},
    )
    return np.asarray(res.x, dtype=float), bool(res.success), str(res.message)


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(outdir: Path) -> dict:
    outdir.mkdir(parents=True, exist_ok=True)
    t0, tf = 0.0, 12000.0
    t_eval = np.linspace(t0, tf, 1201)
    initial = np.concatenate([Q_INITIAL, V_INITIAL])

    safe_sol = solve_ivp(
        rhs_safe, (t0, tf), initial, method="RK45", t_eval=t_eval,
        rtol=2e-9, atol=1e-10, max_step=10.0,
    )
    nominal_sol = solve_ivp(
        rhs_nominal, (t0, tf), initial, method="RK45", t_eval=t_eval,
        rtol=2e-9, atol=1e-10, max_step=10.0,
    )
    if not safe_sol.success or not nominal_sol.success:
        raise RuntimeError(f"Integration failed: {safe_sol.message}; {nominal_sol.message}")

    safe_states = safe_sol.y.T
    nominal_states = nominal_sol.y.T
    records: list[dict] = []
    active_counts = {"none": 0, "upper_radial": 0, "lower_radial": 0,
                     "keep_out": 0, "upper_radial+keep_out": 0,
                     "lower_radial+keep_out": 0, "upper+lower (forbidden)": 0,
                     "other": 0}
    barrier_residuals = []
    commands = []
    nominal_commands = []
    normalized_slacks = []
    max_qp_feasibility_violation = 0.0

    for t, state in zip(safe_sol.t, safe_states):
        q, v = state[:3], state[3:]
        u, unom, A, b, names, g, gdot, active, _ = safety_filter(q, v)
        raw_residual = A @ u - b             # <= 0 is feasible
        row_norms = np.linalg.norm(A, axis=1)
        normalized_residual = raw_residual / row_norms
        barrier_residuals.append(raw_residual)
        normalized_slacks.append(-normalized_residual)
        commands.append(u)
        nominal_commands.append(unom)
        max_qp_feasibility_violation = max(max_qp_feasibility_violation,
                                           float(max(0.0, np.max(raw_residual))))
        active_by_tolerance = tuple(names[i] for i, value in enumerate(normalized_residual)
                                    if abs(value) <= 2e-7)
        if not active_by_tolerance:
            pattern = "none"
        elif len(active_by_tolerance) == 1:
            pattern = active_by_tolerance[0]
        elif len(active_by_tolerance) == 2 and "upper_radial" in active_by_tolerance and "keep_out" in active_by_tolerance:
            pattern = "upper_radial+keep_out"
        elif len(active_by_tolerance) == 2 and "lower_radial" in active_by_tolerance and "keep_out" in active_by_tolerance:
            pattern = "lower_radial+keep_out"
        elif "upper_radial" in active_by_tolerance and "lower_radial" in active_by_tolerance:
            pattern = "upper+lower (forbidden)"
        else:
            pattern = "other"
        active_counts[pattern] += 1
        psi1 = -gdot - LAMBDA_1 * g
        dist = float(np.linalg.norm(q))
        records.append({
            "time_s": float(t), "x_radial_m": float(q[0]),
            "y_along_track_m": float(q[1]), "z_cross_track_m": float(q[2]),
            "vx_mps": float(v[0]), "vy_mps": float(v[1]), "vz_mps": float(v[2]),
            "u_nom_x_mps2": float(unom[0]), "u_nom_y_mps2": float(unom[1]),
            "u_nom_z_mps2": float(unom[2]), "u_x_mps2": float(u[0]),
            "u_y_mps2": float(u[1]), "u_z_mps2": float(u[2]),
            "u_norm_mps2": float(np.linalg.norm(u)),
            "filtered_tracking_energy_J_per_kg": float(total_energy(q, v)),
            "correction_power_W_per_kg": float(v @ (u-unom)),
            "distance_to_chief_m": dist,
            "g_upper_m": float(g[0]), "g_lower_m": float(g[1]),
            "g_keep_out_m2": float(g[2]),
            "psi1_upper": float(psi1[0]), "psi1_lower": float(psi1[1]),
            "psi1_keep_out": float(psi1[2]),
            "residual_upper_mps2": float(normalized_residual[0]),
            "residual_lower_mps2": float(normalized_residual[1]),
            "residual_keep_out_mps2": float(normalized_residual[2]),
            "active_pattern": pattern,
        })

    write_csv(outdir / "hcw_trajectory.csv", records)
    write_csv(outdir / "hcw_active_set_counts.csv", [
        {"pattern": key, "sample_count": value} for key, value in active_counts.items()
    ])

    # Unfiltered nominal path: same HCW model and energy-based second-order
    # gradient controller, without the minimum-correction safety filter.
    nominal_rows = []
    for t, state in zip(nominal_sol.t, nominal_states):
        q, v = state[:3], state[3:]
        nominal_rows.append({"time_s": float(t), "x_radial_m": float(q[0]),
                             "y_along_track_m": float(q[1]), "z_cross_track_m": float(q[2]),
                             "vx_mps": float(v[0]), "vy_mps": float(v[1]), "vz_mps": float(v[2]),
                             "energy_J_per_kg": float(total_energy(q, v)),
                             "distance_to_chief_m": float(np.linalg.norm(q))})
    write_csv(outdir / "hcw_nominal_trajectory.csv", nominal_rows)

    # Pointwise comparison of the active-set solution and an independent SLSQP
    # solution at 100 evenly spaced safe-trajectory samples.
    compare_indices = np.linspace(0, len(safe_sol.t)-1, 100, dtype=int)
    comparison = []
    errors, objective_gaps = [], []
    slsqp_failures = 0
    for idx in compare_indices:
        state = safe_states[idx]
        q, v = state[:3], state[3:]
        unom = nominal_acceleration(q, v)
        A, b, names, _g, _gd = barrier_inequalities(q, v)
        custom, _active, _slack = project_qp_active_set(unom, A, b)
        t_start = time.perf_counter()
        reference, success, message = solve_qp_slsqp(unom, A, b)
        elapsed_ms = 1000.0 * (time.perf_counter() - t_start)
        if not success:
            slsqp_failures += 1
        error = float(np.linalg.norm(custom-reference))
        obj_custom = 0.5 * float((custom-unom) @ (custom-unom))
        obj_reference = 0.5 * float((reference-unom) @ (reference-unom))
        gap = abs(obj_custom-obj_reference)
        errors.append(error); objective_gaps.append(gap)
        comparison.append({
            "sample_index": int(idx), "time_s": float(safe_sol.t[idx]),
            "custom_ux": float(custom[0]), "custom_uy": float(custom[1]),
            "custom_uz": float(custom[2]), "slsqp_ux": float(reference[0]),
            "slsqp_uy": float(reference[1]), "slsqp_uz": float(reference[2]),
            "solution_difference_norm": error, "objective_gap": gap,
            "slsqp_success": success, "slsqp_message": message,
            "minimum_barrier_slack_normalized": float(np.min((b-A@custom)/np.linalg.norm(A,axis=1))),
        })
    write_csv(outdir / "hcw_qp_validation.csv", comparison)

    q_safe = safe_states[:, :3]
    v_safe = safe_states[:, 3:]
    q_nom = nominal_states[:, :3]
    distances_safe = np.linalg.norm(q_safe, axis=1)
    distances_nom = np.linalg.norm(q_nom, axis=1)
    us = np.asarray(commands)
    unoms = np.asarray(nominal_commands)
    residuals = np.asarray(barrier_residuals)
    norm_slacks = np.asarray(normalized_slacks)

    psi1_initial = []
    A0, b0, _names, g0, gdot0 = barrier_inequalities(Q_INITIAL, V_INITIAL)
    psi1_initial = -gdot0 - LAMBDA_1*g0
    if np.min(psi1_initial) < -1e-10:
        raise AssertionError("Initial high-order barrier state is not in the required psi_1 set.")
    if distances_safe.min() < D_MIN - 1e-5:
        raise AssertionError("Safety-filtered trajectory entered the keep-out sphere.")
    if np.max(q_safe[:,0]) > X_MAX + 1e-5 or np.min(q_safe[:,0]) < X_MIN - 1e-5:
        raise AssertionError("Safety-filtered trajectory left the radial corridor.")
    if np.max(residuals) > 2e-8:
        raise AssertionError("A sampled high-order barrier inequality was violated.")
    if active_counts["upper+lower (forbidden)"] != 0:
        raise AssertionError("Upper and lower radial barrier residuals were both classified as binding.")

    max_control = float(np.max(np.linalg.norm(us, axis=1)))
    energy_safe = np.array([total_energy(q, v) for q, v in zip(q_safe, v_safe)])
    energy_nom = np.array([total_energy(q, v) for q, v in zip(q_nom, nominal_states[:, 3:])])
    correction_power = np.einsum("ij,ij->i", v_safe, us-unoms)
    energy_dot_nominal_theory = -DAMPING_K * np.einsum("ij,ij->i", nominal_states[:, 3:], nominal_states[:, 3:])
    energy_dot_filtered_theory = -DAMPING_K * np.einsum("ij,ij->i", v_safe, v_safe) + correction_power
    final_position_error = float(np.linalg.norm(q_safe[-1]-Q_DESIRED))
    final_velocity_error = float(np.linalg.norm(v_safe[-1]-V_DESIRED))
    nominal_final_position_error = float(np.linalg.norm(q_nom[-1]-Q_DESIRED))
    nominal_final_velocity_error = float(np.linalg.norm(nominal_states[-1, 3:]-V_DESIRED))
    safe_min_clearance = float(distances_safe.min()-D_MIN)
    nominal_min_clearance = float(distances_nom.min()-D_MIN)

    # The unfiltered nominal trajectory should violate the keep-out distance.
    if nominal_min_clearance >= 0:
        raise AssertionError("Chosen nominal maneuver did not create the intended collision conflict.")

    write_csv(outdir / "hcw_energy_history.csv", [
        {"time_s": float(t), "nominal_energy_J_per_kg": float(en),
         "filtered_energy_J_per_kg": float(es),
         "nominal_energy_rate_W_per_kg": float(edn),
         "filtered_energy_rate_W_per_kg": float(eds),
         "correction_power_W_per_kg": float(cp)}
        for t, en, es, edn, eds, cp in zip(
            safe_sol.t, energy_nom, energy_safe, energy_dot_nominal_theory,
            energy_dot_filtered_theory, correction_power)
    ])

    summary = {
        "model": "3D Hill-Clohessy-Wiltshire relative motion about a circular chief orbit",
        "reference_orbit_altitude_m": ORBIT_ALTITUDE,
        "reference_orbit_radius_m": A_CHIEF,
        "mean_motion_rad_per_s": N_MEAN,
        "reference_orbit_period_s": ORBIT_PERIOD,
        "reference_orbit_period_min": ORBIT_PERIOD/60.0,
        "initial_relative_position_m": Q_INITIAL.tolist(),
        "desired_relative_position_m": Q_DESIRED.tolist(),
        "initial_relative_velocity_mps": V_INITIAL.tolist(),
        "desired_relative_velocity_mps": V_DESIRED.tolist(),
        "radial_corridor_m": [X_MIN, X_MAX],
        "keep_out_radius_m": D_MIN,
        "nominal_controller": "u_T = -F(q,v) - grad(f(q)) - k*v",
        "tracking_objective": "f(q)=0.5*K_P*||q-Q_DESIRED||^2",
        "energy_function": "E(q,v)=0.5*||v||^2+f(q)",
        "nominal_energy_derivative": "Edot=-k*||v||^2 <= 0",
        "filter_energy_derivative": "Edot=-k*||v||^2+v^T*(u_filtered-u_nominal)",
        "energy_gradient_parameters": {"K_P_per_s2": K_P, "k_damping_per_s": DAMPING_K},
        "hocbf_lambdas_per_s": [LAMBDA_1, LAMBDA_2],
        "hocbf_kappa1_per_s": KAPPA_1,
        "hocbf_kappa0_per_s2": KAPPA_0,
        "assumed_available_acceleration_mps2_for_postcheck": ACCELERATION_CAP,
        "computed_max_control_norm_mps2": max_control,
        "initial_nominal_energy_J_per_kg": float(energy_nom[0]),
        "final_nominal_energy_J_per_kg": float(energy_nom[-1]),
        "nominal_energy_max_step_increase_J_per_kg": float(np.max(np.diff(energy_nom))),
        "nominal_energy_derivative_identity_max_abs_error": float(np.max(np.abs(np.gradient(energy_nom, safe_sol.t) - energy_dot_nominal_theory))),
        "initial_filtered_energy_J_per_kg": float(energy_safe[0]),
        "final_filtered_energy_J_per_kg": float(energy_safe[-1]),
        "filtered_energy_max_step_increase_J_per_kg": float(np.max(np.diff(energy_safe))),
        "filtered_energy_derivative_max": float(np.max(energy_dot_filtered_theory)),
        "filtered_correction_power_max_W_per_kg": float(np.max(correction_power)),
        "filtered_correction_power_min_W_per_kg": float(np.min(correction_power)),
        "filtered_energy_increases_are_not_claimed_to_be_monotone": True,
        "control_within_postchecked_acceleration_cap": bool(max_control <= ACCELERATION_CAP),
        "integration_interval_s": [t0, tf],
        "output_samples": int(len(safe_sol.t)),
        "rtol": 2e-9,
        "atol": 1e-10,
        "max_step_s": 10.0,
        "safe_min_distance_to_chief_m": float(distances_safe.min()),
        "safe_min_clearance_m": safe_min_clearance,
        "nominal_min_distance_to_chief_m": float(distances_nom.min()),
        "nominal_min_clearance_m": nominal_min_clearance,
        "safe_max_radial_displacement_m": float(np.max(q_safe[:,0])),
        "safe_min_radial_displacement_m": float(np.min(q_safe[:,0])),
        "final_position_error_m": final_position_error,
        "final_velocity_error_mps": final_velocity_error,
        "nominal_final_position_error_m": nominal_final_position_error,
        "nominal_final_velocity_error_mps": nominal_final_velocity_error,
        "max_positive_raw_barrier_residual": float(max(0.0, np.max(residuals))),
        "max_positive_normalized_barrier_residual_mps2": float(max(0.0, -np.min(norm_slacks))),
        "minimum_initial_recursive_barrier_value": float(np.min(psi1_initial)),
        "maximum_qp_feasibility_violation_raw": max_qp_feasibility_violation,
        "qp_validation_samples": int(len(comparison)),
        "qp_max_control_difference_vs_slsqp": float(max(errors)),
        "qp_median_control_difference_vs_slsqp": float(np.median(errors)),
        "qp_max_absolute_objective_gap": float(max(objective_gaps)),
        "slsqp_failure_count": slsqp_failures,
        "active_set_sample_counts": active_counts,
        "integration_success": bool(safe_sol.success and nominal_sol.success),
        "python_version": __import__("sys").version.split()[0],
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }
    (outdir / "hcw_study_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    make_figures(outdir, safe_sol.t, q_safe, q_nom, distances_safe, distances_nom,
                 us, unoms, norm_slacks, energy_safe, energy_nom,
                 correction_power, energy_dot_nominal_theory, energy_dot_filtered_theory)
    print(json.dumps(summary, indent=2))
    return summary


def make_figures(outdir: Path, t: np.ndarray, q_safe: np.ndarray, q_nom: np.ndarray,
                 d_safe: np.ndarray, d_nom: np.ndarray, u_safe: np.ndarray,
                 u_nom: np.ndarray, normalized_slacks: np.ndarray,
                 energy_safe: np.ndarray, energy_nom: np.ndarray,
                 correction_power: np.ndarray, energy_dot_nominal: np.ndarray,
                 energy_dot_filtered: np.ndarray) -> None:
    # Reader-friendly in-plane projection (radial displacement vs along-track).
    # The deputy's cross-track coordinate remains close to 5 m in this run.
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    circle = plt.Circle((0.0, 0.0), D_MIN, fill=False, linestyle=":", linewidth=2.0,
                        label=f"Chief keep-out boundary ({D_MIN:.0f} m)")
    ax.add_patch(circle)
    ax.plot(q_nom[:,1], q_nom[:,0], "--", linewidth=1.7,
            label="Nominal tracking (unsafe)")
    ax.plot(q_safe[:,1], q_safe[:,0], linewidth=2.2,
            label="Safety-filtered HCW path")
    ax.scatter([Q_INITIAL[1]], [Q_INITIAL[0]], marker="o", s=48, label="Initial position")
    ax.scatter([Q_DESIRED[1]], [Q_DESIRED[0]], marker="*", s=95, label="Desired position")
    ax.scatter([0], [0], marker="x", s=60, label="Chief spacecraft")
    ax.axhline(X_MAX, linestyle="-.", linewidth=1.1, label="Radial corridor limits")
    ax.axhline(X_MIN, linestyle="-.", linewidth=1.1)
    ax.set_xlabel("Along-track displacement y (m)")
    ax.set_ylabel("Radial displacement x (m)")
    ax.set_xlim(-140, 140)
    ax.set_ylim(-42, 42)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.suptitle("Deputy maneuver in the Hill-frame orbital plane", y=0.99)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.92),
               ncol=4, fontsize=7, frameon=True)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(outdir / "hcw_trajectory.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 3D relative trajectory with the chief-centered keep-out sphere.
    fig = plt.figure(figsize=(8.4, 6.3))
    ax = fig.add_subplot(111, projection="3d")
    uu = np.linspace(0, 2*np.pi, 60)
    vv = np.linspace(0, np.pi, 30)
    xs = D_MIN*np.outer(np.cos(uu), np.sin(vv))
    ys = D_MIN*np.outer(np.sin(uu), np.sin(vv))
    zs = D_MIN*np.outer(np.ones_like(uu), np.cos(vv))
    ax.plot_surface(xs, ys, zs, alpha=0.18, linewidth=0)
    ax.plot(q_nom[:,0], q_nom[:,1], q_nom[:,2], "--", linewidth=1.5, label="Nominal tracking (unsafe)")
    ax.plot(q_safe[:,0], q_safe[:,1], q_safe[:,2], linewidth=2.2, label="Safety-filtered HCW path")
    ax.scatter([0], [0], [0], marker="x", s=65, label="Chief spacecraft")
    ax.scatter(*Q_INITIAL, marker="o", s=45, label="Initial deputy position")
    ax.scatter(*Q_DESIRED, marker="*", s=90, label="Desired formation point")
    ax.set_xlabel("Radial x (m)")
    ax.set_ylabel("Along-track y (m)")
    ax.set_zlabel("Cross-track z (m)")
    ax.set_title("Deputy relative motion in the Hill frame")
    ax.legend(loc="best", fontsize=8)
    ax.set_box_aspect((1, 2, 0.7))
    fig.tight_layout()
    fig.savefig(outdir / "hcw_trajectory_3d.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    ax.plot(t/60, d_nom, "--", linewidth=1.7, label="Nominal controller")
    ax.plot(t/60, d_safe, linewidth=2.0, label="Safety-filtered controller")
    ax.axhline(D_MIN, linestyle=":", linewidth=1.8, label=f"Keep-out radius ({D_MIN:.0f} m)")
    ax.set_xlabel("Elapsed time (minutes)")
    ax.set_ylabel("Distance from chief (m)")
    ax.set_title("Collision-avoidance effect of the safety filter")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "hcw_clearance.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    for j, label in enumerate(("Radial", "Along-track", "Cross-track")):
        ax.plot(t/60, u_nom[:,j]*1e3, linestyle="--", linewidth=1.1, label=f"Nominal {label.lower()}")
        ax.plot(t/60, u_safe[:,j]*1e3, linewidth=1.5, label=f"Filtered {label.lower()}")
    ax.axhline(ACCELERATION_CAP*1e3, linestyle=":", linewidth=1.2)
    ax.axhline(-ACCELERATION_CAP*1e3, linestyle=":", linewidth=1.2)
    ax.set_xlabel("Elapsed time (minutes)")
    ax.set_ylabel("Acceleration command (mm/s$^2$)")
    ax.set_title("Nominal and safety-filtered acceleration commands")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(outdir / "hcw_control_commands.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    labels = ["Upper radial", "Lower radial", "Keep-out sphere"]
    for j, label in enumerate(labels):
        ax.plot(t/60, normalized_slacks[:,j], linewidth=1.6, label=label)
    ax.axhline(0.0, color="black", linewidth=1.0)
    ax.set_xlabel("Elapsed time (minutes)")
    ax.set_ylabel("Normalized barrier slack (m/s$^2$)")
    ax.set_title("High-order barrier constraints along the filtered trajectory")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "hcw_barrier_slacks.png", dpi=220)
    plt.close(fig)

    # Energy comparison: the nominal energy is analytically nonincreasing;
    # the safety correction contributes the additional v^T delta-u term.
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.plot(t/60, energy_nom, linestyle="--", linewidth=1.8,
            label="Nominal controller energy")
    ax.plot(t/60, energy_safe, linewidth=2.0,
            label="Safety-filtered energy")
    ax.set_xlabel("Elapsed time (minutes)")
    ax.set_ylabel("Tracking energy per unit mass (J/kg)")
    ax.set_title("Tracking energy along nominal and safety-filtered HCW trajectories")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "hcw_energy.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    ax.plot(t/60, energy_dot_nominal, linestyle="--", linewidth=1.7,
            label=r"Nominal $-k\|v\|^2$")
    ax.plot(t/60, energy_dot_filtered, linewidth=1.8,
            label=r"Filtered $-k\|v\|^2+v^T\delta u$")
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("Elapsed time (minutes)")
    ax.set_ylabel("Energy rate (W/kg)")
    ax.set_title("Energy-rate identity and the effect of safety corrections")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "hcw_energy_rate.png", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default=Path("hcw_results"))
    args = parser.parse_args()
    run(args.outdir)


if __name__ == "__main__":
    main()
