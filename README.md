# KF Implementation for Drone

[![CI](https://github.com/hunkarsuci/KF_Implementation_for_Drone/actions/workflows/ci.yml/badge.svg)](https://github.com/hunkarsuci/KF_Implementation_for_Drone/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![NumPy 1.26+](https://img.shields.io/badge/NumPy-1.26%2B-013243.svg?logo=numpy&logoColor=white)](https://numpy.org/)
[![SciPy 1.11+](https://img.shields.io/badge/SciPy-1.11%2B-8CAAE6.svg?logo=scipy&logoColor=white)](https://scipy.org/)
[![Lint and format: Ruff](https://img.shields.io/badge/lint%20%26%20format-Ruff-d7ff64.svg)](https://github.com/astral-sh/ruff)

Error-State Kalman Filter (ESKF) for 3D drone state estimation, following
Joan Solà's [tutorial](https://arxiv.org/abs/1711.02508). Estimates position,
velocity, attitude, gyroscope bias, and accelerometer bias from IMU, GPS, and
barometer measurements.

## Why this project exists

This is a learning project. I wrote it to understand how an ESKF works
by implementing one from the equations in Solà (2017) and seeing where the
implementation diverges from the textbook case. All validation uses synthetic
measurements; no flight data is involved.

## Scope

Implemented and tested:

- 15-dimensional error state with position, velocity, quaternion attitude, and two bias vectors in the nominal state
- IMU prediction with debiased gyroscope and accelerometer readings
- GPS position + velocity update (6-DOF measurement)
- Barometric altitude update (1-DOF measurement)
- Joseph-form covariance update with symmetry enforcement
- Error-reset Jacobian after quaternion injection
- Quaternion attitude representation (Hamilton convention, `[w, x, y, z]`)
- Parametric figure-8 trajectory with synthetic sensor data

Not yet implemented:

- Magnetometer update (heading)
- Outlier rejection / measurement gating
- NaN or infinite-value guards on incoming measurements
- Asynchronous arrival and latency handling beyond fixed-rate simulated sensors
- Sensor calibration states
- NEES/NIS consistency checks (requires validated covariance propagation)

## Reproducible results

Run the deterministic evaluation to produce metrics for your environment:

```bash
python examples/evaluate_filter.py --duration 30 --seed 42
```

Results are printed to stdout. Use `--output` to save a JSON file.

Run the deterministic seed comparison with:

```bash
python examples/evaluate_seeds.py --output results.json
```

Measured locally with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0, using
the default 30 s figure-8, dt=0.01 s and final 20% evaluation window.
The historical baseline is commit `86982908`. The updated synthetic
angular-rate calculation uses the shortest relative quaternion rotation.
No filter or noise parameter changes were made for this historical comparison. A subsequent evaluation timestamp fix changes current CLI results separately.

| 3D RMSE (mean over seeds 0–9) | Historical | Quaternion fix | Current (also timestamp fix) |
| --- | ---: | ---: | ---: |
| Position (m) | 0.11991 | 0.11927 | 0.11895 |
| Velocity (m/s) | 0.10389 | 0.08817 | 0.09090 |
| Attitude (deg) | 7.78256 | 1.41910 | 1.29962 |
| Gyro bias (rad/s) | 0.00340 | 0.00313 | 0.00314 |
| Accelerometer bias (m/s²) | 0.02517 | 0.01457 | 0.02606 |

Seed 42: attitude RMSE 7.81° → 1.93°, peak synthetic angular rate 313.12 → 2.23 rad/s. With the quaternion fix alone, gyro bias RMSE increased from 0.00202 to 0.00383 rad/s for this seed. After the separate timestamp correction, seed 42 attitude RMSE is 1.53°, gyro bias RMSE is 0.00378 rad/s and accelerometer bias RMSE is 0.03388 m/s². Some individual position or bias metrics also worsened. These finite scenarios do not establish statistical or flight performance guarantees.

All results are produced with **synthetic measurements only**. No flight
data is used and no flight-test claims are made.

## State and sensor model

| State | Dim | Description |
|-------|-----|-------------|
| Position | 3 | World-frame NED (m) |
| Velocity | 3 | World-frame NED (m/s) |
| Attitude | 4 | Unit quaternion (body → world) |
| Gyro bias | 3 | rad/s |
| Accel bias | 3 | m/s² |

The nominal state (16 stored scalar components, with a unit-quaternion constraint) is propagated nonlinearly. The error state
(15 DOF: δp, δv, δθ, δb_g, δb_a) is estimated by a linear Kalman filter.
After each correction, the error is injected into the nominal state and
reset to zero, with the covariance transformed by the reset Jacobian.

| Sensor | Rate | Noise model |
|--------|------|-------------|
| IMU gyro | 100 Hz | White noise + bias random walk |
| IMU accel | 100 Hz | White noise + bias random walk |
| GPS | 10 Hz | Additive white noise (pos + vel) |
| Barometer | 50 Hz | Additive white noise (altitude) |

## Filter pipeline

```
IMU (ω_m, a_m) ──► PREDICT (nonlinear nominal + linearized error covariance)
                         │
GPS (p, v) ──────────────┼──► UPDATE (Kalman correction) ──► inject_error()
Barometer (alt) ─────────┘
```

## Installation

```bash
pip install -e ".[dev]"
```

Requires Python ≥ 3.11, numpy ≥ 1.26, scipy ≥ 1.11.
Optional: matplotlib (for animation).

## Running the evaluation

```bash
# Deterministic evaluation (prints summary to stdout)
python examples/evaluate_filter.py --duration 30 --seed 42

# Save results to a file
python examples/evaluate_filter.py --duration 30 --seed 42 --output /tmp/results.json

# Interactive animation
python examples/animate_demo.py

# Text-only statistics
python examples/animate_demo.py --no-animate
```

## Real-time simulation

`examples/realtime_sim.py` replays the synthetic IMU, GPS, and barometer streams against wall-clock time. It keeps the lower-rate GPS and barometer updates timestamped, prints live filter status, and can show a lightweight trajectory/error plot.

![Animated quadcopter following the simulated figure-8 trajectory](docs/drone_simulation.gif)

*The preview runs one complete 4π-second figure-8 period from the repository's synthetic trajectory and ESKF estimate. Blue shows the simulated drone and trajectory; red shows the estimated path.*

```bash
# Run at real time for 10 seconds
python examples/realtime_sim.py

# Run twice as fast for 30 seconds
python examples/realtime_sim.py --duration 30 --speed 2

# Add a live matplotlib view (requires the demo extra)
pip install -e ".[demo]"
python examples/realtime_sim.py --duration 20 --plot
```

This is a timing and visualization demo, not hardware-in-the-loop: all sensor samples are generated before replay. The next steps for a flight-ready integration are live sensor adapters, timestamp and latency handling, packet drop/outlier injection, and a safety layer around invalid measurements.
## Diagnostic tools

```bash
# Attitude-error decomposition across 5 seeds
python tools/diagnose_attitude.py

# Finite-difference Jacobian verification
python tools/verify_jacobians.py
```

## Testing

```bash
pytest tests/ -v
pytest --cov=src/kf_drone --cov-report=term-missing
```

## Modeling conventions

- **Frame**: local NED (North-East-Down). x = North, y = East, z = Down.
- **Gravity**: g_world = [0, 0, 9.81] (positive z in NED points toward Earth center).
- **Quaternion**: Hamilton convention `[w, x, y, z]`. Active rotation: v' = q ⊗ v ⊗ q⁻¹. `quat_to_rotmat(q)` returns the matrix R such that v_world = R @ v_body.
- **Body frame**: z-body = thrust direction (upward at hover). At level hover, body z points to world -z.
- **Accelerometer**: measures specific force = Rᵀ @ (a_world − g_world). At hover, reads [0, 0, 9.81] in body frame.
- **Attitude error**: rotation vector δθ = quat_log(q_est⁻¹ ⊗ q_true), reported in degrees. No Euler angles.
- **Kalman gain**: explicit matrix inversion (acceptable for ≤ 6×6 measurement covariance).
- **Process noise**: sigma values are continuous-time spectral densities. Discrete covariance is σ²·Δt.
- **IMU measurement noise**: σ/√Δt (discrete-time equivalent of continuous white noise).
- **Covariance**: Joseph-form update; symmetrised after every operation.
- **Error injection**: p ← p + δp, v ← v + δv, q ← q ⊗ exp(δθ), biases ← biases + δb.

## Known limitations

- All validation uses synthetic measurements. No flight data.
- The ten-seed comparison uses a single synthetic trajectory and noise model.
- No magnetometer. Heading is unobservable, and yaw error may drift.
- No innovation gating or measurement outlier rejection.
- Non-finite IMU, GPS and barometer measurements raise ValueError; callers must handle failures.
- Barometer provides only altitude (z), not horizontal position.
- The evaluation uses regular sensor schedules; extended GPS outage behavior remains to be validated.
- Process noise parameters are not tuned against real hardware.
- NEES and NIS are not currently reported.
- The current trajectory uses a figure-8 with sinusoidal altitude.
  More aggressive maneuvers would stress the filter differently.
- Attitude errors were decomposed via Euler angles and rotation vectors
  for diagnostic purposes (`tools/diagnose_attitude.py`). Euler RMSE values
  are not an additive decomposition of the geodesic attitude error.

## Remaining risks and uncertainties

- Orientation accuracy depends on the trajectory and sensor model. Independent reference datasets and analytical performance bounds remain future work.
- The finite-difference comparison identified a maximum absolute discrepancy
  of approximately 4.7×10⁻⁴ in the propagation Jacobian under the tested
  configuration. The discrepancy is associated with terms omitted by the
  current first-order discrete-time approximation. Its effect over longer
  propagation intervals, especially during extended GPS outages, has not
  yet been quantified and should be investigated separately.
- Results may vary slightly across Python and dependency versions; use the documented seed and environment to compare.
- The current validation uses synthetic measurements and deterministic
  simulation scenarios. It does not constitute validation using flight
  data or hardware measurements.

## Planned engineering work

- Add NEES/NIS consistency checks after validating covariance propagation.
- Implement magnetometer update for heading observability.
- Add measurement gating (chi-squared innovation test).
- Run Monte Carlo evaluation across multiple seeds for statistical significance.
- Add sensor dropout and outlier injection scenarios.
- Validate against a published benchmark trajectory.
- Document mathematical derivations in `docs/`.

## References

- Solà, J. (2017). *Quaternion kinematics for the error-state Kalman filter.* arXiv:1711.02508.
- Maybeck, P. S. (1979). *Stochastic Models, Estimation, and Control.* Academic Press.

## License

MIT; see [LICENSE](LICENSE).

