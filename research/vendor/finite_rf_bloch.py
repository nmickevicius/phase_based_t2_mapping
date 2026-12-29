"""Affine Bloch propagation of the actual PyPulseq RF and balanced gradients.

RF and off-resonance act simultaneously. Relaxation remains active during RF.
The echo is measured TE after RF center, in the excitation's rotating frame.
No hard-pulse-equivalent flip profile is substituted for the finite excitation.
"""

from dataclasses import dataclass

import numpy as np
import pypulseq as pp


@dataclass(frozen=True)
class Settings:
    tr: float = 0.00726
    duration: float = 0.002
    tbp: float = 4.0
    flip_degrees: float = 20.0
    apodization: float = 0.5
    thickness: float = 0.004
    extent: float = 3.0  # -extent to +extent times nominal thickness
    positions: int = 200
    offsets: int = 801
    t1: float = 1.0
    t2: float = 0.08
    rf_step: float = 4e-6
    phase_increment: float = np.pi
    echo_time: float | None = None

    @property
    def te(self):
        return self.tr / 2 if self.echo_time is None else self.echo_time

    def validate(self):
        if not 0 < self.t2 <= self.t1 or self.tr <= 0:
            raise ValueError("Require positive times and T2 <= T1")
        if self.positions < 2 or self.offsets < 3:
            raise ValueError("Need at least two slice positions and three offsets")
        if self.duration <= 0 or self.extent <= 0 or self.thickness <= 0:
            raise ValueError(
                "RF duration, thickness and spatial extent must be positive"
            )
        if not 0 <= self.apodization <= 1 or not 0 < self.flip_degrees < 180:
            raise ValueError("Invalid apodization or nominal flip angle")
        if self.rf_step < 1e-6 or not np.isclose(
            self.rf_step / 1e-6, round(self.rf_step / 1e-6)
        ):
            raise ValueError("Simulation RF dwell must be an integer multiple of 1 us")


def make_pulse(settings):
    settings.validate()
    system = pp.Opts(
        max_grad=40,
        grad_unit="mT/m",
        max_slew=150,
        slew_unit="T/m/s",
        rf_raster_time=1e-6,
        grad_raster_time=10e-6,
        rf_dead_time=0,
        rf_ringdown_time=0,
    )
    rf, gz, gzr = pp.make_sinc_pulse(
        flip_angle=np.deg2rad(settings.flip_degrees),
        duration=settings.duration,
        time_bw_product=settings.tbp,
        apodization=settings.apodization,
        slice_thickness=settings.thickness,
        return_gz=True,
        system=system,
        use="excitation",
    )
    if not np.allclose(np.imag(rf.signal), 0):
        raise ValueError("This illustration expects a real RF waveform")
    if not np.isclose(gz.area + 2 * gzr.area, 0, atol=1e-10):
        raise ValueError("Slice gradients are not balanced")
    return rf, gz, gzr, system


def compose(later, earlier):
    a, b = later
    c, d = earlier
    return a @ c, (a @ d[..., None])[..., 0] + b


def free_map(df, z, duration, t1, t2, gradient_area=0.0):
    if duration < -1e-12:
        raise ValueError("Sequence blocks do not fit the requested timing")
    duration = max(0, duration)
    angle = -2 * np.pi * (df[:, None] * duration + z[None, :] * gradient_area)
    c, s = np.cos(angle), np.sin(angle)
    a = np.zeros((*angle.shape, 3, 3))
    e1, e2 = np.exp(-duration / t1), np.exp(-duration / t2)
    a[..., 0, 0], a[..., 0, 1] = e2 * c, -e2 * s
    a[..., 1, 0], a[..., 1, 1] = e2 * s, e2 * c
    a[..., 2, 2] = e1
    b = np.zeros((*angle.shape, 3))
    b[..., 2] = 1 - e1
    return a, b


def rf_dwell_map(rf_hz, off_hz, dt, t1, t2):
    """Exact combined-field rotation, Strang-split with relaxation/recovery.

    Real RF is along +x. Positive frequency precesses Mx+iMy clockwise.
    PyPulseq RF and off-resonance are both in Hz, converted exactly once to rad/s.
    """
    x = -2 * np.pi * rf_hz * dt
    z = -2 * np.pi * off_hz * dt
    angle = np.sqrt(x * x + z * z)
    a = np.sinc(angle / np.pi)
    b = 0.5 * np.sinc(angle / (2 * np.pi)) ** 2
    r = np.empty((*off_hz.shape, 3, 3))
    r[..., 0, 0] = 1 - b * z * z
    r[..., 0, 1] = -a * z
    r[..., 0, 2] = b * x * z
    r[..., 1, 0] = a * z
    r[..., 1, 1] = 1 - b * (x * x + z * z)
    r[..., 1, 2] = -a * x
    r[..., 2, 0] = b * x * z
    r[..., 2, 1] = a * x
    r[..., 2, 2] = 1 - b * x * x
    half = np.array(
        [np.exp(-dt / (2 * t2)), np.exp(-dt / (2 * t2)), np.exp(-dt / (2 * t1))]
    )
    recovery = 1 - half[2]
    A = half[:, None] * r * half[None, :]
    B = half * r[..., 2] * recovery
    B[..., 2] += recovery
    return A, B


def rf_map(df, z, settings, rf, gz):
    source_dt = rf.shape_dur / len(rf.signal)
    block = round(settings.rf_step / source_dt)
    if len(rf.signal) % block:
        raise ValueError("RF simulation dwell must divide the actual RF waveform")
    waveform = np.asarray(rf.signal).real.reshape(-1, block).mean(axis=1)
    dt = block * source_dt
    # Block averaging preserves the integral/nominal flip of the actual waveform.
    shape = (len(df), len(z))
    result = (np.broadcast_to(np.eye(3), (*shape, 3, 3)).copy(), np.zeros((*shape, 3)))
    off_hz = df[:, None] + gz.amplitude * z[None, :]  # gradient is Hz/m, not T/m
    for value in waveform:
        result = compose(
            rf_dwell_map(value, off_hz, dt, settings.t1, settings.t2), result
        )
    return result


def steady_echo(period, echo, phase_increment):
    c, s = np.cos(-phase_increment), np.sin(-phase_increment)
    frame = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    A = frame @ period[0]
    b = (frame @ period[1][..., None])[..., 0]
    before = np.linalg.solve(np.eye(3) - A, b)
    residual = before - ((A @ before[..., None])[..., 0] + b)
    after = (echo[0] @ before[..., None])[..., 0] + echo[1]
    return after[..., 0] + 1j * after[..., 1], before, float(np.max(abs(residual)))


def simulate(settings, df=None, z=None, return_maps=False):
    rf, gz, gzr, _system = make_pulse(settings)
    df = np.asarray(
        np.linspace(-1 / settings.tr, 1 / settings.tr, settings.offsets)
        if df is None
        else df,
        dtype=float,
    )
    if z is None:
        # Exactly 200 equal-width midpoint samples by default. The center is
        # simulated separately: an even grid has no point exactly at z=0.
        width = 2 * settings.extent * settings.thickness
        z = (
            np.arange(settings.positions) + 0.5
        ) * width / settings.positions - width / 2
    z = np.asarray(z, dtype=float)

    def free(dt, area=0):
        return free_map(df, z, dt, settings.t1, settings.t2, area)

    ramp_up = free(gz.rise_time, 0.5 * gz.amplitude * gz.rise_time)
    excitation = rf_map(df, z, settings, rf, gz)
    ramp_down = free(gz.fall_time, 0.5 * gz.amplitude * gz.fall_time)
    rewind_duration = gzr.rise_time + gzr.flat_time + gzr.fall_time
    rewind = free(rewind_duration, gzr.area)
    rf_center = rf.delay + rf.shape_dur / 2
    selection_end = gz.rise_time + gz.flat_time + gz.fall_time
    echo_time = rf_center + settings.te
    free_before = free(echo_time - selection_end - rewind_duration)
    free_after = free(settings.tr - echo_time - rewind_duration)
    echo = compose(
        free_before, compose(rewind, compose(ramp_down, compose(excitation, ramp_up)))
    )
    period = compose(rewind, compose(free_after, echo))
    signal, state, residual = steady_echo(period, echo, settings.phase_increment)
    result = {
        "signal": signal,
        "df_hz": df,
        "z_m": z,
        "fixed_point_residual": residual,
        "net_gradient_area_cycles_per_m": float(gz.area + 2 * gzr.area),
        "echo_time_from_period_start_s": float(echo_time),
        "rf_center_from_period_start_s": float(rf_center),
        "gradient_hz_per_m": float(gz.amplitude),
        "rewinder_duration_s": float(rewind_duration),
    }
    if return_maps:
        result.update(period=period, echo=echo, state=state)
    return result


def hard_pulse_signal(df, settings):
    """Independent closed-form, ideal instantaneous-RF bSSFP solution.

    Same physical RF-x, clockwise free-precession and excitation-frame convention
    as the finite-pulse propagator. Signal is in units of equilibrium M0.
    """
    df = np.asarray(df)
    E1, E2 = np.exp(-settings.tr / settings.t1), np.exp(-settings.tr / settings.t2)
    alpha = np.deg2rad(settings.flip_degrees)
    c = np.cos(alpha)
    theta = 2 * np.pi * df * settings.tr + settings.phase_increment
    denominator = (1 - E1 * c) * (1 - E2 * np.cos(theta)) - E2 * (E1 - c) * (
        E2 - np.cos(theta)
    )
    return (
        1j
        * (1 - E1)
        * np.sin(alpha)
        * (1 - E2 * np.exp(1j * theta))
        / denominator
        * np.exp(-settings.te / settings.t2)
        * np.exp(-2j * np.pi * df * settings.te)
    )


def phase_cycle_signals(settings, phase_increments, df_hz=0.0, z=None):
    """Actual RF phase cycling at fixed B0, not samples of an off-resonance sweep.

    RF/gradient evolution within a TR is unchanged between phase cycles. Reuse
    those affine maps and change the inter-excitation frame rotation, solving a
    separate steady state for each increment. This distinction matters for a
    finite selective pulse: changing B0 would change excitation as well.
    """
    result = simulate(settings, df=np.array([df_hz]), z=z, return_maps=True)
    signals, residuals = [], []
    phases = np.asarray(phase_increments, dtype=float)
    for phase in phases:
        signal, _, residual = steady_echo(result["period"], result["echo"], phase)
        signals.append(signal[0])
        residuals.append(residual)
    return {
        "signal": np.asarray(signals),
        "phase_increments_radians": phases,
        "z_m": result["z_m"],
        "df_hz": float(df_hz),
        "fixed_point_residual": float(max(residuals)),
    }
