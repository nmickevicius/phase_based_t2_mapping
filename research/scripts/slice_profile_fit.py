"""Scalable variable-projection nonlinear fitting of the Figure 3 finite-RF model."""
from dataclasses import replace
from importlib import import_module
from time import perf_counter

import numpy as np
from scipy.ndimage import map_coordinates, spline_filter
from scipy.optimize import least_squares

from n2_figure4_vendor import package, phase_drift

LOW = np.array([np.log(.05), np.log(.002), -.5])
HIGH = np.array([np.log(6.), 0., .5])
GRID = (17, 29, 11)
PHASES = 512
PAD = 6
MAX_MODEL_ERROR = .025
SCREEN_ERROR = .02


def project(model, data):
    """Eliminate the unconstrained common complex receive gain."""
    return model * (np.vdot(model, data) / np.vdot(model, model).real)


class SliceProfileFit:
    """Cubic interpolant of directly integrated finite-RF Bloch responses."""

    def __init__(self, tr, te, tbp, failure):
        self.bloch = import_module(".finite_rf_bloch", package.__name__)
        self.failure = failure
        self.settings = self.bloch.Settings(tr=tr, echo_time=te, duration=.002, tbp=int(tbp),
                                            flip_degrees=20., apodization=.5, thickness=.004,
                                            extent=5., positions=640, rf_step=4e-6)
        start = perf_counter()
        rf, gradient, rewinder, _ = self.bloch.make_pulse(self.settings)
        width = 2 * self.settings.extent * self.settings.thickness
        z = (np.arange(self.settings.positions) + .5) * width / self.settings.positions - width / 2
        stride = int(tbp) // 2
        spacing = gradient.amplitude * width / (self.settings.positions * stride)
        node_offsets = np.arange(GRID[2]) - GRID[2] // 2
        frequencies = node_offsets * spacing
        lattice_indices = stride * np.arange(z.size)[None, :] + np.arange(GRID[2])[:, None]
        lattice = frequencies[0] + gradient.amplitude * z[0] + spacing * np.arange(lattice_indices.max() + 1)
        self.origin = LOW.copy()
        self.origin[2] = frequencies[0] * tr
        self.step = (HIGH - LOW) / (np.asarray(GRID) - 1)
        self.step[2] = spacing * tr
        if frequencies[0] * tr > LOW[2] or frequencies[-1] * tr < HIGH[2]:
            raise ValueError("RF frequency lattice does not span the fit bounds")
        source_dt = rf.shape_dur / len(rf.signal)
        block = round(self.settings.rf_step / source_dt)
        waveform = rf.signal.real.reshape(-1, block).mean(axis=1)
        dwell = source_dt * block
        rotations = np.array([self.bloch.rf_dwell_map(value, lattice, dwell, np.inf, np.inf)[0]
                              for value in waveform])
        adjusted_phases = 2 * np.pi * np.arange(PHASES) / PHASES
        table = np.empty((*GRID, PHASES), dtype=np.complex128)
        for first in range(GRID[0]):
            for second in range(GRID[1]):
                t1 = np.exp(self.origin[0] + self.step[0] * first)
                t2 = t1 * np.exp(min(0., self.origin[1] + self.step[1] * second))
                excitation = self.rf_propagate(rotations, dwell, t1, t2)
                excitation = tuple(array[lattice_indices] for array in excitation)
                period, echo = self.sequence_maps(rf, gradient, rewinder, excitation, frequencies, z, t1, t2)
                phases = adjusted_phases[None, :] + 2 * np.pi * frequencies[:, None] * tr
                response = self.echo_signal(period, echo, phases)
                response *= np.exp(2j * np.pi * frequencies[:, None] * te)
                table[first, second] = response / np.sqrt(np.mean(abs(response)**2, axis=1, keepdims=True))
            if (first + 1) % 4 == 0 or first + 1 == GRID[0]:
                print(f"TBP {tbp}: response atlas {first + 1}/{GRID[0]} ({perf_counter() - start:.1f}s)", flush=True)
        self.check_atlas_node(table, adjusted_phases)
        self.coarse_coefficients = self.spline_coefficients(table[::2, ::2, ::2, ::2])
        self.coefficients = self.spline_coefficients(table)
        print(f"TBP {tbp}: atlas ready and checked in {perf_counter() - start:.1f}s", flush=True)

    @staticmethod
    def spline_coefficients(table):
        table = np.pad(table, ((PAD, PAD),) * 3 + ((0, 0),), mode="reflect", reflect_type="odd")
        table = np.pad(table, ((0, 0),) * 3 + ((PAD, PAD),), mode="wrap")
        return tuple(spline_filter(part, order=3, mode="mirror") for part in (table.real, table.imag))

    @staticmethod
    def rf_propagate(rotations, dwell, t1, t2):
        """Apply Figure 3 relaxation around cached combined-field rotations."""
        half = np.exp(-dwell / (2 * np.array([t2, t2, t1])))
        decay = half[:, None] * half[None, :]
        recovery = 1 - half[2]
        matrix = np.broadcast_to(np.eye(3), rotations.shape[1:]).copy()
        offset = np.zeros((*matrix.shape[:-1], 1))
        for rotation in rotations:
            dwell_matrix = rotation * decay
            matrix = dwell_matrix @ matrix
            offset = dwell_matrix @ offset + (rotation[..., 2] * (half * recovery))[..., None]
            offset[:, 2, 0] += recovery
        return matrix, offset[..., 0]

    def sequence_maps(self, rf, gradient, rewinder, excitation, df, z, t1, t2):
        """Assemble the same balanced gradients and echo timing as Figure 3."""
        def free(duration, area=0.):
            return self.bloch.free_map(df, z, duration, t1, t2, area)

        ramp_up = free(gradient.rise_time, .5 * gradient.amplitude * gradient.rise_time)
        ramp_down = free(gradient.fall_time, .5 * gradient.amplitude * gradient.fall_time)
        rewind_duration = rewinder.rise_time + rewinder.flat_time + rewinder.fall_time
        rewind = free(rewind_duration, rewinder.area)
        echo_time = rf.delay + rf.shape_dur / 2 + self.settings.te
        selection_end = gradient.rise_time + gradient.flat_time + gradient.fall_time
        before = free(echo_time - selection_end - rewind_duration)
        after = free(self.settings.tr - echo_time - rewind_duration)
        compose = self.bloch.compose
        echo = compose(before, compose(rewind, compose(ramp_down, compose(excitation, ramp_up))))
        return compose(rewind, compose(after, echo)), echo

    @staticmethod
    def echo_signal(period, echo, phases):
        """Eliminate longitudinal magnetization and solve the remaining 2x2 fixed point."""
        matrix, offset = period
        echo_matrix, echo_offset = echo
        inverse = 1 / (1 - matrix[..., 2, 2])
        longitudinal = matrix[..., 2, :2] * inverse[..., None]
        equilibrium = offset[..., 2] * inverse
        transverse = matrix[..., :2, :2] + matrix[..., :2, 2, None] * longitudinal[..., None, :]
        drive = offset[..., :2] + matrix[..., :2, 2] * equilibrium[..., None]
        response = echo_matrix[..., 0, :] + 1j * echo_matrix[..., 1, :]
        constant = echo_offset[..., 0] + 1j * echo_offset[..., 1] + response[..., 2] * equilibrium
        weights = response[..., :2] + response[..., 2, None] * longitudinal
        denominator_base = (1. + transverse[..., 0, 0] * transverse[..., 1, 1]
                            - transverse[..., 0, 1] * transverse[..., 1, 0])
        denominator_cos = -transverse[..., 0, 0] - transverse[..., 1, 1]
        denominator_sin = transverse[..., 1, 0] - transverse[..., 0, 1]
        numerator_cos = np.sum(weights * drive, axis=-1)
        numerator_sin = weights[..., 1] * drive[..., 0] - weights[..., 0] * drive[..., 1]
        numerator_base = (weights[..., 0] * (-transverse[..., 1, 1] * drive[..., 0]
                                             + transverse[..., 0, 1] * drive[..., 1])
                          + weights[..., 1] * (transverse[..., 1, 0] * drive[..., 0]
                                              - transverse[..., 0, 0] * drive[..., 1]))
        result = []
        for start in range(0, phases.shape[1], 64):
            angle = phases[:, start:start + 64, None]
            cosine, sine = np.cos(angle), np.sin(angle)
            determinant = (denominator_base[:, None, :] + cosine * denominator_cos[:, None, :]
                           + sine * denominator_sin[:, None, :])
            numerator = (numerator_base[:, None, :] + cosine * numerator_cos[:, None, :]
                         + sine * numerator_sin[:, None, :])
            result.append(np.mean(numerator / determinant, axis=-1) + constant.mean(axis=-1)[:, None])
        return np.concatenate(result, axis=1)

    def check_atlas_node(self, table, adjusted_phases):
        """Verify accelerated propagation and fixed point against the Figure 3 implementation."""
        phase_indices = np.arange(0, PHASES, PHASES // 16)
        for node in ((5, 20, 2), (12, 25, 8)):
            params = self.origin + self.step * node
            phases = adjusted_phases[phase_indices] + 2 * np.pi * params[2]
            df = params[2] / self.settings.tr
            t1 = np.exp(params[0])
            settings = replace(self.settings, t1=t1, t2=t1 * np.exp(params[1]))
            signal = self.bloch.phase_cycle_signals(settings, -phases, df_hz=df)["signal"].mean(axis=1)
            signal *= np.exp(2j * np.pi * df * self.settings.te)
            accelerated = table[node][phase_indices]
            relative_error = np.linalg.norm(project(accelerated, signal) - signal) / np.linalg.norm(signal)
            if not np.isfinite(relative_error) or relative_error > 1e-8:
                raise RuntimeError(f"TBP {self.settings.tbp}: accelerated Bloch mismatch {relative_error:.3g}")

    def exact(self, params, rf, grid=None):
        """Reuse one RF propagation for all phase increments at fixed physical B0."""
        grid = self.settings if grid is None else grid
        t1 = float(np.exp(params[0]))
        settings = replace(grid, t1=t1, t2=t1 * float(np.exp(params[1])))
        df = params[2] / settings.tr
        state = self.bloch.simulate(settings, df=np.array([df]), return_maps=True)
        period_matrix, period_offset = (array[0] for array in state["period"])
        echo_matrix, echo_offset = (array[0] for array in state["echo"])
        result = []
        for start in range(0, len(rf), 32):
            phase = rf[start:start + 32]
            cosine, sine = np.cos(phase), np.sin(phase)
            frame = np.zeros((len(phase), 1, 3, 3))
            frame[:, 0, 0, 0] = frame[:, 0, 1, 1] = cosine
            frame[:, 0, 1, 0], frame[:, 0, 0, 1] = sine, -sine
            frame[:, 0, 2, 2] = 1.
            before = np.linalg.solve(np.eye(3) - frame @ period_matrix,
                                     frame @ period_offset[..., None])
            after = (echo_matrix @ before)[..., 0] + echo_offset
            result.append((after[..., 0] + 1j * after[..., 1]).mean(axis=1))
        return np.concatenate(result) * np.exp(2j * np.pi * df * settings.te)

    def predict(self, params, rf, *, coarse=False):
        scalar = params.ndim == 1
        params = np.atleast_2d(params)
        stride = 2 if coarse else 1
        coefficients = self.coarse_coefficients if coarse else self.coefficients
        adjusted = np.mod(rf[None, :] / (2 * np.pi) - params[:, 2, None], 1.) * (PHASES // stride)
        coordinates = np.empty((4, len(params), rf.size))
        coordinates[:3] = ((params - self.origin) / (self.step * stride) + PAD).T[..., None]
        coordinates[3] = adjusted + PAD
        real, imag = (map_coordinates(part, coordinates, order=3, mode="mirror", prefilter=False)
                      for part in coefficients)
        result = real + 1j * imag
        return result[0] if scalar else result

    @staticmethod
    def ranked_sample(times):
        valid = np.flatnonzero(np.isfinite(times))
        if not valid.size:
            return valid
        order = valid[np.argsort(times[valid], kind="stable")]
        return order[np.linspace(0, len(order) - 1, min(9, len(order)), dtype=int)]

    def direct_refit(self, params, rf, points):
        """Refine a ranked atlas solution without interpolating the complex signal."""
        def residual(trial):
            signal = self.exact(trial, rf)
            error = project(signal, points) - points
            return np.concatenate((error.real, error.imag))

        fit = least_squares(residual, params, bounds=(LOW, HIGH), method="trf", max_nfev=80,
                            diff_step=1e-4, ftol=1e-7, xtol=1e-7, gtol=1e-7)
        return fit.x if fit.success and np.isfinite(fit.cost) else np.full(3, np.nan)

    def repair_atlas_fits(self, params, rf, data, ceiling):
        """Audit the fitted parameter region and refit failed interpolants directly."""
        valid = np.flatnonzero(np.isfinite(params).all(axis=1))
        fine = self.predict(params[valid], rf)
        coarse = self.predict(params[valid], rf, coarse=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            gain = np.sum(coarse.conj() * fine, axis=1) / np.sum(abs(coarse)**2, axis=1)
            error = np.linalg.norm(coarse * gain[:, None] - fine, axis=1) / np.linalg.norm(fine, axis=1)
        suspect = valid[(error > SCREEN_ERROR) | ~np.isfinite(error)]
        print(f"TBP {self.settings.tbp}: {len(suspect)} voxels flagged by atlas screening", flush=True)
        pending = set(suspect.tolist())
        audited = np.zeros(len(params), dtype=bool)
        direct = np.zeros(len(params), dtype=bool)
        max_error = 0.
        while True:
            estimated = 1000 * np.exp(params[:, 0] + params[:, 1])
            pending.update(self.ranked_sample(np.where(estimated <= ceiling, estimated, np.nan)).tolist())
            queue = sorted(voxel for voxel in pending if not audited[voxel])
            pending.clear()
            if not queue:
                break
            for voxel in queue:
                candidate = params[voxel].copy()
                exact = self.exact(candidate, rf)
                interpolated = self.predict(candidate, rf)
                relative_error = np.linalg.norm(project(interpolated, exact) - exact) / np.linalg.norm(exact)
                if not np.isfinite(relative_error):
                    raise RuntimeError(f"TBP {self.settings.tbp}: nonfinite direct model comparison")
                audited[voxel] = True
                max_error = max(max_error, float(relative_error))
                if relative_error > MAX_MODEL_ERROR:
                    neighbors = np.all(abs(params[valid] - candidate) <= self.step, axis=1)
                    pending.update(valid[neighbors & ~audited[valid]].tolist())
                    params[voxel] = self.direct_refit(candidate, rf, data[voxel])
                    direct[voxel] = True
        return direct, dict(atlas_screen_flagged_voxels=len(suspect), direct_audited_voxels=int(audited.sum()),
                            direct_refit_voxels=int(direct.sum()),
                            direct_refit_failures=int((direct & ~np.isfinite(params[:, 0])).sum()),
                            max_pre_refit_interpolation_error=max_error if audited.any() else None)

    def residuals(self, params, rf, points):
        model = self.predict(params, rf)
        gain = np.sum(model.conj() * points, axis=-1) / np.sum(abs(model)**2, axis=-1)
        error = model * gain[:, None] - points
        return np.concatenate((error.real, error.imag), axis=-1)

    def fit_batch(self, starts, points, rf):
        """Solve independent bounded least-squares problems in one active batch."""
        params = starts.copy()
        residual = self.residuals(params, rf, points)
        cost = np.sum(residual**2, axis=1)
        damp = np.full(len(params), 1e-3)
        converged = np.zeros(len(params), dtype=bool)
        identity = np.eye(3)
        delta = 2e-5
        for _ in range(80):
            active = np.flatnonzero(~converged & (damp < 1e10) & np.isfinite(cost))
            if not active.size:
                break
            current, data = params[active], points[active]
            shifted = current[:, None, :] + identity[None, :, :] * delta
            shifted = np.where(shifted > HIGH, shifted - 2 * delta * identity, shifted)
            stepped = self.residuals(shifted.reshape(-1, 3), rf, np.repeat(data, 3, axis=0))
            base = residual[active]
            divisor = np.diagonal(shifted - current[:, None, :], axis1=1, axis2=2)
            jacobian = (stepped.reshape(len(active), 3, -1) - base[:, None, :]) / divisor[..., None]
            gradient = (jacobian @ base[..., None])[..., 0]
            fixed = ((current <= LOW + 1e-9) & (gradient > 0)) | ((current >= HIGH - 1e-9) & (gradient < 0))
            jacobian[fixed] = 0.
            gradient[fixed] = 0.
            stationary = np.max(abs(gradient), axis=1) <= 1e-7
            hessian = jacobian @ jacobian.transpose(0, 2, 1)
            diagonal = np.maximum(np.diagonal(hessian, axis1=1, axis2=2), 1e-8)
            regularized = hessian + (damp[active, None] * diagonal)[..., None] * identity
            step = np.linalg.solve(regularized, -gradient[..., None])[..., 0]
            trial = np.clip(current + np.clip(step, -.75, .75), LOW, HIGH)
            new_residual = self.residuals(trial, rf, data)
            new_cost = np.sum(new_residual**2, axis=1)
            improvement = cost[active] - new_cost
            accepted = improvement > 0
            small = ((improvement <= 1e-7 * np.maximum(cost[active], 1e-8))
                     & (np.max(abs(trial - current), axis=1) <= 1e-5))
            accepted_ids = active[accepted]
            params[accepted_ids] = trial[accepted]
            cost[accepted_ids] = new_cost[accepted]
            residual[accepted_ids] = new_residual[accepted]
            damp[active] = np.where(accepted, np.maximum(1e-8, damp[active] / 3), damp[active] * 8)
            converged[active] = stationary | (accepted & small)
        return params, cost, converged

    def fit_map(self, images, rf, mask, max_t2_ms):
        observed = images[:, mask].T.astype(np.complex128)
        rms = np.sqrt(np.mean(abs(observed)**2, axis=1))
        usable = np.isfinite(observed).all(axis=1) & np.isfinite(rms) & (rms > 0)
        usable_indices = np.flatnonzero(usable)
        flags = np.full(len(observed), int(self.failure.NONFINITE), dtype=np.int16)
        flags[usable] = int(self.failure.OPTIMIZER)
        times = np.full(len(observed), np.nan)
        candidates = np.full((len(observed), 3), np.nan)
        direct = np.zeros(len(observed), dtype=bool)
        audit = dict(atlas_screen_flagged_voxels=0, direct_audited_voxels=0,
                     direct_refit_voxels=0, direct_refit_failures=0,
                     max_pre_refit_interpolation_error=None)
        coarse = np.asarray([[np.log(t1), np.log(t2 / t1), offset]
                             for t1, t2 in ((.25, .025), (1., .12), (2.5, .6))
                             for offset in np.linspace(-.5, .5, 17)])
        basis = self.predict(coarse, rf)
        basis /= np.linalg.norm(basis, axis=1, keepdims=True)
        data = observed[usable] / rms[usable, None]
        scores = abs(data @ basis.conj().T)**2
        if len(data):
            q, _, phase_t2, phase_ok = phase_drift.profile_parameters(np.angle(data), rf, self.settings.tr)
        fallback_count = 0
        if len(data):
            leading = coarse[np.argmax(scores, axis=1)]
            far = abs(leading[:, 2, None] - coarse[None, :, 2]) >= .2
            alternate = coarse[np.argmax(np.where(far, scores, -np.inf), axis=1)]
            good_phase = phase_ok & np.isfinite(phase_t2) & np.isfinite(q)
            phase_indices = np.flatnonzero(good_phase)
            phase_start = np.column_stack((np.zeros(len(phase_indices)),
                                           np.log(np.clip(phase_t2[phase_indices], .025, .7)),
                                           np.angle(q[phase_indices]) / (2 * np.pi)))
            starts = np.concatenate((leading, alternate, phase_start))
            owners = np.concatenate((np.arange(len(data)), np.arange(len(data)), phase_indices))
            fitted = np.full_like(starts, np.nan)
            costs = np.full(len(starts), np.inf)
            for begin in range(0, len(starts), 512):
                block = slice(begin, begin + 512)
                params, cost, converged = self.fit_batch(starts[block], data[owners[block]], rf)
                fitted[block] = params
                costs[block] = np.where(converged, cost, np.inf)
            best = np.full((len(data), 3), np.nan)
            valid_starts = np.flatnonzero(np.isfinite(costs))
            for index in valid_starts[np.argsort(-costs[valid_starts], kind="stable")]:
                best[owners[index]] = fitted[index]
            missed = np.flatnonzero(~np.isfinite(best[:, 0]))
            fallback_count = len(missed)
            for index in missed:
                fit = least_squares(lambda params: self.residuals(params[None], rf, data[index:index + 1])[0],
                                    leading[index], bounds=(LOW, HIGH), max_nfev=100)
                if fit.success and np.isfinite(fit.cost):
                    best[index] = fit.x
            if np.isfinite(best[:, 0]).any():
                direct[usable_indices], audit = self.repair_atlas_fits(best, rf, data, max_t2_ms)
            valid = np.isfinite(best[:, 0])
            voxels = usable_indices[valid]
            candidates[voxels] = best[valid]
            estimates = 1000 * np.exp(best[valid, 0] + best[valid, 1])
            accepted = estimates <= max_t2_ms
            flags[voxels] = np.where(accepted, 0, int(self.failure.T2_CEILING))
            times[voxels[accepted]] = estimates[accepted]

        checks = dict(**self.check_map(candidates, times, rf, direct), **audit, usable_voxels=int(usable.sum()),
                      fitted_voxels=int(np.isfinite(times).sum()), scalar_fallback_voxels=fallback_count)
        time_map = np.full(mask.shape, np.nan)
        failure_map = np.full(mask.shape, -1, dtype=np.int16)
        time_map[mask], failure_map[mask] = times, flags
        return time_map, failure_map, checks

    def check_map(self, candidates, times, rf, direct):
        """Check the final forward model and slice grid at sampled fitted voxels."""
        selected = self.ranked_sample(times)
        if not selected.size:
            return dict(check_count=0, max_model_error=None, max_tail_error=None, max_grid_error=None)
        errors = []
        for voxel in selected:
            params = candidates[voxel]
            exact = self.exact(params, rf)
            predicted = exact if direct[voxel] else self.predict(params, rf)
            wider = 1.5 * self.exact(params, rf, replace(self.settings, extent=7.5, positions=960))
            finer = self.exact(params, rf, replace(self.settings, positions=1280))
            norm = np.linalg.norm(exact)
            errors.append([np.linalg.norm(project(predicted, exact) - exact) / norm,
                           np.linalg.norm(wider - exact) / norm, np.linalg.norm(finer - exact) / norm])
        model, tail, grid = np.max(errors, axis=0).tolist()
        if not np.isfinite([model, tail, grid]).all() or max(model, tail, grid) > MAX_MODEL_ERROR:
            raise RuntimeError(f"TBP {self.settings.tbp}: forward-model check failed "
                               f"(interpolation={model:.3g}, tail={tail:.3g}, spacing={grid:.3g})")
        return dict(check_count=len(selected), max_model_error=model, max_tail_error=tail, max_grid_error=grid)


def specification():
    return dict(name="Slice Profile Fit", kernel="Figure 3 finite-RF affine Bloch solver",
                duration_ms=2, apodization=.5, flip_degrees=20, thickness_mm=4, rf_step_us=4,
                subslices=640, slice_half_span_mm=20, phase_knots=PHASES,
                interpolation="Cubic splines on normalized complex forward responses, "
                              "using periodic phase after removing the B0-induced phase shift",
                parameter_knots=list(GRID), lower_bounds=LOW.tolist(), upper_bounds=HIGH.tolist(),
                parameter_order=["log(T1 in seconds)", "log(T2/T1)", "B0 in cycles/TR"],
                objective="Batched bounded multistart nonlinear least squares on complex samples "
                          "with analytic complex gain and scalar fallback for nonconvergence. "
                          "Atlas fits that fail a direct comparison are reoptimized with direct Bloch evaluation.",
                atlas_acceleration="Reused RF rotations on an exact shared frequency lattice and "
                                   "closed-form transverse fixed point; two knots per TBP checked "
                                   "against the Figure 3 Bloch solver at relative tolerance 1e-8",
                validation="Direct Bloch audits cover voxels flagged by disagreement between the two atlas grids, "
                           "deterministic T2-ranked samples, and nearby solutions when a check fails. "
                           "Wider/finer grid differences are checked at final T2-ranked samples. "
                           "Audits do not establish parameter uncertainty or guarantee global optimality.",
                coarse_atlas_screen_threshold=SCREEN_ERROR,
                max_relative_validation_error=MAX_MODEL_ERROR)
