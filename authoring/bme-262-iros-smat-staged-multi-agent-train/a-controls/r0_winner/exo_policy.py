"""Modified bilateral deployment controller. Flat weights, CPU array inference,
and a compensation interface. See LICENSE and accompanying distribution notices.
"""
from pathlib import Path
from collections import deque

import numpy as np

INPUT_HISTORY_FRAMES = 2
OUTPUT_HISTORY_FRAMES = 3
# Exchanges right and left entries of every frame (see CustomNetworkHumanExo.EXO_SWAP_INDICES)
SWAP_INDICES = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14, 17, 16]


class ExoPolicy:
    def __init__(self, symmetric: bool = True):
        weights = np.load(Path(__file__).with_name("net.npy"))
        self.layers = []
        for i, o in [(18,128),(128,64),(64,2)]:
            self.layers.append((weights[:i*o].reshape(o,i), weights[i*o:i*o+o]))
            weights = weights[i*o+o:]
        self.symmetric = symmetric
        self._swap_idx = SWAP_INDICES
        self.reset()

    def net(self, x):
        for w,b in self.layers:
            x = np.tanh(x @ w.T + b)
        return x

    def reset(self):
        """Clear the observation history (call before each walking trial)."""
        self._input_history = deque([np.zeros(4)] * INPUT_HISTORY_FRAMES, maxlen=INPUT_HISTORY_FRAMES)
        self._output_history = deque([np.zeros(2)] * OUTPUT_HISTORY_FRAMES, maxlen=OUTPUT_HISTORY_FRAMES)

    def act(self, obs: np.ndarray) -> np.ndarray:
        """Map one 18-dim observation to normalized torque [R, L] without touching the history."""
        x = np.asarray(obs, dtype=np.float32).reshape(1, 18)
        if self.symmetric:
            right = self.net(x)[:, 0]
            left = self.net(x[:, self._swap_idx])[:, 0]
            return np.stack([right, left], axis=-1)[0]
        return self.net(x)[0]

    def step(self, r_angle: float, l_angle: float, r_velocity: float, l_velocity: float) -> np.ndarray:
        """Feed the current hip state (rad, rad/s, flexion positive) and get normalized torque [R, L]."""
        current = np.array([r_angle, l_angle, r_velocity, l_velocity], dtype=np.float64)
        obs = np.concatenate([*self._input_history, current, *self._output_history])
        command = self.act(obs)
        self._input_history.append(current)
        self._output_history.append(command.astype(np.float64))
        return command


# Compensation extension
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar


class Controller(ExoPolicy):
    """Estimate stride phase and fit, then plan requests through the motor queue."""

    dt = 0.02
    horizon = 9

    def __init__(self):
        super().__init__()
        reference = np.loadtxt(Path(__file__).with_name("hips.txt"))
        self.harmonics = 2 * np.fft.rfft(reference, axis=0)[1:7].T / len(reference)
        self.orders = np.arange(1, 7)
        # Paired states: phase, phase rate and acceleration, amplitude and rate,
        # anatomical center (encoder slip after fitting), compliance correction
        # in units of 0.1 rad/Nm, and corrections to inertia, stiffness and opposition.
        self.motion = np.zeros(20)
        self.cov = np.diag(np.repeat(
            np.square([0.45, 1.5, 1.0, 0.18, 0.15, 0.045, 0.008, 0.25, 0.11, 0.10]), 2
        ))
        self.transition = np.eye(20)
        for pos, vel in [(0, 2), (2, 4), (6, 8)]:
            self.transition[pos:pos+2, vel:vel+2] = self.dt * np.eye(2)
        self.transition[:2, 4:6] = 0.5 * self.dt**2 * np.eye(2)
        self.transition[4:6, 4:6] *= 0.965
        self.transition[8:10, 8:10] *= 0.98
        self.process = np.diag(np.repeat(
            np.square([0.00025, 0.002, 0.15, 0.00035, 0.012, 0, 0.0011, 0.0002, 0.00013, 0.0045]), 2
        ))
        self.process[4, 5] = self.process[5, 4] = 0.019
        self.body = np.zeros((3, 2))
        self.body_jac = np.zeros((2, 2, 6))
        self.calibration = []
        self.scale = np.ones(2)
        self.offset = np.zeros(2)
        self.retention = np.full(2, 0.5)
        self.compliance = np.full(2, 0.009)
        self.strap = np.zeros(2)
        self.noise = np.array([0.006, 0.006, 0.19, 0.19])
        self.plan = np.zeros((self.horizon, 2))
        self.requests = deque(maxlen=3)

    def _wave(self, phase):
        wave = self.harmonics * np.exp(1j * phase[..., :, None] * self.orders)
        return (wave.real.sum(axis=-1),
                -(wave.imag * self.orders).sum(axis=-1),
                -(wave.real * self.orders**2).sum(axis=-1))

    def _gait(self, motion):
        f, slope, curvature = self._wave(motion[..., :2])
        rate, amp, amp_rate, center = (
            motion[..., 2:4], motion[..., 6:8], motion[..., 8:10], motion[..., 10:12]
        )
        q = center + amp * f
        w = amp * slope * rate + amp_rate * f
        return np.concatenate((q, w), axis=-1), (f, slope, curvature)

    def _advance_body(self, body, torque, sensitivity=None):
        displacement, velocity, reaction = body
        inertia = 1.8 * (1 + self.motion[14:16])
        stiffness = 195 * (1 + self.motion[16:18])
        opposition = 0.32 + self.motion[18:20]
        reaction = reaction + (self.dt / 0.18) * (torque - reaction)
        accel = (torque - opposition * reaction - 24 * velocity - stiffness * displacement
                 - 13 * (displacement - displacement[::-1])) / inertia
        velocity = velocity + self.dt * accel
        next_body = np.array([displacement + self.dt * velocity, velocity, reaction])
        if sensitivity is not None:
            dx, dv = sensitivity
            force = (-24 * dv - stiffness[:, None]*dx - 13*(dx-dx[::-1]))
            sides = np.arange(2)
            force[sides, sides] -= 1.8 * accel
            force[sides, 2+sides] -= 195 * displacement
            force[sides, 4+sides] -= reaction
            dv = dv + (self.dt/inertia[:, None])*force
            self.body_jac = np.array([dx + self.dt*dv, dv])
        return next_body

    def _fit_passive_gait(self):
        optic = np.asarray([record[1] for record in self.calibration])
        time = self.dt * np.arange(len(optic))
        knots = np.linspace(time[0], time[-1], 8)
        spline = CubicSpline(knots, np.eye(len(knots)))
        basis, derivative = spline(time), spline(time, 1)
        # Search a common phase and cadence before fitting the two trajectories.
        phase, rate = np.meshgrid(np.linspace(0, 2*np.pi, 60, endpoint=False),
                                  np.linspace(4., 8.6, 24))
        profiles = phase.ravel()[:, None] + rate.ravel()[:, None]*time[::4]
        f, slope, _ = self._wave(np.repeat(profiles[..., None], 2, axis=-1))
        errors = ((.135 + .88*f - optic[::4, :2])**2
                  + (.12*(.88*slope*rate.ravel()[:, None, None] - optic[::4, 2:]))**2)
        best = np.argmin(errors.sum(axis=(1, 2)))
        initial_phase = phase.ravel()[best] + rate.ravel()[best]*knots

        for side in range(2):
            target = optic[:, [side, side+2]]
            n = len(knots)

            def evaluate(parameters, jacobian=False):
                phase, amp = parameters[:n], parameters[n:2*n]
                p, w = basis @ phase, derivative @ phase
                a, da = basis @ amp, derivative @ amp
                wave = np.exp(1j*p[:, None]*self.orders) * self.harmonics[side]
                f = wave.real.sum(axis=1)
                slope = -(wave.imag*self.orders).sum(axis=1)
                if jacobian:
                    curve = -(wave.real*self.orders**2).sum(axis=1)
                    zero = np.zeros_like(f)
                    jq = np.column_stack(((a*slope)[:, None]*basis, f[:, None]*basis,
                                          np.ones_like(f)))
                    jw = np.column_stack((((a*curve*w+da*slope)[:, None]*basis
                                           + (a*slope)[:, None]*derivative),
                                          (slope*w)[:, None]*basis + f[:, None]*derivative, zero))
                    return np.vstack((jq, .12*jw))
                return np.r_[parameters[-1]+a*f-target[:, 0],
                             .12*(a*slope*w+da*f-target[:, 1])]

            fit = least_squares(evaluate, np.r_[initial_phase, np.full(n, .88), .135],
                                jac=lambda p: evaluate(p, True), max_nfev=24).x
            phase, amp = fit[:n], fit[n:2*n]
            self.motion[[side, side+2, side+4, side+6, side+8, side+10]] = [
                phase[-1], derivative[-1] @ phase, spline(time[-1], 2) @ phase,
                amp[-1], derivative[-1] @ amp, fit[-1],
            ]
        self.cov[:12, :12] = np.diag(np.repeat(
            np.square([0.006, 0.045, 0.5, 0.008, 0.06, 0.001]), 2
        ))

    def _fit_encoders(self):
        enc, optic, torque = map(np.asarray, zip(*self.calibration))
        for side in range(2):
            angle = optic[:, side]
            velocity = optic[:, side+2]
            observed = enc[:, [side, side+2]].T
            valid = np.isfinite(observed)
            values = observed[valid]
            applied = torque[:, side]
            sigma = np.broadcast_to(np.array([[0.006], [0.19]]), observed.shape)[valid]

            def fit(retention):
                filtered = np.empty(len(applied))
                old = 0.
                for i, value in enumerate(applied):
                    old = retention * old + (1 - retention) * value
                    filtered[i] = old
                rate = np.diff(filtered, prepend=0) / self.dt
                regressors = np.array([
                    np.column_stack((angle, np.ones(len(angle)), filtered)),
                    np.column_stack((velocity, np.zeros(len(angle)), rate)),
                ])[valid]
                params = np.linalg.lstsq(regressors / sigma[:, None], values / sigma,
                                         rcond=None)[0]
                residual = (observed - np.array([
                    params[0]*angle + params[1] + params[2]*filtered,
                    params[0]*velocity + params[2]*rate,
                ]))
                return np.sum(np.square(residual[valid] / sigma)), params, filtered[-1], residual

            optimum = minimize_scalar(lambda alpha: fit(alpha)[0], bounds=(0.29, 0.71),
                                      method="bounded")
            _, params, self.strap[side], residual = fit(optimum.x)
            self.retention[side] = optimum.x
            self.scale[side] = np.clip(params[0], 0.93, 1.10)
            self.offset[side] = params[1]
            self.compliance[side] = np.clip(params[2], 0.0045, 0.014)
            self.noise[[side, side+2]] = np.maximum(
                np.nanstd(residual, axis=1), [0.003, 0.09]
            )
        self.calibration.clear()

    def _observe(self, observed, anatomical, strap_response):
        gait_motion = self.motion if anatomical else self._anatomical_motion()
        predicted, (f, slope, curvature) = self._gait(gait_motion)
        amp, rate = self.motion[6:8], self.motion[2:4]
        jac = np.zeros((4, 20))
        sides = np.arange(2)
        jac[sides, sides] = amp * slope
        jac[sides, 6+sides] = f
        jac[sides, 10+sides] = 1
        jac[2+sides, sides] = amp * curvature * rate + self.motion[8:10] * slope
        jac[2+sides, 2+sides] = amp * slope
        jac[2+sides, 6+sides] = slope * rate
        jac[2+sides, 8+sides] = f
        predicted += self.body[:2].ravel()
        jac[:, 14:20] = self.body_jac.reshape(4, 6)
        if anatomical:
            noise = np.array([0.0025, 0.0025, 0.045, 0.045])
        else:
            noise = self.noise
            scale = np.tile(self.scale, 2)
            jac *= scale[:, None]
            jac[sides, 10+sides] = self.scale
            jac[sides, 12+sides] = strap_response[:2] / 10
            jac[2+sides, 12+sides] = strap_response[2:] / 10
            predicted = (predicted * scale + np.r_[self.offset, [0., 0.]]
                         + strap_response * np.tile(self.compliance + self.motion[12:14]/10, 2))
            # Maintain a separate encoder slip estimate so the anatomical center stays fixed.
            predicted[:2] += self.scale * (self.motion[10:12] - self.center)
        valid = np.isfinite(observed)
        if not np.any(valid):
            return
        residual = (observed - predicted)[valid]
        jac = jac[valid]
        cross = self.cov @ jac.T
        innovation = jac @ cross
        variance = noise[valid]**2
        if not anatomical:
            normalized = np.abs(residual) / np.sqrt(variance + innovation.diagonal())
            weights = 1 + np.maximum(0, normalized - 2.0)**3
            variance = variance * weights
        gain = np.linalg.solve(innovation + np.diag(variance), cross.T).T
        delta = gain @ residual
        bounds = np.repeat([0.29, 0.17, 0.19], 2)
        updated_body = np.clip(self.motion[14:20]+delta[14:20], -bounds, bounds)
        delta[14:20] = updated_body-self.motion[14:20]
        # Carry the parameter correction into the current displacement and rate.
        self.body[:2] += self.body_jac @ delta[14:20]
        self.motion += delta
        self.cov -= gain @ cross.T
        self.cov = (self.cov + self.cov.T) * 0.5
        self.motion[2:4] = np.clip(self.motion[2:4], 3, 10)
        self.motion[6:8] = np.clip(self.motion[6:8], 0.55, 1.30)
        self.motion[12:14] = np.clip(self.motion[12:14], -4*self.compliance, 4*self.compliance)

    def estimate(self, frame):
        k, optic = frame["k"], frame["optic"]
        torque = frame["limit"] * frame["u"]
        if k == 0:
            phases = np.linspace(0, 2*np.pi, 120, endpoint=False)
            f, slope, _ = self._wave(np.column_stack((phases, phases)))
            error = ((0.135 + .88*f - optic[:2])**2
                     + (0.13*(.88*6*slope - optic[2:]))**2)
            self.motion[:2] = phases[np.argmin(error.sum(axis=1))]
            self.motion[2:4] = 6
            self.motion[6:8] = 0.88
            self.motion[10:12] = 0.135
        else:
            self.motion = self.transition @ self.motion
            self.cov = self.transition @ self.cov @ self.transition.T + self.process
        if optic is not None:
            self._observe(optic, True, None)
            self.calibration.append((frame["enc"].copy(), optic.copy(), torque.copy()))
            if k == 119:
                self._fit_passive_gait()
            if k == 299:
                self._fit_encoders()
                self.center = self.motion[10:12].copy()
                self.cov[10:12, :] = 0
                self.cov[:, 10:12] = 0
                self.cov[10:12, 10:12] = np.eye(2)*0.003**2
                self.process[10:12, 10:12] = np.eye(2)*0.00038**2
            state = optic
        else:
            change = (1-self.retention) * (torque-self.strap)
            self.strap += change
            self._observe(frame["enc"], False, np.r_[self.strap, change/self.dt])
            state, _ = self._gait(self._anatomical_motion())
            state += self.body[:2].ravel()
        self.body = self._advance_body(self.body, torque, self.body_jac)
        return np.clip(state, [-1.5, -1.5, -10, -10], [1.5, 1.5, 10, 10])

    def _anatomical_motion(self):
        motion = self.motion.copy()
        motion[10:12] = self.center
        return motion

    def _forecast(self, frame, state, nominal):
        delay = frame["d"] + 1
        g = frame["g"]
        count = delay + self.horizon
        u = frame["u"].copy()
        # The first d requests are already queued. Decisions start at k+d+1.
        queued = np.array(self.requests)
        prior_plan = np.vstack((self.plan[1:], self.plan[-1]))
        free = np.empty((self.horizon, 2))
        motion = self._anatomical_motion()
        body = self.body
        forecast_motion = np.empty((count-1, len(motion)))
        forecast_body = np.empty((count-1, 4))
        for tick in range(1, count):
            u *= 1 - g
            if tick < delay:
                u += g * queued[tick-1]
                free_start = u.copy()
            else:
                free[tick-delay] = (1-g)**(tick-delay+1)*free_start
                u += g * prior_plan[tick-delay]
            motion = self.transition @ motion
            forecast_motion[tick-1] = motion
            forecast_body[tick-1] = body[:2].ravel()
            body = self._advance_body(body, frame["limit"] * u)
        gait, _ = self._gait(forecast_motion)
        states = gait + forecast_body
        past_states = deque([self._input_history[-1], state], maxlen=2)
        past_commands = self._output_history.copy()
        past_commands.append(nominal)
        commands = np.empty((count, 2))
        commands[0] = nominal
        for i, predicted in enumerate(states):
            command = self.act(np.concatenate((*past_states, predicted, *past_commands)))
            past_states.append(predicted)
            past_commands.append(command)
            commands[i+1] = command
        return free, commands[delay:], states[delay-1:, 2:], commands[:self.horizon]

    def drive(self, frame, state, nominal):
        k = frame["k"]
        low = np.maximum(-0.95, nominal - 0.60)
        high = np.minimum(0.95, nominal + 0.60)
        if k < 300:
            request = np.clip(nominal, low, high)
        else:
            if k == 300:
                self.requests.extend(np.zeros((frame["d"], 2)))
                lag = np.arange(self.horizon)[:, None] - np.arange(self.horizon)
                g = frame["g"]
                self.motor = np.where(lag >= 0, g*(1-g)**np.maximum(0, lag), 0)
                diff = np.eye(self.horizon) - np.eye(self.horizon, k=-1)
                smooth = 0.34
                hessian = self.motor.T @ self.motor + smooth * (diff.T @ diff)
                self.hessian = hessian
                self.gradient_step = 1 / np.linalg.eigvalsh(hessian)[-1]
                self.control_fit = np.linalg.solve(hessian, self.motor.T)
                self.control_previous = np.linalg.solve(hessian, smooth*diff[0])
            previous = self.requests[-1]
            free, desired, velocity, future_nominal = self._forecast(frame, state, nominal)
            assist = np.clip(velocity/2, -1, 1)
            target = (desired + 0.45*assist)/1.45
            # The opposing-power penalty has a different slope for each torque sign.
            brake_weight = 0.60
            target = (np.maximum(0, target-brake_weight*np.maximum(0, 0.20-velocity))
                      + np.minimum(0, target+brake_weight*np.maximum(0, 0.20+velocity)))
            target = np.clip(target, -0.81, 0.81)
            unconstrained = (self.control_fit @ (target-free)
                             + self.control_previous[:, None]*previous)
            low = np.maximum(low, previous-0.40)
            high = np.minimum(high, previous+0.40)
            lower = np.maximum(-0.95, future_nominal - 0.60)
            upper = np.minimum(0.95, future_nominal + 0.60)
            lower[0], upper[0] = low, high
            # Project the quadratic motor fit onto the current and forecast request bounds.
            projected = np.clip(unconstrained, lower, upper)
            extrapolated = projected
            for iteration in range(1, 13):
                gradient = self.hessian @ (extrapolated - unconstrained)
                updated = np.clip(extrapolated-self.gradient_step*gradient, lower, upper)
                extrapolated = updated + ((iteration-1)/(iteration+2))*(updated-projected)
                projected = updated
            self.plan = projected
            request = self.plan[0].copy()
            self.requests.append(request.copy())
            while len(self.requests) > frame["d"]:
                self.requests.popleft()
        # Forecasts start from the histories of the actual nominal actor.
        self._input_history.append(state.copy())
        self._output_history.append(nominal.copy())
        return request
