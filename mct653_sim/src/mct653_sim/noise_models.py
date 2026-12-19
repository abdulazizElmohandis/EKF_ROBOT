"""
Seeded, ROS-independent sensor noise models for the MCT653 testbed.

Design rules (they are what make Monte Carlo experiments reproducible):

1. Every sensor owns an *independent* random stream derived from one master
   seed (``make_rng``). Changing e.g. the GPS rate or outage schedule never
   shifts the odometry or IMU noise sequence.
2. Noise is drawn for every sample the sensor *would* produce, even while the
   sample is suppressed (GPS outage). Two experiments that differ only in the
   outage schedule therefore see the exact same noise realisation outside it.
3. Models are pure functions of (input sample, dt, rng state): no wall-clock,
   no ROS. Given the same input stream and seed they are bit-reproducible.
4. Each model draws a FIXED number of standard normals per sample and scales
   them by the configured std, regardless of whether a std is zero. Two
   experiments with different noise *levels* but the same seed therefore use
   common random numbers (variance reduction for paired comparisons).

The *true* noise parameters live here. The covariance the estimator is TOLD
about ("assumed" covariance) is configured separately in sensor_noise.yaml, so
filter consistency under mis-specified noise can be studied.
"""
import math

import numpy as np

# Stable stream identifiers. Never renumber: it would change every realisation.
STREAM_IDS = {
    "odom": 1,
    "imu": 2,
    "gps": 3,
    # Added for the 'field' realism layer. Separate streams, so enabling or
    # disabling slip / yaw drift never changes the odom / imu / gps noise.
    "slip": 4,
    "yawbias": 5,
}

# WGS-84 ellipsoid
_WGS84_A = 6378137.0
_WGS84_E2 = 6.69437999014e-3


def make_rng(seed, stream):
    """Independent, reproducible numpy Generator for one named sensor stream."""
    if stream not in STREAM_IDS:
        raise ValueError("unknown noise stream '%s'" % stream)
    seq = np.random.SeedSequence(entropy=int(seed), spawn_key=(STREAM_IDS[stream],))
    return np.random.default_rng(seq)


def wrap_angle(a):
    """Wrap an angle to [-pi, pi)."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# --------------------------------------------------------------------------- #
#  Generic stochastic processes
# --------------------------------------------------------------------------- #
class RandomWalk(object):
    """Bias random walk: b_k = b_{k-1} + sigma_rw * sqrt(dt) * w,  b_0 ~ N(0, sigma0^2)."""

    def __init__(self, rng, initial_std, walk_std, size=1):
        self._rng = rng
        self._walk_std = float(walk_std)
        self.value = float(initial_std) * rng.standard_normal(size)

    def step(self, dt):
        w = self._rng.standard_normal(self.value.shape)
        if dt > 0.0:
            self.value = self.value + self._walk_std * math.sqrt(dt) * w
        return self.value


class GaussMarkov(object):
    """First-order Gauss-Markov process (exponentially correlated noise).

    Stationary std ``sigma`` and correlation time ``tau`` [s]. Exact
    discretisation: b_k = phi b_{k-1} + sigma sqrt(1 - phi^2) w, phi = exp(-dt/tau).
    sigma = 0 disables the process (always zero).
    """

    def __init__(self, rng, sigma, tau, size=1):
        self._rng = rng
        self._sigma = float(sigma)
        self._tau = float(tau)
        if self._sigma > 0.0 and self._tau <= 0.0:
            raise ValueError("Gauss-Markov correlation time must be > 0")
        self.value = self._sigma * rng.standard_normal(size)

    def step(self, dt):
        w = self._rng.standard_normal(self.value.shape)
        if self._sigma > 0.0 and dt > 0.0:
            phi = math.exp(-dt / self._tau)
            self.value = phi * self.value + self._sigma * math.sqrt(1.0 - phi * phi) * w
        return self.value


# --------------------------------------------------------------------------- #
#  Sensor models
# --------------------------------------------------------------------------- #
class WheelSlip(object):
    """Per-wheel longitudinal slip ratio s_i(t) = s_run_i + g_i(t)   (dimensionless).

    * s_run_i ~ N(0, run_std^2), drawn ONCE per run: soil / load condition of that
      run (a different but reproducible value per Monte Carlo seed).
    * g_i(t): first-order Gauss-Markov (stationary std ``gm_std``, correlation
      time ``tau`` [s]): slowly varying traction (soil patches, residue, moisture).
    A wheel with slip s_i travels (1 - s_i) of what its encoder reports, so the
    measured rim speed is v_i' = v_i (1 +- s_i); the sign is irrelevant for a
    zero-mean process and we apply it as a multiplicative error (1 - s_i).
    Std 0 disables slip exactly (the factor is then 1.0 - 0.0).
    Fixed draws per call: 2 (one per wheel), regardless of the configuration.
    """

    def __init__(self, rng, run_std, gm_std, tau):
        n = rng.standard_normal(2)
        self.run = float(run_std) * n
        self._gm = GaussMarkov(rng, gm_std, tau, size=2)
        self.value = self.run + self._gm.value

    def step(self, dt):
        """Advance by dt and return the current (left, right) slip ratios."""
        self.value = self.run + self._gm.step(dt)
        return self.value


class WheelOdometryNoise(object):
    """Wheel-level odometry error model for a differential-drive robot.

    The noise-free body twist (v, w) is converted into left/right wheel rim
    speeds, corrupted, and converted back:

        v_i' = v_i * (1 + scale_error_i) + N(0, speed_noise_std^2)

    ``scale_error_*`` model systematic errors (tyre radius calibration) and
    produce deterministic drift. ``scale_error_std`` adds a random calibration
    error per wheel, drawn ONCE per run from the odometry stream (a different
    but reproducible calibration for each Monte Carlo seed); the effective
    scale errors are exposed as ``left_scale`` / ``right_scale``.
    ``speed_noise_std`` models random encoder / slip noise. The corrupted twist is integrated (exact arc integration) into
    a dead-reckoned wheel-only pose so the message is a complete odometry.
    """

    def __init__(self, rng, wheel_separation, left_scale_error, right_scale_error, speed_noise_std,
                 scale_error_std=0.0, slip=None):
        self._rng = rng
        self._slip = slip           # optional WheelSlip (own random stream)
        self._b = float(wheel_separation)
        n = rng.standard_normal(2)          # always drawn: keeps the stream layout fixed
        self._kl = float(left_scale_error) + float(scale_error_std) * n[0]
        self._kr = float(right_scale_error) + float(scale_error_std) * n[1]
        self.left_scale, self.right_scale = self._kl, self._kr
        self._sigma = float(speed_noise_std)
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0

    def corrupt(self, v, w, dt=0.0):
        """Return the noisy (v, w) body twist. ``dt`` advances the slip process."""
        vl = v - 0.5 * w * self._b
        vr = v + 0.5 * w * self._b
        n = self._rng.standard_normal(2)
        sl, sr = (0.0, 0.0) if self._slip is None else self._slip.step(dt)
        vl = vl * (1.0 + self._kl - sl) + self._sigma * n[0]
        vr = vr * (1.0 + self._kr - sr) + self._sigma * n[1]
        return 0.5 * (vl + vr), (vr - vl) / self._b

    def integrate(self, v, w, dt):
        """Advance the wheel-only dead-reckoning pose with a constant twist over dt."""
        if dt <= 0.0:
            return self.x, self.y, self.yaw
        dth = w * dt
        if abs(dth) < 1e-9:
            self.x += v * dt * math.cos(self.yaw)
            self.y += v * dt * math.sin(self.yaw)
        else:
            r = v / w
            self.x += r * (math.sin(self.yaw + dth) - math.sin(self.yaw))
            self.y -= r * (math.cos(self.yaw + dth) - math.cos(self.yaw))
        self.yaw = wrap_angle(self.yaw + dth)
        return self.x, self.y, self.yaw


class ImuNoise(object):
    """IMU error model (AHRS-style yaw + gyro + accelerometer).

    * yaw:  yaw' = yaw + yaw_bias + d(t) + N(0, yaw_noise_std^2)  (magnetometer-like);
            d(t) = slowly varying Gauss-Markov heading bias (soft/hard iron, motor
            fields, steel structures); optional, own random stream
    * gyro: w'   = w + b_g + N(0, gyro_noise_std^2),  b_g random walk
    * acc:  a'   = a + N(0, accel_noise_std^2)
    Roll and pitch receive white noise of ``rollpitch_noise_std``.
    """

    def __init__(self, rng, yaw_noise_std, yaw_bias, rollpitch_noise_std,
                 gyro_noise_std, gyro_bias_initial_std, gyro_bias_walk_std, accel_noise_std,
                 yaw_drift=None):
        self._rng = rng
        self._yaw_drift = yaw_drift   # optional GaussMarkov (own stream): magnetometer bias
        self._yaw_std = float(yaw_noise_std)
        self._yaw_bias = float(yaw_bias)
        self._rp_std = float(rollpitch_noise_std)
        self._gyro_std = float(gyro_noise_std)
        self._acc_std = float(accel_noise_std)
        # Bias process is created first so its draws never depend on other settings.
        self.gyro_bias = RandomWalk(rng, gyro_bias_initial_std, gyro_bias_walk_std, size=3)

    def corrupt(self, roll, pitch, yaw, gyro, accel, dt):
        """gyro/accel: length-3 sequences. Returns (roll, pitch, yaw, gyro', accel')."""
        bias = self.gyro_bias.step(dt)
        # Fixed draw layout per sample: 3 attitude, 3 gyro, 3 accel.
        n_att = self._rng.standard_normal(3)
        n_gyr = self._rng.standard_normal(3)
        n_acc = self._rng.standard_normal(3)
        roll_n = roll + self._rp_std * n_att[0]
        pitch_n = pitch + self._rp_std * n_att[1]
        drift = 0.0 if self._yaw_drift is None else float(self._yaw_drift.step(dt)[0])
        yaw_n = wrap_angle(yaw + self._yaw_bias + drift + self._yaw_std * n_att[2])
        gyro_n = np.asarray(gyro, dtype=float) + bias + self._gyro_std * n_gyr
        accel_n = np.asarray(accel, dtype=float) + self._acc_std * n_acc
        return roll_n, pitch_n, yaw_n, gyro_n, accel_n


class GpsNoise(object):
    """GNSS position error in local ENU metres.

    error = white N(0, horizontal_noise_std^2) (E, N), N(0, vertical_noise_std^2) (U)
          + Gauss-Markov bias (bias_std, bias_tau) per axis (horizontal only).
    """

    def __init__(self, rng, horizontal_noise_std, vertical_noise_std, bias_std, bias_tau):
        self._rng = rng
        self._h = float(horizontal_noise_std)
        self._v = float(vertical_noise_std)
        self.bias = GaussMarkov(rng, bias_std, bias_tau, size=2)

    def sample_enu(self, dt):
        """Return the (east, north, up) error [m] for one fix."""
        b = self.bias.step(dt)
        n = self._rng.standard_normal(3)
        return (b[0] + self._h * n[0], b[1] + self._h * n[1], self._v * n[2])


def enu_offset_to_geodetic(lat_deg, lon_deg, alt, de, dn, du):
    """Apply a small ENU offset [m] to a WGS-84 geodetic position.

    Uses the local meridian / prime-vertical radii of curvature; the error of
    this linearisation is < 1 mm for offsets below ~100 m.
    """
    lat = math.radians(lat_deg)
    s2 = math.sin(lat) ** 2
    rn = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * s2)                       # prime vertical
    rm = _WGS84_A * (1.0 - _WGS84_E2) / (1.0 - _WGS84_E2 * s2) ** 1.5    # meridian
    dlat = dn / (rm + alt)
    dlon = de / ((rn + alt) * math.cos(lat))
    return lat_deg + math.degrees(dlat), lon_deg + math.degrees(dlon), alt + du


# --------------------------------------------------------------------------- #
#  Timing helpers
# --------------------------------------------------------------------------- #
class RateLimiter(object):
    """Deterministic, timestamp-driven down-sampler.

    Accepts a sample when its stamp reaches the next due time, then schedules
    the following one exactly one period later (no drift). If the output rate
    does not divide the input rate, the output period jitters by at most one
    input period while the long-run mean rate is exact.
    """

    def __init__(self, rate_hz):
        if rate_hz <= 0:
            raise ValueError("rate must be > 0")
        self.period = 1.0 / float(rate_hz)
        self._next = None
        # tolerance absorbs floating-point error in sim-time stamps
        self._eps = 1e-6

    def accept(self, t):
        if self._next is None:
            self._next = t + self.period
            return True
        if t + self._eps >= self._next:
            self._next += self.period
            if self._next <= t:      # input gap longer than one period: resync
                self._next = t + self.period
            return True
        return False


class OutageSchedule(object):
    """GPS outage windows [start, end) in seconds relative to experiment start."""

    def __init__(self, windows):
        self.windows = []
        for w in windows or []:
            if len(w) != 2 or float(w[1]) <= float(w[0]):
                raise ValueError("invalid outage window %r (need [start, end] with end > start)" % (w,))
            self.windows.append((float(w[0]), float(w[1])))
        self.windows.sort()
        for (a0, a1), (b0, b1) in zip(self.windows, self.windows[1:]):
            if b0 < a1:
                raise ValueError("outage windows overlap: %r and %r" % ((a0, a1), (b0, b1)))

    def window_index(self, t_rel):
        """Index of the active window, or -1 if GPS is available (or t_rel unknown)."""
        if t_rel is None:
            return -1
        for i, (a, b) in enumerate(self.windows):
            if a <= t_rel < b:
                return i
        return -1
