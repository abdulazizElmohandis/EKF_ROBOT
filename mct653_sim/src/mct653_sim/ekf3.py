"""
Custom 3-state planar EKF  x = [x, y, theta]  (ROS-independent, pure numpy).

Model sources (attribution): the structure follows the four-state EKF of
Odry et al. (2022), reduced to a planar pose [x, y, theta]; the multi-rate
handling (a fast dead-reckoning prediction driven by odometry, slower absolute
corrections applied only when a fresh measurement exists) follows the dual-rate
timing principle of Pizá et al. (2022). No code from those papers is used.

Motion model (unicycle, midpoint rule), inputs u = [v, w] from odometry or gyro:
    th_m = th + w dt / 2
    x'   = x + v dt cos(th_m)
    y'   = y + v dt sin(th_m)
    th'  = th + w dt
Explicit Jacobians:
    F = dx'/dstate = [[1, 0, -v dt sin th_m], [0, 1, v dt cos th_m], [0, 0, 1]]
    G = dx'/du     = [[dt cos th_m, -v dt^2 sin th_m / 2],
                      [dt sin th_m,  v dt^2 cos th_m / 2],
                      [0,            dt                 ]]
Process noise  Q = G diag(sv^2, sw^2) G^T + diag(q_pos, q_pos, q_yaw) dt
    (sv, sw: the input noise the sensor REPORTS = the 'assumed' covariance;
     samples are independent, so no extra dt scaling of the input term).
Measurements (linear, explicit H):
    GPS   z = [x, y]       H = [[1,0,0],[0,1,0]],  R = sigma_gps^2 I
    yaw   z = theta        H = [0,0,1],            R = sigma_yaw^2   (innovation wrapped)
Covariance update uses the Joseph form. The innovation nu and its covariance
S = H P H^T + R are returned, so the TRUE NIS = nu^T S^-1 nu is available.
"""
import math

import numpy as np


def wrap(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class Ekf3(object):

    def __init__(self, x0, p0_diag, q_pos, q_yaw):
        self.x = np.asarray(x0, dtype=float).copy()
        self.P = np.diag(np.asarray(p0_diag, dtype=float))
        self.q = np.array([q_pos, q_pos, q_yaw], dtype=float)   # [m^2/s, m^2/s, rad^2/s]

    def copy(self):
        c = Ekf3.__new__(Ekf3)
        c.x, c.P, c.q = self.x.copy(), self.P.copy(), self.q
        return c

    # ------------------------------------------------------------------ #
    def predict(self, v, w, dt, sv, sw):
        """Propagate by dt with constant body twist (v, w) of std (sv, sw)."""
        if dt <= 0.0:
            return
        th = self.x[2]
        thm = th + 0.5 * w * dt
        c, s = math.cos(thm), math.sin(thm)
        F = np.array([[1.0, 0.0, -v * dt * s],
                      [0.0, 1.0, v * dt * c],
                      [0.0, 0.0, 1.0]])
        G = np.array([[dt * c, -0.5 * v * dt * dt * s],
                      [dt * s, 0.5 * v * dt * dt * c],
                      [0.0, dt]])
        Q = G @ np.diag([sv * sv, sw * sw]) @ G.T + np.diag(self.q * dt)
        self.x = np.array([self.x[0] + v * dt * c, self.x[1] + v * dt * s, wrap(th + w * dt)])
        self.P = F @ self.P @ F.T + Q
        self.P = 0.5 * (self.P + self.P.T)

    def _update(self, nu, H, R):
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ nu
        self.x[2] = wrap(self.x[2])
        I_KH = np.eye(3) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T          # Joseph form
        self.P = 0.5 * (self.P + self.P.T)
        return S

    def update_gps(self, z_xy, sigma):
        """Absolute position fix. Returns (nu[2], S[2x2], NIS)."""
        H = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        R = np.eye(2) * sigma * sigma
        nu = np.asarray(z_xy, dtype=float) - H @ self.x
        S = H @ self.P @ H.T + R                                 # prior S (before the update)
        nis = float(nu @ np.linalg.solve(S, nu))
        self._update(nu, H, R)
        return nu, S, nis

    def update_yaw(self, z_yaw, sigma):
        """Absolute heading (AHRS / magnetometer). Returns (nu, S, NIS) with scalar nu, S."""
        H = np.array([[0.0, 0.0, 1.0]])
        R = np.array([[sigma * sigma]])
        nu = np.array([wrap(z_yaw - self.x[2])])
        S = H @ self.P @ H.T + R
        nis = float(nu @ np.linalg.solve(S, nu))
        self._update(nu, H, R)
        return float(nu[0]), float(S[0, 0]), nis
