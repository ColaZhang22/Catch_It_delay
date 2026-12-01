"""Cloud-side physics filter: per-frame 3-D ball measurements -> (p, v) for the teacher.

The teacher needs the object's velocity, which no single frame contains. Rather
than learning it (the GRU route over-fits: its effective sample count is the
number of episodes), it is fitted from consecutive positions with the true
flight model, measured in this simulator to be exact:

    a = (0, 0, -g) - k v          (linear damping of the free joint; no air)

with k = damping / mass constant per env (0.14..0.57) and g = 9.81 +/- 0.5 per
episode. Both are filter states, because an unmodelled 10% velocity bias costs
13-32 pp of success (outputs/state_noise).

Phases:
  static   the object is held still for 0.5-0.75 s; v = 0, p is averaged.
  flight   entered when a measurement leaves the static gate. The release time
           inside the last frame is unknown, so the first velocity estimate is
           a Gaussian mixture over it, combined with a throw prior.
  contact  a measurement far outside the ballistic prediction (the hand) inflates
           the covariance so the filter follows the measurements instead.

State is in the world frame; the output is converted to the teacher's frame
(arm_base position, base yaw) and its velocity is the same finite difference
the env computes, so the two are directly comparable.
"""
from __future__ import annotations

import math

import numpy as np

DT = 0.04                        # one control step (20 x 2 ms)
CHI2_3_999 = 16.27               # 3-dof chi-square 99.9%
CHI2_3_9999 = 21.11

# Priors, from the env's own sampling ranges (DcmmCfg / random_object_pose).
K_RANGE = (0.005 / 0.035, 0.02 / 0.035)
G_RANGE = (9.81 - 0.5, 9.81 + 0.5)


def _uniform_moments(lo, hi):
    return 0.5 * (lo + hi), (hi - lo) / math.sqrt(12.0)


def _throw_velocity_samples(n=20000, seed=0):
    """Throw velocity before the position-dependent offsets (world frame)."""
    rng = np.random.RandomState(seed)
    r = 1 + rng.rand(n)
    alpha = math.pi * (rng.rand(n) / 6 + 5 / 12)
    vx = r * np.cos(alpha)
    vy = -r * np.sin(alpha)
    vz = 0.5 * rng.rand(n) + 2.0
    return np.stack([vx, vy, vz], 1)


_V_SAMPLES = _throw_velocity_samples()


def throw_prior(p_static: np.ndarray, informed: bool = True):
    """Prior on the throw velocity. ``informed`` conditions on the held
    position exactly as the env does (y > 2.25 -> vy -= 0.4; z < 1 -> vz += 1).
    The uninformed prior is a broad generic one, for the ablation."""
    if not informed:
        return np.array([0.0, -1.0, 2.5]), np.diag([1.5, 1.5, 1.5]) ** 2
    s = _V_SAMPLES.copy()
    if p_static[1] > 2.25:
        s[:, 1] -= 0.4
    if p_static[2] < 1.0:
        s[:, 2] += 1.0
    return s.mean(0), np.cov(s.T)


def propagate(x: np.ndarray, dt: float) -> np.ndarray:
    """Exact flight model over dt (dt may be negative)."""
    p, v, k, g = x[:3], x[3:6], max(x[6], 0.0), x[7]
    out = x.copy()
    if k < 1e-6:
        a = np.array([0.0, 0.0, -g])
        out[:3] = p + v * dt + 0.5 * a * dt * dt
        out[3:6] = v + a * dt
        return out
    vinf = np.array([0.0, 0.0, -g / k])
    e = math.exp(-k * dt)
    out[3:6] = vinf + (v - vinf) * e
    out[:3] = p + vinf * dt + (v - vinf) * (1 - e) / k
    return out


def _jacobian(x, dt, eps=1e-6):
    J = np.empty((8, 8))
    for i in range(8):
        d = np.zeros(8)
        d[i] = eps
        J[:, i] = (propagate(x + d, dt) - propagate(x - d, dt)) / (2 * eps)
    return J


class BallEKF:
    """One environment's filter. Call ``step(z, R)`` once per control step, with
    ``z=None`` when no measurement arrived; then ``output(...)``."""

    def __init__(self, drag: bool = True, informed_prior: bool = True,
                 detect_throw: bool = True, q_v: float = 0.02,
                 maneuver_std: float = 2.0, carry_k=None, robust_attach: bool = False,
                 grasp_prior=None, gap_window: bool = False):
        """``robust_attach``: once the object is in the hand, treat the hand
        (known from proprioception) as the model and vision as a check --
        offset updated by a gated Kalman step that respects R, and detached
        only after three precise, mutually consistent disagreements. Needed
        with a learned measurer, whose in-hand failures (the mask grabs the
        fingers, depth off by 0.2-0.3 m) the old fixed-gain update absorbed."""
        self.robust_attach = robust_attach
        # ``gap_window``: the release-time hypotheses span every step since the
        # last measurement of the held object (+1), instead of a fixed two
        # frames. Identical when every frame arrives; needed when frames are
        # skipped (capacity-limited uplink, eval_pipeline.py ..._c<Mb/s>).
        self.gap_window = gap_window
        # (mean, cov) of a caught object in the wrist frame (tools/grasp_prior.py):
        # where to put it when it disappears into the hand unseen
        self.grasp_prior = grasp_prior
        self.drag, self.informed = drag, informed_prior
        self.detect_throw = detect_throw
        self.q_v, self.maneuver_std = q_v, maneuver_std
        k0, ks = _uniform_moments(*K_RANGE)
        if carry_k is not None:                       # (mean, std) from earlier episodes
            k0, ks = carry_k
        self.k_prior = (k0, ks) if drag else (0.0, 0.0)
        self.g_prior = _uniform_moments(*G_RANGE)
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(self):
        self.mode = "empty"                          # empty -> static -> flight
        self.x = np.zeros(8)
        self.P = np.eye(8)
        self.n_static = 0
        self.n_since_static = 0       # steps since the last held measurement
        self.contact_steps = 0
        self.t_rel = 0.0              # time since release, at the filter's time
        self.p_static = None
        self.offset = None            # ball in the hand frame while attached
        self.P_off = None
        self.n_out = 0
        self.last_out = None

    def _flight_init_generic(self, z, R):
        """No throw detection: start in flight with a broad prior from frame 0."""
        mu, cov = throw_prior(z, informed=False)
        self.x = np.r_[z, np.zeros(3), self.k_prior[0], self.g_prior[0]]
        self.P = np.diag(np.r_[np.diag(R), np.full(3, 1.5 ** 2),
                               max(self.k_prior[1], 1e-9) ** 2, self.g_prior[1] ** 2])
        self.mode = "flight"
        self.t_rel = 10.0

    def _start_flight(self, z, R):
        """Released somewhere in the last two frames: mixture over release time."""
        m_s, P_s = self.x[:3].copy(), self.P[:3, :3].copy()
        mu, Sv = throw_prior(m_s, self.informed)
        k, g = self.k_prior[0], self.g_prior[0]
        a0 = np.array([0.0, 0.0, -g]) - k * mu
        Sn = P_s + R
        Sv_inv = np.linalg.inv(Sv)
        Sn_inv = np.linalg.inv(Sn)
        n = max(self.n_since_static, 1) if self.gap_window else 1
        n_hyp = 20 if n <= 1 else 10 * (n + 1)
        taus = np.linspace((n + 1) * DT / n_hyp, (n + 1) * DT, n_hyp)
        logw, means, covs = [], [], []
        for tau in taus:
            y = z - m_s - 0.5 * a0 * tau * tau
            C = tau * tau * Sv + Sn                  # marginal cov of y given tau
            r = y - tau * mu
            _, logdet = np.linalg.slogdet(C)
            logw.append(-0.5 * (r @ np.linalg.solve(C, r) + logdet))
            Sp = np.linalg.inv(Sv_inv + tau * tau * Sn_inv)
            mv = Sp @ (Sv_inv @ mu + tau * Sn_inv @ y)
            # joint (p, v) at the measurement time given tau
            mp = m_s + tau * mv + 0.5 * a0 * tau * tau
            J = np.vstack([tau * np.eye(3), np.eye(3)])
            cov = J @ Sp @ J.T
            cov[:3, :3] += P_s
            # mv is the release velocity; the state is at the measurement time
            means.append(np.r_[mp, mv + a0 * tau])
            covs.append(cov)
        logw = np.array(logw)
        w = np.exp(logw - logw.max())
        w /= w.sum()
        self.t_rel = float(w @ taus)
        self.p_static = m_s
        m = sum(wi * mi for wi, mi in zip(w, means))
        C = sum(wi * (Ci + np.outer(mi - m, mi - m)) for wi, mi, Ci in zip(w, means, covs))
        self.x = np.r_[m, k, g]
        self.P = np.zeros((8, 8))
        self.P[:6, :6] = C
        self.P[6, 6] = max(self.k_prior[1], 1e-9) ** 2
        self.P[7, 7] = self.g_prior[1] ** 2
        self.mode = "flight"
        # the release measurement itself is used once more as a regular update
        self._update(z, R)

    def _Q(self):
        q = np.zeros(8)
        q[:3] = (0.1 * self.q_v * DT) ** 2
        q[3:6] = self.q_v ** 2
        q[6] = (1e-3 if self.drag else 0.0) ** 2
        q[7] = 1e-3 ** 2
        return np.diag(q)

    def _update(self, z, R, allow_maneuver=False):
        H = np.zeros((3, 8))
        H[:, :3] = np.eye(3)
        nu = z - self.x[:3]
        S = self.P[:3, :3] + R
        nis = float(nu @ np.linalg.solve(S, nu))
        if self.robust_attach and nis > CHI2_3_9999 and not self._precise(R):
            return nis                   # far off the arc and unsure of itself: drop it
        if allow_maneuver and nis > CHI2_3_9999:
            # off the ballistic arc: the hand has it. Follow the measurements.
            self.P[3:6, 3:6] += self.maneuver_std ** 2 * np.eye(3)
            self.P[:3, :3] += 0.05 ** 2 * np.eye(3)
            S = self.P[:3, :3] + R
            self.contact_steps += 1
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ nu
        I_KH = np.eye(8) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T      # Joseph form
        if not self.drag:
            self.x[6] = 0.0
        return nis

    # ------------------------------------------------------------------ #
    # attach when the ball is predicted inside the hand and the arc no longer
    # explains things (lost from view, or a measurement far off the parabola)
    ATTACH_RADIUS = 0.15
    DETACH_GATE = 0.08

    def _attach(self, hand, unseen=False):
        pos, Rm = hand
        if unseen and self.robust_attach and self.grasp_prior is not None:
            # caught out of sight: extrapolating the flight would put it one
            # step of travel (~10 cm) past where the hand stopped it
            self.offset = np.array(self.grasp_prior[0], dtype=float)
            self.P_off = np.array(self.grasp_prior[1], dtype=float)
        else:
            self.offset = Rm.T @ (self.x[:3] - pos)
            self.P_off = np.eye(3) * 0.02 ** 2
        self.n_out = 0
        self.mode = "attached"

    def _detach(self, z, R):
        self.x[:3] = z
        self.x[3:6] = 0.0
        self.P = np.diag(np.r_[np.diag(R), np.full(3, 1.0),
                               max(self.k_prior[1], 1e-9) ** 2, self.g_prior[1] ** 2])
        self.mode, self.t_rel = "flight", 10.0

    PRECISE = 0.02        # a measurement whose largest std is below this is trusted

    def _precise(self, R):
        return math.sqrt(max(np.linalg.eigvalsh(R).max(), 0.0)) < self.PRECISE

    def _attached_step_robust(self, z, R, hand):
        """The measurer's own sigma decides who wins a disagreement: a precise
        measurement is believed (the hand knocked the object, or the attach
        offset was off -> re-attach there, or detach if it is no longer at the
        hand); an imprecise one (fingers mistaken for the object: depth off by
        0.2-0.3 m, sigma_z 0.1-0.25 m) is ignored and the hand carries it."""
        pos, Rm = hand
        self.P_off = self.P_off + np.eye(3) * 0.005 ** 2        # slip in the grasp
        if z is None:
            return
        m = Rm.T @ (z - pos)
        Rh = Rm.T @ R @ Rm
        nu = m - self.offset
        S = self.P_off + Rh
        if float(nu @ np.linalg.solve(S, nu)) <= CHI2_3_999:
            K = self.P_off @ np.linalg.inv(S)
            self.offset = self.offset + K @ nu
            self.P_off = (np.eye(3) - K) @ self.P_off
            return
        if not self._precise(R):
            return
        if np.linalg.norm(z - pos) < self.ATTACH_RADIUS + 0.05:
            self.offset = m
            self.P_off = np.eye(3) * 0.01 ** 2
        else:
            self._detach(z, R)

    def _attached_step(self, z, R, hand):
        if self.robust_attach:
            return self._attached_step_robust(z, R, hand)
        pos, Rm = hand
        pred = pos + Rm @ self.offset
        if z is None:
            return
        if np.linalg.norm(z - pred) > self.DETACH_GATE + 3 * math.sqrt(np.trace(R) / 3):
            # it left the hand: back to flight, velocity unknown
            self.x[:3] = z
            self.x[3:6] = 0.0
            self.P = np.diag(np.r_[np.diag(R), np.full(3, 1.0),
                                   max(self.k_prior[1], 1e-9) ** 2, self.g_prior[1] ** 2])
            self.mode, self.t_rel = "flight", 10.0
            return
        self.offset = 0.7 * self.offset + 0.3 * (Rm.T @ (z - pos))

    def step(self, z, R, hand=None):
        """Advance one control step; z (3,) world position or None. ``hand`` is
        (position, rotation matrix) of the wrist at the measurement time, known
        from proprioception."""
        if self.mode == "attached":
            self._attached_step(z, R, hand)
            return
        if self.mode == "empty":
            if z is None:
                return
            if not self.detect_throw:
                self._flight_init_generic(z, R)
                return
            self.x = np.r_[z, np.zeros(3), self.k_prior[0], self.g_prior[0]]
            self.P = np.diag(np.r_[np.diag(R), np.zeros(3),
                                   max(self.k_prior[1], 1e-9) ** 2, self.g_prior[1] ** 2])
            self.mode, self.n_static = "static", 1
            self.n_since_static = 0
            return

        if self.mode == "static":
            self.n_since_static += 1
            if z is None:
                return
            nu = z - self.x[:3]
            S = self.P[:3, :3] + R
            nis = float(nu @ np.linalg.solve(S, nu))
            # every throw goes up (vz >= 2 m/s): require an upward move too
            if nis > CHI2_3_999 and nu[2] > 2.0 * math.sqrt(S[2, 2]):
                self._start_flight(z, R)
                return
            # held still: plain averaging
            K = self.P[:3, :3] @ np.linalg.inv(S)
            self.x[:3] += K @ nu
            self.P[:3, :3] = (np.eye(3) - K) @ self.P[:3, :3]
            self.n_static += 1
            self.n_since_static = 0
            return

        # flight
        F = _jacobian(self.x, DT)
        self.x = propagate(self.x, DT)
        self.P = F @ self.P @ F.T + self._Q()
        self.t_rel += DT
        near = hand is not None and \
            np.linalg.norm(self.x[:3] - hand[0]) < self.ATTACH_RADIUS
        if z is None:
            if near:
                self._attach(hand, unseen=True)
            return
        before = self.contact_steps
        x_pred, P_pred = self.x.copy(), self.P.copy()
        self._update(z, R, allow_maneuver=True)
        if near and self.contact_steps > before:
            if self.robust_attach:
                # the off-arc measurement triggered the attach. Precise: the
                # hand really deflected the object, attach where it was seen.
                # Imprecise: likely the fingers, attach at the prediction.
                if self._precise(R):
                    self.x[:3] = z
                    self._attach(hand)
                else:
                    self.x, self.P = x_pred, P_pred
                    self._attach(hand, unseen=True)
            else:
                self._attach(hand)

    def output(self, steps_ahead: int, hand_now=None):
        """World (p_now, p_prev): the ball ``steps_ahead`` control steps after
        the filter's time, and one control step before that, in the same sense
        as the env's finite-difference velocity."""
        if self.mode == "attached" and hand_now is not None:
            p = hand_now[0] + hand_now[1] @ self.offset
            prev = p if self.last_out is None else self.last_out
        elif self.mode != "flight":
            p = self.x[:3].copy()
            prev = p
        else:
            x = self.x
            for _ in range(steps_ahead):
                x = propagate(x, DT)
            p = x[:3].copy()
            if self.t_rel + steps_ahead * DT < DT and self.p_static is not None:
                prev = self.p_static          # one frame ago it was still held
            else:
                prev = propagate(x, -DT)[:3]
        self.last_out = p
        return p, prev


# ---------------------------------------------------------------------- #
# frame conversion: world -> what the teacher sees
# ---------------------------------------------------------------------- #

def to_teacher_frame(p_world: np.ndarray, arm_base: np.ndarray, yaw: float) -> np.ndarray:
    """Same as DcmmVecEnv._get_relative_object_pos3d."""
    dx, dy = p_world[0] - arm_base[0], p_world[1] - arm_base[1]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([dx * c + dy * s, -dx * s + dy * c, p_world[2] - arm_base[2]])
