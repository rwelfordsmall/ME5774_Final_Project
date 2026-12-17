"""UR10e motion: damped-least-squares IK, dome-clamped transits, weld grasping, payload feed-forward."""
import math

import mujoco
import numpy as np

HOME = np.array([-math.pi / 2, -math.pi / 2, math.pi / 2, -math.pi / 2, -math.pi / 2, 0.0])
TOOL_DOWN = np.diag([1.0, -1.0, -1.0])  # attachment_site frame when tool points straight down, yaw 0
GAP = 0.12  # vacuum gripper length: box top sits this far below flange
G = 9.81
PENETRATION = 0.0005  # m: contacts deeper than 0.5 mm count as collisions (rest contacts sink ~0.1 mm)
# Measured UR10e vertical reach dome (tool-down max z vs horizontal radius r)
_DOME_R = (0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20)
_DOME_Z = (1.92, 1.89, 1.83, 1.75, 1.67, 1.62, 1.56, 1.50, 1.44, 1.36, 1.26)


def _dome(r):
    return float(np.interp(r, _DOME_R, _DOME_Z))


def rotz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def near(cur, ang):
    """Angle equal to `ang` mod pi (boxes are 180-deg symmetric) closest to `cur`."""
    return cur + (ang - cur + math.pi / 2) % math.pi - math.pi / 2


def weld_on(m, d, eq):
    """Activate weld `eq` holding body1 at its current pose relative to body2."""
    b0, b1 = m.eq_obj1id[eq], m.eq_obj2id[eq]
    q0inv, rel = np.zeros(4), np.zeros(4)
    mujoco.mju_negQuat(q0inv, d.xquat[b0])
    mujoco.mju_mulQuat(rel, q0inv, d.xquat[b1])
    m.eq_data[eq, :3] = 0
    m.eq_data[eq, 3:6] = d.xmat[b0].reshape(3, 3).T @ (d.xpos[b1] - d.xpos[b0])
    m.eq_data[eq, 6:10] = rel
    m.eq_data[eq, 10] = 1
    d.eq_active[eq] = 1


class Robot:
    def __init__(self, m, d, vmax=2.0, on_step=None, descent=0.5):
        self.m, self.d, self.vmax, self.on_step = m, d, vmax, on_step
        self.descent = descent  # half-speed vertical descent cuts servo lag from ~5 mm to ~2 mm
        self.site = m.site("attachment_site").id
        self.wrist = m.body("wrist_3_link").id
        self.link_mask = np.zeros(m.nbody, bool)
        self.link_mask[m.body("shoulder_link").id:self.wrist + 1] = True
        self.qadr, self.dadr = m.jnt_qposadr[:6], m.jnt_dofadr[:6]
        self.scratch = mujoco.MjData(m)
        self.payload = None
        self.collisions = 0
        self.carried, self.carried_ok, self.carried_floor = None, set(), None
        self.stats = []
        d.qpos[self.qadr] = HOME
        d.ctrl[:6] = HOME
        mujoco.mj_forward(m, d)

    def q(self):
        return self.d.qpos[self.qadr].copy()

    def tool_yaw(self):
        R = self.d.site_xmat[self.site].reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def ik(self, pos, yaw, q0, iters=200):
        """Damped-least-squares IK putting the tool at `pos` pointing down with `yaw`, seeded at q0."""
        m, d, s = self.m, self.scratch, self.site
        qt, qc, qe = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(qt, (rotz(yaw) @ TOOL_DOWN).ravel())
        jp, jr, er = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros(3)
        lo, hi = m.jnt_range[:6].T
        q = q0.copy()
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)  # required before mj_jacSite
            ep = pos - d.site_xpos[s]
            mujoco.mju_mat2Quat(qc, d.site_xmat[s])
            mujoco.mju_negQuat(qe, qc)
            mujoco.mju_mulQuat(qe, qt, qe.copy())
            mujoco.mju_quat2Vel(er, qe, 1.0)
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                return q
            mujoco.mj_jacSite(m, d, jp, jr, s)
            J = np.vstack([jp[:, self.dadr], jr[:, self.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([ep, er]))
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lo, hi)
        return None

    def plan_path(self, waypoints, q0=None):
        """Seed each waypoint's IK from the previous solution (falling back to elbow-up HOME aimed at target)."""
        q, out = (self.q() if q0 is None else q0), []
        for pos, yaw in waypoints:
            pos = np.asarray(pos, float)
            qn = self.ik(pos, yaw, q)
            if qn is None:
                seed = HOME.copy()
                seed[0] = (math.atan2(pos[1], pos[0]) - math.pi + 1.5 * math.pi) % (2 * math.pi) - 1.5 * math.pi
                qn = self.ik(pos, yaw, seed)
            if qn is None:
                return None
            out.append(q := qn)
        return out

    def travel_waypoints(self, target, yaw, z_safe, step=0.05, z_start=None, z_end=None, z_arc=None):
        """Lift to z_start, tuck/climb along _dome(r) to z_arc if tall, rotate to target angle, extend, descend."""
        p0 = self.d.site_xpos[self.site].copy()
        y0 = self.tool_yaw()
        zs = max(p0[2], z_safe if z_start is None else z_start)
        ze = max(target[2], z_safe if z_end is None else z_end)
        za = max(zs, ze, zs if z_arc is None else z_arc)
        r0, a0 = math.hypot(*p0[:2]), math.atan2(p0[1], p0[0])
        r1, a1 = math.hypot(*target[:2]), math.atan2(target[1], target[0])
        da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
        # unwind base if short turn would push q[0] past [-3pi/2, pi/2]
        pan = self.q()[0] + da
        da += -2 * math.pi if pan > math.pi / 2 + 0.3 else 2 * math.pi if pan < -1.5 * math.pi - 0.3 else 0
        yaw = near(y0 + self.q()[5] + da, yaw)  # keep |wrist_3| <= pi/2
        pts = [(np.array([p0[0], p0[1], z]), y0) for z in np.arange(p0[2], zs, step)[1:]]
        r_arc0 = min(r0, 0.45) if za > zs + 1e-6 else r0
        r_arc1 = min(r1, 0.45) if za > ze + 1e-6 else r1
        if za > zs + 1e-6:  # climb radially inward along dome before rotating across pallet
            nc = max(2, int(math.hypot(r0 - r_arc0, za - zs) / step))
            for u in np.linspace(0, 1, nc + 1)[1:]:
                r = r0 + u * (r_arc0 - r0)
                z = min(za, max(zs, _dome(r))) if u < 1.0 else za
                pts.append((np.array([r * math.cos(a0), r * math.sin(a0), z]), y0))
        n = max(2, int(max(abs(da) * max(r_arc0, r_arc1), abs(r_arc1 - r_arc0)) / step))
        for s in np.linspace(0, 1, n + 1)[1:]:
            a, r = a0 + s * da, r_arc0 + s * (r_arc1 - r_arc0)
            pts.append((np.array([r * math.cos(a), r * math.sin(a), za]), y0 + s * (yaw - y0)))
        if za > ze + 1e-6:  # extend radially hugging dome ceiling down to ze at r1
            nd = max(2, int(math.hypot(r1 - r_arc1, za - ze) / step))
            for u in np.linspace(0, 1, nd + 1)[1:]:
                r = r_arc1 + u * (r1 - r_arc1)
                z = min(za, max(ze, _dome(r))) if u < 1.0 else ze
                pts.append((np.array([r * math.cos(a1), r * math.sin(a1), z]), yaw))
        pts += [(np.array([target[0], target[1], z]), yaw) for z in np.arange(ze, target[2], -step)[1:]]
        return pts + [(np.asarray(target, float), yaw)]

    def follow(self, qs, settle=0.25, speed=1.0):
        """Track a joint-space polyline with quintic time scaling (smooth start/stop) and log joint stats."""
        m, d = self.m, self.d
        pts = np.array([self.q()] + list(qs))
        seg = np.abs(np.diff(pts, axis=0)).max(axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        T = max(1.875 * cum[-1] / (self.vmax * speed), 0.3)  # quintic peak speed = 1.875 x average
        n, t0 = int(T / m.opt.timestep), d.time
        tau2, err2, peak = np.zeros(6), np.zeros(6), np.zeros(6)
        steps = n + int(settle / m.opt.timestep)
        for k in range(1, steps + 1):
            s = min(k / n, 1.0)
            L = cum[-1] * (10 * s**3 - 15 * s**4 + 6 * s**5)
            i = min(np.searchsorted(cum, L, side="right") - 1, len(seg) - 1)
            f = 0.0 if seg[i] == 0 else (L - cum[i]) / seg[i]
            ref = pts[i] + f * (pts[i + 1] - pts[i])
            self.step(ref)
            tau = d.qfrc_actuator[self.dadr] + d.qfrc_applied[self.dadr]
            tau2 += tau**2
            peak = np.maximum(peak, np.abs(tau))
            err2 += (ref - self.q()) ** 2
        self.stats.append(dict(duration=d.time - t0, tau_rms=np.sqrt(tau2 / steps), tau_peak=peak,
                               err_rms=np.sqrt(err2 / steps), payload=self.payload[1] if self.payload else 0.0))

    def step(self, ref):
        m, d = self.m, self.d
        d.ctrl[:6] = ref
        d.qfrc_applied[self.dadr] = 0
        if self.payload:  # static payload gravity feed-forward: tau = J_z^T * m * g
            body, mass = self.payload
            jp = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, jp, None, d.xipos[body], self.wrist)
            d.qfrc_applied[self.dadr] = jp[2, self.dadr] * mass * G
        mujoco.mj_step(m, d)
        if d.ncon and int(round(d.time / m.opt.timestep)) % 10 == 0:
            deep = d.contact.dist[:d.ncon] < -PENETRATION
            b1, b2 = m.geom_bodyid[d.contact.geom1[:d.ncon][deep]], m.geom_bodyid[d.contact.geom2[:d.ncon][deep]]
            hit = self.link_mask[b1] | self.link_mask[b2]
            if self.carried is not None:
                other = np.where(b1 == self.carried, b2, np.where(b2 == self.carried, b1, -1))
                ok = np.isin(other, list(self.carried_ok))
                if self.carried_floor is not None:  # exempt target touchdown plane during final descent only
                    ok |= np.abs(d.contact.pos[:d.ncon, 2][deep] - self.carried_floor) < 0.01
                hit |= (other >= 0) & ~ok
            if hit.any():
                self.collisions += 1
        if self.on_step:
            self.on_step()

    def move(self, target, yaw, z_safe, floor_z=None, z_start=None, z_end=None):
        """Plan and execute transit to `target`, settling directly above before descending at half speed."""
        p0 = self.d.site_xpos[self.site]
        p0_z, r0, r1 = p0[2], math.hypot(*p0[:2]), math.hypot(*target[:2])
        zs0 = max(p0_z, z_safe if z_start is None else z_start)
        ze0 = max(target[2], z_safe if z_end is None else z_end)
        za0 = max(zs0, ze0, z_safe)
        if za0 <= 1.55:  # normal-height moves try flat transit first before tucking in
            attempts = [(z, z, z) for z in np.arange(za0, max(p0_z, target[2], za0 - 0.055) - 1e-9, -0.025)]
        else:
            attempts = [(zs0, za0, ze0)]
        za_hi = max(p0_z, target[2], min(za0, 1.89))
        zs_hi = max(p0_z, min(zs0, _dome(r0)))
        ze_hi = max(target[2], min(ze0, _dome(r1)))
        for ze in np.arange(ze_hi, target[2] - 1e-9, -0.025):
            attempts.append((zs_hi, za_hi, ze))
        for za in np.arange(za_hi - 0.05, max(p0_z, target[2]) - 1e-9, -0.05):
            attempts.append((min(zs_hi, za), za, min(ze_hi, za)))
            if ze_hi > target[2] + 0.05:
                attempts.append((min(zs_hi, za), za, target[2]))
        for zs, za, ze in attempts:
            wps = self.travel_waypoints(target, yaw, z_safe, z_start=zs, z_end=ze, z_arc=za)
            qs = self.plan_path(wps)
            if qs is not None:
                top = max(range(len(wps)), key=lambda i: (np.allclose(wps[i][0][:2], target[:2]), wps[i][0][2], i))
                if qs[top + 1:]:
                    self.carried_floor = None
                    self.follow(qs[:top + 1])
                    self.carried_floor = floor_z
                    try:
                        self.follow(qs[top + 1:], speed=self.descent)
                    finally:
                        self.carried_floor = None
                else:
                    self.carried_floor = floor_z
                    try:
                        self.follow(qs[:top + 1])
                    finally:
                        self.carried_floor = None
                return True
        return False
