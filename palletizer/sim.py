"""MuJoCo executors implementing the cell.py interface (SimCell,GantryCell,DryCell)"""
import math
import time

import mujoco
import mujoco.viewer
import numpy as np

from . import scene

from dataclasses import replace
import pandas as pd
from .boxes import Box
from .maintenance import Thermal, apply_wear, cycle_features
from .robot import GAP, Robot, weld_on
from .sensing import Sensors

SCAN_ERR, SCAN_P = np.array([0.0, -0.001, -0.005]), np.array([0.82, 0.11, 0.07])


T_CONVEYOR = 2.0  # s for conveyor indexing


class SimCell:
    def __init__(self, boxes, viewer=False, rng=None, vmax=2.0, arrival_noise=(0.02, 10), wear=0.0, monitor=None,
                 speed=1.0):
        self.rng = np.random.default_rng(rng)
        self._scan_rng, self._scanned = self.rng.spawn(1)[0], {}
        self.k = {b.id: k for k, b in enumerate(boxes)}
        self.truth, self.stream = {b.id: b for b in boxes}, [b.id for b in boxes]
        self.arrival_noise = arrival_noise
        self.m = scene.build(boxes)
        self.d = mujoco.MjData(self.m)
        self.viewer = mujoco.viewer.launch_passive(self.m, self.d) if viewer else None
        self.speed, self._sync_every = speed, max(1, round(speed / (60 * self.m.opt.timestep)))
        self._act = self.m.body(scene.ACTIVE).id
        self.active = None
        self._wall, self._t0_wall = None, 0.0
        self.robot = Robot(self.m, self.d, vmax, on_step=self._on_step if viewer else None)
        self.sensors = Sensors(self.m, self.rng)
        self.pose, self.sensed, self.at_station, self.in_buffer = {}, {}, None, {}
        self.hmap = np.zeros((round(scene.PALLET_SIZE[0] / 0.01), round(scene.PALLET_SIZE[1] / 0.01)))
        self.place_errors, self._grip = [], 0.0
        self._healthy = (self.m.dof_damping.copy(), self.m.dof_frictionloss.copy())
        self.set_wear(wear)
        self.monitor, self.thermal, self.health, self._n0, self._derated = monitor, Thermal(), [], 0, False
        self.cycles = []

    def set_wear(self, w):
        apply_wear(self.m, w, self._healthy)

    @property
    def time(self):
        return self.d.time

    def _on_step(self):
        if not self.viewer.is_running():
            return
        if int(round(self.d.time / self.m.opt.timestep)) % self._sync_every == 0:
            now = time.perf_counter()
            if self._wall is None:
                self._wall, self._t0_wall = now, self.d.time
            self.viewer.sync()
            lag = (self.d.time - self._t0_wall) / self.speed - (now - self._wall)
            if lag > 0:
                time.sleep(lag)
            elif lag < -0.5:  # re-anchor wall clock after a slow planning pause
                self._wall, self._t0_wall = time.perf_counter(), self.d.time

    def _wait(self, seconds):
        for _ in range(int(seconds / self.m.opt.timestep)):
            self.robot.step(self.robot.q())

    def _body(self, box_id):
        return self.m.body(f"box{self.k[box_id]}").id

    def _eq(self, kind):
        return self.m.equality(kind).id

    def _set_pose(self, box_id, pos, yaw):
        mc = self.m.body_mocapid[self._body(box_id)]
        self.d.mocap_pos[mc] = pos
        self.d.mocap_quat[mc] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        mujoco.mj_forward(self.m, self.d)

    def _set_active(self, pos, quat):
        m, d = self.m, self.d
        qa, da = m.jnt_qposadr[m.body_jntadr[self._act]], m.jnt_dofadr[m.body_jntadr[self._act]]
        d.qpos[qa:qa + 7] = [*pos, *quat]
        d.qvel[da:da + 6] = 0

    def _activate(self, box_id, pos, quat):
        """Swap box_id from its static mocap body onto the single reusable dynamic ACTIVE body."""
        m, d = self.m, self.d
        scene.size_active(m, self.truth[box_id], m.geom_rgba[m.body(self._body(box_id)).geomadr[0]])
        d.mocap_pos[m.body_mocapid[self._body(box_id)]] = scene.park_pos(self.k[box_id], self.truth[box_id].h)
        self._set_active(pos, quat)
        d.eq_active[self._eq("lock")] = 0
        self.active = box_id
        mujoco.mj_forward(m, d)

    def _deactivate(self):
        """Freeze ACTIVE back into box_id's static mocap body and park ACTIVE out of the way."""
        m, d = self.m, self.d
        mujoco.mj_forward(m, d)
        mc = m.body_mocapid[self._body(self.active)]
        d.mocap_pos[mc], d.mocap_quat[mc] = d.xpos[self._act], d.xquat[self._act]
        self._set_active(scene.ACTIVE_PARK, [1, 0, 0, 0])
        mujoco.mj_forward(m, d)
        weld_on(m, d, self._eq("lock"))
        self.active = None

    def _z_pick(self, carry_h):
        station_h = self.sensed[self.at_station].h if self.at_station is not None else 0.0
        tops = [scene.STATION[2] + station_h, scene.BUFFER_Z + max(self.in_buffer.values(), default=0.0)]
        return max(tops) + carry_h + GAP + 0.08

    def _z_safe(self, carry_h):
        return max(scene.DECK_Z + self.hmap.max() + carry_h + GAP + 0.08, self._z_pick(carry_h))

    def peek(self, k):
        for i in self.stream[:k]:
            if i not in self._scanned:
                b, (dl, dw) = self.truth[i], self._scan_rng.choice(SCAN_ERR, 2, p=SCAN_P)
                self._scanned[i] = replace(b, l=round(b.l + dl, 3), w=round(b.w + dw, 3))
        return [self._scanned[i] for i in self.stream[:k]]

    def arrive(self, box_id=None):
        if box_id is None:
            if not self.stream:
                return None
            box_id = self.stream.pop(0)
        elif box_id not in self.truth:
            return None
        b = self.truth[box_id]
        dp, dyaw = self.arrival_noise
        xy = scene.STATION[:2] + self.rng.uniform(-dp, dp, 2)
        yaw = math.radians(90 + self.rng.uniform(-dyaw, dyaw))
        self._activate(box_id, [*xy, scene.STATION[2] + b.h / 2 + 0.002], [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        self._wait(T_CONVEYOR)
        reading = self.sensors.station_box(self.d)
        if reading is None:
            raise RuntimeError(f"pick camera did not detect box {box_id}")
        top, l, w, h, yaw_s = reading
        sensed = Box(box_id, round(l, 3), round(w, 3), round(h, 3), round(self.sensors.weight(self.d), 2))
        self._deactivate()
        self.pose[box_id], self.sensed[box_id], self.at_station = (top, yaw_s), sensed, box_id
        return sensed

    def _pick(self, box_id, src):
        top, yaw = self.pose[box_id]
        z_safe = self._z_safe(0)
        # cap station/buffer end height to the UR10e's outer-radius dome; keep full z_safe over the pallet
        on_pallet = self.d.site_xpos[self.robot.site][1] > 0.1
        z_start = z_safe if on_pallet else min(z_safe, max(self._z_pick(0), 1.45))
        z_end = min(z_safe, max(self._z_pick(0), 1.45))
        if not self.robot.move(top + [0, 0, GAP], yaw, z_safe, z_start=z_start, z_end=z_end):
            raise RuntimeError(f"IK failed reaching box {box_id}")
        self._grip = self.robot.tool_yaw() - yaw
        mc = self.m.body_mocapid[self._body(box_id)]
        self._activate(box_id, self.d.mocap_pos[mc].copy(), self.d.mocap_quat[mc].copy())
        weld_on(self.m, self.d, self._eq("carry"))
        self.robot.payload = (self._act, self.sensed[box_id].mass)
        table = "station" if src == "station" else f"buffer{src[1]}"
        self.robot.carried, self.robot.carried_ok, self.robot.carried_floor = self._act, {self.m.body(table).id}, None
        self.in_buffer.pop(box_id, None)
        if box_id == self.at_station:
            self.at_station = None

    def _drop(self, box_id, bottom_center, yaw):
        h = self.sensed[box_id].h
        z_safe = self._z_safe(h)
        to_pallet = bottom_center[1] > 0.1
        z_pick = min(z_safe, max(self._z_pick(h), 1.45))
        z_end = z_safe if to_pallet else z_pick
        if not self.robot.move(bottom_center + [0, 0, h + GAP], yaw + self._grip, z_safe,
                               floor_z=bottom_center[2], z_start=z_pick, z_end=z_end):
            raise RuntimeError(f"IK failed reaching the drop pose of box {box_id}")
        self.d.eq_active[self._eq("carry")] = 0
        self._deactivate()
        self.robot.payload, self.robot.carried = None, None
        qs = self.robot.plan_path([(self.d.site_xpos[self.robot.site] + [0, 0, 0.12], self.robot.tool_yaw())])
        if qs:
            self.robot.follow(qs, settle=0.05)
        self.pose[box_id] = (bottom_center + [0, 0, h], yaw)

    def place(self, src, pl):
        box_id = pl.box.id
        self._n0 = len(self.robot.stats)
        self._pick(box_id, src)
        c = scene.pallet_to_world(np.array([(pl.i + pl.nx / 2) * 0.01, (pl.j + pl.ny / 2) * 0.01, pl.z]))
        self._drop(box_id, c, math.pi / 2 * pl.rot)
        actual = self.d.xpos[self._body(box_id)] - [0, 0, self.truth[box_id].h / 2]
        self.place_errors.append(c - actual)
        self.hmap = self.sensors.pallet_heightmap(self.d)
        self.cycles.append(cycle_features(self.robot.stats[self._n0:], self.thermal, self.rng))
        self._check_health()
        return self.hmap.copy()

    def _check_health(self):
        if not self.monitor:
            return
        bad, wear = self.monitor.predict(pd.DataFrame(self.cycles[-self.monitor.window:]))
        est = float(wear.mean())
        self.health.append((self.time, bool(bad[-1]), est))
        if not self._derated and len(self.cycles) >= self.monitor.window and est >= self.monitor.alarm_wear:
            self.robot.vmax *= 0.6
            self._derated = True

    def to_buffer(self, src, slot):
        box_id = self.at_station
        self._pick(box_id, src)
        xyz, yaw = scene.buffer_slot(slot)
        self._drop(box_id, xyz, yaw)
        self.in_buffer[box_id] = self.sensed[box_id].h

    def _park(self, box_id):
        self._set_pose(box_id, scene.park_pos(self.k[box_id], self.truth[box_id].h), 0.0)
        del self.pose[box_id]

    def reject(self, src):
        box_id, self.at_station = self.at_station, None
        self._park(box_id)
        self._wait(T_CONVEYOR)

    def remove(self, box_id):
        self._park(box_id)
        self.hmap = self.sensors.pallet_heightmap(self.d)

    def close(self):
        self.sensors.close()
        if self.viewer:
            self.viewer.close()
            self.viewer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def snapshot(self, path, size=(720, 1280), azimuth=-60, elevation=-28):
        import cv2
        r = mujoco.Renderer(self.m, *size)
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0, 0.1, 0.7], 4.4, azimuth, elevation
        r.update_scene(self.d, cam)
        cv2.imwrite(str(path), r.render()[:, :, ::-1])
        r.close()



class GantryCell:
    """Simple top-down/gantry executor. No arm limits (problems with UR10e), drops boxes straight onto the stack"""

    def __init__(self, boxes, viewer=False, speed=1.0):
        self.truth = {b.id: b for b in boxes}
        self.stream = [b.id for b in boxes]
        self.k = {b.id: k for k, b in enumerate(boxes)}
        self.time, self.speed = 0.0, speed
        self.place_errors = []
        self.m = scene.build_gantry(boxes)
        self.d = mujoco.MjData(self.m)
        mujoco.mj_forward(self.m, self.d)
        self.viewer  = mujoco.viewer.launch_passive(self.m, self.d) if viewer else None

    def peek(self, k):
        return [self.truth[i] for i in self.stream[:k] if i in self.truth]

    def arrive(self, box_id=None):
        if box_id is None:
            box_id = self.stream.pop(0) if self.stream else None
        if box_id in self.truth:
            self.time += T_CONVEYOR
            return self.truth[box_id]
        return None

    def to_buffer(self, src, slot):
        self.time += 2.0

    def reject(self, src):
        self.time += T_CONVEYOR

    def place(self, src, pl):
        self.time += 3.0
        c = scene.pallet_to_world(np.array([(pl.i + pl.nx / 2) * 0.01, 
                            (pl.j + pl.ny / 2) * 0.01, pl.z + pl.box.h / 2]))
        yaw = np.pi / 2 * pl.rot
        mc = self.m.body_mocapid[self.m.body(f"box{self.k[pl.box.id]}").id]
        self.d.mocap_quat[mc] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        if self.viewer and self.viewer.is_running():
            for dz in np.linspace(0.35, 0.0, 10):
                self.d.mocap_pos[mc] = c + [0, 0, dz]
                mujoco.mj_forward(self.m, self.d)
                self.viewer.sync()
                time.sleep(0.025 / self.speed)
        self.d.mocap_pos[mc] = c
        mujoco.mj_forward(self.m, self.d)
        if self.viewer and self.viewer.is_running():
            self.viewer.sync()
        self.place_errors.append(np.zeros(3))
        return None  # exact heightmap (no camera noise)

    def close(self):
        if self.viewer:
            self.viewer.close()
            self.viewer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def snapshot(self, path, size=(720, 1280), azimuth=-60, elevation=-28):
        import cv2
        r = mujoco.Renderer(self.m, *size)
        cam = mujoco.MjvCamera()
        cam.lookat[:], cam.distance, cam.azimuth, cam.elevation = [0, 0.725, 0.75], 3.2, azimuth, elevation
        r.update_scene(self.d, cam)
        cv2.imwrite(str(path), r.render()[:, :, ::-1])
        r.close()    