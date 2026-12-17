"""Sensors: overhead orthographic depth cameras (`pick_cam`, `pallet_cam`) and pick-station scale."""
import math

import cv2
import mujoco
import numpy as np

from . import scene
from .robot import G


class Sensors:
    def __init__(self, m, rng=None, depth_noise=0.0015, scale_noise=0.05):
        self.m, self.rng = m, np.random.default_rng(rng)
        self.depth_noise, self.scale_noise = depth_noise, scale_noise
        self.opt = mujoco.MjvOption()
        self.opt.geomgroup[2] = self.opt.geomgroup[3] = 0  # cameras see straight through the robot arm
        self.opt.sitegroup[:] = 0
        self.pick = mujoco.Renderer(m, 180, 180)
        nx, ny = (round(s / 0.01) for s in scene.PALLET_SIZE)
        self.pal = mujoco.Renderer(m, ny, nx)  # 1 pixel per 1 cm pallet cell
        for r in (self.pick, self.pal):
            r.enable_depth_rendering()

    def close(self):
        self.pick.close()
        self.pal.close()

    def _heights(self, renderer, d, cam):
        """Undo MuJoCo's perspective depth formula for orthographic cameras -> (world_z, meters_per_pixel)."""
        renderer.update_scene(d, cam, self.opt)
        ext = self.m.stat.extent
        near, far = self.m.vis.map.znear * ext, self.m.vis.map.zfar * ext
        raw = (1 - near / renderer.render()) / (1 - near / far)
        depth = near + raw * (far - near) + self.rng.normal(0, self.depth_noise, raw.shape)
        c = self.m.camera(cam)
        return d.cam_xpos[c.id][2] - depth, c.fovy[0] / renderer.height

    def station_box(self, d):
        """(top center xyz, l, w, h, yaw) of the box on the pick station, or None if empty."""
        z, px = self._heights(self.pick, d, "pick_cam")
        H, W = z.shape
        cx, cy = scene.STATION[:2]
        xs = cx + (np.arange(W) + 0.5 - W / 2) * px
        ys = cy - (np.arange(H) + 0.5 - H / 2) * px  # image rows go downward (-y in world)
        # restrict to +-0.37 m around station center so tall boxes on nearby buffers can't enter the mask
        mask = (np.abs(xs - cx)[None, :] <= 0.37) & (np.abs(ys - cy)[:, None] <= 0.37) & (z > scene.STATION[2] + 0.01)
        if mask.sum() < 4:
            return None
        rows, cols = np.nonzero(mask)
        xy = np.stack([xs[cols], ys[rows]], 1).astype(np.float32)
        corners = cv2.boxPoints(cv2.minAreaRect(xy))
        e1, e2 = corners[1] - corners[0], corners[2] - corners[1]
        long_edge = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
        l, w = (float(np.linalg.norm(e)) for e in sorted([e1, e2], key=np.linalg.norm, reverse=True))
        top = float(np.median(z[mask]))
        center = corners.mean(0)
        return np.array([center[0], center[1], top]), l, w, top - scene.STATION[2], math.atan2(long_edge[1], long_edge[0])

    def weight(self, d):
        return max(0.01, float(d.sensor("scale").data[0]) / G + self.rng.normal(0, self.scale_noise))

    def pallet_heightmap(self, d):
        """(nx, ny) heights above deck with edge-preserving 5x5 -> 3x3 -> raw median fallback."""
        z, _ = self._heights(self.pal, d, "pallet_cam")
        raw = z.astype(np.float32)
        med5 = cv2.medianBlur(raw, 5)
        med3 = cv2.medianBlur(raw, 3)
        z = np.where(np.abs(med5 - raw) < 0.01, med5, np.where(np.abs(med3 - raw) < 0.01, med3, raw))
        return np.clip(z - scene.DECK_Z, 0, None).T
