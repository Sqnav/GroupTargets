"""Vertical mesh intersections for conservative open-ground starts (planner XYZ)."""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree


class GroundSurface:
    def __init__(self, vertices_path, faces_path):
        self.vertices_path = str(vertices_path)
        self.faces_path = str(faces_path)
        vertices = np.load(vertices_path, mmap_mode="r")
        faces = np.load(faces_path, mmap_mode="r")
        self.base_z = float(vertices[:, 2].min())
        parts = []
        for start in range(0, len(faces), 100000):
            triangles = vertices[faces[start:start+100000]]
            cross = np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0])
            parts.append(triangles[np.abs(cross[:, 2]) > 1e-7])
        self.triangles = np.concatenate(parts)
        self.low = self.triangles[:, :, :2].min(axis=1)
        self.high = self.triangles[:, :, :2].max(axis=1)
        centers = (self.low+self.high)/2
        radii = np.linalg.norm(self.high-self.low, axis=1)/2
        buckets = np.ceil(np.log2(np.maximum(radii, .01))).astype(int)
        self.indices = []
        for bucket in np.unique(buckets):
            ids = np.flatnonzero(buckets == bucket)
            self.indices.append((ids, cKDTree(centers[ids]), 2.**int(bucket)))

    def height(self, xy):
        """Reject missing ground, layered/roof columns and steep surfaces.

        City10 start sites are restricted to the lowest 5 m terrain band.
        This conservative geometric filter is not a semantic terrain classifier.
        """
        xy = np.asarray(xy, dtype=float)
        ids = np.concatenate([ids[tree.query_ball_point(xy, radius+1e-5)]
                              for ids, tree, radius in self.indices])
        mask = np.all(self.low[ids] <= xy+1e-6, axis=1) & np.all(self.high[ids] >= xy-1e-6, axis=1)
        triangles = self.triangles[ids[mask]].astype(float)
        if not len(triangles):
            raise ValueError("No mesh ground beneath start")
        a = triangles[:, 0]; u = triangles[:, 1]-a; v = triangles[:, 2]-a
        q = xy-a[:, :2]; det = u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]
        s = (q[:, 0]*v[:, 1]-q[:, 1]*v[:, 0])/det
        t = (u[:, 0]*q[:, 1]-u[:, 1]*q[:, 0])/det
        inside = (s >= -1e-6) & (t >= -1e-6) & (s+t <= 1+1e-6)
        z = (a[:, 2]+s*u[:, 2]+t*v[:, 2])[inside]
        normals = np.cross(u, v)[inside]
        if not len(z) or np.ptp(z) > .1 or z.max() > self.base_z+5.:
            raise ValueError("Start column is not unambiguous low open ground")
        if np.any(np.abs(normals[:, 2])/np.linalg.norm(normals, axis=1) < .95):
            raise ValueError("Start ground is too steep")
        return float(z.max())


def default_ground():
    root = Path('/data7/ysq/OurVLN/Plandataset/map')
    return GroundSurface(root/'city_10_vertices_swapped.npy', root/'city_10_face_indices.npy')
