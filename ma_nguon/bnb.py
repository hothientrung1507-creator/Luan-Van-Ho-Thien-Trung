"""Nhánh-cận chứng nhận nghiệm tối ưu toàn cục, dùng để tính C_ref.

Miền B = [-pi/2, pi/2] x [-pi, pi] được chia thành các ô kinh-vĩ. Với ô Q có tâm c và
bán kính chỏm bao rho (khoảng cách góc lớn nhất từ c tới 4 góc ô), mọi x thuộc Q thỏa
d(a_i, x) >= max(0, d(a_i, c) - rho). Vì C_max theo ERD là hàm không giảm theo từng thời
điểm sẵn sàng r_i, giá trị F(r_lo) với r_lo,i = tau * max(0, d(a_i, c) - rho) là cận dưới
của f trên Q. Cận trên là f(c). Ô có cận dưới >= UB - eps bị loại; dừng khi không còn ô.
Kết quả: UB (C_ref) và chứng nhận f* >= UB - eps.

Tách nguyên văn từ `thucnghiem/bnb.py` (kèm `to_unit` và `load_instance` từ `src/scheloc.py`).

Cách chạy:
    python ma_nguon/bnb.py du_lieu_dau_vao/CAP_W.xlsx
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

R_EARTH = 6371.0
V_SPEED = 50.0
LO = np.array([-np.pi / 2, -np.pi])
HI = np.array([np.pi / 2, np.pi])


def to_unit(X: np.ndarray) -> np.ndarray:
    """(m, 2) [phi, lam] -> (m, 3) vector đơn vị."""
    X = np.atleast_2d(X)
    cphi = np.cos(X[:, 0])
    return np.column_stack([cphi * np.cos(X[:, 1]), cphi * np.sin(X[:, 1]), np.sin(X[:, 0])])


@dataclass
class ScheLocProblem:
    name: str
    lat: np.ndarray
    lon: np.ndarray
    p: np.ndarray
    R: float = R_EARTH
    v: float | np.ndarray = V_SPEED
    sigma: float | np.ndarray = 0.0
    fes: int = field(default=0, init=False)

    def __post_init__(self):
        self.n = len(self.p)
        self.dim = 2
        self.lower, self.upper = LO.copy(), HI.copy()
        self.v = np.broadcast_to(np.asarray(self.v, dtype=float), (self.n,)).copy()
        self.sigma = np.broadcast_to(np.asarray(self.sigma, dtype=float), (self.n,)).copy()
        self.tau = self.R / self.v
        self.A = to_unit(np.column_stack([self.lat, self.lon]))
        self.LB = float(self.sigma.min() + self.p.sum())


def load_instance(path: str | Path) -> ScheLocProblem:
    import pandas as pd

    path = Path(path)
    jobs = pd.read_excel(path, sheet_name="jobs")
    meta = pd.read_excel(path, sheet_name="meta").set_index("key")["value"]
    v = jobs["v_kmh"].to_numpy(float) if "v_kmh" in jobs.columns else float(meta["v_kmh"])
    if "sigma_hours" in jobs.columns:
        sigma = jobs["sigma_hours"].to_numpy(float)
    elif "a_i" in jobs.columns:
        sigma = jobs["a_i"].to_numpy(float)
    else:
        sigma = 0.0
    return ScheLocProblem(
        name=path.stem,
        lat=np.radians(jobs["lat_deg"].to_numpy(float)),
        lon=np.radians(jobs["lon_deg"].to_numpy(float)),
        p=jobs["p_hours"].to_numpy(float),
        R=float(meta["R_km"]),
        v=v,
        sigma=sigma,
    )


def makespan_from_r(r: np.ndarray, p: np.ndarray) -> np.ndarray:
    """C_max theo ERD cho từng dòng của ma trận thời điểm sẵn sàng r (m, n)."""
    idx = np.argsort(r, axis=1, kind="stable")
    rs = np.take_along_axis(r, idx, 1)
    tail = np.cumsum(p[idx][:, ::-1], 1)[:, ::-1]
    return (rs + tail).max(1)


def solve(problem, eps: float = 1e-4, ub0: float = np.inf, x0=None, h0_deg: float = 5.0,
          max_boxes: float = 5e7) -> dict:
    A, p = problem.A, problem.p
    tau = problem.tau
    sigma = problem.sigma
    n = len(p)
    chunk = max(1, int(2e7 // (n * 8)))
    t0 = time.perf_counter()
    # UB ban đầu: tốt nhất trong các kho (và x0 nếu có)
    best_ub, best_x = np.inf, None
    for s in range(0, n, chunk):
        fd = makespan_from_r(sigma[None, :] + tau[None, :] * np.arccos(np.clip(A[s:s + chunk] @ A.T, -1, 1)), p)
        i = int(fd.argmin())
        if fd[i] < best_ub:
            best_ub, best_x = float(fd[i]), np.array([problem.lat[s + i], problem.lon[s + i]])
    if x0 is not None and ub0 < best_ub:
        best_ub, best_x = float(ub0), np.asarray(x0, float)
    lb2 = float(makespan_from_r(sigma[None, :], p)[0])
    if best_ub <= lb2 + 1e-9:         # đạt cận dưới LB_2
        return dict(opt=best_ub, lb=best_ub, x=best_x, boxes=0, time=time.perf_counter() - t0)
    h = np.radians(h0_deg)
    ph = np.arange(-np.pi / 2, np.pi / 2 - 1e-12, h)
    la = np.arange(-np.pi, np.pi - 1e-12, h)
    P_, L_ = np.meshgrid(ph, la, indexing="ij")
    boxes = np.column_stack([P_.ravel(), L_.ravel(), np.full(P_.size, h), np.full(P_.size, h)])
    total, glb = 0, -np.inf
    while len(boxes):
        lbs = np.empty(len(boxes))
        ubs = np.empty(len(boxes))
        for s in range(0, len(boxes), chunk):
            B = boxes[s:s + chunk]
            c = np.column_stack([B[:, 0] + B[:, 2] / 2, B[:, 1] + B[:, 3] / 2])
            Uc = to_unit(c)
            rho = np.zeros(len(B))
            for i in (0, 1):
                for j in (0, 1):
                    C = to_unit(np.column_stack([B[:, 0] + i * B[:, 2], B[:, 1] + j * B[:, 3]]))
                    rho = np.maximum(rho, np.arccos(np.clip((Uc * C).sum(1), -1, 1)))
            dc = np.arccos(np.clip(Uc @ A.T, -1, 1))
            ubs[s:s + chunk] = makespan_from_r(sigma[None, :] + tau[None, :] * dc, p)
            lbs[s:s + chunk] = makespan_from_r(sigma[None, :] + tau[None, :] * np.maximum(dc - rho[:, None], 0.0), p)
        total += len(boxes)
        i = int(ubs.argmin())
        if ubs[i] < best_ub:
            best_ub = float(ubs[i])
            best_x = boxes[i, :2] + boxes[i, 2:] / 2
        keep = lbs < best_ub - eps
        if not keep.any():
            glb = best_ub - eps
            break
        glb = float(lbs[keep].min())
        if total > max_boxes:
            break
        B = boxes[keep]
        hp, hl = B[:, 2] / 2, B[:, 3] / 2
        boxes = np.vstack([np.column_stack([B[:, 0] + i * hp, B[:, 1] + j * hl, hp, hl])
                           for i in (0, 1) for j in (0, 1)])
    return dict(opt=best_ub, lb=min(glb, best_ub), x=best_x, boxes=total,
                time=time.perf_counter() - t0)


if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "du_lieu_dau_vao/CAP_W.xlsx"
    pb = load_instance(data_path)
    res = solve(pb, eps=1e-4)
    lat_deg, lon_deg = np.degrees(res["x"])
    print(f"BnB | {pb.name} (n={pb.n}) | C_ref = {res['opt']:.6f} h (LB = {res['lb']:.6f} h) | "
          f"x = ({lat_deg:.4f}, {lon_deg:.4f}) deg | boxes = {res['boxes']} | t = {res['time']:.3f}s")
