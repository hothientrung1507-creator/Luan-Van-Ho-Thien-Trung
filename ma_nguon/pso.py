"""Thuật toán Tối ưu hóa bầy đàn (PSO) cho bài toán ScheLoc máy đơn trên mặt cầu.

Tách nguyên văn từ `thucnghiem/thuat_toan.py` (kèm mô hình hàm mục tiêu từ `src/scheloc.py`)
để có thể chạy độc lập trên các tệp dữ liệu trong thư mục `du_lieu_dau_vao/`.

Cách chạy:
    python ma_nguon/pso.py du_lieu_dau_vao/CAP_W.xlsx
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

    def raw_eval(self, X: np.ndarray) -> np.ndarray:
        U = to_unit(X)
        r = self.sigma[None, :] + self.tau[None, :] * np.arccos(np.clip(U @ self.A.T, -1.0, 1.0))
        idx = np.argsort(r, axis=1, kind="stable")
        rs = np.take_along_axis(r, idx, axis=1)
        tail = np.cumsum(self.p[idx][:, ::-1], axis=1)[:, ::-1]
        return (rs + tail).max(axis=1)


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


class Tracker:
    """Bộ đếm FEs và ghi lịch sử best-so-far."""

    def __init__(self, problem, budget: int):
        self.pb = problem
        self.budget = int(budget)
        self.fes = 0
        self.best_f = np.inf
        self.best_x = None
        self.events: list[tuple[int, float]] = []
        self.t0 = time.perf_counter()

    def remaining(self) -> int:
        return self.budget - self.fes

    def ev(self, X: np.ndarray) -> np.ndarray:
        """Đánh giá tối đa `remaining()` dòng đầu của X; trả về mảng f cho các dòng đã đánh giá."""
        X = np.atleast_2d(X)
        m = min(len(X), self.remaining())
        if m <= 0:
            return np.empty(0)
        f = self.pb.raw_eval(X[:m])
        run = np.minimum.accumulate(f)
        for k in np.flatnonzero((run < self.best_f) & np.r_[True, run[1:] < run[:-1]]):
            self.events.append((self.fes + k + 1, float(run[k])))
        i = int(np.argmin(f))
        if f[i] < self.best_f:
            self.best_f, self.best_x = float(f[i]), np.array(X[i], dtype=float)
        self.fes += m
        return f

    def result(self) -> dict:
        return dict(best_f=self.best_f, best_x=self.best_x, fes=self.fes,
                    events=self.events, time=time.perf_counter() - self.t0)


def _init_box(rng, m):
    """x_j = L_j + u_j (U_j - L_j), u_j ~ U[0,1]."""
    return LO + rng.random((m, 2)) * (HI - LO)


def pso(problem, budget, seed, N=50, w=0.7, c1=1.5, c2=1.5):
    """PSO trọng số quán tính (mục 2.1, mã giả bước 1-21).

    - v_i^0 = 0.
    - r_1, r_2 là hai số ngẫu nhiên U[0,1] cho mỗi hạt ở mỗi vòng (bước 9).
    - Hạt ra khỏi B được khởi tạo lại ngẫu nhiên trong B (bước 12-13); vận tốc giữ nguyên.
    - g được cập nhật sau khi cả bầy đã đánh giá (bước 18).
    """
    rng = np.random.default_rng(seed)
    tr = Tracker(problem, budget)
    x = _init_box(rng, N)
    v = np.zeros((N, 2))
    fx = tr.ev(x)
    if len(fx) < N:
        return tr.result()
    p, fp = x.copy(), fx.copy()
    g = p[np.argmin(fp)].copy()
    while tr.remaining() > 0:
        r1 = rng.random((N, 1))
        r2 = rng.random((N, 1))
        v = w * v + c1 * r1 * (p - x) + c2 * r2 * (g - x)
        x = x + v
        out = np.any((x < LO) | (x > HI), axis=1)
        if out.any():
            x[out] = _init_box(rng, int(out.sum()))
        fx = tr.ev(x)
        m = len(fx)
        better = fx < fp[:m]
        idx = np.flatnonzero(better)
        p[idx], fp[idx] = x[idx], fx[idx]
        g = p[np.argmin(fp)].copy()
        if m < N:
            break
    return tr.result()


if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "du_lieu_dau_vao/CAP_W.xlsx"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    pb = load_instance(data_path)
    res = pso(pb, budget=5000, seed=seed, N=10, w=0.7, c1=1.5, c2=1.5)
    lat_deg, lon_deg = np.degrees(res["best_x"])
    print(f"PSO | {pb.name} (n={pb.n}) | C_max = {res['best_f']:.6f} h | "
          f"x = ({lat_deg:.4f}, {lon_deg:.4f}) deg | FEs = {res['fes']} | t = {res['time']:.3f}s")
