"""Thuật toán Di truyền (GA) mã hóa thực cho bài toán ScheLoc máy đơn trên mặt cầu.

Tách nguyên văn từ `thucnghiem/thuat_toan.py` (kèm mô hình hàm mục tiêu từ `src/scheloc.py`)
để có thể chạy độc lập trên các tệp dữ liệu trong thư mục `du_lieu_dau_vao/`.

Cách chạy:
    python ma_nguon/ga.py du_lieu_dau_vao/CAP_W.xlsx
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


def _clip(X):
    """z_j = min(U_j, max(L_j, z_j))."""
    return np.minimum(HI, np.maximum(LO, X))


def ga(problem, budget, seed, N=50, pc=0.8, pm=0.2, h_deg=5.0, eps=1e-6):
    """GA mã hóa thực (mục 2.2, mã giả bước 1-37).

    Chọn lọc bánh xe roulette với Fit = f_max - f + eps, lai ghép số học với xác suất pc,
    đột biến đều từng gen với xác suất pm và biên độ h (độ), hiệu chỉnh biên bằng min/max,
    thay thế toàn bộ quần thể (không giữ cá thể ưu tú).
    """
    assert N % 2 == 0, "N phải chẵn để ghép cặp"
    rng = np.random.default_rng(seed)
    tr = Tracker(problem, budget)
    h = np.radians(h_deg)
    P = _init_box(rng, N)
    while tr.remaining() > 0:
        f = tr.ev(P)                                   # bước 4
        if len(f) < N:
            break
        fit = f.max() - f + eps                        # bước 5-6
        Q = np.cumsum(fit / fit.sum())                 # bước 7-8
        u = 1.0 - rng.random(N)                        # u thuộc (0, 1]
        idx = np.minimum(np.searchsorted(Q, u, side="left"), N - 1)   # Q_{i-1} < u <= Q_i
        M = P[idx]                                     # bước 9-14
        Y = M.copy()
        for s in range(N // 2):                        # bước 15-21
            a, b = 2 * s, 2 * s + 1
            if rng.random() <= pc:
                alpha = rng.random()
                Y[a] = alpha * M[a] + (1 - alpha) * M[b]
                Y[b] = (1 - alpha) * M[a] + alpha * M[b]
        mask = rng.random((N, 2)) <= pm                # bước 23-29
        delta = rng.uniform(-h, h, (N, 2))
        P = _clip(Y + mask * delta)                    # bước 33
    return tr.result()


if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "du_lieu_dau_vao/CAP_W.xlsx"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    pb = load_instance(data_path)
    res = ga(pb, budget=5000, seed=seed, N=100, pc=1.0, pm=0.5, h_deg=5.0)
    lat_deg, lon_deg = np.degrees(res["best_x"])
    print(f"GA | {pb.name} (n={pb.n}) | C_max = {res['best_f']:.6f} h | "
          f"x = ({lat_deg:.4f}, {lon_deg:.4f}) deg | FEs = {res['fes']} | t = {res['time']:.3f}s")
