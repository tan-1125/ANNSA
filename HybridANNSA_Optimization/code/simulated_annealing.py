"""ANN 引导天线优化所需的模拟退火搜索工具。"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# 优化搜索中使用的连续设计变量边界。
BOUNDS = {
    "L1": (1.0, 15.0),
    "L2": (0.5, 5.0),
    "Y": (1.0, 9.0),
}
# Wp 在与已训练 ANN 分块一致的离散取值中搜索。
WP_VALUES = np.array([18.2, 20.8, 23.4], dtype=float)
S11_LIMIT_MAG = 10 ** (-10 / 20)


@dataclass
class Band:
    """单个连续 -10 dB 频带的摘要信息。"""

    f1: float
    f2: float
    center: float
    relative_bandwidth: float


def choose_wp_for_target(f0: float) -> float:
    """论文风格的经验规则：根据目标频段固定 Wp。"""

    if f0 <= 9.5:
        return 18.2
    if f0 <= 10.5:
        return 20.8
    return 23.4


def find_band(freqs: np.ndarray, s11_mag: np.ndarray, f0: float) -> Band | None:
    """寻找中心最接近目标 f0 的有效 -10 dB 频带。"""

    ok = s11_mag <= S11_LIMIT_MAG
    # 先收集所有低于 -10 dB 阈值的连续区间。
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i, flag in enumerate(ok):
        if flag and start is None:
            start = i
        is_last = i == len(ok) - 1
        if start is not None and ((not flag) or is_last):
            end = i if flag and is_last else i - 1
            runs.append((start, end))
            start = None
    if not runs:
        return None

    def band_score(run: tuple[int, int]) -> tuple[float, float]:
        # 优先保证中心频率准确，其次选择更宽的频带。
        f1, f2 = freqs[run[0]], freqs[run[1]]
        center = (f1 + f2) / 2
        return (abs(center - f0), -(f2 - f1))

    best = min(runs, key=band_score)
    f1 = float(freqs[best[0]])
    f2 = float(freqs[best[1]])
    center = (f1 + f2) / 2
    rbw = (f2 - f1) / center if center else 0.0
    return Band(f1=f1, f2=f2, center=center, relative_bandwidth=rbw)


def cost_from_curve(freqs: np.ndarray, s11_mag: np.ndarray, f0: float, omega: float = 0.02) -> tuple[float, Band | None]:
    """根据预测 S11 曲线计算优化代价。

    代价越低越好。第一项鼓励更宽的带宽，第二项约束频带中心靠近目标频率。
    """

    band = find_band(freqs, s11_mag, f0)
    if band is None or band.f2 <= band.f1:
        # 对从未满足 -10 dB 要求的曲线施加惩罚。
        min_s11 = float(np.min(s11_mag))
        miss_penalty = max(0.0, min_s11 - S11_LIMIT_MAG)
        return 10.0 + 10.0 * miss_penalty + abs(float(freqs[np.argmin(s11_mag)]) - f0), None
    cost = omega * (band.f1 / band.f2) + (1.0 - omega) * abs((band.f1 + band.f2) / (2.0 * f0) - 1.0)
    return float(cost), band


def random_params(rng: np.random.Generator, f0: float, wp_mode: str) -> dict[str, float]:
    """在允许搜索空间内随机生成初始天线参数。"""

    params = {name: float(rng.uniform(lo, hi)) for name, (lo, hi) in BOUNDS.items()}
    if wp_mode == "fixed_by_target":
        params["Wp"] = choose_wp_for_target(f0)
    elif wp_mode == "discrete":
        params["Wp"] = float(rng.choice(WP_VALUES))
    else:
        raise ValueError("wp_mode must be fixed_by_target or discrete")
    return params


def perturb_params(
    params: dict[str, float],
    rng: np.random.Generator,
    temp_ratio: float,
    f0: float,
    wp_mode: str,
) -> dict[str, float]:
    """生成邻域设计；扰动步长会随温度降低而缩小。"""

    new = dict(params)
    # 设置一个最小扰动比例，避免搜索后期完全停滞。
    scale_ratio = max(0.04, temp_ratio)
    for name, (lo, hi) in BOUNDS.items():
        sigma = 0.10 * (hi - lo) * scale_ratio
        new[name] = float(np.clip(new[name] + rng.normal(0.0, sigma), lo, hi))
    if wp_mode == "fixed_by_target":
        new["Wp"] = choose_wp_for_target(f0)
    else:
        # 离散 Wp 模式下，偶尔在不同已训练 Wp 分块之间跳转。
        if rng.random() < 0.12:
            new["Wp"] = float(rng.choice(WP_VALUES))
    return new


def simulated_annealing(
    objective,
    f0: float,
    *,
    seed: int = 2026,
    wp_mode: str = "fixed_by_target",
    initial_temp: float = 1.0,
    min_temp: float = 1e-4,
    cooling: float = 0.96,
    inner_loop: int = 50,
    max_steps: int = 2500,
) -> tuple[dict[str, float], float, Band | None, list[dict]]:
    """运行模拟退火，并返回最优设计、代价、频带和迭代轨迹。"""

    rng = np.random.default_rng(seed)
    current = random_params(rng, f0, wp_mode)
    current_cost, current_band = objective(current, f0)
    best = dict(current)
    best_cost = current_cost
    best_band = current_band
    trace: list[dict] = []

    temp = initial_temp
    step = 0
    while temp > min_temp and step < max_steps:
        temp_ratio = temp / initial_temp
        for _ in range(inner_loop):
            if step >= max_steps:
                break
            candidate = perturb_params(current, rng, temp_ratio, f0, wp_mode)
            cand_cost, cand_band = objective(candidate, f0)
            delta = cand_cost - current_cost
            # Metropolis 准则：改进解总是接受；早期也可能接受较差解，
            # 从而帮助搜索跳出局部最优。
            accept = delta < 0 or rng.random() < math.exp(-delta / max(temp, 1e-12))
            if accept:
                current, current_cost, current_band = candidate, cand_cost, cand_band
            if cand_cost < best_cost:
                best, best_cost, best_band = dict(candidate), cand_cost, cand_band
            # 记录轨迹，便于生成收敛图并在运行后审查搜索过程。
            trace.append(
                {
                    "step": step,
                    "temperature": temp,
                    "current_cost": current_cost,
                    "candidate_cost": cand_cost,
                    "best_cost": best_cost,
                    "accepted": accept,
                    **{f"best_{k}": v for k, v in best.items()},
                    "best_f1": np.nan if best_band is None else best_band.f1,
                    "best_f2": np.nan if best_band is None else best_band.f2,
                    "best_center": np.nan if best_band is None else best_band.center,
                    "best_rbw": np.nan if best_band is None else best_band.relative_bandwidth,
                }
            )
            step += 1
        temp *= cooling
    return best, best_cost, best_band, trace
