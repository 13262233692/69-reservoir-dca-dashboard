"""
Arps 递减曲线核心方程模块

包含三大经典递减模型：
1. 指数递减 (Exponential Decline)
2. 双曲线递减 (Hyperbolic Decline)
3. 调和递减 (Harmonic Decline)
"""

from enum import Enum
from typing import Callable, Tuple

import numpy as np


class ArpsModel(str, Enum):
    """Arps 递减模型类型枚举"""
    EXPONENTIAL = "exponential"
    HYPERBOLIC = "hyperbolic"
    HARMONIC = "harmonic"


def exponential_decline(t: np.ndarray, qi: float, Di: float) -> np.ndarray:
    """
    指数递减方程 (b = 0)

    q(t) = qi * exp(-Di * t)

    适用于：边界控制流动阶段、裂缝性油藏中后期

    Parameters
    ----------
    t : np.ndarray
        时间数组 (天)
    qi : float
        初始产量 (bbl/day 或 m3/day)
    Di : float
        初始递减率 (1/day)，应为正值

    Returns
    -------
    np.ndarray
        对应时刻的产量 q(t)
    """
    Di = np.abs(Di)
    return qi * np.exp(-Di * t)


def hyperbolic_decline(t: np.ndarray, qi: float, Di: float, b: float) -> np.ndarray:
    """
    双曲线递减方程 (0 < b < 1)

    q(t) = qi / (1 + b * Di * t) ^ (1 / b)

    适用于：未达边界控制流动、双孔介质油藏、压裂井等

    Parameters
    ----------
    t : np.ndarray
        时间数组 (天)
    qi : float
        初始产量
    Di : float
        初始递减率 (1/day)，应为正值
    b : float
        递减指数，范围 (0, 1)

    Returns
    -------
    np.ndarray
        对应时刻的产量 q(t)
    """
    Di = np.abs(Di)
    b = np.clip(b, 1e-6, 1.0 - 1e-6)
    denominator = (1.0 + b * Di * t) ** (1.0 / b)
    return qi / denominator


def harmonic_decline(t: np.ndarray, qi: float, Di: float) -> np.ndarray:
    """
    调和递减方程 (b = 1)

    q(t) = qi / (1 + Di * t)

    适用于：重力泄油、溶解气驱中后期

    Parameters
    ----------
    t : np.ndarray
        时间数组 (天)
    qi : float
        初始产量
    Di : float
        初始递减率 (1/day)，应为正值

    Returns
    -------
    np.ndarray
        对应时刻的产量 q(t)
    """
    Di = np.abs(Di)
    return qi / (1.0 + Di * t)


def get_model_function(model_type: ArpsModel) -> Callable:
    """
    根据模型类型获取对应的递减函数

    Parameters
    ----------
    model_type : ArpsModel
        递减模型类型

    Returns
    -------
    Callable
        对应的递减函数
    """
    mapping = {
        ArpsModel.EXPONENTIAL: exponential_decline,
        ArpsModel.HYPERBOLIC: hyperbolic_decline,
        ArpsModel.HARMONIC: harmonic_decline,
    }
    return mapping[model_type]


def get_param_names(model_type: ArpsModel) -> Tuple[str, ...]:
    """
    获取模型的参数名称

    Parameters
    ----------
    model_type : ArpsModel
        递减模型类型

    Returns
    -------
    Tuple[str, ...]
        参数名称元组
    """
    mapping = {
        ArpsModel.EXPONENTIAL: ("qi", "Di"),
        ArpsModel.HYPERBOLIC: ("qi", "Di", "b"),
        ArpsModel.HARMONIC: ("qi", "Di"),
    }
    return mapping[model_type]


def get_default_bounds(model_type: ArpsModel) -> Tuple[np.ndarray, np.ndarray]:
    """
    获取模型参数的默认边界约束

    Parameters
    ----------
    model_type : ArpsModel
        递减模型类型

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (下界, 上界) 数组
    """
    if model_type == ArpsModel.EXPONENTIAL:
        return (
            np.array([1e-3, 1e-8]),
            np.array([1e6, 1.0]),
        )
    elif model_type == ArpsModel.HYPERBOLIC:
        return (
            np.array([1e-3, 1e-8, 1e-4]),
            np.array([1e6, 1.0, 0.999]),
        )
    elif model_type == ArpsModel.HARMONIC:
        return (
            np.array([1e-3, 1e-8]),
            np.array([1e6, 1.0]),
        )
