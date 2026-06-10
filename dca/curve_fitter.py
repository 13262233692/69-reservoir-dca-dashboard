"""
非线性曲线拟合求解器模块

基于 SciPy 的 curve_fit (Trust Region Reflective)
对产量数据进行 Arps 递减方程非线性最小二乘回归。

关键防御机制：
- 入口处强硬过滤零/负/极小值，保证传入 curve_fit 的 q 全部 > 0
- 严苛的参数边界约束 (Bounds)，防止雅可比矩阵发散
- 协方差矩阵估计失败时的优雅降级 (graceful degradation)
- 多策略初始值猜测 + 降级重试
"""

import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit, OptimizeWarning

from .arps_models import (
    ArpsModel,
    get_default_bounds,
    get_model_function,
    get_param_names,
)

_MIN_RATE_FLOOR = 0.5


@dataclass
class FitResult:
    """
    拟合结果数据类

    Attributes
    ----------
    model_type : ArpsModel
        使用的递减模型类型
    params : np.ndarray
        拟合得到的参数 [qi, Di, (b)]
    param_names : Tuple[str, ...]
        参数名称
    covariance : Optional[np.ndarray]
        参数协方差矩阵，None 表示估计失败
    r_squared : float
        决定系数 R²
    rmse : float
        均方根误差
    fitted_curve : np.ndarray
        在原始时间点上的拟合产量值
    success : bool
        拟合是否成功
    message : str
        拟合状态信息
    covariance_valid : bool
        协方差矩阵是否有效估计
    """
    model_type: ArpsModel
    params: np.ndarray
    param_names: Tuple[str, ...]
    covariance: Optional[np.ndarray]
    r_squared: float
    rmse: float
    fitted_curve: np.ndarray
    success: bool
    message: str
    covariance_valid: bool = True

    def params_dict(self) -> Dict[str, float]:
        """将参数转换为字典形式"""
        return dict(zip(self.param_names, self.params.tolist()))


@dataclass
class MultiModelFitResult:
    """多模型拟合结果集合"""
    results: Dict[ArpsModel, FitResult] = field(default_factory=dict)

    @property
    def best_model(self) -> FitResult:
        """根据 R² 选择最佳模型"""
        successful = [r for r in self.results.values() if r.success]
        if not successful:
            return max(self.results.values(), key=lambda r: r.r_squared)
        return max(successful, key=lambda r: r.r_squared)

    def add_result(self, result: FitResult):
        self.results[result.model_type] = result


def _enforce_positive_data(
    t: np.ndarray, q: np.ndarray, min_floor: float = _MIN_RATE_FLOOR
) -> Tuple[np.ndarray, np.ndarray]:
    """
    强硬的数据合法性过滤器。

    在送入 curve_fit 之前，将所有 q <= 0、NaN、Inf 的数据点彻底移除。
    这是防止雅可比矩阵发散的核心防线。

    Parameters
    ----------
    t : np.ndarray
        时间数组
    q : np.ndarray
        产量数组
    min_floor : float
        最小有效产量阈值

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        过滤后的 (t, q)，保证 q > min_floor > 0
    """
    t = np.asarray(t, dtype=float).flatten()
    q = np.asarray(q, dtype=float).flatten()

    valid = (
        np.isfinite(t)
        & np.isfinite(q)
        & (q > min_floor)
    )

    return t[valid], q[valid]


def _get_tight_bounds(
    model_type: ArpsModel,
    t: np.ndarray,
    q: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    根据实际数据范围生成严苛的参数边界约束。

    核心原则：
    - qi 必须在 [max(q)*0.5, max(q)*2.0] 范围内，防止过大的 qi 导致指数溢出
    - Di 必须在 [1e-7, 0.01] 范围内，确保每日递减率不超过 1%
    - b 必须在 [0.01, 0.99] 范围内，避开 b→0 和 b→1 的奇异点

    Parameters
    ----------
    model_type : ArpsModel
        模型类型
    t : np.ndarray
        时间数组 (已过滤)
    q : np.ndarray
        产量数组 (已过滤, 保证 > 0)

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        (lower_bounds, upper_bounds)
    """
    q_max = float(np.max(q)) if len(q) > 0 else 1000.0
    t_range = float(np.max(t) - np.min(t)) if len(t) > 1 else 365.0

    qi_lo = max(q_max * 0.3, 1.0)
    qi_hi = q_max * 3.0

    Di_lo = 1e-7
    Di_hi = min(0.01, 5.0 / t_range) if t_range > 0 else 0.01
    Di_hi = max(Di_hi, 1e-4)

    if model_type == ArpsModel.EXPONENTIAL:
        return (
            np.array([qi_lo, Di_lo]),
            np.array([qi_hi, Di_hi]),
        )
    elif model_type == ArpsModel.HYPERBOLIC:
        return (
            np.array([qi_lo, Di_lo, 0.01]),
            np.array([qi_hi, Di_hi, 0.99]),
        )
    elif model_type == ArpsModel.HARMONIC:
        return (
            np.array([qi_lo, Di_lo]),
            np.array([qi_hi, Di_hi]),
        )

    return get_default_bounds(model_type)


class CurveFitter:
    """
    Arps 递减曲线非线性拟合器

    封装 SciPy curve_fit，提供稳健的参数初始猜测和边界约束，
    从含噪声的实际产量数据中回归 qi, Di, b 参数。

    防御策略：
    1. 入口数据强硬过滤：零/负/极小值全部移除
    2. 数据驱动严苛边界约束
    3. 多策略初始值猜测 + 降级重试
    4. 协方差矩阵失败优雅降级
    """

    def __init__(
        self,
        maxfev: int = 50000,
        method: str = "trf",
        time_unit_days: bool = True,
    ):
        """
        Parameters
        ----------
        maxfev : int
            最大函数调用次数
        method : str
            拟合方法: 'trf' (Trust Region Reflective) 或 'lm'
        time_unit_days : bool
            时间单位是否为天
        """
        self.maxfev = maxfev
        self.method = method
        self.time_unit_days = time_unit_days

    def _guess_initial_params(
        self, t: np.ndarray, q: np.ndarray, model_type: ArpsModel
    ) -> np.ndarray:
        """
        多策略启发式参数初始值估计

        策略 1: 对数线性回归估计 qi 和 Di
        策略 2: 首尾比值法 (退化到粗略估计)
        策略 3: 基于数据分位数的保守估计

        Parameters
        ----------
        t : np.ndarray
            时间数组 (已过滤, 保证 > 0)
        q : np.ndarray
            产量数组 (已过滤, 保证 > 0)
        model_type : ArpsModel
            模型类型

        Returns
        -------
        np.ndarray
            初始参数猜测
        """
        q_max = float(np.max(q))
        q_min = float(np.min(q))
        q_median = float(np.median(q))

        Di_guess = 0.001
        if len(t) >= 2 and q_max > 0 and q_min > 0:
            try:
                log_q = np.log(q)
                slope, intercept = np.polyfit(t, log_q, 1)
                Di_guess = abs(float(slope))
                Di_guess = np.clip(Di_guess, 1e-6, 0.01)
            except (np.linalg.LinAlgError, ValueError):
                pass

        if Di_guess < 1e-6 or not np.isfinite(Di_guess):
            t_range = float(t[-1] - t[0]) if len(t) > 1 else 365.0
            if t_range > 0 and q_max > 0 and q_min > 0:
                ratio = q_min / q_max
                if ratio < 1.0 and ratio > 0:
                    Di_guess = -np.log(ratio) / t_range
                    Di_guess = np.clip(Di_guess, 1e-6, 0.01)
                else:
                    Di_guess = 0.001
            else:
                Di_guess = 0.001

        qi_guess = q_max

        if model_type == ArpsModel.EXPONENTIAL:
            return np.array([qi_guess, Di_guess])
        elif model_type == ArpsModel.HARMONIC:
            return np.array([qi_guess, Di_guess])
        elif model_type == ArpsModel.HYPERBOLIC:
            return np.array([qi_guess, Di_guess, 0.5])

    def _guess_initial_params_fallback(
        self, t: np.ndarray, q: np.ndarray, model_type: ArpsModel
    ) -> np.ndarray:
        """
        保守的降级初始值猜测 (当主策略失败时使用)
        """
        qi_guess = float(np.percentile(q, 95)) if len(q) > 0 else 100.0
        Di_guess = 0.0005

        if model_type == ArpsModel.EXPONENTIAL:
            return np.array([qi_guess, Di_guess])
        elif model_type == ArpsModel.HARMONIC:
            return np.array([qi_guess, Di_guess])
        elif model_type == ArpsModel.HYPERBOLIC:
            return np.array([qi_guess, Di_guess, 0.3])

    def _calculate_goodness(
        self, q_actual: np.ndarray, q_fitted: np.ndarray
    ) -> Tuple[float, float]:
        """
        计算拟合优度指标: R² 和 RMSE

        Parameters
        ----------
        q_actual : np.ndarray
            实际产量 (保证 > 0)
        q_fitted : np.ndarray
            拟合产量

        Returns
        -------
        Tuple[float, float]
            (R², RMSE)
        """
        residuals = q_actual - q_fitted
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((q_actual - np.mean(q_actual)) ** 2)
        r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
        r_squared = float(np.clip(r_squared, -1.0, 1.0))
        rmse = float(np.sqrt(np.mean(residuals ** 2)))
        return r_squared, rmse

    def _safe_curve_fit(
        self,
        func,
        t: np.ndarray,
        q: np.ndarray,
        p0: np.ndarray,
        bounds: Tuple[np.ndarray, np.ndarray],
    ) -> Tuple[np.ndarray, Optional[np.ndarray], bool]:
        """
        安全调用 curve_fit，捕获协方差估计失败的警告。

        当 SciPy 抛出 OptimizeWarning: Covariance of the parameters
        could not be estimated 时，不中断流程，而是降级为：
        - 返回 popt (参数估计仍然有效)
        - pcov 设为 None (标记协方差不可信)
        - covariance_valid = False

        Parameters
        ----------
        func : callable
            模型函数
        t : np.ndarray
            时间数组
        q : np.ndarray
            产量数组 (保证 > 0)
        p0 : np.ndarray
            初始参数
        bounds : Tuple[np.ndarray, np.ndarray]
            边界约束

        Returns
        -------
        Tuple[np.ndarray, Optional[np.ndarray], bool]
            (popt, pcov, covariance_valid)
        """
        cov_valid = True
        pcov = None

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always", OptimizeWarning)
            warnings.simplefilter("always", RuntimeWarning)

            try:
                popt, pcov = curve_fit(
                    func,
                    t,
                    q,
                    p0=p0,
                    bounds=bounds,
                    maxfev=self.maxfev,
                    method="trf",
                    tr_solver="exact",
                    loss="linear",
                )
            except RuntimeError as e:
                if "Optimal parameters not found" in str(e):
                    try:
                        popt, pcov = curve_fit(
                            func, t, q,
                            p0=self._guess_initial_params_fallback(
                                t, q,
                                ArpsModel.HYPERBOLIC
                            ),
                            bounds=bounds,
                            maxfev=self.maxfev * 2,
                            method="trf",
                            tr_solver="lsmr",
                            loss="soft_l1",
                            f_scale=float(np.median(q) * 0.1) if len(q) > 0 else 10.0,
                        )
                    except Exception:
                        raise e
                else:
                    raise

        for w in caught_warnings:
            if issubclass(w.category, OptimizeWarning):
                cov_valid = False
                pcov = None
            elif issubclass(w.category, RuntimeWarning):
                if "divide by zero" in str(w.message) or "overflow" in str(w.message):
                    cov_valid = False
                    pcov = None

        if pcov is not None:
            try:
                if np.any(np.isinf(pcov)) or np.any(np.isnan(pcov)):
                    pcov = None
                    cov_valid = False
            except Exception:
                pcov = None
                cov_valid = False

        return popt, pcov, cov_valid

    def fit_single(
        self,
        t: np.ndarray,
        q: np.ndarray,
        model_type: ArpsModel,
        p0: Optional[np.ndarray] = None,
        bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> FitResult:
        """
        对单一模型进行非线性最小二乘拟合

        Parameters
        ----------
        t : np.ndarray
            时间数组 (天)，形状 (N,)
        q : np.ndarray
            产量数组，形状 (N,)
        model_type : ArpsModel
            递减模型类型
        p0 : Optional[np.ndarray]
            自定义初始参数，None 则自动估计
        bounds : Optional[Tuple[np.ndarray, np.ndarray]]
            自定义参数边界，None 则使用数据驱动严苛边界

        Returns
        -------
        FitResult
            拟合结果对象
        """
        param_names = get_param_names(model_type)
        func = get_model_function(model_type)

        t_clean, q_clean = _enforce_positive_data(t, q, _MIN_RATE_FLOOR)

        if len(t_clean) < 3:
            return FitResult(
                model_type=model_type,
                params=np.array([]),
                param_names=param_names,
                covariance=None,
                r_squared=0.0,
                rmse=float("inf"),
                fitted_curve=np.array([]),
                success=False,
                message=f"有效数据点不足 ({len(t_clean)} < 3)，无法进行拟合。可能原因：大量关井数据",
                covariance_valid=False,
            )

        tight_bounds = _get_tight_bounds(model_type, t_clean, q_clean)

        if bounds is not None:
            lb = np.maximum(bounds[0], tight_bounds[0])
            ub = np.minimum(bounds[1], tight_bounds[1])
            bounds = (lb, ub)
        else:
            bounds = tight_bounds

        if p0 is None:
            p0 = self._guess_initial_params(t_clean, q_clean, model_type)

        p0 = np.clip(p0, bounds[0] * 1.01, bounds[1] * 0.99)

        try:
            popt, pcov, cov_valid = self._safe_curve_fit(
                func, t_clean, q_clean, p0, bounds
            )

            q_fitted = func(t_clean, *popt)
            r_squared, rmse = self._calculate_goodness(q_clean, q_fitted)

            msg = "拟合成功"
            if not cov_valid:
                msg = "拟合完成 (协方差矩阵估计失败，参数不确定性不可信，但点估计仍有效)"

            return FitResult(
                model_type=model_type,
                params=popt,
                param_names=param_names,
                covariance=pcov,
                r_squared=r_squared,
                rmse=rmse,
                fitted_curve=q_fitted,
                success=True,
                message=msg,
                covariance_valid=cov_valid,
            )

        except Exception as e:
            fallback_p0 = self._guess_initial_params_fallback(t_clean, q_clean, model_type)
            fallback_p0 = np.clip(fallback_p0, bounds[0] * 1.01, bounds[1] * 0.99)

            try:
                popt, pcov, cov_valid = self._safe_curve_fit(
                    func, t_clean, q_clean, fallback_p0, bounds
                )

                q_fitted = func(t_clean, *popt)
                r_squared, rmse = self._calculate_goodness(q_clean, q_fitted)

                msg = "拟合成功 (降级策略)"
                if not cov_valid:
                    msg = "拟合完成 (降级策略, 协方差不可信)"

                return FitResult(
                    model_type=model_type,
                    params=popt,
                    param_names=param_names,
                    covariance=pcov,
                    r_squared=r_squared,
                    rmse=rmse,
                    fitted_curve=q_fitted,
                    success=True,
                    message=msg,
                    covariance_valid=cov_valid,
                )

            except Exception as e2:
                return FitResult(
                    model_type=model_type,
                    params=fallback_p0,
                    param_names=param_names,
                    covariance=None,
                    r_squared=0.0,
                    rmse=float("inf"),
                    fitted_curve=np.full_like(t_clean, np.nan),
                    success=False,
                    message=f"拟合失败: {str(e2)[:80]}",
                    covariance_valid=False,
                )

    def fit_all(
        self,
        t: np.ndarray,
        q: np.ndarray,
        models: Optional[List[ArpsModel]] = None,
    ) -> MultiModelFitResult:
        """
        对多个模型同时进行拟合并返回结果集合

        Parameters
        ----------
        t : np.ndarray
            时间数组
        q : np.ndarray
            产量数组
        models : Optional[List[ArpsModel]]
            要拟合的模型列表，None 则拟合全部三种

        Returns
        -------
        MultiModelFitResult
            多模型拟合结果集合
        """
        if models is None:
            models = [
                ArpsModel.EXPONENTIAL,
                ArpsModel.HYPERBOLIC,
                ArpsModel.HARMONIC,
            ]

        multi = MultiModelFitResult()
        for m in models:
            result = self.fit_single(t, q, m)
            multi.add_result(result)

        return multi
