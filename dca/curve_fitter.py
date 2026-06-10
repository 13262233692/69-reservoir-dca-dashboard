"""
非线性曲线拟合求解器模块

基于 SciPy 的 curve_fit (Levenberg-Marquardt / Trust Region Reflective)
对产量数据进行 Arps 递减方程非线性最小二乘回归。
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import curve_fit

from .arps_models import (
    ArpsModel,
    get_default_bounds,
    get_model_function,
    get_param_names,
)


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
    covariance : np.ndarray
        参数协方差矩阵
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
        return max(self.results.values(), key=lambda r: r.r_squared)

    def add_result(self, result: FitResult):
        self.results[result.model_type] = result


class CurveFitter:
    """
    Arps 递减曲线非线性拟合器

    封装 SciPy curve_fit，提供稳健的参数初始猜测和边界约束，
    从含噪声的实际产量数据中回归 qi, Di, b 参数。
    """

    def __init__(
        self,
        maxfev: int = 20000,
        method: str = "trf",
        time_unit_days: bool = True,
    ):
        """
        Parameters
        ----------
        maxfev : int
            最大函数调用次数
        method : str
            拟合方法: 'trf' (Trust Region Reflective) 或 'lm' (Levenberg-Marquardt)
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
        基于数据启发式估计参数初始值

        Parameters
        ----------
        t : np.ndarray
            时间数组
        q : np.ndarray
            产量数组
        model_type : ArpsModel
            模型类型

        Returns
        -------
        np.ndarray
            初始参数猜测
        """
        qi_guess = float(np.max(q))

        valid = q > 0
        if np.sum(valid) >= 2:
            t_valid = t[valid]
            q_valid = q[valid]
            log_q = np.log(q_valid)
            slope, _ = np.polyfit(t_valid, log_q, 1)
            Di_guess = abs(float(slope))
            Di_guess = max(Di_guess, 1e-6)
        else:
            Di_guess = 0.001

        if model_type == ArpsModel.EXPONENTIAL:
            return np.array([qi_guess, Di_guess])
        elif model_type == ArpsModel.HARMONIC:
            return np.array([qi_guess, Di_guess])
        elif model_type == ArpsModel.HYPERBOLIC:
            return np.array([qi_guess, Di_guess, 0.5])

    def _calculate_goodness(
        self, q_actual: np.ndarray, q_fitted: np.ndarray
    ) -> Tuple[float, float]:
        """
        计算拟合优度指标: R² 和 RMSE

        Parameters
        ----------
        q_actual : np.ndarray
            实际产量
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
        rmse = np.sqrt(np.mean(residuals ** 2))
        return float(r_squared), float(rmse)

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
            自定义参数边界，None 则使用默认值

        Returns
        -------
        FitResult
            拟合结果对象
        """
        t = np.asarray(t, dtype=float).flatten()
        q = np.asarray(q, dtype=float).flatten()

        valid_mask = (q > 0) & (~np.isnan(q)) & (~np.isnan(t))
        t = t[valid_mask]
        q = q[valid_mask]

        if len(t) < 3:
            return FitResult(
                model_type=model_type,
                params=np.array([]),
                param_names=get_param_names(model_type),
                covariance=None,
                r_squared=0.0,
                rmse=float("inf"),
                fitted_curve=np.array([]),
                success=False,
                message="有效数据点不足 (<3)，无法进行拟合",
            )

        func = get_model_function(model_type)
        param_names = get_param_names(model_type)

        if p0 is None:
            p0 = self._guess_initial_params(t, q, model_type)
        if bounds is None:
            bounds = get_default_bounds(model_type)

        try:
            popt, pcov = curve_fit(
                func,
                t,
                q,
                p0=p0,
                bounds=bounds,
                maxfev=self.maxfev,
                method=self.method if self.method != "lm" else "trf",
            )

            q_fitted = func(t, *popt)
            r_squared, rmse = self._calculate_goodness(q, q_fitted)

            return FitResult(
                model_type=model_type,
                params=popt,
                param_names=param_names,
                covariance=pcov,
                r_squared=r_squared,
                rmse=rmse,
                fitted_curve=q_fitted,
                success=True,
                message="拟合成功",
            )

        except Exception as e:
            return FitResult(
                model_type=model_type,
                params=p0,
                param_names=param_names,
                covariance=None,
                r_squared=0.0,
                rmse=float("inf"),
                fitted_curve=np.full_like(t, np.nan),
                success=False,
                message=f"拟合失败: {str(e)}",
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
