"""
EUR (Estimated Ultimate Recovery) 可采储量计算模块

基于拟合出的 Arps 递减曲线进行:
1. 未来产量推演 (默认 30 年)
2. 经济极限产量 (Economic Limit Rate) 截断
3. 生命周期产量定积分求解 EUR

防御机制：
- 拟合参数合法性检查 (qi, Di, b 必须在物理合理范围)
- 解析积分中的数值溢出保护
- 废弃时间求解的边界防护
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.integrate import quad

from .arps_models import (
    ArpsModel,
    exponential_decline,
    get_model_function,
    harmonic_decline,
    hyperbolic_decline,
)
from .curve_fitter import FitResult


@dataclass
class EURResult:
    """
    EUR 计算结果

    Attributes
    ----------
    eur : float
        最终可采储量 (产量单位 × 时间)
    economic_limit : float
        经济极限产量
    abandonment_time : float
        废弃时间 (从 t=0 开始计算，天)
    actual_production_days : int
        实际生产天数
    forecast_days : int
        预测天数 (经济寿命)
    t_forecast : np.ndarray
        完整时间轴 (实际+预测)
    q_forecast : np.ndarray
        完整产量曲线 (实际拟合+预测)
    cumulative_production : np.ndarray
        累积产量曲线
    eur_historical : float
        历史累积产量
    eur_forecast : float
        未来预测累积产量
    model_type : ArpsModel
        使用的模型类型
    """
    eur: float
    economic_limit: float
    abandonment_time: float
    actual_production_days: int
    forecast_days: int
    t_forecast: np.ndarray
    q_forecast: np.ndarray
    cumulative_production: np.ndarray
    eur_historical: float
    eur_forecast: float
    model_type: ArpsModel


def _validate_fit_params(fit_result: FitResult) -> Tuple[bool, str]:
    """
    验证拟合参数的物理合理性

    Returns
    -------
    Tuple[bool, str]
        (is_valid, reason)
    """
    if not fit_result.success:
        return False, "拟合未成功"

    params = fit_result.params
    if len(params) == 0:
        return False, "参数为空"

    qi = params[0]
    Di = params[1]

    if qi <= 0:
        return False, f"qi = {qi:.4f} <= 0，物理上不合理"
    if qi > 1e6:
        return False, f"qi = {qi:.1f} > 1,000,000，可能溢出"
    if Di <= 0:
        return False, f"Di = {Di:.8f} <= 0，递减率必须为正"
    if Di > 0.1:
        return False, f"Di = {Di:.6f} > 0.1/day，每日递减超 10% 不合理"

    if len(params) == 3:
        b = params[2]
        if b <= 0 or b >= 1:
            return False, f"b = {b:.4f} 不在 (0, 1) 开区间内"

    return True, "参数合法"


class EURCalculator:
    """
    可采储量 (EUR) 计算器

    基于拟合的 Arps 递减曲线，推演未来产量，进行经济极限截断，
    并通过解析积分或数值积分求解最终可采储量。
    """

    def __init__(
        self,
        economic_limit: float = 5.0,
        forecast_years: int = 30,
    ):
        """
        Parameters
        ----------
        economic_limit : float
            经济极限产量 (bbl/day 或 m3/day)，低于此值视为停产
        forecast_years : int
            最大预测年限，默认 30 年
        """
        self.economic_limit = max(economic_limit, 0.1)
        self.forecast_years = forecast_years
        self.days_per_year = 365.0

    def _integrate_analytical(
        self,
        model_type: ArpsModel,
        qi: float,
        Di: float,
        b: float,
        t_start: float,
        t_end: float,
    ) -> float:
        """
        解析积分计算区间 [t_start, t_end] 内的累积产量。
        内置数值溢出保护。

        指数递减 (b=0):
            Np = qi/Di * [exp(-Di*t_start) - exp(-Di*t_end)]

        双曲线递减 (0<b<1):
            Np = qi/[Di*(1-b)] * [(1+b*Di*t_start)^((b-1)/b) - (1+b*Di*t_end)^((b-1)/b)]

        调和递减 (b=1):
            Np = qi/Di * ln[(1+Di*t_end) / (1+Di*t_start)]

        Parameters
        ----------
        model_type : ArpsModel
            模型类型
        qi, Di, b : float
            模型参数
        t_start, t_end : float
            积分区间

        Returns
        -------
        float
            区间累积产量
        """
        if t_end <= t_start:
            return 0.0

        qi = max(qi, 0.0)
        Di = max(Di, 1e-10)

        if model_type == ArpsModel.EXPONENTIAL:
            try:
                exp_start = np.exp(-Di * t_start)
                exp_end = np.exp(-Di * t_end)
                if not (np.isfinite(exp_start) and np.isfinite(exp_end)):
                    return self._integrate_numerical(model_type, qi, Di, b, t_start, t_end)
                result = (qi / Di) * (exp_start - exp_end)
                return float(result) if np.isfinite(result) else 0.0
            except (OverflowError, FloatingPointError):
                return self._integrate_numerical(model_type, qi, Di, b, t_start, t_end)

        elif model_type == ArpsModel.HYPERBOLIC:
            b = np.clip(b, 0.01, 0.99)
            one_minus_b = 1.0 - b
            try:
                base_start = 1.0 + b * Di * t_start
                base_end = 1.0 + b * Di * t_end
                if base_start <= 0 or base_end <= 0:
                    return self._integrate_numerical(model_type, qi, Di, b, t_start, t_end)

                exponent = (b - 1.0) / b
                term_start = base_start ** exponent
                term_end = base_end ** exponent

                if not (np.isfinite(term_start) and np.isfinite(term_end)):
                    return self._integrate_numerical(model_type, qi, Di, b, t_start, t_end)

                result = (qi / (Di * one_minus_b)) * (term_start - term_end)
                return float(result) if np.isfinite(result) else 0.0
            except (OverflowError, FloatingPointError, ZeroDivisionError):
                return self._integrate_numerical(model_type, qi, Di, b, t_start, t_end)

        elif model_type == ArpsModel.HARMONIC:
            try:
                denom_start = 1.0 + Di * t_start
                denom_end = 1.0 + Di * t_end
                if denom_start <= 0 or denom_end <= 0:
                    return 0.0
                log_ratio = np.log(denom_end / denom_start)
                if not np.isfinite(log_ratio):
                    return self._integrate_numerical(model_type, qi, Di, b, t_start, t_end)
                result = (qi / Di) * log_ratio
                return float(result) if np.isfinite(result) else 0.0
            except (OverflowError, FloatingPointError, ZeroDivisionError):
                return self._integrate_numerical(model_type, qi, Di, b, t_start, t_end)

        return 0.0

    def _integrate_numerical(
        self,
        model_type: ArpsModel,
        qi: float,
        Di: float,
        b: float,
        t_start: float,
        t_end: float,
    ) -> float:
        """
        数值积分后备方案，当解析积分溢出时使用

        Parameters
        ----------
        model_type : ArpsModel
            模型类型
        qi, Di, b : float
            模型参数
        t_start, t_end : float
            积分区间

        Returns
        -------
        float
            区间累积产量
        """
        func = get_model_function(model_type)

        if model_type == ArpsModel.EXPONENTIAL:
            def integrand(t):
                return exponential_decline(np.atleast_1d(t), qi, Di)[0]
        elif model_type == ArpsModel.HYPERBOLIC:
            b_safe = np.clip(b, 0.01, 0.99)
            def integrand(t):
                return hyperbolic_decline(np.atleast_1d(t), qi, Di, b_safe)[0]
        elif model_type == ArpsModel.HARMONIC:
            def integrand(t):
                return harmonic_decline(np.atleast_1d(t), qi, Di)[0]
        else:
            return 0.0

        try:
            result, _ = quad(integrand, t_start, t_end, limit=200, epsabs=1e-6)
            return float(result) if np.isfinite(result) else 0.0
        except Exception:
            return 0.0

    def _find_abandonment_time(
        self,
        model_type: ArpsModel,
        params: np.ndarray,
        t_start: float,
        t_max: float,
    ) -> float:
        """
        求解产量下降到经济极限时的时间 (二分法)。
        内置边界防护。

        Parameters
        ----------
        model_type : ArpsModel
            模型类型
        params : np.ndarray
            模型参数
        t_start : float
            起始时间
        t_max : float
            最大搜索时间

        Returns
        -------
        float
            废弃时间
        """
        func = get_model_function(model_type)

        try:
            q_at_start = func(np.array([t_start]), *params)[0]
        except Exception:
            return t_start

        if not np.isfinite(q_at_start) or q_at_start <= 0:
            return t_start

        if q_at_start <= self.economic_limit:
            return t_start

        try:
            q_at_max = func(np.array([t_max]), *params)[0]
        except Exception:
            q_at_max = 0.0

        if not np.isfinite(q_at_max):
            q_at_max = 0.0

        if q_at_max > self.economic_limit:
            extended_max = t_start + 100 * self.days_per_year
            try:
                q_at_extended = func(np.array([extended_max]), *params)[0]
                if np.isfinite(q_at_extended) and q_at_extended > self.economic_limit:
                    return t_max
            except Exception:
                pass
            return t_max

        lo, hi = float(t_start), float(t_max)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            try:
                q_mid = func(np.array([mid]), *params)[0]
            except Exception:
                q_mid = 0.0

            if not np.isfinite(q_mid):
                q_mid = 0.0

            if q_mid > self.economic_limit:
                lo = mid
            else:
                hi = mid
            if abs(hi - lo) < 1e-3:
                break
        return 0.5 * (lo + hi)

    def calculate(
        self,
        fit_result: FitResult,
        t_actual: np.ndarray,
        q_actual: np.ndarray,
        economic_limit: Optional[float] = None,
        forecast_years: Optional[int] = None,
    ) -> EURResult:
        """
        计算 EUR 及完整预测曲线

        Parameters
        ----------
        fit_result : FitResult
            拟合结果
        t_actual : np.ndarray
            实际生产时间数组
        q_actual : np.ndarray
            实际产量数组
        economic_limit : Optional[float]
            覆写经济极限产量
        forecast_years : Optional[int]
            覆写最大预测年限

        Returns
        -------
        EURResult
            EUR 计算结果
        """
        if economic_limit is not None:
            self.economic_limit = max(float(economic_limit), 0.1)
        if forecast_years is not None:
            self.forecast_years = int(forecast_years)

        t_actual = np.asarray(t_actual, dtype=float)
        q_actual = np.asarray(q_actual, dtype=float)

        valid_mask = np.isfinite(t_actual) & np.isfinite(q_actual) & (q_actual > 0)
        t_actual_valid = t_actual[valid_mask]
        q_actual_valid = q_actual[valid_mask]

        t_historical_end = float(np.max(t_actual_valid)) if len(t_actual_valid) > 0 else 0.0

        t_max_forecast = t_historical_end + self.forecast_years * self.days_per_year

        model_type = fit_result.model_type
        params = fit_result.params

        is_valid, reason = _validate_fit_params(fit_result)
        if not is_valid:
            return EURResult(
                eur=0.0,
                economic_limit=self.economic_limit,
                abandonment_time=t_historical_end,
                actual_production_days=int(t_historical_end),
                forecast_days=0,
                t_forecast=np.array([0.0]),
                q_forecast=np.array([0.0]),
                cumulative_production=np.array([0.0]),
                eur_historical=0.0,
                eur_forecast=0.0,
                model_type=model_type,
            )

        t_abandonment = self._find_abandonment_time(
            model_type, params, t_historical_end, t_max_forecast
        )

        func = get_model_function(model_type)
        actual_days = int(t_historical_end)

        n_dense = max(2000, int(t_abandonment * 2))
        n_dense = min(n_dense, 100000)
        t_full = np.linspace(0, t_abandonment, n_dense)

        try:
            q_full = func(t_full, *params)
        except Exception:
            q_full = np.zeros_like(t_full)

        q_full = np.where(
            np.isfinite(q_full) & (q_full >= self.economic_limit),
            q_full,
            0.0,
        )

        qi_val, Di_val, b_val = self._unpack_params(model_type, params)

        eur_historical = self._integrate_analytical(
            model_type, qi_val, Di_val, b_val, 0.0, t_historical_end
        )
        eur_forecast = self._integrate_analytical(
            model_type, qi_val, Di_val, b_val, t_historical_end, t_abandonment
        )
        eur_total = eur_historical + eur_forecast

        if not np.isfinite(eur_total) or eur_total < 0:
            dt = t_full[1] - t_full[0] if len(t_full) > 1 else 1.0
            cumulative = np.cumsum(np.where(q_full > 0, q_full, 0.0)) * dt
            eur_total = float(cumulative[-1]) if len(cumulative) > 0 else 0.0
            eur_historical = eur_total * (t_historical_end / t_abandonment) if t_abandonment > 0 else eur_total
            eur_forecast = eur_total - eur_historical

        dt = t_full[1] - t_full[0] if len(t_full) > 1 else 1.0
        cumulative = np.cumsum(np.where(q_full > 0, q_full, 0.0)) * dt

        return EURResult(
            eur=float(eur_total),
            economic_limit=self.economic_limit,
            abandonment_time=float(t_abandonment),
            actual_production_days=actual_days,
            forecast_days=int(t_abandonment - t_historical_end),
            t_forecast=t_full,
            q_forecast=q_full,
            cumulative_production=cumulative,
            eur_historical=float(eur_historical) if np.isfinite(eur_historical) else 0.0,
            eur_forecast=float(eur_forecast) if np.isfinite(eur_forecast) else 0.0,
            model_type=model_type,
        )

    def _unpack_params(
        self, model_type: ArpsModel, params: np.ndarray
    ) -> Tuple[float, float, float]:
        """将参数数组解包为 (qi, Di, b) 格式"""
        if model_type == ArpsModel.EXPONENTIAL:
            qi, Di = params[0], params[1]
            return qi, Di, 0.0
        elif model_type == ArpsModel.HYPERBOLIC:
            qi, Di, b = params[0], params[1], params[2]
            return qi, Di, b
        elif model_type == ArpsModel.HARMONIC:
            qi, Di = params[0], params[1]
            return qi, Di, 1.0
        return 0.0, 0.0, 0.0
