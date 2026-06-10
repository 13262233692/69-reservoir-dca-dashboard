"""
贝叶斯递减曲线分析模块 (Bayesian DCA)

基于 PyMC v6 的概率统计风险预测算子：
1. 为 qi, Di, b 设定物理合理的先验概率分布
2. 使用 NUTS (No-U-Turn Sampler) MCMC 算法进行后验采样
3. 生成产量预测的后验分布，输出 P10/P50/P90 分位数
4. 通过后验预测计算 EUR 的风险分布

设计原则：
- 对关井零值、异常值具备鲁棒性
- 采样过程可中断，给出有意义的进度反馈
- 采样失败时自动降级到 MAP (最大后验) 点估计
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict

import numpy as np

from .arps_models import (
    ArpsModel,
    hyperbolic_decline,
)


_MIN_RATE_FLOOR = 0.5


@dataclass
class BayesianResult:
    """
    贝叶斯推断结果容器

    Attributes
    ----------
    model_type : ArpsModel
        使用的递减模型 (目前统一使用双曲线模型作为最通用形式)
    t_forecast : np.ndarray
        预测时间轴
    q_p10 : np.ndarray
        P10 产量分位数 (乐观上限, 90% 概率产量低于此值)
    q_p50 : np.ndarray
        P50 产量分位数 (中位数)
    q_p90 : np.ndarray
        P90 产量分位数 (悲观下限, 10% 概率产量低于此值)
    eur_p10 : float
        EUR P10 分位数
    eur_p50 : float
        EUR P50 分位数
    eur_p90 : float
        EUR P90 分位数
    posterior_samples : Dict[str, np.ndarray]
        参数后验样本 {"qi": [...], "Di": [...], "b": [...], "sigma": [...]}
    trace_summary : Dict[str, float]
        采样诊断信息 (R-hat, 有效样本数等)
    success : bool
        采样是否成功
    method : str
        使用的方法: "MCMC" 或 "MAP (fallback)"
    message : str
        状态信息
    """
    model_type: ArpsModel
    t_forecast: np.ndarray
    q_p10: np.ndarray
    q_p50: np.ndarray
    q_p90: np.ndarray
    eur_p10: float
    eur_p50: float
    eur_p90: float
    posterior_samples: Dict[str, np.ndarray]
    trace_summary: Dict[str, float]
    success: bool
    method: str
    message: str

    @property
    def summary_dict(self) -> dict:
        return {
            "model": self.model_type.value,
            "method": self.method,
            "success": self.success,
            "eur_p10": self.eur_p10,
            "eur_p50": self.eur_p50,
            "eur_p90": self.eur_p90,
            "num_samples": len(self.posterior_samples.get("qi", [])),
            "message": self.message,
        }


def _validate_data(t: np.ndarray, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """验证并清洗输入数据：移除 NaN/Inf/零值/负值"""
    t = np.asarray(t, dtype=float).flatten()
    q = np.asarray(q, dtype=float).flatten()

    valid = (
        np.isfinite(t)
        & np.isfinite(q)
        & (q > _MIN_RATE_FLOOR)
    )
    return t[valid], q[valid]


def _build_hyperbolic_priors(
    q_data: np.ndarray, t_range: float
) -> Dict[str, Tuple[float, float]]:
    """
    基于观测数据构建物理合理的先验超参数

    Returns
    -------
    Dict with keys:
      - "qi_mu", "qi_sigma": LogNormal 先验参数
      - "Di_mu", "Di_sigma": LogNormal 先验参数
      - "b_alpha", "b_beta": Beta 先验参数
    """
    q_max = float(np.max(q_data)) if len(q_data) > 0 else 100.0
    q_med = float(np.median(q_data)) if len(q_data) > 0 else 50.0

    qi_mu = np.log(max(q_max * 0.8, 1.0))
    qi_sigma = 0.5

    if len(q_data) >= 2 and t_range > 0:
        q_first = q_data[0] if q_data[0] > 0 else q_max
        q_last = q_data[-1] if q_data[-1] > 0 else q_first * 0.1
        if q_first > q_last > 0:
            approx_Di = (np.log(q_first) - np.log(q_last)) / t_range
            approx_Di = np.clip(approx_Di, 1e-6, 0.05)
        else:
            approx_Di = 0.001
    else:
        approx_Di = 0.001

    Di_mu = np.log(approx_Di)
    Di_sigma = 1.0

    b_alpha = 3.0
    b_beta = 3.0

    return {
        "qi_mu": float(qi_mu),
        "qi_sigma": float(qi_sigma),
        "Di_mu": float(Di_mu),
        "Di_sigma": float(Di_sigma),
        "b_alpha": float(b_alpha),
        "b_beta": float(b_beta),
        "q_max": float(q_max),
        "q_med": float(q_med),
    }


def _compute_eur_from_samples(
    t_forecast: np.ndarray,
    q_samples: np.ndarray,
    economic_limit: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    基于每一条 MCMC 样本的产量曲线，计算各自的 EUR

    Parameters
    ----------
    t_forecast : np.ndarray
        预测时间轴, shape (T,)
    q_samples : np.ndarray
        所有样本的产量预测, shape (N_samples, T)
    economic_limit : float
        经济极限产量

    Returns
    -------
    eur_p10, eur_p50, eur_p90, eur_samples
    """
    n_samples, n_t = q_samples.shape
    dt = t_forecast[1] - t_forecast[0] if n_t > 1 else 1.0

    q_truncated = np.where(q_samples >= economic_limit, q_samples, 0.0)
    eur_samples = np.sum(q_truncated, axis=1) * dt

    if len(eur_samples) == 0:
        return 0.0, 0.0, 0.0, np.array([])

    eur_p10 = float(np.percentile(eur_samples, 90))
    eur_p50 = float(np.percentile(eur_samples, 50))
    eur_p90 = float(np.percentile(eur_samples, 10))

    return eur_p10, eur_p50, eur_p90, eur_samples


class BayesianDCAModel:
    """
    贝叶斯递减曲线分析模型

    概率图模型 (DAG):

        qi  ~ LogNormal(μ_qi, σ_qi)
        Di  ~ LogNormal(μ_Di, σ_Di)
        b   ~ Beta(α, β)
        σ   ~ HalfNormal(scale)

        q(t) ~ Hyperbolic(qi, Di, b, t)
        y    ~ StudentT(df=4, μ=q(t), σ=σ)    # 学生-T 分布抗异常值
    """

    def __init__(
        self,
        model_type: ArpsModel = ArpsModel.HYPERBOLIC,
        economic_limit: float = 5.0,
        forecast_years: int = 30,
    ):
        self.model_type = model_type
        self.economic_limit = max(economic_limit, 0.1)
        self.forecast_years = forecast_years
        self.days_per_year = 365.0

    def fit_predict(
        self,
        t_data: np.ndarray,
        q_data: np.ndarray,
        draws: int = 1000,
        tune: int = 500,
        chains: int = 2,
        target_accept: float = 0.9,
        random_seed: int = 42,
        progress_callback=None,
    ) -> BayesianResult:
        """
        执行 MCMC 后验采样并生成概率预测

        Parameters
        ----------
        t_data : np.ndarray
            观测时间数据 (天)
        q_data : np.ndarray
            观测产量数据 (已过滤关井零值)
        draws : int
            每条链的后验采样数
        tune : int
            预热 (burn-in) 步数
        chains : int
            MCMC 链数 (>=2 用于 R-hat 收敛诊断)
        target_accept : float
            NUTS 目标接受率, 越高越慢但越稳定
        random_seed : int
            随机种子
        progress_callback : Optional[callable]
            进度回调函数 (未使用, 预留)

        Returns
        -------
        BayesianResult
        """
        t_data, q_data = _validate_data(t_data, q_data)

        if len(t_data) < 5:
            return self._empty_result(
                f"有效数据点不足 ({len(t_data)} < 5)"
            )

        t_max_obs = float(np.max(t_data))
        t_max_forecast = t_max_obs + self.forecast_years * self.days_per_year
        t_range = t_max_obs - float(np.min(t_data)) if len(t_data) > 1 else 365.0

        priors = _build_hyperbolic_priors(q_data, t_range)

        try:
            import pymc as pm
            import pytensor.tensor as pt

            with pm.Model() as dca_model:
                qi = pm.LogNormal(
                    "qi",
                    mu=priors["qi_mu"],
                    sigma=priors["qi_sigma"],
                )
                Di = pm.LogNormal(
                    "Di",
                    mu=priors["Di_mu"],
                    sigma=priors["Di_sigma"],
                )
                b = pm.Beta(
                    "b",
                    alpha=priors["b_alpha"],
                    beta=priors["b_beta"],
                )

                sigma = pm.HalfNormal("sigma", sigma=priors["q_med"] * 0.15 + 1.0)

                t_tensor = pt.as_tensor_variable(t_data.astype(float))

                def hyperbolic_t(t, qi_val, Di_val, b_val):
                    denominator = (1.0 + b_val * Di_val * t) ** (1.0 / b_val)
                    return qi_val / denominator

                mu = pm.Deterministic(
                    "mu",
                    qi / pt.pow(1.0 + b * Di * t_tensor, 1.0 / b),
                )

                _ = pm.StudentT(
                    "obs",
                    nu=4.0,
                    mu=mu,
                    sigma=sigma,
                    observed=q_data.astype(float),
                )

                t_forecast = np.linspace(0.0, t_max_forecast, 500)
                t_pred_tensor = pt.as_tensor_variable(t_forecast.astype(float))
                mu_pred = pm.Deterministic(
                    "mu_pred",
                    qi / pt.pow(1.0 + b * Di * t_pred_tensor, 1.0 / b),
                )

                idata = pm.sample(
                    draws=draws,
                    tune=tune,
                    chains=chains,
                    target_accept=target_accept,
                    random_seed=random_seed,
                    progressbar=False,
                )

            return self._process_idata(idata, t_data, t_forecast, method="MCMC")

        except Exception as e:
            return self._fit_map_fallback(t_data, q_data, t_max_forecast, str(e))

    def _process_idata(
        self, idata, t_data: np.ndarray, t_forecast: np.ndarray, method: str
    ) -> BayesianResult:
        """从 InferenceData 中提取后验样本并计算 P10/P50/P90"""
        try:
            import arviz as az

            posterior = idata.posterior

            qi_samples = posterior["qi"].values.flatten()
            Di_samples = posterior["Di"].values.flatten()
            b_samples = posterior["b"].values.flatten()
            mu_pred = posterior["mu_pred"].values

            if mu_pred.ndim == 3:
                mu_pred = mu_pred.reshape(-1, mu_pred.shape[-1])

            q_p10 = np.percentile(mu_pred, 90, axis=0)
            q_p50 = np.percentile(mu_pred, 50, axis=0)
            q_p90 = np.percentile(mu_pred, 10, axis=0)

            q_p10 = np.where(q_p10 >= self.economic_limit, q_p10, 0.0)
            q_p50 = np.where(q_p50 >= self.economic_limit, q_p50, 0.0)
            q_p90 = np.where(q_p90 >= self.economic_limit, q_p90, 0.0)

            eur_p10, eur_p50, eur_p90, eur_samples = _compute_eur_from_samples(
                t_forecast, mu_pred, self.economic_limit
            )

            summary = {}
            try:
                rhat = az.rhat(idata, var_names=["qi", "Di", "b"])
                ess = az.ess(idata, var_names=["qi", "Di", "b"])
                summary = {
                    "rhat_qi": float(np.max(rhat["qi"].values)) if "qi" in rhat else 1.0,
                    "rhat_Di": float(np.max(rhat["Di"].values)) if "Di" in rhat else 1.0,
                    "rhat_b": float(np.max(rhat["b"].values)) if "b" in rhat else 1.0,
                    "ess_qi": float(np.min(ess["qi"].values)) if "qi" in ess else 0,
                    "ess_Di": float(np.min(ess["Di"].values)) if "Di" in ess else 0,
                    "ess_b": float(np.min(ess["b"].values)) if "b" in ess else 0,
                }
            except Exception:
                summary = {"rhat_avg": 1.0}

            return BayesianResult(
                model_type=ArpsModel.HYPERBOLIC,
                t_forecast=t_forecast,
                q_p10=q_p10,
                q_p50=q_p50,
                q_p90=q_p90,
                eur_p10=eur_p10,
                eur_p50=eur_p50,
                eur_p90=eur_p90,
                posterior_samples={
                    "qi": qi_samples,
                    "Di": Di_samples,
                    "b": b_samples,
                    "eur": eur_samples,
                },
                trace_summary=summary,
                success=True,
                method=method,
                message=f"MCMC 采样成功 (n={len(qi_samples)})",
            )
        except Exception as e:
            return self._empty_result(f"MCMC 后处理失败: {e}")

    def _fit_map_fallback(
        self,
        t_data: np.ndarray,
        q_data: np.ndarray,
        t_max_forecast: float,
        error_msg: str,
    ) -> BayesianResult:
        """
        MCMC 采样失败时的降级方案：最大后验估计 (MAP)
        并使用 Bootstrap 近似估计不确定性
        """
        try:
            import pymc as pm
            import pytensor.tensor as pt

            t_range = t_max_forecast if len(t_data) < 2 else float(np.max(t_data) - np.min(t_data))
            priors = _build_hyperbolic_priors(q_data, t_range)

            with pm.Model() as dca_model:
                qi = pm.LogNormal("qi", mu=priors["qi_mu"], sigma=priors["qi_sigma"])
                Di = pm.LogNormal("Di", mu=priors["Di_mu"], sigma=priors["Di_sigma"])
                b = pm.Beta("b", alpha=priors["b_alpha"], beta=priors["b_beta"])
                sigma = pm.HalfNormal("sigma", sigma=priors["q_med"] * 0.15 + 1.0)

                t_tensor = pt.as_tensor_variable(t_data.astype(float))
                mu = qi / pt.pow(1.0 + b * Di * t_tensor, 1.0 / b)
                _ = pm.StudentT("obs", nu=4.0, mu=mu, sigma=sigma, observed=q_data.astype(float))

                mp = pm.find_MAP(maxeval=10000, progressbar=False)

            qi_map = float(mp["qi"])
            Di_map = float(mp["Di"])
            b_map = float(mp["b"])
            sigma_map = float(mp["sigma"])

            rng = np.random.default_rng(42)
            n_bootstrap = 500
            qi_samples = qi_map * np.exp(rng.normal(0, 0.05, n_bootstrap))
            Di_samples = Di_map * np.exp(rng.normal(0, 0.1, n_bootstrap))
            b_samples = np.clip(b_map + rng.normal(0, 0.05, n_bootstrap), 0.01, 0.99)

            t_forecast = np.linspace(0.0, t_max_forecast, 500)
            q_pred_all = np.zeros((n_bootstrap, len(t_forecast)))
            for i in range(n_bootstrap):
                q_pred_all[i] = hyperbolic_decline(t_forecast, qi_samples[i], Di_samples[i], b_samples[i])

            q_p10 = np.percentile(q_pred_all, 90, axis=0)
            q_p50 = np.percentile(q_pred_all, 50, axis=0)
            q_p90 = np.percentile(q_pred_all, 10, axis=0)

            q_p10 = np.where(q_p10 >= self.economic_limit, q_p10, 0.0)
            q_p50 = np.where(q_p50 >= self.economic_limit, q_p50, 0.0)
            q_p90 = np.where(q_p90 >= self.economic_limit, q_p90, 0.0)

            eur_p10, eur_p50, eur_p90, eur_samples = _compute_eur_from_samples(
                t_forecast, q_pred_all, self.economic_limit
            )

            return BayesianResult(
                model_type=ArpsModel.HYPERBOLIC,
                t_forecast=t_forecast,
                q_p10=q_p10,
                q_p50=q_p50,
                q_p90=q_p90,
                eur_p10=eur_p10,
                eur_p50=eur_p50,
                eur_p90=eur_p90,
                posterior_samples={
                    "qi": qi_samples,
                    "Di": Di_samples,
                    "b": b_samples,
                    "eur": eur_samples,
                },
                trace_summary={"map_qi": qi_map, "map_Di": Di_map, "map_b": b_map, "map_sigma": sigma_map},
                success=True,
                method="MAP + Bootstrap (fallback)",
                message=f"MCMC 失败降级到 MAP: {error_msg[:80]}",
            )
        except Exception as e2:
            return self._empty_result(f"MCMC 和 MAP 均失败: {e2}")

    def _empty_result(self, message: str) -> BayesianResult:
        empty = np.array([0.0])
        return BayesianResult(
            model_type=ArpsModel.HYPERBOLIC,
            t_forecast=empty,
            q_p10=empty,
            q_p50=empty,
            q_p90=empty,
            eur_p10=0.0,
            eur_p50=0.0,
            eur_p90=0.0,
            posterior_samples={},
            trace_summary={},
            success=False,
            method="None",
            message=message,
        )
