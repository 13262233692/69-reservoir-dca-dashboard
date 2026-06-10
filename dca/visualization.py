"""
Plotly 图表构建模块

生成产量递减分析所需的强交互图表：
- 实际产量散点 + 多模型拟合曲线 + 未来预测
- 累积产量曲线
- 拟合残差分析
- 模型对比雷达图 / 参数对比
"""

from typing import Dict, Optional

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .arps_models import ArpsModel
from .bayesian_model import BayesianResult
from .curve_fitter import FitResult, MultiModelFitResult
from .data_loader import ProductionData
from .eur_calculator import EURResult


MODEL_COLORS = {
    ArpsModel.EXPONENTIAL: "#EF4444",
    ArpsModel.HYPERBOLIC: "#3B82F6",
    ArpsModel.HARMONIC: "#10B981",
}

MODEL_NAMES_CN = {
    ArpsModel.EXPONENTIAL: "指数递减",
    ArpsModel.HYPERBOLIC: "双曲线递减",
    ArpsModel.HARMONIC: "调和递减",
}


def build_production_forecast_figure(
    prod_data: ProductionData,
    multi_fit: MultiModelFitResult,
    eur_results: Dict[ArpsModel, EURResult],
    selected_models: Optional[list] = None,
    show_water: bool = True,
    rate_type: str = "oil",
) -> go.Figure:
    """
    构建主图：实际产量散点 + 拟合曲线 + 未来预测

    Parameters
    ----------
    prod_data : ProductionData
        实际生产数据
    multi_fit : MultiModelFitResult
        多模型拟合结果
    eur_results : Dict[ArpsModel, EURResult]
        各模型 EUR 计算结果
    selected_models : Optional[list]
        要显示的模型列表
    show_water : bool
        是否显示产水量
    rate_type : str
        产量类型 'oil' 或 'liquid'

    Returns
    -------
    go.Figure
    """
    if selected_models is None:
        selected_models = list(multi_fit.results.keys())

    fig = go.Figure()

    if rate_type == "water":
        actual_q = prod_data.water_rate
    elif rate_type == "liquid":
        actual_q = prod_data.liquid_rate
    else:
        actual_q = prod_data.oil_rate

    fig.add_trace(
        go.Scatter(
            x=prod_data.days,
            y=actual_q,
            mode="markers",
            name=f"实际{('油量' if rate_type == 'oil' else ('水量' if rate_type == 'water' else '液量'))}",
            marker=dict(
                color="#1F2937",
                size=4,
                opacity=0.55,
                line=dict(width=0),
            ),
            hovertemplate="第 %{x:.0f} 天<br>产量: %{y:.2f}<extra></extra>",
        )
    )

    for model_type in selected_models:
        if model_type not in eur_results:
            continue
        eur = eur_results[model_type]
        color = MODEL_COLORS[model_type]
        name_cn = MODEL_NAMES_CN[model_type]

        fit = multi_fit.results[model_type]

        actual_end = prod_data.total_days
        actual_mask = eur.t_forecast <= actual_end
        forecast_mask = eur.t_forecast > actual_end

        fig.add_trace(
            go.Scatter(
                x=eur.t_forecast[actual_mask],
                y=eur.q_forecast[actual_mask],
                mode="lines",
                name=f"{name_cn} · 拟合 (R²={fit.r_squared:.4f})",
                line=dict(color=color, width=2.5),
                hovertemplate="第 %{x:.0f} 天<br>拟合产量: %{y:.2f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=eur.t_forecast[forecast_mask],
                y=eur.q_forecast[forecast_mask],
                mode="lines",
                name=f"{name_cn} · 预测 (EUR={eur.eur/1000:.1f}k)",
                line=dict(color=color, width=2.0, dash="dash"),
                hovertemplate="第 %{x:.0f} 天<br>预测产量: %{y:.2f}<extra></extra>",
            )
        )

    if eur_results:
        any_eur = next(iter(eur_results.values()))
        fig.add_hline(
            y=any_eur.economic_limit,
            line_dash="dot",
            line_color="#6B7280",
            annotation_text=f"经济极限产量 = {any_eur.economic_limit:.1f}",
            annotation_position="top right",
        )

    fig.update_layout(
        template="plotly_white",
        height=520,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
        ),
        xaxis=dict(
            title="生产时间 (天)",
            gridcolor="#E5E7EB",
            showgrid=True,
        ),
        yaxis=dict(
            title="产量 (bbl/day)" if rate_type == "oil" else "产水量 (bbl/day)" if rate_type == "water" else "产液量 (bbl/day)",
            gridcolor="#E5E7EB",
            showgrid=True,
        ),
        hovermode="x unified",
    )

    return fig


def build_cumulative_figure(
    prod_data: ProductionData,
    eur_results: Dict[ArpsModel, EURResult],
    selected_models: Optional[list] = None,
) -> go.Figure:
    """
    构建累积产量 + EUR 预测图
    """
    if selected_models is None:
        selected_models = list(eur_results.keys())

    fig = go.Figure()

    actual_cum = np.cumsum(prod_data.oil_rate)
    fig.add_trace(
        go.Scatter(
            x=prod_data.days,
            y=actual_cum,
            mode="lines",
            name="历史累积产量",
            line=dict(color="#1F2937", width=2),
            fill="tozeroy",
            fillcolor="rgba(31,41,55,0.08)",
        )
    )

    for model_type in selected_models:
        if model_type not in eur_results:
            continue
        eur = eur_results[model_type]
        color = MODEL_COLORS[model_type]
        name_cn = MODEL_NAMES_CN[model_type]

        fig.add_trace(
            go.Scatter(
                x=eur.t_forecast,
                y=eur.cumulative_production,
                mode="lines",
                name=f"{name_cn} · EUR = {eur.eur/1000:.1f}k bbl",
                line=dict(color=color, width=2.5),
            )
        )

        fig.add_hline(
            y=eur.eur,
            line_dash="dash",
            line_color=color,
            opacity=0.5,
        )

    fig.update_layout(
        template="plotly_white",
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
        ),
        xaxis=dict(title="生产时间 (天)", gridcolor="#E5E7EB"),
        yaxis=dict(title="累积产量 (bbl)", gridcolor="#E5E7EB"),
        hovermode="x unified",
    )

    return fig


def build_model_comparison_figure(
    multi_fit: MultiModelFitResult,
) -> go.Figure:
    """
    构建模型参数与拟合优度对比图
    """
    models = list(multi_fit.results.values())
    model_labels = [MODEL_NAMES_CN[m.model_type] for m in models]
    r_squared = [m.r_squared for m in models]
    rmse = [m.rmse for m in models]
    colors = [MODEL_COLORS[m.model_type] for m in models]

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("R² 拟合优度", "RMSE 均方根误差"),
        horizontal_spacing=0.15,
    )

    fig.add_trace(
        go.Bar(
            x=model_labels,
            y=r_squared,
            marker_color=colors,
            text=[f"{v:.4f}" for v in r_squared],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=model_labels,
            y=rmse,
            marker_color=colors,
            text=[f"{v:.2f}" for v in rmse],
            textposition="outside",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_layout(
        template="plotly_white",
        height=300,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    fig.update_yaxes(title_text="R²", row=1, col=1, gridcolor="#E5E7EB")
    fig.update_yaxes(title_text="RMSE", row=1, col=2, gridcolor="#E5E7EB")

    return fig


def build_bayesian_forecast_figure(
    prod_data: ProductionData,
    bayes_result: BayesianResult,
    economic_limit: float,
    rate_type: str = "oil",
    show_deterministic: bool = True,
    multi_fit: Optional[MultiModelFitResult] = None,
    eur_results: Optional[Dict[ArpsModel, EURResult]] = None,
) -> go.Figure:
    """
    构建贝叶斯概率预测主图：P10/P50/P90 概率带宽信封

    Parameters
    ----------
    prod_data : ProductionData
        实际生产数据
    bayes_result : BayesianResult
        贝叶斯推断结果 (含 P10/P50/P90)
    economic_limit : float
        经济极限产量
    rate_type : str
        产量类型
    show_deterministic : bool
        是否叠加显示确定性最小二乘拟合
    multi_fit, eur_results : Optional
        用于叠加显示确定性曲线

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    if rate_type == "water":
        actual_q = prod_data.water_rate
    elif rate_type == "liquid":
        actual_q = prod_data.liquid_rate
    else:
        actual_q = prod_data.oil_rate

    valid_q = actual_q[actual_q > 0.5] if hasattr(actual_q, "__len__") else []
    active_days = prod_data.days[actual_q > 0.5] if hasattr(actual_q, "__len__") else []

    fig.add_trace(
        go.Scatter(
            x=active_days,
            y=valid_q,
            mode="markers",
            name="实际产量 (过滤关井)",
            marker=dict(
                color="#1F2937",
                size=4,
                opacity=0.6,
                line=dict(width=0),
            ),
            hovertemplate="第 %{x:.0f} 天<br>产量: %{y:.2f}<extra></extra>",
        )
    )

    if bayes_result.success and len(bayes_result.t_forecast) > 1:
        t = bayes_result.t_forecast
        p10 = bayes_result.q_p10
        p50 = bayes_result.q_p50
        p90 = bayes_result.q_p90

        actual_end = prod_data.total_days

        fig.add_trace(
            go.Scatter(
                x=np.concatenate([t, t[::-1]]),
                y=np.concatenate([p10, p90[::-1]]),
                fill="toself",
                fillcolor="rgba(59, 130, 246, 0.22)",
                line=dict(color="rgba(59, 130, 246, 0)"),
                hoverinfo="skip",
                name="P10~P90 置信带",
                legendgroup="band",
                showlegend=True,
            )
        )

        actual_mask = t <= actual_end
        forecast_mask = t > actual_end

        fig.add_trace(
            go.Scatter(
                x=t[actual_mask],
                y=p50[actual_mask],
                mode="lines",
                name=f"贝叶斯 P50 (拟合) · {bayes_result.method}",
                line=dict(color="#2563EB", width=3),
                hovertemplate="第 %{x:.0f} 天<br>P50: %{y:.2f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=t[forecast_mask],
                y=p50[forecast_mask],
                mode="lines",
                name=f"贝叶斯 P50 (预测) · EUR P50={bayes_result.eur_p50/1000:.1f}k",
                line=dict(color="#2563EB", width=3, dash="dash"),
                hovertemplate="第 %{x:.0f} 天<br>P50: %{y:.2f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=t[forecast_mask],
                y=p10[forecast_mask],
                mode="lines",
                name=f"P10 (乐观) EUR={bayes_result.eur_p10/1000:.1f}k",
                line=dict(color="#60A5FA", width=1.5, dash="dot"),
                opacity=0.8,
                hovertemplate="第 %{x:.0f} 天<br>P10: %{y:.2f}<extra></extra>",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=t[forecast_mask],
                y=p90[forecast_mask],
                mode="lines",
                name=f"P90 (悲观) EUR={bayes_result.eur_p90/1000:.1f}k",
                line=dict(color="#1D4ED8", width=1.5, dash="dot"),
                opacity=0.8,
                hovertemplate="第 %{x:.0f} 天<br>P90: %{y:.2f}<extra></extra>",
            )
        )

    if show_deterministic and multi_fit is not None and eur_results is not None:
        for mt, eur in eur_results.items():
            fit = multi_fit.results.get(mt)
            if fit is None or not fit.success:
                continue
            color = MODEL_COLORS.get(mt, "#9CA3AF")
            name_cn = MODEL_NAMES_CN.get(mt, mt.value)
            actual_end = prod_data.total_days
            am = eur.t_forecast <= actual_end
            fm = eur.t_forecast > actual_end
            fig.add_trace(
                go.Scatter(
                    x=eur.t_forecast[am],
                    y=eur.q_forecast[am],
                    mode="lines",
                    name=f"{name_cn} (确定性 R²={fit.r_squared:.3f})",
                    line=dict(color=color, width=1.5, dash="solid"),
                    opacity=0.55,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=eur.t_forecast[fm],
                    y=eur.q_forecast[fm],
                    mode="lines",
                    name=f"{name_cn} (预测 EUR={eur.eur/1000:.1f}k)",
                    line=dict(color=color, width=1.5, dash="dash"),
                    opacity=0.55,
                    showlegend=False,
                )
            )

    fig.add_hline(
        y=economic_limit,
        line_dash="dot",
        line_color="#6B7280",
        annotation_text=f"经济极限产量 = {economic_limit:.1f}",
        annotation_position="top right",
    )

    fig.update_layout(
        template="plotly_white",
        height=560,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=10.5),
        ),
        xaxis=dict(
            title="生产时间 (天)",
            gridcolor="#E5E7EB",
            showgrid=True,
        ),
        yaxis=dict(
            title="产量 (bbl/day)" if rate_type == "oil" else "产水量 (bbl/day)",
            gridcolor="#E5E7EB",
            showgrid=True,
        ),
        hovermode="x unified",
    )

    return fig


def build_bayesian_cumulative_figure(
    prod_data: ProductionData,
    bayes_result: BayesianResult,
) -> go.Figure:
    """
    构建累积产量概率图 (P10/P50/P90 带宽)
    """
    fig = go.Figure()

    actual_cum = np.cumsum(np.where(prod_data.oil_rate > 0.5, prod_data.oil_rate, 0.0))
    fig.add_trace(
        go.Scatter(
            x=prod_data.days,
            y=actual_cum,
            mode="lines",
            name="历史累积产量",
            line=dict(color="#1F2937", width=2),
        )
    )

    if bayes_result.success and len(bayes_result.t_forecast) > 1:
        t = bayes_result.t_forecast
        dt = t[1] - t[0] if len(t) > 1 else 1.0

        cum_p10 = np.cumsum(np.where(bayes_result.q_p10 > 0, bayes_result.q_p10, 0.0)) * dt
        cum_p50 = np.cumsum(np.where(bayes_result.q_p50 > 0, bayes_result.q_p50, 0.0)) * dt
        cum_p90 = np.cumsum(np.where(bayes_result.q_p90 > 0, bayes_result.q_p90, 0.0)) * dt

        fig.add_trace(
            go.Scatter(
                x=np.concatenate([t, t[::-1]]),
                y=np.concatenate([cum_p10, cum_p90[::-1]]),
                fill="toself",
                fillcolor="rgba(59, 130, 246, 0.2)",
                line=dict(color="rgba(59, 130, 246, 0)"),
                hoverinfo="skip",
                showlegend=True,
                name="EUR P10~P90 置信带",
            )
        )

        fig.add_trace(
            go.Scatter(
                x=t,
                y=cum_p50,
                mode="lines",
                name=f"EUR P50 = {bayes_result.eur_p50/1000:.2f} Mbbl",
                line=dict(color="#2563EB", width=3),
            )
        )

        fig.add_trace(
            go.Scatter(
                x=t,
                y=cum_p10,
                mode="lines",
                name=f"EUR P10 (乐观) = {bayes_result.eur_p10/1000:.2f} Mbbl",
                line=dict(color="#60A5FA", width=1.5, dash="dot"),
                opacity=0.8,
            )
        )

        fig.add_trace(
            go.Scatter(
                x=t,
                y=cum_p90,
                mode="lines",
                name=f"EUR P90 (悲观) = {bayes_result.eur_p90/1000:.2f} Mbbl",
                line=dict(color="#1D4ED8", width=1.5, dash="dot"),
                opacity=0.8,
            )
        )

        fig.add_hline(
            y=bayes_result.eur_p50,
            line_dash="dash",
            line_color="#2563EB",
            opacity=0.5,
        )

    fig.update_layout(
        template="plotly_white",
        height=380,
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11),
        ),
        xaxis=dict(title="生产时间 (天)", gridcolor="#E5E7EB"),
        yaxis=dict(title="累积产量 (bbl)", gridcolor="#E5E7EB"),
        hovermode="x unified",
    )

    return fig


def build_bayesian_eur_distribution_figure(
    bayes_result: BayesianResult,
    bins: int = 50,
) -> go.Figure:
    """
    构建 EUR 后验分布直方图 + P10/P50/P90 标注
    """
    fig = go.Figure()

    if bayes_result.success and "eur" in bayes_result.posterior_samples:
        eur_samples = bayes_result.posterior_samples["eur"] / 1000.0

        fig.add_trace(
            go.Histogram(
                x=eur_samples,
                nbinsx=bins,
                name="EUR 后验分布",
                marker_color="rgba(59, 130, 246, 0.65)",
                marker_line_color="rgba(37, 99, 235, 0.8)",
                marker_line_width=1,
                histnorm="probability density",
                hovertemplate="EUR: %{x:.2f} Mbbl<br>密度: %{y:.4f}<extra></extra>",
            )
        )

        for label, val, color in [
            ("P10 (乐观)", bayes_result.eur_p10 / 1000.0, "#10B981"),
            ("P50 (中值)", bayes_result.eur_p50 / 1000.0, "#2563EB"),
            ("P90 (悲观)", bayes_result.eur_p90 / 1000.0, "#EF4444"),
        ]:
            fig.add_vline(
                x=val,
                line_dash="dash",
                line_color=color,
                line_width=2.5,
                annotation_text=f"{label}: {val:.2f} Mbbl",
                annotation_position="top",
                annotation_font=dict(color=color, size=12),
            )

    fig.update_layout(
        template="plotly_white",
        height=300,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(title="EUR (Mbbl)", gridcolor="#E5E7EB"),
        yaxis=dict(title="概率密度", gridcolor="#E5E7EB", showticklabels=False),
        bargap=0.02,
        showlegend=False,
    )

    return fig
