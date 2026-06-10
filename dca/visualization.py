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
