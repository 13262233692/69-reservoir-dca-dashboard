"""
油田储量评估 (DCA) 数据面板 - 主应用

基于 Plotly Dash 的交互式前端，提供：
- CSV 上传 / 示例数据加载
- 参数控制面板 (经济极限、预测年限、平滑窗口)
- 强交互产量递减拟合图表
- EUR 可采储量结果 KPI 展示
"""

import base64
import sys
from pathlib import Path

import dash
import numpy as np
import pandas as pd
from dash import dcc, html, Input, Output, State, dash_table
from dash.exceptions import PreventUpdate

sys.path.insert(0, str(Path(__file__).parent))

from dca import (
    ArpsModel,
    CurveFitter,
    EURCalculator,
    ProductionData,
    generate_sample_data,
    load_production_csv,
)
from dca.visualization import (
    MODEL_NAMES_CN,
    MODEL_COLORS,
    build_cumulative_figure,
    build_model_comparison_figure,
    build_production_forecast_figure,
)


app = dash.Dash(
    __name__,
    title="DCA 油田储量评估面板",
    suppress_callback_exceptions=True,
)

server = app.server


def _make_kpi_card(title, value, color, sub=None, icon=None):
    return html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Div(title, className="kpi-title"),
                            html.Div(value, className="kpi-value", style={"color": color}),
                            html.Div(sub, className="kpi-sub") if sub else None,
                        ],
                        className="kpi-text",
                    ),
                ],
                className="kpi-card",
            )
        ]
    )


def _build_model_selector():
    options = [
        {"label": f"🔴 {MODEL_NAMES_CN[ArpsModel.EXPONENTIAL]} (b=0)", "value": ArpsModel.EXPONENTIAL.value},
        {"label": f"🔵 {MODEL_NAMES_CN[ArpsModel.HYPERBOLIC]} (0<b<1)", "value": ArpsModel.HYPERBOLIC.value},
        {"label": f"🟢 {MODEL_NAMES_CN[ArpsModel.HARMONIC]} (b=1)", "value": ArpsModel.HARMONIC.value},
    ]
    return dcc.Checklist(
        id="model-selector",
        options=options,
        value=[ArpsModel.EXPONENTIAL.value, ArpsModel.HYPERBOLIC.value, ArpsModel.HARMONIC.value],
        className="model-selector",
    )


app.layout = html.Div(
    [
        dcc.Store(id="stored-data"),
        dcc.Store(id="stored-fit"),
        dcc.Store(id="stored-eur"),

        html.Div(
            [
                html.Div(
                    [
                        html.H1("🛢️ 油田递减曲线分析面板", className="app-title"),
                        html.Div("Arps Decline Curve Analysis · EUR Reserve Estimation", className="app-subtitle"),
                    ],
                    className="header-left",
                ),
                html.Div(
                    [
                        html.Button(
                            "📊 加载示例数据",
                            id="btn-sample",
                            className="btn btn-secondary",
                            n_clicks=0,
                        ),
                    ],
                    className="header-right",
                ),
            ],
            className="app-header",
        ),

        html.Div(
            [
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div("📁 数据控制", className="panel-title"),
                                dcc.Upload(
                                    id="upload-csv",
                                    children=html.Div(
                                        [
                                            "拖拽 CSV 文件至此 或 ",
                                            html.A("点击选择文件", className="upload-link"),
                                        ],
                                        className="upload-area",
                                    ),
                                    multiple=False,
                                    className="upload-component",
                                ),
                                html.Div(
                                    "CSV 列建议: Date, OilRate, WaterRate",
                                    className="upload-hint",
                                ),
                                html.Hr(className="panel-divider"),

                                html.Div("⚙️ 拟合参数", className="panel-title"),
                                html.Div(
                                    [
                                        html.Label("产量类型"),
                                        dcc.Dropdown(
                                            id="rate-type",
                                            options=[
                                                {"label": "产油量 (Oil)", "value": "oil"},
                                                {"label": "产水量 (Water)", "value": "water"},
                                                {"label": "产液量 (Liquid)", "value": "liquid"},
                                            ],
                                            value="oil",
                                            clearable=False,
                                        ),
                                    ],
                                    className="form-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("数据平滑窗口 (天, 0 = 不平滑)"),
                                        dcc.Slider(
                                            id="smooth-window",
                                            min=0,
                                            max=30,
                                            step=1,
                                            value=7,
                                            marks={0: "0", 7: "7", 14: "14", 30: "30"},
                                        ),
                                    ],
                                    className="form-group",
                                ),
                                html.Hr(className="panel-divider"),

                                html.Div("📈 递减模型", className="panel-title"),
                                _build_model_selector(),
                                html.Hr(className="panel-divider"),

                                html.Div("💰 经济参数", className="panel-title"),
                                html.Div(
                                    [
                                        html.Label("经济极限产量 (bbl/day)"),
                                        dcc.Input(
                                            id="economic-limit",
                                            type="number",
                                            value=5.0,
                                            min=0.1,
                                            step=0.5,
                                            className="form-input",
                                        ),
                                    ],
                                    className="form-group",
                                ),
                                html.Div(
                                    [
                                        html.Label("预测年限 (年)"),
                                        dcc.Input(
                                            id="forecast-years",
                                            type="number",
                                            value=30,
                                            min=1,
                                            max=50,
                                            step=1,
                                            className="form-input",
                                        ),
                                    ],
                                    className="form-group",
                                ),
                                html.Hr(className="panel-divider"),

                                html.Div(
                                    id="data-summary",
                                    className="data-summary-panel",
                                ),
                            ],
                            className="control-panel",
                        ),
                    ],
                    className="sidebar",
                ),

                html.Div(
                    [
                        html.Div(
                            id="kpi-row",
                            className="kpi-row",
                        ),

                        html.Div(
                            [
                                html.Div("产量递减曲线与预测", className="chart-title"),
                                dcc.Graph(
                                    id="forecast-chart",
                                    config={"displaylogo": False, "responsive": True},
                                    className="main-chart",
                                ),
                            ],
                            className="chart-panel",
                        ),

                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.Div("累积产量与 EUR", className="chart-title"),
                                        dcc.Graph(
                                            id="cumulative-chart",
                                            config={"displaylogo": False, "responsive": True},
                                        ),
                                    ],
                                    className="chart-panel chart-half",
                                ),
                                html.Div(
                                    [
                                        html.Div("模型拟合优度对比", className="chart-title"),
                                        dcc.Graph(
                                            id="comparison-chart",
                                            config={"displaylogo": False, "responsive": True},
                                        ),
                                    ],
                                    className="chart-panel chart-half",
                                ),
                            ],
                            className="chart-row",
                        ),

                        html.Div(
                            [
                                html.Div("拟合参数详情", className="chart-title"),
                                dash_table.DataTable(
                                    id="params-table",
                                    style_table={"overflowX": "auto"},
                                    style_cell={
                                        "textAlign": "center",
                                        "padding": "10px",
                                        "fontFamily": "Segoe UI, sans-serif",
                                        "fontSize": "13px",
                                    },
                                    style_header={
                                        "backgroundColor": "#F3F4F6",
                                        "fontWeight": "600",
                                        "color": "#1F2937",
                                    },
                                    style_data_conditional=[
                                        {
                                            "if": {"filter_query": "{最佳模型} = '✔'"},
                                            "backgroundColor": "#ECFDF5",
                                            "fontWeight": "600",
                                        }
                                    ],
                                ),
                            ],
                            className="chart-panel",
                        ),
                    ],
                    className="main-content",
                ),
            ],
            className="app-body",
        ),
    ],
    className="app-root",
)


def _parse_contents(contents, filename, smooth_window):
    if contents is None:
        return None
    content_type, content_string = contents.split(",")
    decoded = base64.b64decode(content_string)
    try:
        csv_str = decoded.decode("utf-8-sig")
        prod = load_production_csv(
            csv_content=csv_str,
            well_name=filename,
            smooth_window=int(smooth_window),
        )
        return prod
    except Exception as e:
        print(f"解析失败: {e}")
        return None


def _run_analysis(prod: ProductionData, rate_type: str, economic_limit: float, forecast_years: int):
    t, q = prod.get_fit_data(rate_type)

    if len(t) < 5:
        fitter = CurveFitter()
        multi_fit = fitter.fit_all(prod.days, prod.oil_rate)
    else:
        fitter = CurveFitter()
        multi_fit = fitter.fit_all(t, q)

    eur_calc = EURCalculator(
        economic_limit=float(economic_limit),
        forecast_years=int(forecast_years),
    )
    eur_results = {}
    for mt, fit in multi_fit.results.items():
        if fit.success:
            try:
                eur_results[mt] = eur_calc.calculate(fit, t, q)
            except Exception:
                pass

    return multi_fit, eur_results


@app.callback(
    Output("stored-data", "data"),
    [
        Input("upload-csv", "contents"),
        Input("btn-sample", "n_clicks"),
    ],
    [
        State("upload-csv", "filename"),
        State("smooth-window", "value"),
    ],
)
def load_data(contents, n_clicks, filename, smooth_window):
    ctx = dash.callback_context
    if not ctx.triggered:
        raise PreventUpdate

    trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]

    if trigger_id == "btn-sample":
        csv_str = generate_sample_data(model_type="hyperbolic", days=2000)
        prod = load_production_csv(
            csv_content=csv_str,
            well_name="Example Well-A (Synthetic)",
            smooth_window=int(smooth_window or 0),
        )
    elif trigger_id == "upload-csv" and contents is not None:
        prod = _parse_contents(contents, filename, smooth_window or 0)
        if prod is None:
            raise PreventUpdate
    else:
        raise PreventUpdate

    return {
        "days": prod.days.tolist(),
        "oil_rate": prod.oil_rate.tolist(),
        "water_rate": prod.water_rate.tolist(),
        "liquid_rate": prod.liquid_rate.tolist(),
        "well_name": prod.well_name,
        "summary": prod.summary(),
    }


@app.callback(
    [Output("stored-fit", "data"), Output("stored-eur", "data")],
    [
        Input("stored-data", "data"),
        Input("rate-type", "value"),
        Input("economic-limit", "value"),
        Input("forecast-years", "value"),
    ],
)
def update_fit(data, rate_type, economic_limit, forecast_years):
    if data is None:
        raise PreventUpdate

    prod = ProductionData(
        dates=pd.DatetimeIndex([]),
        days=np.array(data["days"]),
        oil_rate=np.array(data["oil_rate"]),
        water_rate=np.array(data["water_rate"]),
        liquid_rate=np.array(data["liquid_rate"]),
        well_name=data["well_name"],
        raw_df=pd.DataFrame(),
        mask_active=np.ones(len(data["days"]), dtype=bool),
    )

    multi_fit, eur_results = _run_analysis(
        prod, rate_type or "oil", economic_limit or 5.0, forecast_years or 30
    )

    fit_serializable = {}
    for mt, r in multi_fit.results.items():
        fit_serializable[mt.value] = {
            "params": r.params.tolist() if hasattr(r.params, "tolist") else list(r.params),
            "param_names": list(r.param_names),
            "r_squared": r.r_squared,
            "rmse": r.rmse,
            "success": r.success,
            "message": r.message,
        }

    eur_serializable = {}
    for mt, eur in eur_results.items():
        eur_serializable[mt.value] = {
            "eur": float(eur.eur),
            "eur_historical": float(eur.eur_historical),
            "eur_forecast": float(eur.eur_forecast),
            "economic_limit": float(eur.economic_limit),
            "abandonment_time": float(eur.abandonment_time),
            "actual_production_days": int(eur.actual_production_days),
            "forecast_days": int(eur.forecast_days),
            "t_forecast": eur.t_forecast.tolist(),
            "q_forecast": eur.q_forecast.tolist(),
            "cumulative_production": eur.cumulative_production.tolist(),
        }

    return fit_serializable, eur_serializable


@app.callback(
    [
        Output("kpi-row", "children"),
        Output("forecast-chart", "figure"),
        Output("cumulative-chart", "figure"),
        Output("comparison-chart", "figure"),
        Output("params-table", "data"),
        Output("params-table", "columns"),
        Output("data-summary", "children"),
    ],
    [
        Input("stored-data", "data"),
        Input("stored-fit", "data"),
        Input("stored-eur", "data"),
        Input("model-selector", "value"),
        Input("rate-type", "value"),
    ],
)
def update_charts(data, fit_data, eur_data, selected_models, rate_type):
    if data is None or fit_data is None:
        empty_fig = {"layout": {"template": "plotly_white", "xaxis": {"visible": False}, "yaxis": {"visible": False},
                                "annotations": [{"text": "📊 请先上传 CSV 或加载示例数据",
                                                  "xref": "paper", "yref": "paper",
                                                  "showarrow": False, "font": {"size": 18, "color": "#9CA3AF"}}]}}
        return [], empty_fig, empty_fig, empty_fig, [], [], html.Div("暂无数据", className="empty-summary")

    from dca.curve_fitter import FitResult, MultiModelFitResult
    from dca.eur_calculator import EURResult
    from dca.arps_models import ArpsModel

    prod = ProductionData(
        dates=pd.DatetimeIndex([]),
        days=np.array(data["days"]),
        oil_rate=np.array(data["oil_rate"]),
        water_rate=np.array(data["water_rate"]),
        liquid_rate=np.array(data["liquid_rate"]),
        well_name=data["well_name"],
        raw_df=pd.DataFrame(),
        mask_active=np.ones(len(data["days"]), dtype=bool),
    )

    multi_fit = MultiModelFitResult()
    for mt_str, r in fit_data.items():
        mt = ArpsModel(mt_str)
        multi_fit.add_result(FitResult(
            model_type=mt,
            params=np.array(r["params"]),
            param_names=tuple(r["param_names"]),
            covariance=None,
            r_squared=r["r_squared"],
            rmse=r["rmse"],
            fitted_curve=np.array([]),
            success=r["success"],
            message=r["message"],
        ))

    eur_results = {}
    if eur_data:
        for mt_str, e in eur_data.items():
            mt = ArpsModel(mt_str)
            eur_results[mt] = EURResult(
                eur=e["eur"],
                economic_limit=e["economic_limit"],
                abandonment_time=e["abandonment_time"],
                actual_production_days=e["actual_production_days"],
                forecast_days=e["forecast_days"],
                t_forecast=np.array(e["t_forecast"]),
                q_forecast=np.array(e["q_forecast"]),
                cumulative_production=np.array(e["cumulative_production"]),
                eur_historical=e["eur_historical"],
                eur_forecast=e["eur_forecast"],
                model_type=mt,
            )

    selected = [ArpsModel(v) for v in (selected_models or [])]
    if not selected:
        selected = list(multi_fit.results.keys())

    best = multi_fit.best_model
    best_eur = eur_results.get(best.model_type)

    kpi_children = []
    if best_eur:
        kpi_children = [
            _make_kpi_card(
                "最佳模型 (Best Model)",
                MODEL_NAMES_CN[best.model_type],
                MODEL_COLORS[best.model_type],
                sub=f"R² = {best.r_squared:.4f}",
            ),
            _make_kpi_card(
                "最终可采储量 EUR",
                f"{best_eur.eur / 1000:.2f}k bbl",
                "#0EA5E9",
                sub=f"≈ {best_eur.eur:,.0f} 桶",
            ),
            _make_kpi_card(
                "历史累积产量",
                f"{best_eur.eur_historical / 1000:.2f}k bbl",
                "#6366F1",
                sub=f"占比 {best_eur.eur_historical / best_eur.eur * 100:.1f}%",
            ),
            _make_kpi_card(
                "剩余可采储量",
                f"{best_eur.eur_forecast / 1000:.2f}k bbl",
                "#F59E0B",
                sub=f"预测 {best_eur.forecast_days} 天 ({best_eur.forecast_days / 365:.1f} 年)",
            ),
            _make_kpi_card(
                "初始产量 qi",
                f"{best.params[0]:,.1f} bbl/d",
                "#EC4899",
                sub=f"递减率 Di = {best.params[1]:.6f} /天",
            ),
        ]

    forecast_fig = build_production_forecast_figure(prod, multi_fit, eur_results, selected, rate_type=rate_type)
    cumulative_fig = build_cumulative_figure(prod, eur_results, selected)
    comparison_fig = build_model_comparison_figure(multi_fit)

    table_rows = []
    best_mt = best.model_type
    for mt, r in multi_fit.results.items():
        row = {
            "模型": MODEL_NAMES_CN[mt],
            "最佳模型": "✔" if mt == best_mt else "",
            "R²": f"{r.r_squared:.5f}",
            "RMSE": f"{r.rmse:.2f}",
        }
        pnames = list(r.param_names)
        pvals = list(r.params)
        if "qi" in pnames:
            row["qi (bbl/d)"] = f"{pvals[pnames.index('qi')]:,.2f}"
        if "Di" in pnames:
            row["Di (1/day)"] = f"{pvals[pnames.index('Di')]:.6f}"
        if "b" in pnames:
            row["b"] = f"{pvals[pnames.index('b')]:.4f}"
        if mt in eur_results:
            eur = eur_results[mt]
            row["EUR (bbl)"] = f"{eur.eur:,.0f}"
            row["EUR (Mbbl)"] = f"{eur.eur / 1000:.2f}"
            row["经济寿命 (年)"] = f"{eur.abandonment_time / 365:.1f}"
        else:
            row["EUR (bbl)"] = "—"
            row["EUR (Mbbl)"] = "—"
            row["经济寿命 (年)"] = "—"
        row["状态"] = "✅ 成功" if r.success else f"❌ {r.message[:20]}"
        table_rows.append(row)

    columns = [{"name": col, "id": col} for col in table_rows[0].keys()] if table_rows else []

    summary = data["summary"]
    summary_html = html.Div(
        [
            html.Div(f"🏭 {summary['well_name']}", className="summary-name"),
            html.Div(
                [
                    html.Div(
                        [
                            html.Div("生产天数", className="summary-label"),
                            html.Div(f"{summary['total_days']} 天", className="summary-value"),
                        ],
                        className="summary-item",
                    ),
                    html.Div(
                        [
                            html.Div("数据点数", className="summary-label"),
                            html.Div(f"{summary['num_records']}", className="summary-value"),
                        ],
                        className="summary-item",
                    ),
                    html.Div(
                        [
                            html.Div("最高日产", className="summary-label"),
                            html.Div(f"{summary['max_oil_rate']:.1f} bbl", className="summary-value"),
                        ],
                        className="summary-item",
                    ),
                    html.Div(
                        [
                            html.Div("日期范围", className="summary-label"),
                            html.Div(summary["date_range"], className="summary-value"),
                        ],
                        className="summary-item",
                    ),
                ],
                className="summary-grid",
            ),
        ]
    )

    return kpi_children, forecast_fig, cumulative_fig, comparison_fig, table_rows, columns, summary_html


app.index_string = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>DCA 油田储量评估面板</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; }
        body {
            font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, sans-serif;
            background: #F8FAFC;
            color: #1F2937;
            font-size: 14px;
        }
        .app-root {
            min-height: 100vh;
            display: flex;
            flex-direction: column;
        }
        .app-header {
            background: linear-gradient(135deg, #1E3A5F 0%, #2563EB 100%);
            color: white;
            padding: 18px 28px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }
        .app-title {
            font-size: 22px;
            font-weight: 700;
            letter-spacing: 0.3px;
        }
        .app-subtitle {
            font-size: 12px;
            opacity: 0.8;
            margin-top: 3px;
        }
        .btn {
            border: none;
            padding: 10px 20px;
            border-radius: 8px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 600;
            transition: all 0.2s;
        }
        .btn-secondary {
            background: rgba(255,255,255,0.18);
            color: white;
            backdrop-filter: blur(8px);
            border: 1px solid rgba(255,255,255,0.3);
        }
        .btn-secondary:hover {
            background: rgba(255,255,255,0.3);
            transform: translateY(-1px);
        }
        .app-body {
            display: flex;
            flex: 1;
            gap: 20px;
            padding: 20px;
        }
        .sidebar {
            width: 320px;
            flex-shrink: 0;
        }
        .control-panel {
            background: white;
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        }
        .panel-title {
            font-size: 13px;
            font-weight: 700;
            color: #374151;
            margin-bottom: 12px;
            letter-spacing: 0.3px;
            text-transform: uppercase;
        }
        .panel-divider {
            border: none;
            border-top: 1px solid #F3F4F6;
            margin: 18px 0;
        }
        .upload-component {
            width: 100%;
        }
        .upload-area {
            border: 2px dashed #D1D5DB;
            border-radius: 8px;
            padding: 20px;
            text-align: center;
            color: #6B7280;
            font-size: 13px;
            cursor: pointer;
            transition: all 0.2s;
            background: #F9FAFB;
        }
        .upload-area:hover {
            border-color: #2563EB;
            background: #EFF6FF;
            color: #2563EB;
        }
        .upload-link {
            color: #2563EB;
            font-weight: 600;
            text-decoration: underline;
        }
        .upload-hint {
            font-size: 11px;
            color: #9CA3AF;
            margin-top: 8px;
            text-align: center;
        }
        .form-group {
            margin-bottom: 14px;
        }
        .form-group label {
            display: block;
            font-size: 12px;
            color: #4B5563;
            margin-bottom: 6px;
            font-weight: 500;
        }
        .form-input {
            width: 100%;
            padding: 8px 12px;
            border: 1px solid #D1D5DB;
            border-radius: 6px;
            font-size: 13px;
        }
        .form-input:focus {
            outline: none;
            border-color: #2563EB;
            box-shadow: 0 0 0 3px rgba(37,99,235,0.1);
        }
        .model-selector {
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        .model-selector label {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 8px 10px;
            border: 1px solid #E5E7EB;
            border-radius: 6px;
            cursor: pointer;
            font-size: 13px;
            transition: all 0.15s;
            background: #F9FAFB;
        }
        .model-selector label:hover {
            border-color: #2563EB;
            background: #EFF6FF;
        }
        .model-selector input {
            accent-color: #2563EB;
        }
        .main-content {
            flex: 1;
            min-width: 0;
            display: flex;
            flex-direction: column;
            gap: 20px;
        }
        .kpi-row {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 14px;
        }
        .kpi-card {
            background: white;
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
            border-left: 4px solid currentColor;
        }
        .kpi-title {
            font-size: 11px;
            color: #6B7280;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }
        .kpi-value {
            font-size: 22px;
            font-weight: 700;
            margin-top: 5px;
        }
        .kpi-sub {
            font-size: 12px;
            color: #9CA3AF;
            margin-top: 3px;
        }
        .chart-panel {
            background: white;
            border-radius: 12px;
            padding: 16px 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
        }
        .chart-title {
            font-size: 14px;
            font-weight: 700;
            color: #1F2937;
            margin-bottom: 10px;
        }
        .chart-row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
        }
        .chart-half {
            min-width: 0;
        }
        .main-chart {
            width: 100%;
        }
        .data-summary-panel {
            margin-top: 8px;
        }
        .summary-name {
            font-size: 14px;
            font-weight: 700;
            color: #1F2937;
            margin-bottom: 12px;
            padding: 10px 12px;
            background: #EFF6FF;
            border-radius: 6px;
        }
        .summary-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
        }
        .summary-item {
            padding: 8px 10px;
            background: #F9FAFB;
            border-radius: 6px;
        }
        .summary-label {
            font-size: 10px;
            color: #6B7280;
            text-transform: uppercase;
            font-weight: 600;
        }
        .summary-value {
            font-size: 13px;
            font-weight: 600;
            color: #1F2937;
            margin-top: 2px;
        }
        .empty-summary {
            padding: 20px;
            text-align: center;
            color: #9CA3AF;
            font-size: 13px;
        }
        @media (max-width: 1100px) {
            .chart-row { grid-template-columns: 1fr; }
            .app-body { flex-direction: column; }
            .sidebar { width: 100%; }
        }
    </style>
</head>
<body>
    {%app_entry%}
    <footer>
        {%config%}
        {%scripts%}
        {%renderer%}
    </footer>
</body>
</html>
"""


if __name__ == "__main__":
    print("=" * 60)
    print("🛢️  油田递减曲线分析 (DCA) 数据面板")
    print("=" * 60)
    print("启动中... 浏览器将自动打开 http://127.0.0.1:8050")
    app.run(debug=True, host="127.0.0.1", port=8050)
