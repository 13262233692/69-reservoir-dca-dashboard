"""
生产数据加载与预处理模块

支持从 CSV 文件读取油井逐日产量数据 (产油量、产水量等)，
进行日期解析、缺失值处理、异常值过滤和生产天数计算。
"""

from dataclasses import dataclass
from io import StringIO
from typing import Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ProductionData:
    """
    生产数据容器

    Attributes
    ----------
    dates : pd.DatetimeIndex
        日期索引
    days : np.ndarray
        相对于首产日的生产天数
    oil_rate : np.ndarray
        日产油量
    water_rate : np.ndarray
        日产水量
    liquid_rate : np.ndarray
        日产液量 (油 + 水)
    well_name : str
        井名
    raw_df : pd.DataFrame
        原始 DataFrame
    """
    dates: pd.DatetimeIndex
    days: np.ndarray
    oil_rate: np.ndarray
    water_rate: np.ndarray
    liquid_rate: np.ndarray
    well_name: str
    raw_df: pd.DataFrame

    @property
    def has_oil(self) -> bool:
        return np.any(np.isfinite(self.oil_rate)) and np.nanmax(self.oil_rate) > 0

    @property
    def has_water(self) -> bool:
        return np.any(np.isfinite(self.water_rate)) and np.nanmax(self.water_rate) > 0

    @property
    def total_days(self) -> int:
        return int(np.max(self.days)) if len(self.days) > 0 else 0

    def summary(self) -> dict:
        """返回数据摘要"""
        return {
            "well_name": self.well_name,
            "total_days": self.total_days,
            "num_records": len(self.dates),
            "max_oil_rate": float(np.nanmax(self.oil_rate)) if self.has_oil else 0.0,
            "avg_oil_rate": float(np.nanmean(self.oil_rate[self.oil_rate > 0])) if self.has_oil else 0.0,
            "total_oil": float(np.nansum(self.oil_rate)),
            "max_water_rate": float(np.nanmax(self.water_rate)) if self.has_water else 0.0,
            "date_range": f"{self.dates.min().date()} ~ {self.dates.max().date()}",
        }


_DATE_COL_CANDIDATES = [
    "date", "Date", "DATE", "时间", "日期",
    "production_date", "ProdDate", "prod_date",
]

_OIL_COL_CANDIDATES = [
    "oil", "Oil", "OIL", "oil_rate", "OilRate",
    "q_oil", "产油", "产油量", "日产油",
    "bopd", "BOPD", "bbl/day_oil",
]

_WATER_COL_CANDIDATES = [
    "water", "Water", "WATER", "water_rate", "WaterRate",
    "q_water", "产水", "产水量", "日产水",
    "bwpd", "BWPD", "bbl/day_water",
]

_LIQUID_COL_CANDIDATES = [
    "liquid", "Liquid", "LIQUID", "liquid_rate", "LiquidRate",
    "total", "Total", "液量", "产液量",
]


def _find_column(df: pd.DataFrame, candidates: list) -> Optional[str]:
    """在 DataFrame 列中模糊匹配候选列名"""
    cols = list(df.columns)
    for c in candidates:
        if c in cols:
            return c
    for col in cols:
        col_lower = str(col).lower().strip()
        for c in candidates:
            if str(c).lower() in col_lower:
                return col
    return None


def _parse_dates(df: pd.DataFrame, date_col: str) -> pd.Series:
    """解析日期列，兼容多种格式"""
    return pd.to_datetime(df[date_col], errors="coerce")


def load_production_csv(
    filepath: Optional[str] = None,
    csv_content: Optional[str] = None,
    well_name: str = "Well-01",
    min_rate: float = 0.0,
    smooth_window: int = 0,
) -> ProductionData:
    """
    从 CSV 文件或 CSV 字符串加载生产数据

    Parameters
    ----------
    filepath : Optional[str]
        CSV 文件路径
    csv_content : Optional[str]
        CSV 字符串内容 (与 filepath 二选一)
    well_name : str
        井名标识
    min_rate : float
        过滤低于此值的产量数据
    smooth_window : int
        移动平均窗口大小，0 表示不做平滑

    Returns
    -------
    ProductionData
        标准化的生产数据对象
    """
    if filepath is not None:
        df = pd.read_csv(filepath)
    elif csv_content is not None:
        df = pd.read_csv(StringIO(csv_content))
    else:
        raise ValueError("必须提供 filepath 或 csv_content 之一")

    date_col = _find_column(df, _DATE_COL_CANDIDATES)
    oil_col = _find_column(df, _OIL_COL_CANDIDATES)
    water_col = _find_column(df, _WATER_COL_CANDIDATES)
    liquid_col = _find_column(df, _LIQUID_COL_CANDIDATES)

    if date_col is None:
        if "days" in df.columns or "Days" in df.columns:
            days_col = "days" if "days" in df.columns else "Days"
            df["_parsed_date"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(df[days_col], unit="D")
            date_col = "_parsed_date"
        else:
            df["_parsed_date"] = pd.date_range(
                start="2000-01-01", periods=len(df), freq="D"
            )
            date_col = "_parsed_date"

    df["_parsed_date"] = _parse_dates(df, date_col)

    if oil_col is None and liquid_col is not None and water_col is not None:
        df["_oil_rate"] = df[liquid_col] - df[water_col]
        oil_col = "_oil_rate"

    oil = pd.to_numeric(df[oil_col], errors="coerce").values if oil_col is not None else np.zeros(len(df))
    water = pd.to_numeric(df[water_col], errors="coerce").values if water_col is not None else np.zeros(len(df))

    oil = np.where(np.isfinite(oil) & (oil >= min_rate), oil, 0.0)
    water = np.where(np.isfinite(water) & (water >= min_rate), water, 0.0)

    liquid = oil + water

    if smooth_window > 1:
        kernel = np.ones(smooth_window) / smooth_window
        oil = np.convolve(oil, kernel, mode="same")
        water = np.convolve(water, kernel, mode="same")
        liquid = oil + water

    valid_mask = ~pd.isna(df["_parsed_date"])
    df = df.loc[valid_mask].copy()
    oil = oil[valid_mask]
    water = water[valid_mask]
    liquid = liquid[valid_mask]

    df = df.sort_values("_parsed_date")
    sort_idx = np.argsort(df["_parsed_date"].values)
    oil = oil[sort_idx]
    water = water[sort_idx]
    liquid = liquid[sort_idx]

    dates = pd.DatetimeIndex(df["_parsed_date"].values)
    start_date = dates.min()
    days = (dates - start_date).days.values.astype(float)

    return ProductionData(
        dates=dates,
        days=days,
        oil_rate=oil,
        water_rate=water,
        liquid_rate=liquid,
        well_name=well_name,
        raw_df=df,
    )


def generate_sample_data(
    model_type: str = "hyperbolic",
    days: int = 1800,
    qi: float = 1200.0,
    Di: float = 0.0015,
    b: float = 0.6,
    noise_std: float = 60.0,
    water_start: float = 50.0,
    water_increase_rate: float = 0.08,
    seed: int = 42,
) -> str:
    """
    生成示例合成生产数据，返回 CSV 字符串

    Parameters
    ----------
    model_type : str
        递减模型类型: 'exponential', 'hyperbolic', 'harmonic'
    days : int
        生产天数
    qi : float
        初始产油量
    Di : float
        初始递减率
    b : float
        递减指数 (仅双曲线模型)
    noise_std : float
        高斯噪声标准差
    water_start : float
        初始产水量
    water_increase_rate : float
        产水量增长速率
    seed : int
        随机数种子

    Returns
    -------
    str
        CSV 格式字符串
    """
    rng = np.random.default_rng(seed)
    t = np.arange(days, dtype=float)

    if model_type == "exponential":
        q_oil = qi * np.exp(-Di * t)
    elif model_type == "harmonic":
        q_oil = qi / (1.0 + Di * t)
    else:
        b = np.clip(b, 0.01, 0.99)
        q_oil = qi / (1.0 + b * Di * t) ** (1.0 / b)

    q_oil += rng.normal(0, noise_std, days)
    q_oil = np.maximum(q_oil, 0.0)

    q_water = water_start * (1.0 + water_increase_rate * t / 365.0) + rng.normal(0, noise_std * 0.5, days)
    q_water = np.maximum(q_water, 0.0)

    start_date = pd.Timestamp("2018-01-01")
    dates = [start_date + pd.Timedelta(days=int(d)) for d in t]

    out = StringIO()
    out.write("Date,OilRate,WaterRate\n")
    for i, d in enumerate(dates):
        out.write(f"{d.strftime('%Y-%m-%d')},{q_oil[i]:.2f},{q_water[i]:.2f}\n")

    return out.getvalue()
