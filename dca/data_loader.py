"""
生产数据加载与预处理模块

支持从 CSV 文件读取油井逐日产量数据 (产油量、产水量等)，
进行日期解析、缺失值处理、异常值过滤和生产天数计算。

关键防御机制：
- 关井 (Shut-in) 期间零值/负值/极小值的强硬掩码过滤
- 微小负值误差修正
- 关井区间检测与标记
"""

from dataclasses import dataclass, field
from io import StringIO
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ShutInInterval:
    """
    关井区间记录

    Attributes
    ----------
    start_day : float
        关井起始天
    end_day : float
        关井结束天
    duration_days : float
        关井持续天数
    """
    start_day: float
    end_day: float
    duration_days: float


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
        日产油量 (原始, 含零/关井)
    water_rate : np.ndarray
        日产水量 (原始)
    liquid_rate : np.ndarray
        日产液量 (油 + 水)
    well_name : str
        井名
    raw_df : pd.DataFrame
        原始 DataFrame
    shut_in_intervals : List[ShutInInterval]
        检测到的关井区间列表
    oil_rate_clean : np.ndarray
        清洗后的产油量 (零/负/极小值已替换为 NaN)
    water_rate_clean : np.ndarray
        清洗后的产水量
    days_clean : np.ndarray
        清洗后对应的天数轴
    mask_active : np.ndarray
        布尔掩码: True = 有效生产日, False = 关井/异常日
    """
    dates: pd.DatetimeIndex
    days: np.ndarray
    oil_rate: np.ndarray
    water_rate: np.ndarray
    liquid_rate: np.ndarray
    well_name: str
    raw_df: pd.DataFrame
    shut_in_intervals: List[ShutInInterval] = field(default_factory=list)
    oil_rate_clean: Optional[np.ndarray] = None
    water_rate_clean: Optional[np.ndarray] = None
    days_clean: Optional[np.ndarray] = None
    mask_active: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.mask_active is None:
            self._compute_clean_data()

    def _compute_clean_data(self):
        """基于硬掩码策略计算清洗后的数据"""
        min_threshold = 0.5

        oil_valid = (
            np.isfinite(self.oil_rate)
            & (self.oil_rate > min_threshold)
        )
        water_valid = (
            np.isfinite(self.water_rate)
            & (self.water_rate > min_threshold)
        )

        self.mask_active = oil_valid

        self.oil_rate_clean = np.where(oil_valid, self.oil_rate, np.nan)
        self.water_rate_clean = np.where(water_valid, self.water_rate, np.nan)
        self.days_clean = self.days.copy()

        active_oil = self.oil_rate[self.mask_active]
        active_days = self.days[self.mask_active]
        self._detect_shut_in_intervals(active_days, active_oil)

    def _detect_shut_in_intervals(self, active_days: np.ndarray, active_oil: np.ndarray):
        """检测关井区间：连续零值/极小值段"""
        is_shut = ~self.mask_active
        if not np.any(is_shut):
            return

        shut_indices = np.where(is_shut)[0]
        if len(shut_indices) == 0:
            return

        groups = np.split(shut_indices, np.where(np.diff(shut_indices) > 1)[0] + 1)
        for grp in groups:
            if len(grp) < 1:
                continue
            start_d = float(self.days[grp[0]])
            end_d = float(self.days[grp[-1]])
            self.shut_in_intervals.append(ShutInInterval(
                start_day=start_d,
                end_day=end_d,
                duration_days=end_d - start_d + 1,
            ))

    def get_fit_data(self, rate_type: str = "oil") -> Tuple[np.ndarray, np.ndarray]:
        """
        获取供拟合器使用的 (时间, 产量) 数据对。
        已过滤所有关井零值、负值、极小值和 NaN。

        Parameters
        ----------
        rate_type : str
            'oil', 'water', 或 'liquid'

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            (t, q) 有效数据对，保证 q > 0 且有限
        """
        if rate_type == "water":
            q_raw = self.water_rate
        elif rate_type == "liquid":
            q_raw = self.liquid_rate
        else:
            q_raw = self.oil_rate

        min_threshold = 0.5
        valid = (
            np.isfinite(q_raw)
            & (q_raw > min_threshold)
            & np.isfinite(self.days)
        )

        t = self.days[valid].astype(float)
        q = q_raw[valid].astype(float)

        return t, q

    @property
    def has_oil(self) -> bool:
        return np.any(np.isfinite(self.oil_rate)) and np.nanmax(self.oil_rate) > 0

    @property
    def has_water(self) -> bool:
        return np.any(np.isfinite(self.water_rate)) and np.nanmax(self.water_rate) > 0

    @property
    def total_days(self) -> int:
        return int(np.max(self.days)) if len(self.days) > 0 else 0

    @property
    def num_shut_in_periods(self) -> int:
        return len(self.shut_in_intervals)

    @property
    def total_shut_in_days(self) -> float:
        return sum(si.duration_days for si in self.shut_in_intervals)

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
            "shut_in_periods": self.num_shut_in_periods,
            "shut_in_days": self.total_shut_in_days,
            "active_data_points": int(np.sum(self.mask_active)) if self.mask_active is not None else len(self.dates),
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


def _sanitize_rate_array(
    rate: np.ndarray,
    min_threshold: float = 0.5,
) -> np.ndarray:
    """
    强硬的产量数据清洗管道

    处理规则：
    1. NaN / Inf -> 0.0
    2. 微小负值误差 (由仪表漂移导致) -> 0.0
    3. 绝对零值 (关井) -> 0.0
    4. 极小正值 (< min_threshold，可能是残余噪声) -> 0.0

    Parameters
    ----------
    rate : np.ndarray
        原始产量数组
    min_threshold : float
        最小有效产量阈值，低于此值视为无效/关井

    Returns
    -------
    np.ndarray
        清洗后的产量数组 (无效值设为 0.0)
    """
    rate = np.asarray(rate, dtype=float)

    rate = np.where(np.isfinite(rate), rate, 0.0)

    rate = np.where(rate < min_threshold, 0.0, rate)

    return rate


def load_production_csv(
    filepath: Optional[str] = None,
    csv_content: Optional[str] = None,
    well_name: str = "Well-01",
    min_rate: float = 0.5,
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
        最低有效产量阈值，低于此值视为关井/异常，默认 0.5 bbl/day
    smooth_window : int
        移动平均窗口大小，0 表示不做平滑

    Returns
    -------
    ProductionData
        标准化的生产数据对象 (含关井检测和清洗后数据)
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

    oil_raw = pd.to_numeric(df[oil_col], errors="coerce").values if oil_col is not None else np.zeros(len(df))
    water_raw = pd.to_numeric(df[water_col], errors="coerce").values if water_col is not None else np.zeros(len(df))

    oil = _sanitize_rate_array(oil_raw, min_threshold=min_rate)
    water = _sanitize_rate_array(water_raw, min_threshold=min_rate)

    liquid = oil + water

    if smooth_window > 1:
        kernel = np.ones(smooth_window) / smooth_window
        oil_smoothed = np.convolve(oil, kernel, mode="same")
        oil_smoothed = _sanitize_rate_array(oil_smoothed, min_threshold=min_rate)
        water_smoothed = np.convolve(water, kernel, mode="same")
        water_smoothed = _sanitize_rate_array(water_smoothed, min_threshold=min_rate)
        oil = oil_smoothed
        water = water_smoothed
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
    shut_in_periods: Optional[List[Tuple[int, int]]] = None,
) -> str:
    """
    生成示例合成生产数据，返回 CSV 字符串。
    支持注入关井期间 (产量为零/负值) 以模拟真实场景。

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
    shut_in_periods : Optional[List[Tuple[int, int]]]
        关井区间列表 [(start_day, end_day), ...]。
        默认为 None 时自动注入 3 个典型关井区间。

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

    if shut_in_periods is None:
        shut_in_periods = [
            (300, 318),
            (780, 802),
            (1250, 1265),
        ]

    for start, end in shut_in_periods:
        if start < days and end < days:
            q_oil[start:end + 1] = 0.0

    q_oil = np.maximum(q_oil, 0.0)

    zero_mask = q_oil == 0.0
    neg_noise = rng.normal(0, 0.3, np.sum(zero_mask))
    q_oil[zero_mask] = neg_noise

    q_water = water_start * (1.0 + water_increase_rate * t / 365.0) + rng.normal(0, noise_std * 0.5, days)
    q_water = np.maximum(q_water, 0.0)

    for start, end in shut_in_periods:
        if start < days and end < days:
            q_water[start:end + 1] = 0.0

    start_date = pd.Timestamp("2018-01-01")
    dates = [start_date + pd.Timedelta(days=int(d)) for d in t]

    out = StringIO()
    out.write("Date,OilRate,WaterRate\n")
    for i, d in enumerate(dates):
        out.write(f"{d.strftime('%Y-%m-%d')},{q_oil[i]:.2f},{q_water[i]:.2f}\n")

    return out.getvalue()
