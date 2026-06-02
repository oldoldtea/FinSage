"""短线技术指标分析模块。

基于日K线数据计算多种短线技术指标，为事件分析提供技术面支撑。
"""

from datetime import datetime, timedelta
from typing import Any

import numpy as np

from utils.logger import get_logger

logger = get_logger()


class TechnicalAnalyzer:
    """短线技术指标分析器。"""

    def __init__(self) -> None:
        """初始化。"""
        pass

    def analyze(
        self,
        df: Any,  # pandas DataFrame
        event_date: datetime | None = None,
    ) -> dict[str, Any]:
        """基于日K线数据进行短线技术分析。

        Args:
            df: 日K线数据 DataFrame，需包含 open/high/low/close/volume 列
            event_date: 事件发生日期，用于对齐分析（只分析事件日期之前的数据）

        Returns:
            技术指标分析结果字典
        """
        if df is None or df.empty or len(df) < 5:
            return {"error": "数据不足，无法计算技术指标"}

        # 时间对齐：只保留事件日期之前的数据
        if event_date is not None and "date" in df.columns:
            df = self._align_to_event_date(df, event_date)
            if df.empty:
                return {"error": "事件日期之前无数据"}

        # 确保数据按日期排序
        df = df.sort_values("date").reset_index(drop=True)

        close = df["close"].values
        high = df["high"].values
        low = df["low"].values
        volume = df["volume"].values

        result = {
            "data_range": {
                "start": str(df["date"].iloc[0]) if "date" in df.columns else "",
                "end": str(df["date"].iloc[-1]) if "date" in df.columns else "",
                "days": len(df),
            },
            "price": self._analyze_price(close),
            "trend": self._analyze_trend(close),
            "moving_averages": self._analyze_ma(close),
            "volume": self._analyze_volume(volume, close),
            "momentum": self._analyze_momentum(close),
            "volatility": self._analyze_volatility(high, low, close),
            "support_resistance": self._analyze_support_resistance(high, low, close),
            "overall_score": 0.0,
            "overall_rating": "中性",
        }

        # 计算综合评分
        result["overall_score"] = self._calculate_overall_score(result)
        result["overall_rating"] = self._score_to_rating(result["overall_score"])

        return result

    def _align_to_event_date(self, df: Any, event_date: datetime) -> Any:
        """将数据对齐到事件发生日期（只保留事件日期之前的数据）。

        Args:
            df: 原始数据
            event_date: 事件发生日期

        Returns:
            对齐后的数据
        """
        try:
            # 尝试将 date 列转换为 datetime
            df = df.copy()
            if not pd.api.types.is_datetime64_any_dtype(df["date"]):
                df["date"] = pd.to_datetime(df["date"])

            # 只保留事件日期之前的数据（包含事件当天）
            aligned = df[df["date"] <= event_date].copy()
            return aligned
        except Exception as e:
            logger.warning(f"时间对齐失败: {e}，使用原始数据")
            return df

    def _analyze_price(self, close: np.ndarray) -> dict[str, Any]:
        """价格分析。"""
        latest = close[-1]
        prev = close[-2] if len(close) > 1 else latest
        change_pct = (latest - prev) / prev * 100 if prev > 0 else 0

        return {
            "latest": round(float(latest), 2),
            "prev": round(float(prev), 2),
            "change_pct": round(float(change_pct), 2),
            "high_5d": round(float(np.max(close[-5:])), 2) if len(close) >= 5 else round(float(latest), 2),
            "low_5d": round(float(np.min(close[-5:])), 2) if len(close) >= 5 else round(float(latest), 2),
        }

    def _analyze_trend(self, close: np.ndarray) -> dict[str, Any]:
        """趋势分析。"""
        # 短期趋势（5日）
        if len(close) >= 5:
            short_trend = (close[-1] - close[-5]) / close[-5] * 100
        else:
            short_trend = 0

        # 中期趋势（10日）
        if len(close) >= 10:
            medium_trend = (close[-1] - close[-10]) / close[-10] * 100
        else:
            medium_trend = short_trend

        # 趋势方向
        if short_trend > 3:
            direction = "强势上涨"
        elif short_trend > 0:
            direction = "温和上涨"
        elif short_trend > -3:
            direction = "震荡整理"
        else:
            direction = "下跌趋势"

        return {
            "short_trend_pct": round(float(short_trend), 2),
            "medium_trend_pct": round(float(medium_trend), 2),
            "direction": direction,
        }

    def _analyze_ma(self, close: np.ndarray) -> dict[str, Any]:
        """均线分析。"""
        mas = {}
        for period in [5, 10, 20, 60]:
            if len(close) >= period:
                ma = np.mean(close[-period:])
                mas[f"ma{period}"] = round(float(ma), 2)
            else:
                mas[f"ma{period}"] = None

        latest = close[-1]

        # 均线排列判断
        ma5 = mas.get("ma5")
        ma10 = mas.get("ma10")
        ma20 = mas.get("ma20")

        if ma5 and ma10 and ma20:
            if latest > ma5 > ma10 > ma20:
                arrangement = "多头排列（强势）"
            elif latest < ma5 < ma10 < ma20:
                arrangement = "空头排列（弱势）"
            elif latest > ma20:
                arrangement = "站上中期均线"
            else:
                arrangement = "跌破中期均线"
        else:
            arrangement = "数据不足"

        # 乖离率
        if ma5:
            bias = (latest - ma5) / ma5 * 100
        else:
            bias = 0

        return {
            **mas,
            "arrangement": arrangement,
            "bias_ma5_pct": round(float(bias), 2),
        }

    def _analyze_volume(self, volume: np.ndarray, close: np.ndarray) -> dict[str, Any]:
        """成交量分析。"""
        if len(volume) < 5:
            return {"error": "成交量数据不足"}

        latest_vol = volume[-1]
        avg_5 = np.mean(volume[-5:])
        avg_20 = np.mean(volume[-20:]) if len(volume) >= 20 else avg_5

        vol_ratio_5 = latest_vol / avg_5 if avg_5 > 0 else 1.0
        vol_ratio_20 = latest_vol / avg_20 if avg_20 > 0 else 1.0

        # 量价关系
        price_change = (close[-1] - close[-2]) / close[-2] * 100 if len(close) > 1 else 0

        if price_change > 0 and vol_ratio_5 > 1.5:
            price_volume = "放量上涨（健康）"
        elif price_change > 0 and vol_ratio_5 < 0.8:
            price_volume = "缩量上涨（需警惕）"
        elif price_change < 0 and vol_ratio_5 > 1.5:
            price_volume = "放量下跌（恐慌）"
        elif price_change < 0 and vol_ratio_5 < 0.8:
            price_volume = "缩量下跌（企稳迹象）"
        else:
            price_volume = "量价平稳"

        return {
            "latest": int(latest_vol),
            "avg_5": int(avg_5),
            "avg_20": int(avg_20),
            "ratio_5": round(float(vol_ratio_5), 2),
            "ratio_20": round(float(vol_ratio_20), 2),
            "price_volume_relation": price_volume,
        }

    def _analyze_momentum(self, close: np.ndarray) -> dict[str, Any]:
        """动量指标分析（RSI、MACD简化）。"""
        result = {}

        # RSI (6日)
        if len(close) >= 7:
            deltas = np.diff(close)
            gains = np.where(deltas > 0, deltas, 0)
            losses = np.where(deltas < 0, -deltas, 0)

            avg_gain = np.mean(gains[-6:])
            avg_loss = np.mean(losses[-6:])

            if avg_loss == 0:
                rsi = 100.0
            else:
                rs = avg_gain / avg_loss
                rsi = 100 - (100 / (1 + rs))

            result["rsi6"] = round(float(rsi), 2)

            if rsi > 80:
                rsi_signal = "超买（警惕回调）"
            elif rsi > 60:
                rsi_signal = "强势区"
            elif rsi > 40:
                rsi_signal = "中性区"
            elif rsi > 20:
                rsi_signal = "弱势区"
            else:
                rsi_signal = "超卖（关注反弹）"

            result["rsi_signal"] = rsi_signal
        else:
            result["rsi6"] = None
            result["rsi_signal"] = "数据不足"

        # 简化 MACD（12日EMA - 26日EMA）
        if len(close) >= 26:
            ema12 = self._ema(close, 12)
            ema26 = self._ema(close, 26)
            dif = ema12[-1] - ema26[-1]

            # DEA (9日EMA of DIF)
            dif_series = ema12[-9:] - ema26[-9:]
            dea = np.mean(dif_series)
            macd = 2 * (dif - dea)

            result["macd_dif"] = round(float(dif), 3)
            result["macd_dea"] = round(float(dea), 3)
            result["macd_histogram"] = round(float(macd), 3)

            if dif > dea:
                macd_signal = "金叉/多头"
            else:
                macd_signal = "死叉/空头"
            result["macd_signal"] = macd_signal
        else:
            result["macd_dif"] = None
            result["macd_dea"] = None
            result["macd_histogram"] = None
            result["macd_signal"] = "数据不足"

        return result

    def _ema(self, data: np.ndarray, period: int) -> np.ndarray:
        """计算指数移动平均线。"""
        alpha = 2 / (period + 1)
        ema = np.zeros_like(data)
        ema[0] = data[0]
        for i in range(1, len(data)):
            ema[i] = alpha * data[i] + (1 - alpha) * ema[i - 1]
        return ema

    def _analyze_volatility(self, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> dict[str, Any]:
        """波动率分析（布林带简化）。"""
        if len(close) < 20:
            return {"error": "数据不足"}

        # 20日布林带
        ma20 = np.mean(close[-20:])
        std20 = np.std(close[-20:])

        upper = ma20 + 2 * std20
        lower = ma20 - 2 * std20
        latest = close[-1]

        # 布林带位置
        if latest > upper:
            boll_position = "突破上轨（超买）"
        elif latest < lower:
            boll_position = "跌破下轨（超卖）"
        elif latest > ma20:
            boll_position = "中轨上方"
        else:
            boll_position = "中轨下方"

        # 振幅
        amplitude = (high[-1] - low[-1]) / close[-2] * 100 if len(close) > 1 else 0

        return {
            "boll_upper": round(float(upper), 2),
            "boll_mid": round(float(ma20), 2),
            "boll_lower": round(float(lower), 2),
            "boll_position": boll_position,
            "amplitude_pct": round(float(amplitude), 2),
        }

    def _analyze_support_resistance(self, high: np.ndarray, low: np.ndarray, close: np.ndarray) -> dict[str, Any]:
        """支撑阻力位分析。"""
        if len(close) < 5:
            return {"error": "数据不足"}

        latest = close[-1]

        # 近期高点和低点作为阻力/支撑
        recent_highs = high[-20:] if len(high) >= 20 else high
        recent_lows = low[-20:] if len(low) >= 20 else low

        resistance = float(np.max(recent_highs))
        support = float(np.min(recent_lows))

        # 计算距离
        dist_to_resistance = (resistance - latest) / latest * 100 if latest > 0 else 0
        dist_to_support = (latest - support) / latest * 100 if latest > 0 else 0

        return {
            "nearest_resistance": round(resistance, 2),
            "nearest_support": round(support, 2),
            "dist_to_resistance_pct": round(dist_to_resistance, 2),
            "dist_to_support_pct": round(dist_to_support, 2),
        }

    def _calculate_overall_score(self, result: dict[str, Any]) -> float:
        """计算综合技术评分（-100 到 +100）。"""
        score = 0.0

        # 趋势评分
        trend = result.get("trend", {})
        short_trend = trend.get("short_trend_pct", 0)
        score += min(max(short_trend * 2, -30), 30)  # 趋势贡献 ±30

        # 均线评分
        ma = result.get("moving_averages", {})
        arrangement = ma.get("arrangement", "")
        if "多头" in arrangement:
            score += 20
        elif "空头" in arrangement:
            score -= 20
        elif "站上" in arrangement:
            score += 10
        else:
            score -= 10

        # 量价评分
        vol = result.get("volume", {})
        pv = vol.get("price_volume_relation", "")
        if "放量上涨" in pv:
            score += 15
        elif "缩量上涨" in pv:
            score -= 10
        elif "放量下跌" in pv:
            score -= 20
        elif "缩量下跌" in pv:
            score += 5

        # RSI评分
        momentum = result.get("momentum", {})
        rsi = momentum.get("rsi6", 50)
        if rsi is not None:
            if rsi > 70:
                score -= 10  # 超买扣分
            elif rsi < 30:
                score += 10  # 超卖加分

        # MACD评分
        macd_signal = momentum.get("macd_signal", "")
        if "金叉" in macd_signal or "多头" in macd_signal:
            score += 15
        elif "死叉" in macd_signal or "空头" in macd_signal:
            score -= 15

        return min(max(score, -100), 100)

    def _score_to_rating(self, score: float) -> str:
        """将评分转换为评级。"""
        if score >= 60:
            return "强烈看多"
        elif score >= 30:
            return "看多"
        elif score >= 10:
            return "偏多看"
        elif score > -10:
            return "中性"
        elif score > -30:
            return "偏空看"
        elif score > -60:
            return "看空"
        else:
            return "强烈看空"


# 导入 pandas
try:
    import pandas as pd
except ImportError:
    pd = None  # type: ignore
