"""监控指标采集模块。

提供 Prometheus 风格的指标收集，支持 Counter/Gauge/Histogram。
用于监控系统性能、API 调用质量、缓存效率等。
"""

import threading
import time
from collections import deque
from typing import Any

from utils.logger import get_logger

logger = get_logger()


class MetricsCollector:
    """指标收集器。

    线程安全的内存指标存储，支持多种指标类型。
    """

    def __init__(self, max_histogram_buckets: int = 1000) -> None:
        """初始化收集器。

        Args:
            max_histogram_buckets: 直方图最大样本数。
        """
        self._counters: dict[str, float] = {}
        self._gauges: dict[str, float] = {}
        self._histograms: dict[str, deque[float]] = {}
        self._max_buckets = max_histogram_buckets
        self._lock = threading.RLock()

    def counter(self, name: str, value: float = 1.0, labels: dict[str, str] | None = None) -> None:
        """计数器指标（只增不减）。

        Args:
            name: 指标名称。
            value: 增量。
            labels: 标签字典（用于维度区分）。
        """
        key = self._format_key(name, labels)
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + value

    def gauge(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        """仪表盘指标（可增可减）。

        Args:
            name: 指标名称。
            value: 当前值。
            labels: 标签字典。
        """
        key = self._format_key(name, labels)
        with self._lock:
            self._gauges[key] = value

    def gauge_delta(self, name: str, delta: float, labels: dict[str, str] | None = None) -> None:
        """仪表盘指标增量更新。

        Args:
            name: 指标名称。
            delta: 增量。
            labels: 标签字典。
        """
        key = self._format_key(name, labels)
        with self._lock:
            self._gauges[key] = self._gauges.get(key, 0.0) + delta

    def histogram(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        """直方图指标（记录分布）。

        Args:
            name: 指标名称。
            value: 观测值。
            labels: 标签字典。
        """
        key = self._format_key(name, labels)
        with self._lock:
            if key not in self._histograms:
                self._histograms[key] = deque(maxlen=self._max_buckets)
            self._histograms[key].append(value)

    def timer(self, name: str, labels: dict[str, str] | None = None):
        """计时器上下文管理器。

        用法:
            with metrics.timer("llm_call", labels={"model": "kimi"}):
                response = llm.chat(...)

        Args:
            name: 指标名称。
            labels: 标签字典。
        """
        return _TimerContext(self, name, labels)

    @staticmethod
    def _format_key(name: str, labels: dict[str, str] | None) -> str:
        """格式化指标键。"""
        if not labels:
            return name
        label_str = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
        return f'{name}{{{label_str}}}'

    def get_all(self) -> dict[str, Any]:
        """获取所有指标。

        Returns:
            指标字典。
        """
        with self._lock:
            result = {
                "counters": dict(self._counters),
                "gauges": dict(self._gauges),
                "histograms": {},
            }
            for key, values in self._histograms.items():
                vals = list(values)
                if vals:
                    result["histograms"][key] = {
                        "count": len(vals),
                        "sum": sum(vals),
                        "avg": sum(vals) / len(vals),
                        "min": min(vals),
                        "max": max(vals),
                        "p50": self._percentile(vals, 0.5),
                        "p95": self._percentile(vals, 0.95),
                        "p99": self._percentile(vals, 0.99),
                    }
                else:
                    result["histograms"][key] = {"count": 0}
            return result

    @staticmethod
    def _percentile(values: list[float], p: float) -> float:
        """计算百分位数。"""
        sorted_vals = sorted(values)
        k = (len(sorted_vals) - 1) * p
        f = int(k)
        c = f + 1 if f + 1 < len(sorted_vals) else f
        if f == c:
            return sorted_vals[f]
        return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)

    def export_prometheus(self) -> str:
        """导出 Prometheus 格式文本。

        Returns:
            Prometheus 格式的指标文本。
        """
        lines = []
        data = self.get_all()

        # Counters
        for key, value in data["counters"].items():
            name, labels = self._parse_key(key)
            lines.append(f"# TYPE {name} counter")
            lines.append(f'{key} {value}')

        # Gauges
        for key, value in data["gauges"].items():
            name, labels = self._parse_key(key)
            lines.append(f"# TYPE {name} gauge")
            lines.append(f'{key} {value}')

        # Histograms
        for key, hist in data["histograms"].items():
            name, labels = self._parse_key(key)
            lines.append(f"# TYPE {name} summary")
            lines.append(f'{name}_count{labels} {hist.get("count", 0)}')
            lines.append(f'{name}_sum{labels} {hist.get("sum", 0)}')
            if "avg" in hist:
                lines.append(f'{name}_avg{labels} {hist["avg"]}')

        return "\n".join(lines) + "\n"

    @staticmethod
    def _parse_key(key: str) -> tuple[str, str]:
        """解析指标键为名称和标签。"""
        if "{" in key:
            name = key[:key.index("{")]
            labels = key[key.index("{"):]
            return name, labels
        return key, ""

    def reset(self) -> None:
        """重置所有指标。"""
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()


class _TimerContext:
    """计时器上下文。"""

    def __init__(
        self,
        collector: MetricsCollector,
        name: str,
        labels: dict[str, str] | None,
    ) -> None:
        self.collector = collector
        self.name = name
        self.labels = labels
        self.start = 0.0

    def __enter__(self) -> "_TimerContext":
        self.start = time.time()
        return self

    def __exit__(self, *args: Any) -> None:
        elapsed = time.time() - self.start
        self.collector.histogram(self.name, elapsed, self.labels)


# 全局指标收集器
metrics = MetricsCollector()


def record_llm_call(
    model: str,
    elapsed: float,
    success: bool,
    tokens_in: int = 0,
    tokens_out: int = 0,
) -> None:
    """记录 LLM 调用指标。

    Args:
        model: 模型名称。
        elapsed: 耗时（秒）。
        success: 是否成功。
        tokens_in: 输入 token 数。
        tokens_out: 输出 token 数。
    """
    labels = {"model": model}
    metrics.counter("llm_calls_total", 1, labels)
    metrics.histogram("llm_call_duration_seconds", elapsed, labels)
    if not success:
        metrics.counter("llm_errors_total", 1, labels)
    if tokens_in > 0:
        metrics.counter("llm_tokens_in_total", tokens_in, labels)
    if tokens_out > 0:
        metrics.counter("llm_tokens_out_total", tokens_out, labels)


def record_cache_hit(cache_name: str) -> None:
    """记录缓存命中。"""
    metrics.counter("cache_hits_total", 1, {"cache": cache_name})


def record_cache_miss(cache_name: str) -> None:
    """记录缓存未命中。"""
    metrics.counter("cache_misses_total", 1, {"cache": cache_name})


def record_vector_search(elapsed: float, result_count: int) -> None:
    """记录向量检索指标。"""
    metrics.histogram("vector_search_duration_seconds", elapsed)
    metrics.gauge("vector_search_results", result_count)
