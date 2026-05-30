"""LLM 抽象接口模块。

支持 Kimi API（云端）和本地模型（Qwen2.5-7B）两种模式，通过工厂模式切换。
新增：LLM 响应缓存、API 重试退避机制。
"""

import hashlib
import json
import os
import sqlite3
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import requests

from config import settings
from utils.logger import get_logger
from utils.validators import validate_api_key

logger = get_logger()


class LLMError(Exception):
    """LLM 调用异常。"""

    pass


class LLMCache:
    """LLM 响应缓存。

    使用 SQLite 存储 LLM 响应，避免重复调用 API。
    """

    def __init__(
        self,
        cache_db_path: str | None = None,
        default_ttl: int = 3600,
        max_entries: int = 10000,
    ) -> None:
        """初始化缓存。

        Args:
            cache_db_path: 缓存数据库路径，默认 ~/.cache/finsage/llm_cache.db。
            default_ttl: 默认缓存过期时间（秒），默认 1 小时。
            max_entries: 最大缓存条目数。
        """
        if cache_db_path is None:
            from config import settings
            cache_db_path = settings.get_db_path("llm_cache.db")
        self._db_path = Path(cache_db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._default_ttl = default_ttl
        self._max_entries = max_entries
        self._lock = threading.RLock()
        self._hit_count = 0
        self._miss_count = 0

        self._init_db()

    def _init_db(self) -> None:
        """初始化数据库表结构。"""
        with sqlite3.connect(str(self._db_path)) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS llm_cache (
                    key TEXT PRIMARY KEY,
                    response TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                )
            """)
            conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_expires ON llm_cache(expires_at)
            """)
            conn.commit()

    @staticmethod
    def _make_key(messages: list[dict[str, str]], model: str, **kwargs: Any) -> str:
        """生成缓存键。

        Args:
            messages: 消息列表。
            model: 模型名称。
            **kwargs: 其他参数。

        Returns:
            MD5 哈希键。
        """
        key_data = {
            "messages": messages,
            "model": model,
            "temperature": kwargs.get("temperature", 0.3),
            "max_tokens": kwargs.get("max_tokens", 4096),
        }
        key_str = json.dumps(key_data, sort_keys=True, ensure_ascii=False)
        return hashlib.md5(key_str.encode("utf-8")).hexdigest()

    def get(
        self,
        messages: list[dict[str, str]],
        model: str,
        **kwargs: Any,
    ) -> str | None:
        """从缓存获取响应。

        Args:
            messages: 消息列表。
            model: 模型名称。
            **kwargs: 其他参数。

        Returns:
            缓存的响应，过期或未命中返回 None。
        """
        key = self._make_key(messages, model, **kwargs)
        now = time.time()

        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    row = conn.execute(
                        "SELECT response, expires_at FROM llm_cache WHERE key = ?",
                        (key,),
                    ).fetchone()

                    if row is None:
                        self._miss_count += 1
                        return None

                    response, expires_at = row
                    if expires_at < now:
                        conn.execute("DELETE FROM llm_cache WHERE key = ?", (key,))
                        conn.commit()
                        self._miss_count += 1
                        return None

                    self._hit_count += 1
                    logger.debug(f"LLM 缓存命中: {key[:8]}...")
                    return response
            except Exception as e:
                logger.warning(f"LLM 缓存读取失败: {e}")
                self._miss_count += 1
                return None

    def set(
        self,
        messages: list[dict[str, str]],
        model: str,
        response: str,
        ttl: int | None = None,
        **kwargs: Any,
    ) -> None:
        """写入缓存。

        Args:
            messages: 消息列表。
            model: 模型名称。
            response: 响应文本。
            ttl: 过期时间（秒），None 使用默认值。
            **kwargs: 其他参数。
        """
        key = self._make_key(messages, model, **kwargs)
        ttl = ttl or self._default_ttl
        now = time.time()
        expires_at = now + ttl

        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO llm_cache (key, response, model, created_at, expires_at)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (key, response, model, now, expires_at),
                    )
                    conn.commit()
                    logger.debug(f"LLM 缓存写入: {key[:8]}...")
                    self._cleanup(conn)
            except Exception as e:
                logger.warning(f"LLM 缓存写入失败: {e}")

    def _cleanup(self, conn: sqlite3.Connection) -> None:
        """清理过期和超限的缓存数据。"""
        now = time.time()
        cursor = conn.execute(
            "DELETE FROM llm_cache WHERE expires_at < ?",
            (now,),
        )
        expired_count = cursor.rowcount

        count_row = conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
        total_count = count_row[0] if count_row else 0

        if total_count > self._max_entries:
            to_delete = total_count - int(self._max_entries * 0.8)
            conn.execute(
                """
                DELETE FROM llm_cache WHERE key IN (
                    SELECT key FROM llm_cache ORDER BY created_at ASC LIMIT ?
                )
                """,
                (to_delete,),
            )
            logger.debug(f"LLM 缓存清理: {expired_count} 过期 + {to_delete} 超限")

        conn.commit()

    def get_stats(self) -> dict[str, Any]:
        """获取缓存统计信息。"""
        total = self._hit_count + self._miss_count
        hit_rate = self._hit_count / total if total > 0 else 0.0
        return {
            "hit_count": self._hit_count,
            "miss_count": self._miss_count,
            "hit_rate": round(hit_rate, 4),
            "total_requests": total,
        }

    def clear(self) -> int:
        """清空缓存。"""
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    cursor = conn.execute("DELETE FROM llm_cache")
                    conn.commit()
                    return cursor.rowcount
            except Exception as e:
                logger.warning(f"LLM 缓存清空失败: {e}")
                return 0

    def export_to_json(self, output_path: str) -> int:
        """导出所有 LLM 缓存记录到 JSON 文件。"""
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute("SELECT * FROM llm_cache").fetchall()
                    data = [dict(row) for row in rows]
            except Exception as e:
                logger.warning(f"导出 LLM 缓存失败: {e}")
                return 0
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"LLMCache 导出完成: {output_path} ({len(data)} 条)")
        return len(data)

    def import_from_json(self, input_path: str) -> int:
        """从 JSON 文件导入 LLM 缓存记录。"""
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        count = 0
        with self._lock:
            try:
                with sqlite3.connect(str(self._db_path)) as conn:
                    for item in data:
                        conn.execute(
                            """
                            INSERT OR REPLACE INTO llm_cache
                            (key, response, model, created_at, expires_at)
                            VALUES (?, ?, ?, ?, ?)
                            """,
                            (
                                item.get("key", ""),
                                item.get("response", ""),
                                item.get("model", ""),
                                item.get("created_at", 0.0),
                                item.get("expires_at", 0.0),
                            ),
                        )
                        count += 1
                    conn.commit()
            except Exception as e:
                logger.warning(f"导入 LLM 缓存失败: {e}")
        logger.info(f"LLMCache 导入完成: {input_path} ({count}/{len(data)} 条)")
        return count


def retry_with_backoff(max_retries: int = 3, base_delay: float = 1.0):
    """重试装饰器，带指数退避。

    仅对可重试错误（超时、5xx）进行重试，4xx 错误不重试。

    Args:
        max_retries: 最大重试次数。
        base_delay: 基础延迟（秒），退避策略: base_delay * 2^attempt。
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except requests.exceptions.Timeout as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = base_delay * (2 ** attempt)
                        logger.warning(f"请求超时，{delay:.1f}s 后重试 ({attempt + 1}/{max_retries})...")
                        time.sleep(delay)
                    else:
                        raise LLMError(f"请求超时，已重试 {max_retries} 次: {e}")
                except requests.exceptions.HTTPError as e:
                    last_exception = e
                    response = getattr(e, "response", None)
                    if response is not None and response.status_code >= 500:
                        if attempt < max_retries:
                            delay = base_delay * (2 ** attempt)
                            logger.warning(
                                f"服务器错误 {response.status_code}，{delay:.1f}s 后重试 "
                                f"({attempt + 1}/{max_retries})..."
                            )
                            time.sleep(delay)
                        else:
                            raise LLMError(f"服务器错误，已重试 {max_retries} 次: {e}")
                    else:
                        # 4xx 错误不重试
                        raise LLMError(f"请求失败: {e}")
                except requests.exceptions.RequestException as e:
                    last_exception = e
                    if attempt < max_retries:
                        delay = base_delay * (2 ** attempt)
                        logger.warning(f"请求异常，{delay:.1f}s 后重试 ({attempt + 1}/{max_retries})...")
                        time.sleep(delay)
                    else:
                        raise LLMError(f"请求异常，已重试 {max_retries} 次: {e}")

            raise LLMError(f"请求失败，已重试 {max_retries} 次: {last_exception}")

        return wrapper
    return decorator


class BaseLLM(ABC):
    """LLM 抽象基类。"""

    def __init__(
        self,
        temperature: float = 0.3,
        max_tokens: int = 4096,
        use_cache: bool = True,
        cache_ttl: int = 3600,
    ) -> None:
        """初始化 LLM。

        Args:
            temperature: 采样温度，越低越确定。
            max_tokens: 最大生成 token 数。
            use_cache: 是否启用响应缓存。
            cache_ttl: 缓存过期时间（秒）。
        """
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._cache = LLMCache(default_ttl=cache_ttl) if use_cache else None

    @abstractmethod
    def _chat_impl(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """实际执行对话生成（子类实现）。"""
        ...

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> Any:
        """流式对话生成（默认回退到非流式）。

        Args:
            messages: 消息列表。
            **kwargs: 额外参数。

        Yields:
            文本片段。
        """
        # 默认实现：非流式，一次性返回
        response = self.chat(messages, **kwargs)
        yield response

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """执行对话生成（带缓存）。

        Args:
            messages: 消息列表，每条包含 role 和 content。
            **kwargs: 额外参数。

        Returns:
            生成的文本内容。
        """
        # 尝试从缓存获取
        if self._cache is not None and kwargs.get("use_cache", True):
            cached = self._cache.get(
                messages,
                kwargs.get("model", getattr(self, "model", "unknown")),
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )
            if cached is not None:
                return cached

        # 调用实际实现
        response = self._chat_impl(messages, **kwargs)

        # 写入缓存
        if self._cache is not None and kwargs.get("use_cache", True):
            self._cache.set(
                messages,
                kwargs.get("model", getattr(self, "model", "unknown")),
                response,
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )

        return response

    def complete(self, prompt: str, system_prompt: str = "", **kwargs: Any) -> str:
        """单轮补全。

        Args:
            prompt: 用户提示。
            system_prompt: 系统提示。
            **kwargs: 额外参数。

        Returns:
            生成的文本。
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.chat(messages, **kwargs)

    def get_cache_stats(self) -> dict[str, Any]:
        """获取缓存统计信息。"""
        if self._cache is None:
            return {"enabled": False}
        return {"enabled": True, **self._cache.get_stats()}

    def clear_cache(self) -> int:
        """清空缓存。"""
        if self._cache is not None:
            return self._cache.clear()
        return 0


class KimiLLM(BaseLLM):
    """Kimi API LLM 实现。

    通过 Moonshot API 调用云端大模型。
    支持重试退避机制。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        **kwargs: Any,
    ) -> None:
        """初始化 Kimi LLM。

        Args:
            api_key: Kimi API Key，默认从环境变量读取。
            base_url: API 基础 URL。
            model: 模型名称。
            max_retries: 最大重试次数。
            retry_delay: 重试基础延迟（秒）。
            **kwargs: 传递给 BaseLLM 的参数。
        """
        super().__init__(**kwargs)

        config = settings.kimi_config
        self.api_key = api_key or config.get("api_key", "")
        self.base_url = base_url or config.get("base_url", "https://api.moonshot.cn/v1")
        self.model = model or config.get("model", "moonshot-v1-8k")
        self.timeout = config.get("timeout", 30)
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        if not self.api_key or self.api_key == "your_kimi_api_key_here":
            logger.warning("Kimi API Key 未配置，请设置 KIMI_API_KEY 环境变量")

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def _chat_impl(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """调用 Kimi API 进行对话（带重试）。

        Args:
            messages: 消息列表。
            **kwargs: 额外参数覆盖默认配置。

        Returns:
            模型生成的文本。

        Raises:
            LLMError: 当 API 调用失败时抛出。
        """
        if not self.api_key or self.api_key == "your_kimi_api_key_here":
            raise LLMError("Kimi API Key 未配置")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        data = response.json()
        content = data["choices"][0]["message"]["content"]
        logger.info(f"Kimi API 调用成功，生成 {len(content)} 字符")
        return content.strip()

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        **kwargs: Any,
    ) -> Any:
        """流式对话生成（SSE）。

        Args:
            messages: 消息列表。
            **kwargs: 额外参数。

        Yields:
            文本片段。
        """
        if not self.api_key or self.api_key == "your_kimi_api_key_here":
            raise LLMError("Kimi API Key 未配置")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": kwargs.get("model", self.model),
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "stream": True,
        }

        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
                stream=True,
            )
            response.raise_for_status()

            for line in response.iter_lines():
                if not line:
                    continue
                line = line.decode("utf-8")
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        delta = chunk.get("choices", [{}])[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            yield content
                    except json.JSONDecodeError:
                        continue

        except requests.exceptions.RequestException as e:
            logger.error(f"Kimi 流式 API 请求失败: {e}")
            raise LLMError(f"流式请求失败: {e}")


class LocalLLM(BaseLLM):
    """本地 LLM 实现（预留接口）。

    支持 Qwen2.5-7B 等本地模型，可通过 transformers 或 llama.cpp 加载。
    """

    def __init__(
        self,
        model_path: str | None = None,
        device: str = "auto",
        quantization: str = "int4",
        **kwargs: Any,
    ) -> None:
        """初始化本地 LLM。

        Args:
            model_path: 本地模型路径。
            device: 运行设备。
            quantization: 量化方式。
            **kwargs: 传递给 BaseLLM 的参数。
        """
        super().__init__(**kwargs)

        config = settings.local_config
        self.model_path = model_path or config.get("model_path", "")
        self.device = device or config.get("device", "auto")
        self.quantization = quantization or config.get("quantization", "int4")
        self._model = None
        self._tokenizer = None

        if not self.model_path or self.model_path == "/path/to/Qwen2.5-7B":
            logger.warning("本地模型路径未配置")

    def _load_model(self) -> None:
        """懒加载模型。"""
        if self._model is not None:
            return

        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer

            logger.info(f"正在加载本地模型: {self.model_path}")
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_path,
                trust_remote_code=True,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                device_map=self.device,
                trust_remote_code=True,
            )
            logger.info("本地模型加载完成")
        except ImportError:
            raise LLMError("本地模型需要安装 transformers 库: pip install transformers torch")
        except Exception as e:
            logger.error(f"本地模型加载失败: {e}")
            raise LLMError(f"模型加载失败: {e}")

    def _chat_impl(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """使用本地模型进行对话。

        Args:
            messages: 消息列表。
            **kwargs: 额外参数。

        Returns:
            模型生成的文本。
        """
        if not self.model_path or self.model_path == "/path/to/Qwen2.5-7B":
            raise LLMError("本地模型路径未配置")

        self._load_model()

        try:
            # 构建 prompt
            prompt = self._build_prompt(messages)
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)

            outputs = self._model.generate(
                **inputs,
                max_new_tokens=kwargs.get("max_tokens", self.max_tokens),
                temperature=kwargs.get("temperature", self.temperature),
                do_sample=True,
            )

            response = self._tokenizer.decode(outputs[0], skip_special_tokens=True)
            # 去除 prompt 部分
            response = response[len(prompt) :].strip()
            logger.info(f"本地模型生成完成，输出 {len(response)} 字符")
            return response
        except Exception as e:
            logger.error(f"本地模型推理失败: {e}")
            raise LLMError(f"推理失败: {e}")

    def _build_prompt(self, messages: list[dict[str, str]]) -> str:
        """将消息列表构建为模型输入 prompt。

        Args:
            messages: 消息列表。

        Returns:
            拼接后的 prompt 字符串。
        """
        parts = []
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role == "system":
                parts.append(f"System: {content}")
            elif role == "user":
                parts.append(f"User: {content}")
            elif role == "assistant":
                parts.append(f"Assistant: {content}")
        parts.append("Assistant:")
        return "\n".join(parts)


class LLMFactory:
    """LLM 工厂类。

    根据配置创建对应的 LLM 实例。
    """

    @staticmethod
    def create(provider: str | None = None, **kwargs: Any) -> BaseLLM:
        """创建 LLM 实例。

        Args:
            provider: 提供商名称，默认从配置读取。
            **kwargs: 额外参数。

        Returns:
            LLM 实例。

        Raises:
            LLMError: 当提供商不支持时抛出。
        """
        provider = provider or settings.llm_provider

        if provider == "kimi":
            return KimiLLM(**kwargs)
        elif provider == "local":
            return LocalLLM(**kwargs)
        else:
            raise LLMError(f"不支持的 LLM 提供商: {provider}（支持: kimi, local）")
