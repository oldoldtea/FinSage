"""LLM 抽象接口模块。

支持 Kimi API（云端）和本地模型（Qwen2.5-7B）两种模式，通过工厂模式切换。
"""

import os
from abc import ABC, abstractmethod
from typing import Any

import requests

from config import settings
from utils.logger import get_logger
from utils.validators import validate_api_key

logger = get_logger()


class LLMError(Exception):
    """LLM 调用异常。"""

    pass


class BaseLLM(ABC):
    """LLM 抽象基类。"""

    def __init__(self, temperature: float = 0.3, max_tokens: int = 4096) -> None:
        """初始化 LLM。

        Args:
            temperature: 采样温度，越低越确定。
            max_tokens: 最大生成 token 数。
        """
        self.temperature = temperature
        self.max_tokens = max_tokens

    @abstractmethod
    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """执行对话生成。

        Args:
            messages: 消息列表，每条包含 role 和 content。
            **kwargs: 额外参数。

        Returns:
            生成的文本内容。
        """
        ...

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


class KimiLLM(BaseLLM):
    """Kimi API LLM 实现。

    通过 Moonshot API 调用云端大模型。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        **kwargs: Any,
    ) -> None:
        """初始化 Kimi LLM。

        Args:
            api_key: Kimi API Key，默认从环境变量读取。
            base_url: API 基础 URL。
            model: 模型名称。
            **kwargs: 传递给 BaseLLM 的参数。
        """
        super().__init__(**kwargs)

        config = settings.kimi_config
        self.api_key = api_key or config.get("api_key", "")
        self.base_url = base_url or config.get("base_url", "https://api.moonshot.cn/v1")
        self.model = model or config.get("model", "moonshot-v1-8k")
        self.timeout = config.get("timeout", 30)

        if not self.api_key or self.api_key == "your_kimi_api_key_here":
            logger.warning("Kimi API Key 未配置，请设置 KIMI_API_KEY 环境变量")

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """调用 Kimi API 进行对话。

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

        try:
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
        except requests.exceptions.Timeout:
            logger.error("Kimi API 调用超时")
            raise LLMError("Kimi API 调用超时")
        except requests.exceptions.RequestException as e:
            logger.error(f"Kimi API 请求失败: {e}")
            raise LLMError(f"Kimi API 请求失败: {e}")
        except (KeyError, IndexError) as e:
            logger.error(f"Kimi API 响应解析失败: {e}")
            raise LLMError(f"响应解析失败: {e}")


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

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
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
