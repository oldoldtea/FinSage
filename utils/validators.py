"""输入验证工具模块。

提供对外部输入数据的校验功能，防止注入攻击和格式错误。
"""

import re
from typing import Any


class ValidationError(Exception):
    """验证错误异常。"""

    pass


def validate_text_input(text: str, max_length: int = 10000) -> str:
    """验证文本输入。

    Args:
        text: 输入文本。
        max_length: 允许的最大长度。

    Returns:
        清洗后的文本。

    Raises:
        ValidationError: 当输入不合法时抛出。
    """
    if not text or not isinstance(text, str):
        raise ValidationError("输入文本不能为空且必须为字符串类型")

    if len(text) > max_length:
        raise ValidationError(f"输入文本长度超过限制（最大 {max_length} 字符）")

    # 去除控制字符，防止注入
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    return cleaned.strip()


def validate_stock_code(code: str) -> str:
    """验证 A 股股票代码格式。

    Args:
        code: 股票代码，如 "600519" 或 "000001.SZ"。

    Returns:
        标准化后的股票代码。

    Raises:
        ValidationError: 当代码格式不合法时抛出。
    """
    if not code or not isinstance(code, str):
        raise ValidationError("股票代码不能为空")

    code = code.strip().upper()

    # 支持纯数字代码或带后缀格式
    if re.match(r"^\d{6}$", code):
        return code
    if re.match(r"^\d{6}\.(SH|SZ|BJ)$", code):
        return code

    raise ValidationError(f"股票代码格式错误: {code}（应为6位数字或带.SZ/.SH/.BJ后缀）")


def validate_api_key(key: str | None, name: str = "API Key") -> str:
    """验证 API Key 是否已配置。

    Args:
        key: API Key 值。
        name: Key 名称，用于错误提示。

    Returns:
        非空的 API Key。

    Raises:
        ValidationError: 当 Key 为空时抛出。
    """
    if not key or not isinstance(key, str) or not key.strip():
        raise ValidationError(f"{name} 未配置，请检查环境变量或 .env 文件")

    return key.strip()


def sanitize_filename(filename: str) -> str:
    """清洗文件名，防止路径遍历攻击。

    Args:
        filename: 原始文件名。

    Returns:
        清洗后的安全文件名。
    """
    if not filename:
        return ""

    # 去除路径分隔符和危险字符
    sanitized = re.sub(r"[\\/:*?\"<>|]", "_", filename)
    sanitized = sanitized.replace("..", "_")

    return sanitized.strip()
