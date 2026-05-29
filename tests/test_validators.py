"""输入验证模块单元测试。"""

import pytest

from utils.validators import (
    ValidationError,
    sanitize_filename,
    validate_api_key,
    validate_stock_code,
    validate_text_input,
)


class TestValidateTextInput:
    """测试文本输入验证。"""

    def test_valid_text(self):
        """测试正常文本通过验证。"""
        result = validate_text_input("这是一段正常文本")
        assert result == "这是一段正常文本"

    def test_empty_text(self):
        """测试空文本抛出异常。"""
        with pytest.raises(ValidationError, match="不能为空"):
            validate_text_input("")

    def test_none_text(self):
        """测试 None 输入抛出异常。"""
        with pytest.raises(ValidationError, match="不能为空"):
            validate_text_input(None)

    def test_too_long_text(self):
        """测试超长文本抛出异常。"""
        with pytest.raises(ValidationError, match="超过限制"):
            validate_text_input("a" * 10001, max_length=10000)

    def test_control_chars_removed(self):
        """测试控制字符被去除。"""
        result = validate_text_input("文本\x00\x01\x02内容")
        assert "\x00" not in result

    def test_whitespace_trimmed(self):
        """测试首尾空白被去除。"""
        result = validate_text_input("  文本内容  ")
        assert result == "文本内容"


class TestValidateStockCode:
    """测试股票代码验证。"""

    def test_valid_pure_code(self):
        """测试纯数字代码。"""
        assert validate_stock_code("600519") == "600519"
        assert validate_stock_code("000001") == "000001"

    def test_valid_code_with_suffix(self):
        """测试带后缀代码。"""
        assert validate_stock_code("600519.SH") == "600519.SH"
        assert validate_stock_code("000001.sz") == "000001.SZ"

    def test_invalid_code_length(self):
        """测试错误长度代码。"""
        with pytest.raises(ValidationError, match="格式错误"):
            validate_stock_code("12345")

    def test_invalid_code_format(self):
        """测试错误格式代码。"""
        with pytest.raises(ValidationError, match="格式错误"):
            validate_stock_code("abc123")

    def test_empty_code(self):
        """测试空代码。"""
        with pytest.raises(ValidationError, match="不能为空"):
            validate_stock_code("")


class TestValidateApiKey:
    """测试 API Key 验证。"""

    def test_valid_key(self):
        """测试有效 Key。"""
        assert validate_api_key("sk-test123") == "sk-test123"

    def test_empty_key(self):
        """测试空 Key。"""
        with pytest.raises(ValidationError, match="未配置"):
            validate_api_key("")

    def test_none_key(self):
        """测试 None Key。"""
        with pytest.raises(ValidationError, match="未配置"):
            validate_api_key(None)


class TestSanitizeFilename:
    """测试文件名清洗。"""

    def test_valid_filename(self):
        """测试正常文件名。"""
        assert sanitize_filename("report.pdf") == "report.pdf"

    def test_path_traversal(self):
        """测试路径遍历字符被替换。"""
        assert ".." not in sanitize_filename("../../etc/passwd")
        assert "/" not in sanitize_filename("path/file.txt")

    def test_special_chars(self):
        """测试特殊字符被替换。"""
        result = sanitize_filename('file:name<>|?"*.txt')
        assert ":" not in result
        assert "<" not in result
