"""CLI 主入口单元测试。"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import main


class TestParseArgs:
    """测试参数解析。"""

    def test_parse_args_text(self):
        with patch("sys.argv", ["main.py", "--text", "利好"]):
            args = main.parse_args()
            assert args.text == "利好"

    def test_parse_args_file(self):
        with patch("sys.argv", ["main.py", "--file", "news.txt"]):
            args = main.parse_args()
            assert args.file == "news.txt"

    def test_parse_args_interactive(self):
        with patch("sys.argv", ["main.py", "--interactive"]):
            args = main.parse_args()
            assert args.interactive is True

    def test_parse_args_no_rag(self):
        with patch("sys.argv", ["main.py", "--text", "test", "--no-rag"]):
            args = main.parse_args()
            assert args.no_rag is True

    def test_parse_args_health_check(self):
        with patch("sys.argv", ["main.py", "--health-check"]):
            args = main.parse_args()
            assert args.health_check is True

    def test_parse_args_import(self):
        with patch("sys.argv", ["main.py", "--import", "doc.pdf"]):
            args = main.parse_args()
            assert args.import_file == "doc.pdf"
            assert args.import_type == "auto"

    def test_parse_args_verify(self):
        with patch("sys.argv", ["main.py", "--verify", "r1", "--actual-direction", "bullish", "--actual-return", "0.05"]):
            args = main.parse_args()
            assert args.verify == "r1"
            assert args.actual_direction == "bullish"
            assert args.actual_return == 0.05

    def test_parse_args_iterate(self):
        with patch("sys.argv", ["main.py", "--iterate"]):
            args = main.parse_args()
            assert args.iterate is True

    def test_parse_args_iteration_stats(self):
        with patch("sys.argv", ["main.py", "--iteration-stats"]):
            args = main.parse_args()
            assert args.iteration_stats is True

    def test_parse_args_history(self):
        with patch("sys.argv", ["main.py", "--history", "--history-limit", "10"]):
            args = main.parse_args()
            assert args.history is True
            assert args.history_limit == 10

    def test_parse_args_verbose(self):
        with patch("sys.argv", ["main.py", "--text", "t", "--verbose"]):
            args = main.parse_args()
            assert args.verbose is True

    def test_parse_args_output(self):
        with patch("sys.argv", ["main.py", "--text", "t", "--output", "out.md"]):
            args = main.parse_args()
            assert args.output == "out.md"

    def test_parse_args_stock(self):
        with patch("sys.argv", ["main.py", "--text", "t", "--stock", "600519"]):
            args = main.parse_args()
            assert args.stock == "600519"


class TestReadInputFile:
    """测试文件读取。"""

    def test_read_success(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("hello", encoding="utf-8")
        result = main.read_input_file(str(f))
        assert result == "hello"

    def test_read_not_exists(self, tmp_path, capsys):
        with pytest.raises(SystemExit) as exc_info:
            main.read_input_file(str(tmp_path / "no.txt"))
        assert exc_info.value.code == 1

    def test_read_error(self, tmp_path, capsys):
        f = tmp_path / "test.txt"
        f.write_text("data", encoding="utf-8")
        with patch("builtins.open", side_effect=PermissionError("denied")):
            with pytest.raises(SystemExit) as exc_info:
                main.read_input_file(str(f))
            assert exc_info.value.code == 1


class TestPrintResult:
    """测试结果打印。"""

    def test_print_success(self, capsys):
        result = {
            "success": True,
            "formatted_output": "分析结果",
            "elapsed_seconds": 1.23,
            "disclaimer": "免责声明",
        }
        main.print_result(result)
        captured = capsys.readouterr()
        assert "分析结果" in captured.out
        assert "1.23" in captured.out
        assert "免责声明" in captured.out

    def test_print_failure(self, capsys):
        result = {"success": False, "error": "出错了"}
        main.print_result(result)
        captured = capsys.readouterr()
        assert "分析失败" in captured.out
        assert "出错了" in captured.out

    def test_print_verbose(self, capsys):
        result = {
            "success": True,
            "formatted_output": "out",
            "elapsed_seconds": 0.5,
            "result": {"key": "value"},
        }
        main.print_result(result, verbose=True)
        captured = capsys.readouterr()
        assert "详细数据" in captured.out
        assert '"key"' in captured.out


class TestInteractiveMode:
    """测试交互模式。"""

    @patch("builtins.input", side_effect=["事件文本", "quit"])
    def test_interactive_normal(self, mock_input, capsys):
        agent = MagicMock()
        agent.analyze_event.return_value = {
            "success": True,
            "formatted_output": "结果",
            "elapsed_seconds": 1.0,
        }
        main.interactive_mode(agent)
        agent.analyze_event.assert_called_once_with("事件文本", use_rag=True, stock_code='')

    @patch("builtins.input", side_effect=["", "q"])
    def test_interactive_empty_input(self, mock_input, capsys):
        agent = MagicMock()
        main.interactive_mode(agent)
        agent.analyze_event.assert_not_called()

    @patch("builtins.input", side_effect=KeyboardInterrupt)
    def test_interactive_keyboard_interrupt(self, mock_input, capsys):
        agent = MagicMock()
        main.interactive_mode(agent)
        assert "再见" in capsys.readouterr().out

    @patch("builtins.input", side_effect=EOFError)
    def test_interactive_eof(self, mock_input, capsys):
        agent = MagicMock()
        main.interactive_mode(agent)
        assert "再见" in capsys.readouterr().out


class TestHandleImport:
    """测试资源导入处理。"""

    def test_import_text(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("内容", encoding="utf-8")
        agent = MagicMock()
        agent.import_resource.return_value = {"models_extracted": 2}
        assert main.handle_import(agent, str(f), "auto") == 0
        agent.import_resource.assert_called_once()

    def test_import_pdf(self, tmp_path):
        f = tmp_path / "test.pdf"
        f.write_text("pdf", encoding="utf-8")
        agent = MagicMock()
        agent.import_resource.return_value = {"models_extracted": 1}
        assert main.handle_import(agent, str(f), "auto") == 0

    def test_import_video(self, tmp_path):
        f = tmp_path / "test.mp4"
        f.write_text("video", encoding="utf-8")
        agent = MagicMock()
        agent.import_resource.return_value = {"models_extracted": 0}
        assert main.handle_import(agent, str(f), "auto") == 0

    def test_import_not_exists(self, capsys):
        agent = MagicMock()
        assert main.handle_import(agent, "/no/file.txt", "text") == 1

    def test_import_error(self, tmp_path):
        f = tmp_path / "test.txt"
        f.write_text("内容", encoding="utf-8")
        agent = MagicMock()
        agent.import_resource.side_effect = Exception("fail")
        assert main.handle_import(agent, str(f), "text") == 1


class TestHandleVerify:
    """测试验证处理。"""

    def test_verify_success(self):
        agent = MagicMock()
        agent.verify_analysis.return_value = {
            "success": True,
            "predicted": "bullish",
            "actual": "bullish",
            "status": "correct",
            "cognitive_iteration": {"model_evolutions": []},
        }
        assert main.handle_verify(agent, "r1", "bullish", 0.05) == 0

    def test_verify_failure(self):
        agent = MagicMock()
        agent.verify_analysis.return_value = {"success": False, "error": "not found"}
        assert main.handle_verify(agent, "r1", "neutral", 0.0) == 1

    def test_verify_exception(self):
        agent = MagicMock()
        agent.verify_analysis.side_effect = Exception("fail")
        assert main.handle_verify(agent, "r1", "neutral", 0.0) == 1


class TestHandleIteration:
    """测试认知迭代处理。"""

    def test_iteration_success(self):
        agent = MagicMock()
        agent.run_cognitive_iteration.return_value = {"success": True, "processed": 5}
        assert main.handle_iteration(agent) == 0

    def test_iteration_failure(self):
        agent = MagicMock()
        agent.run_cognitive_iteration.return_value = {"success": False, "error": "fail"}
        assert main.handle_iteration(agent) == 1

    def test_iteration_exception(self):
        agent = MagicMock()
        agent.run_cognitive_iteration.side_effect = Exception("fail")
        assert main.handle_iteration(agent) == 1


class TestHandleIterationStats:
    """测试迭代统计处理。"""

    def test_stats_success(self):
        agent = MagicMock()
        agent.get_cognitive_iteration_stats.return_value = {
            "total_iterations": 10,
            "type_distribution": {"a": 5},
        }
        assert main.handle_iteration_stats(agent) == 0

    def test_stats_exception(self):
        agent = MagicMock()
        agent.get_cognitive_iteration_stats.side_effect = Exception("fail")
        assert main.handle_iteration_stats(agent) == 1


class TestHandleHistory:
    """测试历史查询处理。"""

    def test_history_success(self):
        agent = MagicMock()
        agent.get_analysis_history.return_value = [
            {"result_id": "r1", "event_text": "事件", "sentiment": "利好", "confidence": 0.9},
        ]
        assert main.handle_history(agent, 10) == 0

    def test_history_exception(self):
        agent = MagicMock()
        agent.get_analysis_history.side_effect = Exception("fail")
        assert main.handle_history(agent, 10) == 1


class TestMain:
    """测试主入口。"""

    @patch("main.EventAnalysisAgent")
    @patch("main.parse_args")
    def test_main_health_check(self, mock_parse, mock_agent_cls, capsys):
        args = MagicMock()
        args.health_check = True
        args.verbose = False
        args.import_file = None
        args.verify = None
        args.iterate = False
        args.iteration_stats = False
        args.history = False
        args.text = None
        args.file = None
        args.interactive = False
        args.no_rag = False
        args.stock = None
        args.output = None
        mock_parse.return_value = args
        agent = MagicMock()
        agent.health_check.return_value = {
            "llm": True, "rag": True, "data_collector": True, "overall": True,
        }
        mock_agent_cls.return_value = agent
        assert main.main() == 0

    @patch("main.EventAnalysisAgent")
    @patch("main.parse_args")
    def test_main_text_analysis(self, mock_parse, mock_agent_cls, capsys):
        args = MagicMock()
        args.health_check = False
        args.verbose = False
        args.import_file = None
        args.verify = None
        args.iterate = False
        args.iteration_stats = False
        args.history = False
        args.text = "利好"
        args.file = None
        args.interactive = False
        args.no_rag = False
        args.stock = None
        args.output = None
        mock_parse.return_value = args
        agent = MagicMock()
        agent.analyze_event.return_value = {
            "success": True,
            "formatted_output": "结果",
            "elapsed_seconds": 1.0,
        }
        mock_agent_cls.return_value = agent
        assert main.main() == 0

    @patch("main.EventAnalysisAgent")
    @patch("main.parse_args")
    def test_main_text_analysis_failure(self, mock_parse, mock_agent_cls, capsys):
        args = MagicMock()
        args.health_check = False
        args.verbose = False
        args.import_file = None
        args.verify = None
        args.iterate = False
        args.iteration_stats = False
        args.history = False
        args.text = "利好"
        args.file = None
        args.interactive = False
        args.no_rag = False
        args.stock = None
        args.output = None
        mock_parse.return_value = args
        agent = MagicMock()
        agent.analyze_event.return_value = {"success": False}
        mock_agent_cls.return_value = agent
        assert main.main() == 1

    @patch("main.EventAnalysisAgent")
    @patch("main.parse_args")
    def test_main_with_stock(self, mock_parse, mock_agent_cls, capsys):
        args = MagicMock()
        args.health_check = False
        args.verbose = False
        args.import_file = None
        args.verify = None
        args.iterate = False
        args.iteration_stats = False
        args.history = False
        args.text = "利好"
        args.file = None
        args.interactive = False
        args.no_rag = False
        args.stock = "600519"
        args.output = None
        mock_parse.return_value = args
        agent = MagicMock()
        agent.analyze_with_context.return_value = {
            "success": True,
            "formatted_output": "结果",
            "elapsed_seconds": 1.0,
        }
        mock_agent_cls.return_value = agent
        assert main.main() == 0

    @patch("main.EventAnalysisAgent")
    @patch("main.parse_args")
    def test_main_file_input(self, mock_parse, mock_agent_cls, tmp_path):
        f = tmp_path / "news.txt"
        f.write_text("file content", encoding="utf-8")
        args = MagicMock()
        args.health_check = False
        args.verbose = False
        args.import_file = None
        args.verify = None
        args.iterate = False
        args.iteration_stats = False
        args.history = False
        args.text = None
        args.file = str(f)
        args.interactive = False
        args.no_rag = False
        args.stock = None
        args.output = None
        mock_parse.return_value = args
        agent = MagicMock()
        agent.analyze_event.return_value = {
            "success": True,
            "formatted_output": "结果",
            "elapsed_seconds": 1.0,
        }
        mock_agent_cls.return_value = agent
        assert main.main() == 0

    @patch("main.EventAnalysisAgent")
    @patch("main.parse_args")
    def test_main_no_input(self, mock_parse, mock_agent_cls, capsys):
        args = MagicMock()
        args.health_check = False
        args.verbose = False
        args.import_file = None
        args.verify = None
        args.iterate = False
        args.iteration_stats = False
        args.history = False
        args.text = None
        args.file = None
        args.interactive = False
        args.no_rag = False
        args.stock = None
        args.output = None
        mock_parse.return_value = args
        agent = MagicMock()
        mock_agent_cls.return_value = agent
        assert main.main() == 1

    @patch("main.EventAnalysisAgent")
    @patch("main.parse_args")
    def test_main_agent_init_failure(self, mock_parse, mock_agent_cls, capsys):
        args = MagicMock()
        args.health_check = True
        args.verbose = False
        args.import_file = None
        args.verify = None
        args.iterate = False
        args.iteration_stats = False
        args.history = False
        args.text = None
        args.file = None
        args.interactive = False
        args.no_rag = False
        args.stock = None
        args.output = None
        mock_parse.return_value = args
        mock_agent_cls.side_effect = Exception("init fail")
        assert main.main() == 1

    @patch("main.EventAnalysisAgent")
    @patch("main.parse_args")
    def test_main_validation_error(self, mock_parse, mock_agent_cls, capsys):
        args = MagicMock()
        args.health_check = False
        args.verbose = False
        args.import_file = None
        args.verify = None
        args.iterate = False
        args.iteration_stats = False
        args.history = False
        args.text = "test"
        args.file = None
        args.interactive = False
        args.no_rag = False
        args.stock = None
        args.output = None
        mock_parse.return_value = args
        agent = MagicMock()
        from utils.validators import ValidationError
        agent.analyze_event.side_effect = ValidationError("invalid")
        mock_agent_cls.return_value = agent
        assert main.main() == 1

    @patch("main.EventAnalysisAgent")
    @patch("main.parse_args")
    def test_main_analysis_exception(self, mock_parse, mock_agent_cls, capsys):
        args = MagicMock()
        args.health_check = False
        args.verbose = False
        args.import_file = None
        args.verify = None
        args.iterate = False
        args.iteration_stats = False
        args.history = False
        args.text = "test"
        args.file = None
        args.interactive = False
        args.no_rag = False
        args.stock = None
        args.output = None
        mock_parse.return_value = args
        agent = MagicMock()
        agent.analyze_event.side_effect = Exception("fail")
        mock_agent_cls.return_value = agent
        assert main.main() == 1

    @patch("main.EventAnalysisAgent")
    @patch("main.parse_args")
    @patch("main.interactive_mode")
    def test_main_interactive(self, mock_interactive, mock_parse, mock_agent_cls):
        args = MagicMock()
        args.health_check = False
        args.verbose = False
        args.import_file = None
        args.verify = None
        args.iterate = False
        args.iteration_stats = False
        args.history = False
        args.text = None
        args.file = None
        args.interactive = True
        args.no_rag = True
        args.stock = None
        args.output = None
        mock_parse.return_value = args
        agent = MagicMock()
        mock_agent_cls.return_value = agent
        assert main.main() == 0
        mock_interactive.assert_called_once_with(agent, use_rag=False)

    @patch("main.EventAnalysisAgent")
    @patch("main.parse_args")
    def test_main_output_file(self, mock_parse, mock_agent_cls, tmp_path):
        out = tmp_path / "out.md"
        args = MagicMock()
        args.health_check = False
        args.verbose = False
        args.import_file = None
        args.verify = None
        args.iterate = False
        args.iteration_stats = False
        args.history = False
        args.text = "test"
        args.file = None
        args.interactive = False
        args.no_rag = False
        args.stock = None
        args.output = str(out)
        mock_parse.return_value = args
        agent = MagicMock()
        agent.analyze_event.return_value = {
            "success": True,
            "formatted_output": "结果内容",
            "elapsed_seconds": 1.0,
        }
        mock_agent_cls.return_value = agent
        assert main.main() == 0
        assert out.exists()
        assert out.read_text(encoding="utf-8") == "结果内容"
