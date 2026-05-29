#!/usr/bin/env python3
"""A股事件分析 RAG Agent — CLI 主入口。

提供命令行接口，支持单条事件分析、批量分析和交互模式。

用法示例：
    python main.py --text "某公司发布半年报，净利润同比增长50%"
    python main.py --file news.txt
    python main.py --interactive
"""

import argparse
import sys
from pathlib import Path

from config import settings
from core.agent import EventAnalysisAgent
from utils.logger import get_logger, setup_logger
from utils.validators import ValidationError, validate_text_input

logger = get_logger()


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="A股事件分析 RAG Agent",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s --text "某公司发布利好公告"
  %(prog)s --file news.txt --stock 600519
  %(prog)s --interactive
        """,
    )

    parser.add_argument(
        "--text",
        type=str,
        help="要分析的新闻/公告文本",
    )
    parser.add_argument(
        "--file",
        type=str,
        help="从文件读取事件文本（支持 .txt 和 .md）",
    )
    parser.add_argument(
        "--stock",
        type=str,
        help="关联股票代码（如 600519）",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="进入交互模式",
    )
    parser.add_argument(
        "--no-rag",
        action="store_true",
        help="禁用 RAG 检索增强",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="输出结果到文件",
    )
    parser.add_argument(
        "--health-check",
        action="store_true",
        help="执行健康检查并退出",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="输出详细日志",
    )

    return parser.parse_args()


def read_input_file(file_path: str) -> str:
    """从文件读取输入文本。

    Args:
        file_path: 文件路径。

    Returns:
        文件内容。

    Raises:
        SystemExit: 当文件读取失败时退出程序。
    """
    path = Path(file_path)
    if not path.exists():
        print(f"错误: 文件不存在: {path}", file=sys.stderr)
        sys.exit(1)

    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        print(f"错误: 无法读取文件: {e}", file=sys.stderr)
        sys.exit(1)


def print_result(result: dict, verbose: bool = False) -> None:
    """打印分析结果。

    Args:
        result: Agent 返回的结果字典。
        verbose: 是否输出详细信息。
    """
    print("\n" + "=" * 60)

    if not result.get("success"):
        print(f"❌ 分析失败: {result.get('error', '未知错误')}")
        print("=" * 60)
        return

    # 输出格式化分析结果
    print(result.get("formatted_output", ""))

    print("\n" + "-" * 60)
    print(f"⏱  分析耗时: {result.get('elapsed_seconds', 0):.2f} 秒")

    if verbose:
        print("\n📊 详细数据:")
        import json

        print(json.dumps(result.get("result", {}), ensure_ascii=False, indent=2))

    # 免责声明
    disclaimer = result.get("disclaimer", settings.disclaimer)
    print("\n" + "=" * 60)
    print(f"⚠️  {disclaimer}")
    print("=" * 60 + "\n")


def interactive_mode(agent: EventAnalysisAgent, use_rag: bool = True) -> None:
    """交互模式。

    Args:
        agent: Agent 实例。
        use_rag: 是否启用 RAG。
    """
    print("\n" + "=" * 60)
    print("🤖 A股事件分析 RAG Agent — 交互模式")
    print("=" * 60)
    print("输入新闻/公告文本进行分析，输入 'quit' 或 'exit' 退出\n")

    while True:
        try:
            user_input = input("📰 请输入事件文本 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit", "q"):
            print("再见！")
            break

        try:
            result = agent.analyze_event(user_input, use_rag=use_rag)
            print_result(result)
        except Exception as e:
            print(f"❌ 错误: {e}")


def main() -> int:
    """主入口函数。

    Returns:
        退出码，0 表示成功。
    """
    args = parse_args()

    # 配置日志
    log_level = "DEBUG" if args.verbose else settings.get("app.log_level", "INFO")
    setup_logger(log_level=log_level)

    # 初始化 Agent
    try:
        agent = EventAnalysisAgent()
    except Exception as e:
        print(f"❌ Agent 初始化失败: {e}", file=sys.stderr)
        return 1

    # 健康检查
    if args.health_check:
        print("🔍 执行健康检查...")
        status = agent.health_check()
        print(f"\nLLM: {'✅' if status['llm'] else '❌'}")
        print(f"RAG: {'✅' if status['rag'] else '❌'}")
        print(f"数据源: {'✅' if status['data_collector'] else '❌'}")
        if "vector_db_stats" in status:
            print(f"向量库文档数: {status['vector_db_stats'].get('document_count', 0)}")
        print(f"\n整体状态: {'✅ 正常' if status['overall'] else '❌ 异常'}")
        return 0 if status["overall"] else 1

    # 确定输入文本
    event_text = None
    if args.text:
        event_text = args.text
    elif args.file:
        event_text = read_input_file(args.file)

    use_rag = not args.no_rag

    # 交互模式
    if args.interactive:
        interactive_mode(agent, use_rag=use_rag)
        return 0

    # 单次分析
    if not event_text:
        print("错误: 请提供 --text、--file 或 --interactive 参数", file=sys.stderr)
        print("使用 --help 查看帮助", file=sys.stderr)
        return 1

    try:
        if args.stock:
            result = agent.analyze_with_context(event_text, stock_code=args.stock)
        else:
            result = agent.analyze_event(event_text, use_rag=use_rag)

        print_result(result, verbose=args.verbose)

        # 保存到文件
        if args.output:
            output_path = Path(args.output)
            output_path.write_text(
                result.get("formatted_output", ""),
                encoding="utf-8",
            )
            print(f"💾 结果已保存到: {output_path}")

        return 0 if result.get("success") else 1

    except ValidationError as e:
        print(f"❌ 输入验证失败: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"❌ 分析过程出错: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
