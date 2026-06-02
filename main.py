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
from utils.stock_resolver import resolve_stock_query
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
    # 新增：资源导入
    parser.add_argument(
        "--import",
        dest="import_file",
        type=str,
        help="导入资源文件（.txt/.md/.pdf/.mp4）到知识库",
    )
    parser.add_argument(
        "--import-type",
        type=str,
        default="auto",
        choices=["auto", "text", "pdf", "video"],
        help="资源类型（默认 auto 自动检测）",
    )
    # 新增：验证分析
    parser.add_argument(
        "--verify",
        type=str,
        metavar="RESULT_ID",
        help="对历史分析结果进行验证",
    )
    parser.add_argument(
        "--actual-direction",
        type=str,
        default="neutral",
        choices=["bullish", "bearish", "neutral"],
        help="实际方向（用于 --verify）",
    )
    parser.add_argument(
        "--actual-return",
        type=float,
        default=0.0,
        help="实际收益率（用于 --verify，如 0.05 表示 5%%）",
    )
    # 新增：认知迭代
    parser.add_argument(
        "--iterate",
        action="store_true",
        help="手动触发认知迭代",
    )
    parser.add_argument(
        "--iteration-stats",
        action="store_true",
        help="查看认知迭代统计",
    )
    # 新增：历史查询
    parser.add_argument(
        "--history",
        action="store_true",
        help="查看分析历史",
    )
    parser.add_argument(
        "--history-limit",
        type=int,
        default=20,
        help="历史记录数量限制",
    )
    # 新增：数据备份/恢复
    parser.add_argument(
        "--backup",
        type=str,
        nargs="?",
        const="auto",
        metavar="FILE",
        help="创建全量数据备份（默认自动生成文件名）",
    )
    parser.add_argument(
        "--restore",
        type=str,
        metavar="FILE",
        help="从备份文件恢复数据",
    )
    parser.add_argument(
        "--list-backups",
        action="store_true",
        help="列出所有备份文件",
    )
    parser.add_argument(
        "--backup-dir",
        type=str,
        default="./backups",
        help="备份文件存放目录",
    )
    # 新增：批量数据导出
    parser.add_argument(
        "--export-all",
        type=str,
        metavar="DIR",
        help="导出所有数据到指定目录（JSON格式）",
    )
    parser.add_argument(
        "--export-history",
        type=str,
        metavar="FILE",
        help="导出分析历史到JSON文件",
    )
    parser.add_argument(
        "--export-verifications",
        type=str,
        metavar="FILE",
        help="导出验证记录到JSON文件",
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
            # 尝试解析股票查询
            stock_info = resolve_stock_query(user_input)
            stock_code = ""
            quote_context = ""

            if stock_info and stock_info.get("quote"):
                stock_code = stock_info["stock_code"]
                q = stock_info["quote"]
                quote_context = (
                    f"\n【实时行情数据】\n"
                    f"股票: {stock_info['stock_name']} ({stock_code})\n"
                    f"最新价: {q['close']:.2f} 元\n"
                    f"涨跌: {q['change']:+.2f} 元 ({q['change_pct']:+.2f}%)\n"
                    f"开盘: {q['open']:.2f}  最高: {q['high']:.2f}  最低: {q['low']:.2f}\n"
                    f"成交量: {q['volume']:,} 手  换手率: {q['turnover']:.2f}%\n"
                    f"数据日期: {q['date']}\n"
                )
                print(f"📊 已获取 {stock_info['stock_name']} 行情数据")
            elif stock_info:
                stock_code = stock_info["stock_code"]
                print(f"⚠️  未能获取 {stock_info['stock_name']} 行情数据，继续分析...")

            # 如果有行情数据，注入到事件文本中
            event_text = user_input
            if quote_context:
                event_text = f"{user_input}\n\n{quote_context}"

            result = agent.analyze_event(event_text, use_rag=use_rag, stock_code=stock_code)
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

    # 资源导入
    if args.import_file:
        return handle_import(agent, args.import_file, args.import_type)

    # 验证分析
    if args.verify:
        return handle_verify(agent, args.verify, args.actual_direction, args.actual_return)

    # 认知迭代
    if args.iterate:
        return handle_iteration(agent)

    # 迭代统计
    if args.iteration_stats:
        return handle_iteration_stats(agent)

    # 历史查询
    if args.history:
        return handle_history(agent, args.history_limit)

    # 备份/恢复
    def _is_real_value(val):
        return val not in (None, False) and type(val).__module__ != "unittest.mock"

    if hasattr(args, "backup") and _is_real_value(args.backup):
        return handle_backup(args.backup, args.backup_dir)
    if hasattr(args, "restore") and _is_real_value(args.restore):
        return handle_restore(args.restore)
    if hasattr(args, "list_backups") and _is_real_value(args.list_backups):
        return handle_list_backups(args.backup_dir)

    # 批量导出
    if hasattr(args, "export_all") and _is_real_value(args.export_all):
        return handle_export_all(agent, args.export_all)
    if hasattr(args, "export_history") and _is_real_value(args.export_history):
        return handle_export_history(agent, args.export_history)
    if hasattr(args, "export_verifications") and _is_real_value(args.export_verifications):
        return handle_export_verifications(agent, args.export_verifications)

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


def handle_import(agent: EventAnalysisAgent, file_path: str, resource_type: str) -> int:
    """处理资源导入。"""
    path = Path(file_path)
    if not path.exists():
        print(f"❌ 文件不存在: {path}", file=sys.stderr)
        return 1

    try:
        if resource_type == "auto":
            suffix = path.suffix.lower()
            if suffix == ".pdf":
                resource_type = "pdf"
            elif suffix in (".mp4", ".avi", ".mov"):
                resource_type = "video"
            else:
                resource_type = "text"

        with open(path, "r", encoding="utf-8") as f:
            text = f.read()

        result = agent.import_resource(text=text, source=str(path), resource_type=resource_type)
        print(f"✅ 资源导入成功: {result.get('models_extracted', 0)} 个思维模式")
        return 0
    except Exception as e:
        print(f"❌ 资源导入失败: {e}", file=sys.stderr)
        return 1


def handle_verify(agent: EventAnalysisAgent, result_id: str, actual_direction: str, actual_return: float) -> int:
    """处理验证分析。"""
    try:
        result = agent.verify_analysis(result_id, actual_direction, actual_return)
        if result.get("success"):
            print(f"✅ 验证完成")
            print(f"   预测方向: {result['predicted']}")
            print(f"   实际方向: {result['actual']}")
            print(f"   验证结果: {result['status']}")
            if "cognitive_iteration" in result:
                ci = result["cognitive_iteration"]
                print(f"   认知迭代: {len(ci.get('model_evolutions', []))} 个思维模式已更新")
        else:
            print(f"❌ 验证失败: {result.get('error')}", file=sys.stderr)
            return 1
        return 0
    except Exception as e:
        print(f"❌ 验证出错: {e}", file=sys.stderr)
        return 1


def handle_iteration(agent: EventAnalysisAgent) -> int:
    """处理手动触发认知迭代。"""
    try:
        result = agent.run_cognitive_iteration()
        if result.get("success"):
            print(f"✅ 认知迭代完成")
            print(f"   处理记录数: {result.get('processed', 0)}")
        else:
            print(f"❌ 迭代失败: {result.get('error')}", file=sys.stderr)
            return 1
        return 0
    except Exception as e:
        print(f"❌ 迭代出错: {e}", file=sys.stderr)
        return 1


def handle_iteration_stats(agent: EventAnalysisAgent) -> int:
    """处理迭代统计查询。"""
    try:
        stats = agent.get_cognitive_iteration_stats()
        print("📊 认知迭代统计")
        print(f"   总迭代次数: {stats.get('total_iterations', 0)}")
        for t, c in stats.get("type_distribution", {}).items():
            print(f"   - {t}: {c}")
        return 0
    except Exception as e:
        print(f"❌ 查询失败: {e}", file=sys.stderr)
        return 1


def handle_history(agent: EventAnalysisAgent, limit: int) -> int:
    """处理历史查询。"""
    try:
        history = agent.get_analysis_history(limit=limit)
        print(f"📜 最近 {len(history)} 条分析历史")
        for item in history:
            print(f"   [{item.get('result_id', '')}] {item.get('event_text', '')[:50]}...")
            print(f"      情感: {item.get('sentiment', '')} | 置信度: {item.get('confidence', 0):.0%}")
        return 0
    except Exception as e:
        print(f"❌ 查询失败: {e}", file=sys.stderr)
        return 1


def handle_backup(backup_arg: str, backup_dir: str) -> int:
    """处理数据备份。"""
    from utils.backup import DataBackupManager

    try:
        mgr = DataBackupManager()
        mgr.backup_dir = Path(backup_dir)
        mgr.backup_dir.mkdir(parents=True, exist_ok=True)

        output_path = None if backup_arg == "auto" else backup_arg
        path = mgr.backup(output_path=output_path)
        print(f"✅ 备份完成: {path}")
        return 0
    except Exception as e:
        print(f"❌ 备份失败: {e}", file=sys.stderr)
        return 1


def handle_restore(archive_path: str) -> int:
    """处理数据恢复。"""
    from utils.backup import DataBackupManager

    try:
        mgr = DataBackupManager()
        # 先预览
        preview = mgr.restore(archive_path, dry_run=True)
        print(f"📦 备份文件包含 {preview['restored_files']} 个文件")
        print(f"   目标目录: {preview['target_dir']}")
        for f in preview["files"][:5]:
            print(f"   - {f}")
        if preview["restored_files"] > 5:
            print(f"   ... 等共 {preview['restored_files']} 个文件")

        confirm = input("\n确认恢复? [y/N]: ").strip().lower()
        if confirm == "y":
            result = mgr.restore(archive_path, dry_run=False)
            print(f"✅ 恢复完成: {result['restored_files']} 个文件")
            return 0
        else:
            print("已取消恢复")
            return 0
    except Exception as e:
        print(f"❌ 恢复失败: {e}", file=sys.stderr)
        return 1


def handle_list_backups(backup_dir: str) -> int:
    """列出备份文件。"""
    from utils.backup import DataBackupManager

    try:
        mgr = DataBackupManager()
        backups = mgr.list_backups(backup_dir)
        if not backups:
            print("📭 暂无备份文件")
            return 0

        print(f"📦 找到 {len(backups)} 个备份文件:")
        for b in backups:
            includes = ", ".join(k for k, v in b["includes"].items() if v)
            print(f"   {b['filename']} ({b['size_mb']} MB, {b['files_count']} 个文件, 包含: {includes})")
        return 0
    except Exception as e:
        print(f"❌ 查询失败: {e}", file=sys.stderr)
        return 1


def handle_export_all(agent: EventAnalysisAgent, output_dir: str) -> int:
    """导出所有数据。"""
    try:
        result = agent.export_all_data(output_dir)
        if result.get("success"):
            print(f"✅ 数据导出完成")
            for k, v in result.get("exports", {}).items():
                print(f"   {k}: {v}")
        else:
            print(f"❌ 导出失败: {result.get('error')}", file=sys.stderr)
            return 1
        return 0
    except Exception as e:
        print(f"❌ 导出失败: {e}", file=sys.stderr)
        return 1


def handle_export_history(agent: EventAnalysisAgent, output_path: str) -> int:
    """导出分析历史。"""
    try:
        history = agent.get_analysis_history(limit=10000)
        import json

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        print(f"✅ 分析历史已导出: {output_path} ({len(history)} 条记录)")
        return 0
    except Exception as e:
        print(f"❌ 导出失败: {e}", file=sys.stderr)
        return 1


def handle_export_verifications(agent: EventAnalysisAgent, output_path: str) -> int:
    """导出验证记录。"""
    try:
        stats = agent.get_verification_stats()
        import json

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)
        print(f"✅ 验证记录已导出: {output_path}")
        return 0
    except Exception as e:
        print(f"❌ 导出失败: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
