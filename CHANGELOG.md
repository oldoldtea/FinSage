# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- GitHub community health files: LICENSE, CONTRIBUTING, CHANGELOG, SECURITY, issue/PR templates.

## [1.1.0] - 2024-05-31

### Added
- **统一数据目录**: 所有 SQLite 数据库和 Embedding 缓存默认迁移到 `./data/`，支持通过 `FINSAGE_DATA_DIR` 环境变量自定义。
- **全量备份/恢复 CLI**: 新增 `--backup`、`--restore`、`--list-backups` 命令，支持 `.zip` 和 `.tar.gz` 格式。
- **Store JSON 导出/导入**: `ResultStore`、`VerificationStore`、`IterationLogStore`、`StrategyEvolutionStore`、`ConclusionStore`、`DataCache`、`LLMCache` 均支持 `export_to_json()` / `import_from_json()`。
- **Agent 批量数据接口**: `export_all_data()` 和 `import_all_data()` 一键导出/导入所有持久化数据。
- **Docker 支持**: 新增 `Dockerfile`、`docker-compose.yml`、`.dockerignore`，支持一键容器化部署。
- **旧数据迁移脚本**: `scripts/migrate_data.py` 自动将 `~/.cache/finsage/` 迁移到 `./data/`。
- **迁移指南文档**: `docs/migration.md` 详细说明数据迁移、备份恢复、Docker 部署。

### Changed
- 9 处硬编码的 `~/.cache/finsage/` 路径改为通过 `settings.get_db_path()` 动态解析。
- `.gitignore` 新增 `data/`、`backups/` 排除项。

### Fixed
- `test_main.py` MagicMock 兼容性问题导致部分 CLI 测试误触发备份逻辑。

## [1.0.0] - 2024-05-29

### Added
- **核心分析引擎**: 事件定性（利好/利空/中性）、逻辑拆解（直接影响/间接传导/资金面）、影响推演（短期/中期/长期）。
- **RAG 检索增强**: 基于 ChromaDB 的金融知识库，支持语义检索和向量化存储。
- **多数据源支持**: AkShare 为主数据源，Tushare 为降级备用。
- **LLM 灵活切换**: 支持 Kimi API（云端）和本地 Qwen2.5-7B 模型。
- **认知迭代引擎**: 自动根据验证结果优化思维模式权重和策略参数。
- **冲突消解器**: 处理新旧结论冲突，遵循"永不覆盖旧结论"原则。
- **验证闭环**: 提取可验证的预测信号，与实际市场走势对比。
- **视频资源处理**: 支持 MP4/AVI/MOV 导入，集成 Whisper ASR 和关键帧提取。
- **多层级缓存**: LLM 响应缓存、数据缓存、Embedding 磁盘缓存、结果缓存。
- **CLI 主入口**: `main.py` 支持单条分析、批量分析、交互模式、健康检查、资源导入。
- **完整测试套件**: 35+ 测试文件，覆盖率 80%+。

### Infrastructure
- 项目结构：`core/`、`data/`、`knowledge/`、`utils/`、`config/`、`tests/`、`docs/`。
- 配置管理：`config/settings.yaml` + 环境变量插值。
- 代码规范：black、isort、flake8、mypy。
- CI 就绪：pytest + pytest-cov + pytest-asyncio。
