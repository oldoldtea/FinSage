# A股事件分析 RAG Agent

基于 RAG（检索增强生成）架构的 A 股事件分析系统，自动对新闻/公告进行事件定性、逻辑拆解和影响推演。

## 功能特性

- **事件定性**：自动识别利好/利空/中性，含置信度评分
- **逻辑拆解**：从直接影响、间接传导、资金面三维度分析
- **影响推演**：输出短期（1-3天）和中期（1-3月）影响预测
- **不确定性量化**：明确标注前提假设和潜在风险
- **RAG 检索增强**：基于金融知识库提升分析准确度
- **多数据源支持**：AkShare 为主，Tushare 降级备用
- **LLM 灵活切换**：支持 Kimi API 和本地 Qwen2.5-7B 模型
- **认知迭代**：根据验证结果自动优化思维模式与策略权重
- **数据可迁移**：统一数据目录、全量备份/恢复、JSON 导出/导入
- **Docker 支持**：一键容器化部署

## 快速开始

### 环境要求

- Python 3.11+
- （可选）GPU 用于本地模型推理

### 安装

```bash
# 克隆仓库
git clone <repository-url>
cd FinSage

# 创建虚拟环境
python3.11 -m venv .venv
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 配置

复制环境变量模板并填写：

```bash
cp .env.example .env
```

编辑 `.env` 文件：

```bash
# LLM 配置（二选一）
LLM_PROVIDER=kimi
KIMI_API_KEY=your_api_key_here

# 或本地模型
# LLM_PROVIDER=local
# LOCAL_MODEL_PATH=/path/to/Qwen2.5-7B

# 数据源（可选）
TUSHARE_TOKEN=your_tushare_token
```

### 使用

#### 分析单条事件

```bash
python main.py --text "某公司发布半年报，净利润同比增长50%"
```

#### 从文件读取

```bash
python main.py --file news.txt --stock 600519
```

#### 交互模式

```bash
python main.py --interactive
```

#### 健康检查

```bash
python main.py --health-check
```

#### 数据备份与恢复

```bash
# 创建全量备份（含 SQLite + ChromaDB + Embedding 缓存）
python main.py --backup

# 从备份恢复
python main.py --restore ./backups/finsage_backup_20240115_143022.zip

# 列出所有备份
python main.py --list-backups
```

#### 批量数据导出/导入

```bash
# 导出所有数据为 JSON
python main.py --export-all ./exports

# 导出分析历史
python main.py --export-history history.json

# 导出验证记录
python main.py --export-verifications verifications.json
```

## Docker 部署

```bash
# 构建并启动
docker-compose up -d

# 查看日志
docker-compose logs -f

# 执行分析
docker-compose exec finsage python main.py --text "某公司发布利好"

# 交互模式
docker-compose exec finsage python main.py --interactive
```

数据持久化：Docker 会自动挂载 `./data`（SQLite）、`./chroma_db`（向量库）和 `./backups`（备份）到宿主机。

## 项目结构

```
FinSage/
├── core/                # 核心业务逻辑
│   ├── agent.py         # Agent 主循环与工具路由
│   ├── analyzer.py      # 事件分析核心算法
│   ├── rag_pipeline.py  # RAG 检索增强流程
│   ├── llm_provider.py  # LLM 抽象接口
│   ├── cognitive_iterator.py  # 认知迭代引擎
│   ├── conflict_resolver.py   # 冲突消解器
│   ├── dynamic_analyzer.py    # 动态分析策略
│   └── verification.py        # 验证闭环
├── data/                # 数据接入与处理
│   ├── collector.py     # 多源数据采集器（AkShare/Tushare）
│   ├── collector_cache.py     # 数据缓存
│   ├── loader.py        # 文档加载与解析（PDF/TXT/MD/视频）
│   ├── cleaner.py       # 数据清洗与标准化
│   ├── result_store.py  # 分析结果持久化
│   └── video_processor.py     # 视频处理（ASR + 关键帧）
├── knowledge/           # 知识库管理
│   ├── embedder.py      # Embedding 向量化
│   ├── embedder_cache.py      # Embedding 磁盘缓存
│   ├── embedder_service.py    # Embedding 服务化队列
│   ├── vector_store.py  # ChromaDB 接口封装
│   ├── indexer.py       # 文档分块与索引构建
│   ├── resource_classifier.py # 资源分类器
│   └── thinking_models.py     # 思维模式存储
├── utils/               # 工具函数
│   ├── logger.py        # 日志配置
│   ├── validators.py    # 输入验证
│   ├── metrics.py       # 指标统计
│   └── backup.py        # 数据备份管理
├── config/              # 配置文件
│   ├── settings.yaml    # 主配置文件
│   └── prompts/         # Prompt 模板库
├── scripts/             # 实用脚本
│   └── migrate_data.py  # 旧数据迁移
├── docs/                # 文档
│   ├── migration.md     # 迁移与部署指南
│   └── adr/             # 架构决策记录
├── tests/               # 单元测试（35+ 文件，覆盖率 80%+）
├── main.py              # CLI 主入口
├── Dockerfile           # Docker 镜像
├── docker-compose.yml   # Docker Compose 配置
├── requirements.txt     # 依赖清单
└── .env.example         # 环境变量模板
```

## 输出格式示例

```markdown
【事件定性】
某公司发布半年报，净利润同比增长50%，业绩超预期

【利好/利空判断】
利好（置信度 85%）

【逻辑拆解】
1. 直接影响：直接提升公司盈利能力，增强投资者信心
2. 间接传导：带动同行业公司估值修复，吸引机构关注
3. 资金面/情绪面：短期资金可能流入该板块，推动股价上涨

【影响推演】
- 短期（1-3天）：股价大概率高开，关注成交量变化
- 中期（1-3月）：若业绩持续性得到验证，有望开启趋势行情
- 关联板块：半导体、消费电子

【不确定性说明】
- 前提假设：
  • 业绩增长来源于主营业务而非一次性收益
  • 市场环境整体稳定
- 关注风险：
  • 后续季度业绩能否持续高增长
  • 宏观经济政策变化
```

> ⚠️ **免责声明**：本分析仅供参考，不构成投资建议。投资有风险，入市需谨慎。

## 测试

```bash
# 运行全部测试
pytest

# 运行指定模块
pytest tests/test_validators.py -v

# 生成覆盖率报告
pytest --cov=core --cov=data --cov=knowledge --cov=utils --cov-report=html
```

## 代码规范

```bash
# 格式化代码
black .

# 排序 import
isort .

# 静态检查
flake8
```

## 开发里程碑

| 里程碑 | 内容 | 状态 |
|:---|:---|:---:|
| M1 | 基础框架搭建 | ✅ |
| M2 | 数据接入完成 | ✅ |
| M3 | RAG 知识库上线 | ✅ |
| M4 | Agent 核心功能 | ✅ |
| M5 | 优化与发布 | ✅ |
| M6 | 数据可迁移 + Docker 支持 | ✅ |

## 技术栈

| 类别 | 方案 |
|:---|:---|
| 编程语言 | Python 3.11 |
| RAG 框架 | 自研 + ChromaDB |
| 向量数据库 | ChromaDB |
| Embedding | BGE-large-zh / sentence-transformers |
| LLM | Kimi API / Qwen2.5-7B（本地） |
| 数据源 | AkShare / Tushare |

## 许可证

MIT License
