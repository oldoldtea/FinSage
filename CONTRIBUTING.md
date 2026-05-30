# Contributing to FinSage

感谢您对 FinSage 项目的关注！我们欢迎所有形式的贡献，包括但不限于功能建议、Bug 报告、代码提交和文档改进。

## 开发环境搭建

### 前置要求

- Python 3.11+
- Git
- （可选）Docker & Docker Compose

### 本地开发步骤

```bash
# 1. 克隆仓库
git clone <repository-url>
cd FinSage

# 2. 创建虚拟环境
python3.11 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 3. 安装依赖
pip install -r requirements.txt

# 4. 配置环境变量
cp .env.example .env
# 编辑 .env，填入 KIMI_API_KEY 等必要配置

# 5. 运行测试
pytest

# 6. 运行健康检查
python main.py --health-check
```

## 代码规范

本项目使用以下工具保证代码质量，提交前请确保通过所有检查：

```bash
# 代码格式化
black .

# Import 排序
isort .

# 静态检查
flake8
mypy
```

配置已写入 `pyproject.toml`，无需额外配置。

## 提交信息规范

请遵循 [Conventional Commits](https://www.conventionalcommits.org/) 规范：

```
<type>(<scope>): <subject>

<body>

<footer>
```

**常用类型：**

| 类型 | 说明 |
|------|------|
| `feat` | 新功能 |
| `fix` | Bug 修复 |
| `docs` | 文档变更 |
| `style` | 代码格式调整（不影响功能） |
| `refactor` | 代码重构 |
| `perf` | 性能优化 |
| `test` | 测试相关 |
| `chore` | 构建/工具链变更 |

**示例：**

```
feat(core): 新增冲突消解策略权重动态调整

- 根据验证准确率自动调整 macro/technical/alternative 权重
- 新增 StrategyEvolutionStore 持久化策略变更历史
- 补充单元测试覆盖

Closes #123
```

## 分支策略

- `master` — 主分支，保持稳定可运行
- `feature/<name>` — 功能分支
- `fix/<name>` — 修复分支
- `docs/<name>` — 文档分支

## 测试要求

- 所有新功能必须附带单元测试
- 测试覆盖率不应低于当前水平（80%）
- 使用 `pytest` 运行测试：

```bash
# 运行全部测试
pytest

# 运行指定模块
pytest tests/test_analyzer.py -v

# 生成覆盖率报告
pytest --cov --cov-report=html
```

## Issue 和 PR 流程

1. **提交 Issue**：在创建 PR 前，建议先提交 Issue 描述问题或功能需求
2. **Fork & Branch**：从 `master` 切出功能分支
3. **开发 & 测试**：编写代码并通过全部测试
4. **提交 PR**：填写 PR 模板，关联相关 Issue
5. **Code Review**：等待维护者 Review，根据反馈修改
6. **合并**：Review 通过后由维护者合并

## 项目结构速览

```
FinSage/
├── core/           # 核心业务逻辑（Agent、分析器、RAG、LLM）
├── data/           # 数据接入与处理（采集、清洗、加载、存储）
├── knowledge/      # 知识库管理（Embedding、向量存储、索引）
├── utils/          # 工具函数（日志、指标、验证器、备份）
├── config/         # 配置文件和 Prompt 模板
├── tests/          # 单元测试
├── scripts/        # 实用脚本（数据迁移等）
├── docs/           # 文档
└── main.py         # CLI 主入口
```

## 获取帮助

- 查看 [README.md](README.md) 了解项目概览
- 查看 [docs/migration.md](docs/migration.md) 了解数据迁移和部署
- 提交 Issue 时请参考 Issue 模板填写必要信息

## 行为准则

参与本项目即表示您同意以专业和尊重的态度对待所有贡献者。禁止任何形式的骚扰、歧视或不当行为。
