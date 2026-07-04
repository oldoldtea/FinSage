# FinSage 优化清单

> 基于五项目对比分析（TradingAgents / ai-hedge-fund / TradingAgents-CN / aiagents-stock / FinRL）
> 结合 FinSage 当前架构现状，逐层梳理优化项
> 生成日期：2026-06-03

---

## 当前架构速览

```
用户输入 (CLI) → Agent层 → 分析引擎(10 Steps) → 基础设施 → 验证迭代闭环
                                                    ↓
                                              SQLite/ChromaDB
```

**核心优势**：事件驱动RAG、时间对齐数据、认知迭代闭环、冲突永不覆盖、行业影响评级
**核心差距**：无多Agent协作、无多空辩论、数据源脆弱、LLM单一、缺乏A股特色功能

---

## 第一层：数据层优化（data/）

### 1.1 数据源管理重构 ⭐⭐⭐⭐⭐
**现状**：`collector.py` 只有 AkShare + Tushare 两级，无自动降级，公告接口已坏
**目标**：三级降级 + 统一接口 + 反爬虫

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 创建 `DataSourceManager` 统一调度器 | P0 | 2d | TradingAgents-CN |
| 实现 MongoDB → Tushare → AKShare → BaoStock 自动降级 | P0 | 2d | TradingAgents-CN |
| 接入东方财富直接API（绕过AKShare headers限制） | P0 | 1d | TradingAgents-CN |
| 使用 `curl_cffi` 模拟Chrome TLS指纹反爬虫 | P0 | 1d | TradingAgents-CN |
| 接入 pywencai（问财）自然语言选股 | P1 | 2d | aiagents-stock |
| 接入 StockAPI 龙虎榜数据 | P1 | 1d | aiagents-stock |
| 数据源健康检查与自动切换监控 | P1 | 1d | TradingAgents-CN |
| 数据质量评分机制（完整性/时效性/准确性） | P2 | 2d | - |

**文件变更**：
- 新增 `data/source_manager.py`
- 新增 `data/sources/akshare_source.py`, `tushare_source.py`, `baostock_source.py`, `eastmoney_source.py`, `wencai_source.py`
- 修改 `data/collector.py` → 委托给 SourceManager

---

### 1.2 实时数据增强升级 ⭐⭐⭐⭐
**现状**：`realtime_enricher.py` 有行情+K线+技术指标+新闻+公告，但新闻匹配粗糙、公告不可用
**目标**：精准新闻匹配 + 资金流向 + 市场情绪

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 新闻按个股精准匹配（非全市场接口） | P0 | 1d | aiagents-stock |
| 接入20日主力资金流向数据 | P1 | 1d | aiagents-stock |
| 接入北向资金流向（沪深港通） | P1 | 1d | aiagents-stock |
| 接入市场情绪指标（ARBR、涨跌停统计） | P1 | 1d | aiagents-stock |
| 接入限售解禁/大股东减持数据 | P1 | 1d | aiagents-stock |
| 接入融资融券数据 | P2 | 1d | - |

**文件变更**：
- 修改 `core/realtime_enricher.py` 增加资金流向、市场情绪模块
- 新增 `data/fund_flow_akshare.py`
- 新增 `data/market_sentiment_data.py`
- 新增 `data/risk_data_fetcher.py`

---

### 1.3 缓存层升级 ⭐⭐⭐
**现状**：仅 SQLite 缓存（llm_cache.db, result_cache.db, collector_cache.py）
**目标**：多级缓存 + Redis支持

| 子任务 | 优先级 | 工作量 |
|--------|--------|--------|
| 实现三级缓存：内存 → Redis → SQLite | P1 | 2d |
| 缓存TTL策略差异化（行情5min / 新闻30min / 基本面1d） | P1 | 1d |
| 缓存预热机制（开盘前预加载热门股） | P2 | 1d |

**文件变更**：
- 新增 `utils/cache_manager.py`
- 修改 `core/llm_provider.py` LLMCache
- 修改 `data/collector_cache.py`

---

## 第二层：核心分析引擎优化（core/）

### 2.1 多空辩论机制引入 ⭐⭐⭐⭐⭐
**现状**：`conflict_resolver.py` 是**事后**冲突消解（新结论 vs 旧结论）
**目标**：**事前**多空辩论（Bull Analyst vs Bear Analyst）

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 创建 `BullAnalyst` 角色（基于事件构建看涨论据） | P0 | 2d | TradingAgents |
| 创建 `BearAnalyst` 角色（基于事件构建看跌论据） | P0 | 2d | TradingAgents |
| 实现 `DebateState` 状态机（TypedDict追踪对话历史） | P0 | 1d | TradingAgents |
| 实现多轮辩论循环（强制攻防：必须逐一反驳对方论点） | P0 | 2d | TradingAgents |
| 辩论结果整合到 `analyzer.py` Step 6 之后 | P0 | 1d | - |
| 辩论Prompt设计（禁止和稀泥，必须数据驱动） | P1 | 1d | TradingAgents |

**辩论流程设计**：
```
Step 6 并行分析完成后
    ↓
Bull Analyst 发言（基于定性+影响+技术+行业数据构建论据）
    ↓
Bear Analyst 反驳（攻击Bull每个核心论点的薄弱环节）
    ↓
Bull 再反驳（逐一回应Bear的攻击）
    ↓
...（ configurable 轮数，默认1轮=2次交换）
    ↓
Research Manager 综合（输出投资计划：强烈买入/买入/持有/卖出/强烈卖出）
```

**文件变更**：
- 新增 `core/agents/bull_analyst.py`
- 新增 `core/agents/bear_analyst.py`
- 新增 `core/agents/debate_manager.py`
- 新增 `core/agents/schemas.py`（信号标准化）
- 修改 `core/analyzer.py` 插入辩论步骤

---

### 2.2 信号标准化 ⭐⭐⭐⭐⭐
**现状**：各模块输出格式不统一（classify返回dict, predict返回dict, technical返回dict，结构各异）
**目标**：全系统统一信号格式

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 定义 `SignalOutput` Pydantic模型（signal/confidence/reasoning/target_price/stop_loss） | P0 | 0.5d | ai-hedge-fund |
| 重构 `_classify_event()` 输出 SignalOutput | P0 | 1d | - |
| 重构 `_predict_impact()` 输出 SignalOutput | P0 | 1d | - |
| 重构 `TechnicalAnalyzer.analyze()` 输出 SignalOutput | P0 | 1d | - |
| 重构 `IndustryImpactAssessor.assess()` 输出 SignalOutput | P0 | 1d | - |
| 统一 `format_output()` 渲染逻辑 | P0 | 1d | - |

**SignalOutput 设计**：
```python
class SignalOutput(BaseModel):
    signal: Literal["strong_bullish", "bullish", "neutral", "bearish", "strong_bearish"]
    confidence: int = Field(ge=0, le=100)
    reasoning: str = Field(max_length=500)
    target_price: Optional[float] = None
    stop_loss: Optional[float] = None
    time_horizon: Literal["short", "medium", "long"] = "short"
    source: str = ""  # 来源模块名
```

**文件变更**：
- 新增 `core/agents/schemas.py`
- 修改 `core/analyzer.py` 所有分析步骤
- 修改 `core/technical_analyzer.py`
- 修改 `core/industry_impact.py`

---

### 2.3 投资人角色量化 ⭐⭐⭐⭐
**现状**：分析缺乏投资哲学框架，纯LLM推理无量化约束
**目标**：引入价值投资/成长投资/动量投资等角色量化评分

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 创建 `ValueInvestorAgent`（ROE>15%, D/E<0.5, 安全边际>30%） | P1 | 2d | ai-hedge-fund |
| 创建 `GrowthInvestorAgent`（营收CAGR, PEG<1, R&D强度） | P1 | 2d | ai-hedge-fund |
| 创建 `MomentumInvestorAgent`（价格动量, 成交量确认） | P1 | 2d | ai-hedge-fund |
| 创建 `RiskAverseAgent`（尾部风险, 最大回撤, 波动率） | P1 | 2d | ai-hedge-fund |
| 角色评分聚合到最终信号（加权平均） | P1 | 1d | ai-hedge-fund |

**文件变更**：
- 新增 `core/agents/value_investor.py`
- 新增 `core/agents/growth_investor.py`
- 新增 `core/agents/momentum_investor.py`
- 新增 `core/agents/risk_averse.py`
- 新增 `core/agents/portfolio_manager.py`（信号聚合）
- 修改 `core/analyzer.py` 在Step 6并行调用角色Agent

---

### 2.4 技术分析五策略集成 ⭐⭐⭐⭐
**现状**：`technical_analyzer.py` 只有MA/RSI/MACD/布林带/支撑阻力，单一视角
**目标**：五策略集成加权

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 创建 `TrendFollowingStrategy`（EMA8/21/55, ADX） | P1 | 1d | ai-hedge-fund |
| 创建 `MeanReversionStrategy`（Z-score, 布林带, RSI14/28） | P1 | 1d | ai-hedge-fund |
| 创建 `MomentumStrategy`（1m/3m/6m收益, 成交量确认） | P1 | 1d | ai-hedge-fund |
| 创建 `VolatilityStrategy`（历史波动率, ATR比率, 波动率制度） | P1 | 1d | ai-hedge-fund |
| 创建 `StatArbStrategy`（Hurst指数, 偏度, 峰度） | P2 | 1d | ai-hedge-fund |
| 实现加权聚合（默认权重：趋势0.25/均值回归0.20/动量0.25/波动率0.15/统计套利0.15） | P1 | 1d | - |

**文件变更**：
- 新增 `core/strategies/trend_following.py`
- 新增 `core/strategies/mean_reversion.py`
- 新增 `core/strategies/momentum.py`
- 新增 `core/strategies/volatility.py`
- 新增 `core/strategies/stat_arb.py`
- 新增 `core/strategies/ensemble.py`
- 修改 `core/technical_analyzer.py` 委托给策略集成

---

### 2.5 延迟反思模式 ⭐⭐⭐⭐
**现状**：`cognitive_iterator.py` 有验证闭环，但验证是即时触发（人工verify后立即迭代）
**目标**：延迟到"下次同股票运行时"获取真实收益再反思

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 修改 `VerificationStore` 增加 `pending` 状态（分析后不立即验证） | P1 | 1d | TradingAgents |
| 在 `agent.py/analyze_event()` 开头检查同股票历史pending记录 | P1 | 1d | TradingAgents |
| 获取实际收益数据（AkShare历史行情） | P1 | 1d | - |
| 生成反思教训（LLM对比预测vs实际） | P1 | 1d | TradingAgents |
| 将反思注入 `ThinkingModelStore` 和后续分析prompt | P1 | 1d | TradingAgents |
| 自动benchmark对比（vs沪深300/中证500） | P2 | 1d | TradingAgents |

**延迟反思流程**：
```
Day 0: 分析股票600183 → 记录预测（看涨，目标价X）→ 标记 pending
Day N: 再次分析600183 → 获取Day 0~Day N实际收益 → 对比预测 → 生成反思
       → 更新思维模式confidence → 注入本次分析prompt
```

**文件变更**：
- 修改 `core/verification.py` 增加 pending 状态管理
- 修改 `core/cognitive_iterator.py` 延迟反思逻辑
- 修改 `core/agent.py` 分析前检查pending记录
- 新增 `core/reflection.py`

---

### 2.6 事件时间提取增强（已完成✅）
**现状**：已增强支持URL日期、事件名+年份、上下文组合
**状态**：已完成，见 `core/event_time_extractor.py`

---

## 第三层：A股特色功能（新增模块）

### 3.1 龙虎榜分析模块 ⭐⭐⭐
**现状**：无
**目标**：追踪游资行为、预测次日上涨概率

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 接入 StockAPI 获取龙虎榜数据 | P1 | 1d | aiagents-stock |
| 创建 `HotMoneyAnalyzer`（游资行为识别） | P1 | 1d | aiagents-stock |
| 创建 `PotentialAnalyzer`（次日上涨概率预测） | P1 | 1d | aiagents-stock |
| 创建 `ThemeTracker`（题材追踪与轮动） | P1 | 1d | aiagents-stock |
| 创建 `RiskExpert`（高风险股识别） | P1 | 1d | aiagents-stock |
| 创建 `ChiefStrategist`（综合推荐列表） | P1 | 1d | aiagents-stock |
| AI评分排序（多维度打分） | P1 | 1d | aiagents-stock |

**文件变更**：
- 新增 `core/longhubang/` 目录
- 新增 `core/longhubang/engine.py`, `scoring.py`, `agents.py`

---

### 3.2 板块轮动预警 ⭐⭐⭐
**现状**：`industry_impact.py` 是静态评估，非动态轮动预测
**目标**：三维预测（板块多空/板块轮动/板块热度）

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 创建 `MacroStrategist`（宏观政策影响） | P1 | 1d | aiagents-stock |
| 创建 `SectorDiagnostician`（板块趋势估值） | P1 | 1d | aiagents-stock |
| 创建 `FundFlowAnalyst`（资金流向分析） | P1 | 1d | aiagents-stock |
| 创建 `SentimentDecoder`（市场情绪量化） | P1 | 1d | aiagents-stock |
| 三维预测输出（多空+轮动+热度） | P1 | 1d | aiagents-stock |
| 板块轮动信号与事件分析联动 | P2 | 1d | - |

**文件变更**：
- 新增 `core/sector_rotation/` 目录
- 新增 `core/sector_rotation/engine.py`, `agents.py`, `data.py`

---

### 3.3 实时监测与通知 ⭐⭐⭐
**现状**：无
**目标**：价格触发监测 + 多通道通知

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 创建 `MonitorService`（价格阈值监测，30-300秒间隔） | P1 | 2d | aiagents-stock |
| 钉钉Webhook通知 | P1 | 0.5d | aiagents-stock |
| 飞书Webhook通知 | P1 | 0.5d | aiagents-stock |
| 邮件SMTP通知 | P1 | 0.5d | aiagents-stock |
| 通知去重（60分钟窗口） | P1 | 0.5d | aiagents-stock |
| MiniQMT预留接口（自动下单框架） | P2 | 1d | aiagents-stock |

**文件变更**：
- 新增 `core/monitor/service.py`
- 新增 `core/monitor/notification.py`
- 新增 `core/monitor/miniqmt_interface.py`

---

## 第四层：基础设施优化

### 4.1 LLM Provider 多模型支持 ⭐⭐⭐⭐
**现状**：仅 Kimi API + 本地模型（本地为占位符）
**目标**：10+提供商 + 能力感知 + 自动路由

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 创建 `LLMClientFactory`（工厂模式创建客户端） | P0 | 1d | TradingAgents |
| 支持 DeepSeek API | P0 | 0.5d | TradingAgents-CN |
| 支持 OpenAI / Azure OpenAI | P1 | 0.5d | TradingAgents |
| 支持 Anthropic Claude | P1 | 0.5d | TradingAgents |
| 支持 通义千问 / 智谱GLM | P1 | 0.5d | TradingAgents-CN |
| 实现能力感知表（json_schema/tool_calling/response_schema） | P1 | 1d | TradingAgents |
| 结构化输出失败降级到free-text | P1 | 0.5d | TradingAgents |
| 多模型路由（快速模型+深度模型可不同厂家） | P1 | 1d | TradingAgents-CN |
| Token用量统计与成本控制 | P2 | 1d | - |

**文件变更**：
- 新增 `core/llm_clients/` 目录
- 新增 `core/llm_clients/factory.py`, `base_client.py`, `capabilities.py`
- 新增 `core/llm_clients/openai_client.py`, `anthropic_client.py`, `deepseek_client.py`
- 修改 `core/llm_provider.py` → 委托给新架构

---

### 4.2 检查点恢复 ⭐⭐⭐
**现状**：长分析中断后需重新开始
**目标**：断点续分析

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 创建 `AnalysisCheckpoint`（保存分析状态到SQLite） | P1 | 1d | TradingAgents |
| 在 analyzer.py 每个Step后保存检查点 | P1 | 1d | TradingAgents |
| 分析开始时检查是否存在未完成检查点 | P1 | 0.5d | TradingAgents |
| 从最后成功Step恢复 | P1 | 0.5d | TradingAgents |
| 成功后自动清理检查点 | P1 | 0.5d | TradingAgents |

**文件变更**：
- 新增 `core/checkpoint.py`
- 修改 `core/analyzer.py` 插入检查点保存/恢复

---

### 4.3 反幻觉设计 ⭐⭐⭐
**现状**：无显式反幻觉措施
**目标**：数据 grounding + 身份验证

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| 创建 `InstrumentVerifier`（验证股票代码→公司名称匹配） | P1 | 1d | TradingAgents |
| 创建 `MarketSnapshot`（验证价格数据 grounding） | P1 | 1d | TradingAgents |
| 在prompt中强制要求"所有价格声明必须基于提供的数据" | P1 | 0.5d | TradingAgents |
| LLM输出中的价格/数值与数据源交叉验证 | P2 | 1d | TradingAgents |

**文件变更**：
- 新增 `core/grounding.py`
- 修改 `core/analyzer.py` 各步骤增加grounding验证

---

## 第五层：服务层与部署

### 5.1 API服务层 ⭐⭐⭐
**现状**：仅CLI，无API/Web服务
**目标**：FastAPI REST API + WebSocket

| 子任务 | 优先级 | 工作量 |
|--------|--------|--------|
| 创建 FastAPI 应用（`api/main.py`） | P1 | 1d |
| /analyze 接口（同步分析） | P1 | 0.5d |
| /analyze/async 接口（异步分析+回调） | P1 | 1d |
| /batch 接口（批量分析） | P1 | 0.5d |
| /verify 接口（验证提交） | P1 | 0.5d |
| /history 接口（历史查询） | P1 | 0.5d |
| WebSocket 实时进度推送 | P2 | 1d |
| JWT认证 + 角色权限 | P2 | 1d |

**文件变更**：
- 新增 `api/` 目录
- 新增 `api/main.py`, `api/routers/`, `api/models.py`

---

### 5.2 部署优化 ⭐⭐
**现状**：有Dockerfile但无编排
**目标**：Docker Compose + 多架构

| 子任务 | 优先级 | 工作量 | 参考项目 |
|--------|--------|--------|---------|
| Docker Compose编排（app + ChromaDB + Redis + MongoDB） | P2 | 1d | TradingAgents-CN |
| ARM64支持（Apple Silicon/AWS Graviton） | P2 | 0.5d | TradingAgents-CN |
| 中文字体支持（fonts-noto-cjk） | P2 | 0.5d | TradingAgents-CN |
| GitHub Actions CI/CD | P2 | 1d | - |

**文件变更**：
- 修改 `docker-compose.yml`
- 修改 `Dockerfile`
- 新增 `.github/workflows/ci.yml`

---

## 第六层：测试与质量

### 6.1 测试覆盖提升 ⭐⭐⭐
**现状**：有单元测试但覆盖度未知
**目标**：核心模块全覆盖

| 子任务 | 优先级 | 工作量 |
|--------|--------|--------|
| `test_event_time_extractor.py` 补充URL/事件名测试 | P0 | 0.5d |
| `test_analyzer.py` 补充端到端集成测试 | P1 | 2d |
| `test_data_source_manager.py` 降级逻辑测试 | P1 | 1d |
| `test_debate.py` 多空辩论测试 | P1 | 1d |
| Mock LLM响应（避免测试调用真实API） | P1 | 1d |
| 性能测试（批量分析并发） | P2 | 1d |

---

## 优化清单总表

### 按优先级排序

| 序号 | 优化项 | 优先级 | 工作量 | 参考项目 | 影响模块 |
|------|--------|--------|--------|---------|---------|
| 1 | DataSourceManager + 三级降级 | P0 | 4d | TradingAgents-CN | data/ |
| 2 | 反爬虫（curl_cffi） | P0 | 1d | TradingAgents-CN | data/ |
| 3 | 多空辩论机制（Bull/Bear） | P0 | 7d | TradingAgents | core/ |
| 4 | 信号标准化（SignalOutput） | P0 | 4d | ai-hedge-fund | core/ |
| 5 | LLM多模型支持（工厂+能力感知） | P0 | 4d | TradingAgents | core/llm/ |
| 6 | 精准新闻匹配+资金流向 | P1 | 2d | aiagents-stock | core/data/ |
| 7 | 投资人角色量化 | P1 | 8d | ai-hedge-fund | core/agents/ |
| 8 | 技术分析五策略集成 | P1 | 5d | ai-hedge-fund | core/strategies/ |
| 9 | 延迟反思模式 | P1 | 5d | TradingAgents | core/ |
| 10 | 检查点恢复 | P1 | 3d | TradingAgents | core/ |
| 11 | 反幻觉设计 | P1 | 3d | TradingAgents | core/ |
| 12 | 缓存层升级（Redis） | P1 | 3d | - | utils/ |
| 13 | 龙虎榜分析 | P1 | 6d | aiagents-stock | core/longhubang/ |
| 14 | 板块轮动预警 | P1 | 5d | aiagents-stock | core/sector_rotation/ |
| 15 | 实时监测通知 | P1 | 4d | aiagents-stock | core/monitor/ |
| 16 | pywencai问财集成 | P1 | 2d | aiagents-stock | data/ |
| 17 | FastAPI服务层 | P1 | 4d | - | api/ |
| 18 | Docker Compose编排 | P2 | 2d | TradingAgents-CN | deploy/ |
| 19 | 测试覆盖提升 | P2 | 5d | - | tests/ |
| 20 | 数据质量评分 | P2 | 2d | - | data/ |

### 按模块分组

| 模块 | 优化项数 | 总工作量 | 核心优化 |
|------|---------|---------|---------|
| data/ | 5项 | 10d | 数据源降级、反爬虫、问财 |
| core/agents/ | 3项 | 15d | 多空辩论、投资人角色 |
| core/strategies/ | 1项 | 5d | 技术五策略 |
| core/llm/ | 1项 | 4d | 多模型支持 |
| core/ | 4项 | 16d | 延迟反思、检查点、反幻觉、信号标准化 |
| core/longhubang/ | 1项 | 6d | 龙虎榜 |
| core/sector_rotation/ | 1项 | 5d | 板块轮动 |
| core/monitor/ | 1项 | 4d | 实时监测 |
| api/ | 1项 | 4d | REST API |
| utils/ | 1项 | 3d | 缓存升级 |
| tests/ | 1项 | 5d | 测试覆盖 |
| deploy/ | 1项 | 2d | Docker编排 |

**总计：20项优化，约79人天工作量**

---

## 实施建议

### 第一阶段（2周）：基础设施 + 核心机制
- DataSourceManager + 三级降级
- 反爬虫
- 信号标准化
- LLM多模型支持
- 精准新闻匹配

### 第二阶段（3周）：分析引擎增强
- 多空辩论机制
- 投资人角色量化
- 技术分析五策略
- 延迟反思模式

### 第三阶段（3周）：A股特色功能
- 龙虎榜分析
- 板块轮动预警
- 实时监测通知
- 问财集成

### 第四阶段（2周）：服务化 + 部署
- FastAPI服务层
- 检查点恢复
- Docker Compose
- 测试覆盖

---

*清单完成。如需针对某个具体优化项展开详细实施方案，请告知。*
