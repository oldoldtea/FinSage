# FinSage 数据迁移与部署指南

## 数据目录结构

从 v1.1 开始，所有持久化数据默认存放在项目根目录的 `./data/` 下：

```
FinSage/
├── data/                          # 数据根目录（可通过 FINSAGE_DATA_DIR 调整）
│   ├── results.db                 # 分析结果
│   ├── verification.db            # 验证记录
│   ├── iteration_log.db           # 认知迭代日志
│   ├── strategy_evolution.db      # 策略进化记录
│   ├── conclusions.db             # 冲突消解结论
│   ├── data_cache.db              # 数据采集缓存
│   ├── llm_cache.db               # LLM 响应缓存
│   ├── result_cache.db            # 分析结果缓存
│   └── embeddings/                # Embedding 磁盘缓存
│       └── {model_name}/
│           ├── index.json
│           └── *.npy
├── chroma_db/                     # ChromaDB 向量库
│   └── chroma.sqlite3
├── backups/                       # 自动备份存放目录
└── ...
```

## 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `FINSAGE_DATA_DIR` | `./data` | 数据根目录 |
| `CHROMA_DB_PATH` | `./chroma_db` | 向量库路径 |
| `KEYFRAMES_DIR` | `./keyframes` | 视频关键帧目录 |
| `TEMP_DIR` | `./temp` | 临时文件目录 |

## 迁移到新机器

### 方式一：手动复制

```bash
# 1. 在新机器克隆代码并安装依赖
git clone <repo-url> && cd FinSage
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. 复制配置文件
cp .env.example .env
# 编辑 .env 填入 API Key

# 3. 从旧机器复制数据目录
rsync -av old_machine:~/FinSage/data/ ./data/
rsync -av old_machine:~/FinSage/chroma_db/ ./chroma_db/
```

### 方式二：备份/恢复 CLI

```bash
# 旧机器：创建备份
python main.py --backup finsage_backup.zip

# 新机器：恢复备份
python main.py --restore finsage_backup.zip
```

### 方式三：Docker 部署

```bash
# 1. 构建镜像
docker-compose build

# 2. 启动服务（数据自动挂载）
docker-compose up -d

# 3. 查看日志
docker-compose logs -f

# 4. 执行分析
docker-compose exec finsage python main.py --text "某公司发布利好"

# 5. 交互模式
docker-compose exec finsage python main.py --interactive
```

## 从旧版本迁移数据

如果之前版本的数据存放在 `~/.cache/finsage/`，运行迁移脚本：

```bash
python scripts/migrate_data.py
```

## 数据导出/导入

### 全量导出（JSON 格式）

```bash
python main.py --export-all ./exports
# 输出: results.json, verifications.json, iteration_logs.json, strategy_evolution.json, conclusions.json
```

### 全量导入

```bash
python main.py --import-all ./exports
```

### 备份打包（含 SQLite + ChromaDB + Embedding 缓存）

```bash
# 创建备份
python main.py --backup
# 输出: ./backups/finsage_backup_20250115_143022.zip

# 查看备份列表
python main.py --list-backups

# 恢复备份
python main.py --restore ./backups/finsage_backup_20250115_143022.zip
```

## 注意事项

1. **API Key 安全**：`.env` 文件包含敏感信息，请勿提交到版本控制
2. **数据备份**：建议定期执行 `--backup` 或使用 cron 定时备份
3. **ChromaDB 兼容性**：不同版本的 ChromaDB 可能不兼容，升级前请备份
4. **Embedding 缓存**：模型更换后建议清空 `data/embeddings/` 目录
