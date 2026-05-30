# FinSage A股事件分析 RAG Agent — Docker 镜像

FROM python:3.11-slim

LABEL maintainer="FinSage Team"
LABEL description="A股事件分析 RAG Agent"

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 设置工作目录
WORKDIR /app

# 复制依赖文件并安装
COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements.txt

# 复制项目代码
COPY . .

# 创建数据目录（会被 docker-compose 挂载覆盖）
RUN mkdir -p /app/data /app/chroma_db /app/backups

# 环境变量默认值
ENV PYTHONUNBUFFERED=1
ENV FINSAGE_DATA_DIR=/app/data
ENV CHROMA_DB_PATH=/app/chroma_db
ENV KEYFRAMES_DIR=/app/keyframes
ENV TEMP_DIR=/app/temp

# 健康检查
HEALTHCHECK --interval=60s --timeout=10s --start-period=30s --retries=3 \
    CMD python main.py --health-check || exit 1

# 默认入口
ENTRYPOINT ["python", "main.py"]
CMD ["--help"]
