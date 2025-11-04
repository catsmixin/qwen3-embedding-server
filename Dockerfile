FROM python:3.13-slim

# 环境变量设定：避免生成 .pyc 文件、启用无缓冲输出，并指定 Hugging Face 缓存路径
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/models/cache \
    HUGGINGFACE_HUB_CACHE=/models/cache

# 复制项目文件到容器前先安装依赖所需的系统组件
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 预先复制依赖声明，利用 Docker 层缓存
COPY requirements.txt .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# 拷贝项目代码
COPY . .

# 服务默认监听 8000 端口
EXPOSE 8000

# 启动 FastAPI 服务
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
