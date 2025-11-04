# OpenAI 兼容的 Qwen3 向量化服务

## 本地运行
```bash
# 1. 创建虚拟环境（避免默认缓存路径权限问题）
UV_CACHE_DIR=./.uv_cache uv venv .venv

# 2. 激活虚拟环境
source .venv/bin/activate

# 3. 安装依赖
uv pip install -r requirements.txt

# 4. 启动服务
uv run uvicorn main:app --host 0.0.0.0 --port 8000
```
首次启动会自动将模型同步到 `models/Qwen3-Embedding-0.6B` 目录，后续运行将直接复用本地缓存。

## Docker 部署方案

### 1. 构建镜像
```bash
docker build -t qwen-embedding-service .
```
- 基础镜像采用 `python:3.13-slim`，已包含运行服务所需依赖。
- `Dockerfile` 会将 Hugging Face 缓存目录设置为 `/models/cache`，便于后续挂载。

### 2. 准备本地模型缓存路径
```bash
mkdir -p /path/to/qwen-models
```
- 如果已经下载过模型，可以直接把 `Qwen3-Embedding-0.6B` 目录放到该路径下复用。
- 若目录为空，服务第一次启动时会自动下载权重并写入。

### 3. 启动容器
```bash
docker run --rm \
  -p 8000:8000 \
  --cpus="2.0" \
  --memory="8g" \
  --memory-reservation="4g" \
  -v /path/to/qwen-models:/app/models \
  -e HF_HOME=/app/models/cache \
  qwen-embedding-service
```
- 端口映射把容器内的 `8000` 暴露到宿主机。
- 通过 `-v` 挂载本地模型目录到容器的 `/app/models`，确保模型下载与缓存可持久化。
- `HF_HOME` 指向当前挂载目录下的缓存位置，避免重复下载。
- `--cpus` 与 `--memory` / `--memory-reservation` 用于限制容器资源占用，可根据实际情况调整。

### 4. 运行健康检查
```bash
curl -X POST http://127.0.0.1:8000/v1/embeddings \
     -H "Content-Type: application/json" \
     -d '{"input": ["健康检查"], "model": "Qwen/Qwen3-Embedding-0.6B"}'
```
- 返回应包含 `object: "list"` 以及一条 1024 维向量，表示服务可用。

### 5. 生产环境建议
- 如需自定义日志或超时时间，可在 `docker run` 时追加 `--env LOG_LEVEL=info` 等环境变量，并在代码中读取。
- 建议使用反向代理（如 Nginx）或编排工具（如 Docker Compose、Kubernetes）管理多个实例与负载均衡。
- 定期清理 `/path/to/qwen-models/cache` 以控制磁盘占用。

## API 示例
```bash
curl -X POST http://127.0.0.1:8000/v1/embeddings \
     -H "Content-Type: application/json" \
     -d '{"input": ["第一条","第二条"], "model": "Qwen/Qwen3-Embedding-0.6B"}'
```
返回体与 OpenAI Embeddings 接口兼容，可直接集成至现有客户端。
