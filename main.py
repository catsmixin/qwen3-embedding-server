from pathlib import Path
from typing import List, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from fastapi import FastAPI, HTTPException
from huggingface_hub import snapshot_download
from pydantic import BaseModel, Field
from torch import Tensor
from transformers import AutoModel, AutoTokenizer

MODEL_REPO = "Qwen/Qwen3-Embedding-0.6B"
MODEL_DIR = Path(__file__).resolve().parent / "models" / "Qwen3-Embedding-0.6B"
MAX_LENGTH = 8192
MIN_DIMENSION = 32
MAX_DIMENSION = 1024

app = FastAPI(title="Qwen Embedding Service", version="0.1.0")

_tokenizer: AutoTokenizer | None = None
_model: AutoModel | None = None


class EmbeddingUsage(BaseModel):
    """向量计算的Token统计信息。"""

    prompt_tokens: int = Field(..., description="此次请求中的提示Token总量")
    total_tokens: int = Field(..., description="此次请求消耗的总Token数")


class EmbeddingItem(BaseModel):
    """与OpenAI Embedding对象格式一致的数据结构。"""

    object: str = Field("embedding", description="对象类型，固定为embedding")
    embedding: List[float] = Field(..., description="最终生成的向量")
    index: int = Field(..., description="向量在请求批次中的位置")


class EmbeddingResponse(BaseModel):
    """向量服务响应体，与OpenAI Embeddings接口兼容。"""

    object: str = Field("list", description="返回类型，OpenAI规范中的list")
    data: List[EmbeddingItem] = Field(..., description="包含所有向量结果的列表")
    model: str = Field(..., description="实际使用的模型名称")
    usage: EmbeddingUsage = Field(..., description="Token使用统计")


class EmbeddingRequest(BaseModel):
    """向量服务的请求体定义。"""

    model: str = Field(MODEL_REPO, description="希望使用的模型名称，仅支持Qwen3-Embedding-0.6B")
    input: Union[str, Sequence[str]] = Field(
        ..., description="单段文本字符串或字符串列表，用于计算向量"
    )
    encoding_format: str = Field(
        "float", description="输出向量格式，目前仅支持float"
    )
    dimensions: int | None = Field(
        None, description="可选的向量维度，范围为32到1024"
    )


def ensure_model_dir() -> Path:
    """确保模型已经下载到本地目录并返回模型路径。"""
    config_file = MODEL_DIR / "config.json"
    if config_file.exists():
        return MODEL_DIR
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=MODEL_REPO,
        local_dir=MODEL_DIR,
        allow_patterns=["*.json", "*.safetensors", "*.bin", "*.model", "*.txt", "*.py"],
    )
    return MODEL_DIR


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    """执行最后一个非填充标记的池化操作以获得句向量。"""
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths
    ]


def get_model_components() -> Tuple[AutoTokenizer, AutoModel]:
    """延迟加载分词器与模型，避免重复初始化。"""
    global _tokenizer, _model
    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model
    model_path = ensure_model_dir()
    _tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    _model = AutoModel.from_pretrained(model_path)
    _model.eval()
    return _tokenizer, _model


def normalize_input_texts(raw_input: Union[str, Sequence[str]]) -> List[str]:
    """将输入统一整理为非空的字符串列表。"""
    if isinstance(raw_input, str):
        texts = [raw_input]
    else:
        texts = list(raw_input)
    texts = [text for text in texts if isinstance(text, str) and text.strip()]
    if not texts:
        raise HTTPException(status_code=400, detail="输入文本不能为空")
    return texts


def validate_request(payload: EmbeddingRequest) -> None:
    """校验请求参数是否满足服务约束。"""
    if payload.model != MODEL_REPO:
        raise HTTPException(status_code=400, detail="仅支持模型 Qwen/Qwen3-Embedding-0.6B")
    if payload.encoding_format != "float":
        raise HTTPException(status_code=400, detail="当前仅支持返回float格式的向量")
    if payload.dimensions is not None:
        if not (MIN_DIMENSION <= payload.dimensions <= MAX_DIMENSION):
            raise HTTPException(
                status_code=400,
                detail=f"向量维度必须介于{MIN_DIMENSION}与{MAX_DIMENSION}之间",
            )


@app.post("/v1/embeddings", response_model=EmbeddingResponse)
def create_embeddings(payload: EmbeddingRequest) -> EmbeddingResponse:
    """计算输入文本的向量表示，并返回兼容OpenAI格式的响应。"""
    validate_request(payload)
    texts = normalize_input_texts(payload.input)
    tokenizer, model = get_model_components()

    encoded_inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )
    token_count = int(encoded_inputs["attention_mask"].sum().item())
    encoded_inputs = encoded_inputs.to(model.device)

    with torch.inference_mode():
        outputs = model(**encoded_inputs)
    embeddings = last_token_pool(outputs.last_hidden_state, encoded_inputs["attention_mask"])
    embeddings = F.normalize(embeddings, p=2, dim=1)

    if payload.dimensions is not None:
        embeddings = embeddings[:, : payload.dimensions]

    vectors = embeddings.cpu().tolist()
    data = [
        EmbeddingItem(embedding=vector, index=index)
        for index, vector in enumerate(vectors)
    ]
    usage = EmbeddingUsage(prompt_tokens=token_count, total_tokens=token_count)
    return EmbeddingResponse(data=data, model=MODEL_REPO, usage=usage)
