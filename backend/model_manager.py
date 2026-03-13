"""
模型管理模块
负责从HuggingFace下载模型、列出本地模型、删除模型等操作
"""

import os
import shutil
import threading
from typing import Optional, Callable
from huggingface_hub import snapshot_download, HfApi
from transformers import AutoModelForCausalLM, AutoTokenizer
from backend.config import MODELS_DIR

# 下载进度跟踪
download_progress: dict = {}


def list_local_models() -> list[dict]:
    """
    列出本地已下载的所有模型
    返回模型名称和大小信息的列表
    """
    models = []
    if not os.path.exists(MODELS_DIR):
        return models
    for name in os.listdir(MODELS_DIR):
        model_path = os.path.join(MODELS_DIR, name)
        if os.path.isdir(model_path):
            size = sum(
                os.path.getsize(os.path.join(dp, f))
                for dp, _, filenames in os.walk(model_path)
                for f in filenames
            )
            models.append({
                "name": name,
                "path": model_path,
                "size_mb": round(size / (1024 * 1024), 2),
            })
    return models


def search_huggingface_models(query: str, limit: int = 20) -> list[dict]:
    """
    在HuggingFace Hub上搜索模型
    Args:
        query: 搜索关键词
        limit: 返回结果数量上限
    Returns:
        模型信息列表
    """
    api = HfApi()
    models = api.list_models(search=query, limit=limit, sort="downloads", direction=-1)
    return [
        {
            "id": m.id,
            "downloads": m.downloads,
            "likes": m.likes,
            "pipeline_tag": m.pipeline_tag,
        }
        for m in models
    ]


def download_model(
    model_id: str,
    progress_callback: Optional[Callable] = None,
) -> str:
    """
    从HuggingFace Hub下载模型到本地
    Args:
        model_id: HuggingFace模型ID，如 'meta-llama/Llama-2-7b'
        progress_callback: 进度回调函数
    Returns:
        本地模型存储路径
    """
    local_name = model_id.replace("/", "_")
    local_path = os.path.join(MODELS_DIR, local_name)
    task_id = model_id

    download_progress[task_id] = {"status": "downloading", "progress": 0}

    def _download():
        try:
            snapshot_download(
                repo_id=model_id,
                local_dir=local_path,
                local_dir_use_symlinks=False,
            )
            download_progress[task_id] = {"status": "completed", "progress": 100}
            if progress_callback:
                progress_callback(task_id, "completed", 100)
        except Exception as e:
            download_progress[task_id] = {"status": "error", "error": str(e)}
            if progress_callback:
                progress_callback(task_id, "error", 0)

    thread = threading.Thread(target=_download, daemon=True)
    thread.start()
    return task_id


def delete_model(model_name: str) -> bool:
    """
    删除本地已下载的模型
    Args:
        model_name: 本地模型名称
    Returns:
        是否删除成功
    """
    model_path = os.path.join(MODELS_DIR, model_name)
    if os.path.exists(model_path):
        shutil.rmtree(model_path)
        return True
    return False


def load_model_and_tokenizer(model_path: str, load_in_4bit: bool = False):
    """
    加载模型和分词器
    Args:
        model_path: 模型本地路径
        load_in_4bit: 是否使用4bit量化加载（用于QLoRA）
    Returns:
        (model, tokenizer) 元组
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs = {"trust_remote_code": True, "device_map": "auto"}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        import torch
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(model_path, **load_kwargs)
    return model, tokenizer

