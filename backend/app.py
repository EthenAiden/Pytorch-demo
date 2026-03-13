"""
FastAPI主入口
提供REST API和WebSocket接口，用于模型管理、数据集管理、微调训练控制
"""

import asyncio
import json
import os
from typing import Optional

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend import dataset_manager, finetune_engine, model_manager
from backend.config import FINETUNE_STRATEGIES

app = FastAPI(title="AI模型微调平台", version="1.0.0")

# WebSocket连接管理
ws_connections: list[WebSocket] = []


# ==================== 请求模型 ====================

class SearchRequest(BaseModel):
    """HuggingFace模型搜索请求"""
    query: str
    limit: int = 20


class DownloadRequest(BaseModel):
    """模型下载请求"""
    model_id: str


class FinetuneRequest(BaseModel):
    """微调任务启动请求"""
    model_name: str
    dataset_name: str
    strategy: str = "lora"
    output_name: Optional[str] = None
    lora_config: Optional[dict] = None
    training_args: Optional[dict] = None


class ConvertRequest(BaseModel):
    """数据集格式转换请求"""
    name: str
    instruction_col: str
    input_col: Optional[str] = None
    output_col: str


# ==================== 模型管理API ====================

@app.get("/api/models")
def get_models():
    """获取本地已下载的模型列表"""
    return {"models": model_manager.list_local_models()}


@app.post("/api/models/search")
def search_models(req: SearchRequest):
    """在HuggingFace Hub上搜索模型"""
    results = model_manager.search_huggingface_models(req.query, req.limit)
    return {"models": results}


@app.post("/api/models/download")
def download_model(req: DownloadRequest):
    """从HuggingFace下载模型到本地"""
    task_id = model_manager.download_model(req.model_id)
    return {"task_id": task_id, "message": f"开始下载 {req.model_id}"}


@app.get("/api/models/download/status/{task_id}")
def download_status(task_id: str):
    """查询模型下载进度"""
    return model_manager.download_progress.get(task_id, {"status": "not_found"})


@app.delete("/api/models/{model_name}")
def delete_model(model_name: str):
    """删除本地模型"""
    ok = model_manager.delete_model(model_name)
    return {"success": ok}


# ==================== 数据集管理API ====================

@app.get("/api/datasets")
def get_datasets():
    """获取本地数据集列表"""
    return {"datasets": dataset_manager.list_datasets()}


@app.post("/api/datasets/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """上传数据集文件"""
    content = await file.read()
    path = await dataset_manager.save_uploaded_file(file.filename, content)
    return {"message": "上传成功", "path": path}


@app.get("/api/datasets/preview/{name}")
def preview_dataset(name: str, rows: int = 10):
    """预览数据集内容"""
    data = dataset_manager.preview_dataset(name, rows)
    return {"data": data, "count": len(data)}


@app.delete("/api/datasets/{name}")
def delete_dataset(name: str):
    """删除数据集"""
    ok = dataset_manager.delete_dataset(name)
    return {"success": ok}


@app.post("/api/datasets/convert")
def convert_dataset(req: ConvertRequest):
    """将数据集转换为instruction微调格式"""
    new_name = dataset_manager.convert_to_instruction_format(
        req.name, req.instruction_col, req.input_col, req.output_col
    )
    return {"message": "转换成功", "new_name": new_name}


# ==================== 微调训练API ====================

@app.get("/api/finetune/strategies")
def get_strategies():
    """获取支持的微调策略列表"""
    return {"strategies": FINETUNE_STRATEGIES}


@app.post("/api/finetune/start")
def start_finetune(req: FinetuneRequest):
    """启动微调训练任务"""
    import os

    from backend.config import DATA_DIR, MODELS_DIR

    model_path = os.path.join(MODELS_DIR, req.model_name)
    dataset_path = os.path.join(DATA_DIR, req.dataset_name)

    if not os.path.exists(model_path):
        return {"error": f"模型不存在: {req.model_name}"}
    if not os.path.exists(dataset_path):
        return {"error": f"数据集不存在: {req.dataset_name}"}

    def ws_log_callback(task_id, msg):
        """通过WebSocket广播训练日志"""
        asyncio.run(_broadcast(json.dumps({
            "type": "train_log", "task_id": task_id, "message": msg
        })))

    task_id = finetune_engine.start_finetune(
        model_path=model_path,
        dataset_path=dataset_path,
        strategy=req.strategy,
        lora_config=req.lora_config,
        training_args=req.training_args,
        output_name=req.output_name,
        log_callback=ws_log_callback,
    )
    return {"task_id": task_id, "message": "训练任务已启动"}


@app.get("/api/finetune/status/{task_id}")
def training_status(task_id: str):
    """查询训练任务状态"""
    return finetune_engine.get_training_status(task_id)


@app.get("/api/finetune/tasks")
def list_tasks():
    """列出所有训练任务"""
    return finetune_engine.list_training_tasks()


@app.get("/api/finetune/outputs")
def list_outputs():
    """列出所有微调输出"""
    return {"outputs": finetune_engine.list_outputs()}


# ==================== WebSocket ====================

async def _broadcast(message: str):
    """
    向所有已连接的WebSocket客户端广播消息
    Args:
        message: 要广播的JSON字符串消息
    """
    for ws in ws_connections[:]:
        try:
            await ws.send_text(message)
        except Exception:
            ws_connections.remove(ws)


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    """WebSocket端点，用于实时推送训练日志和下载进度"""
    await ws.accept()
    ws_connections.append(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_connections.remove(ws)


# ==================== 静态文件与前端 ====================

FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")


@app.get("/")
def serve_frontend():
    """提供前端页面"""
    return FileResponse(os.path.join(FRONTEND_DIR, "index.html"))


# CORS配置，允许前端开发时跨域访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

