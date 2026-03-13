# AI模型微调平台

基于 PyTorch + HuggingFace + PEFT 的模型微调 Web 平台，支持 LoRA / QLoRA / 全量微调。

## 功能

- **模型管理**: 搜索并下载 HuggingFace 模型，管理本地模型
- **数据集管理**: 上传 JSON/JSONL/CSV 数据集，预览与格式转换
- **微调训练**: 支持 LoRA、QLoRA(4bit)、全量微调，可自定义训练参数
- **训练监控**: 实时查看训练进度、Loss 曲线、训练日志

## 快速开始

### 环境要求
- Python 3.10+
- CUDA 11.8+（GPU训练）
- 8GB+ 显存（推荐）

### 安装与启动

```bash
# 安装依赖
pip install -r requirements.txt

# 启动服务
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

或直接双击 `start.bat`（Windows）

### 访问
浏览器打开 http://localhost:8000

## 项目结构

```
├── backend/
│   ├── app.py              # FastAPI 主入口与API路由
│   ├── config.py           # 全局配置
│   ├── model_manager.py    # HuggingFace模型下载与管理
│   ├── finetune_engine.py  # LoRA/QLoRA/全量微调引擎
│   └── dataset_manager.py  # 数据集管理
├── frontend/
│   └── index.html          # Vue3 单文件前端
├── models/                 # 下载的模型存放目录
├── data/                   # 数据集存放目录
├── outputs/                # 微调输出目录
├── requirements.txt
└── start.bat               # Windows启动脚本
```

## API 接口

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | /api/models | 获取本地模型列表 |
| POST | /api/models/search | 搜索HuggingFace模型 |
| POST | /api/models/download | 下载模型 |
| GET | /api/datasets | 获取数据集列表 |
| POST | /api/datasets/upload | 上传数据集 |
| POST | /api/finetune/start | 启动微调训练 |
| GET | /api/finetune/tasks | 查看训练任务 |
| WS | /ws | WebSocket实时日志 |

