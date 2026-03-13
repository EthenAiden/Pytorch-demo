"""
应用全局配置模块
定义模型存储路径、数据集路径、训练输出路径等全局配置项
"""

import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 模型存储目录
MODELS_DIR = os.path.join(BASE_DIR, "models")

# 数据集存储目录
DATA_DIR = os.path.join(BASE_DIR, "data")

# 微调输出目录
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# 确保目录存在
for d in [MODELS_DIR, DATA_DIR, OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)

# 支持的微调策略
FINETUNE_STRATEGIES = ["lora", "qlora", "full"]

# 默认LoRA配置
DEFAULT_LORA_CONFIG = {
    "r": 8,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "target_modules": ["q_proj", "v_proj"],
    "bias": "none",
    "task_type": "CAUSAL_LM",
}

# 默认训练参数
DEFAULT_TRAINING_ARGS = {
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "warmup_steps": 100,
    "logging_steps": 10,
    "save_steps": 500,
    "fp16": True,
    "max_seq_length": 512,
}
