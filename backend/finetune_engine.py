"""
微调引擎模块
支持LoRA、QLoRA、全量微调三种策略
基于PyTorch + HuggingFace Transformers + PEFT实现
"""

import os
import threading
import time
from typing import Callable, Optional

from backend.config import (DEFAULT_LORA_CONFIG, DEFAULT_TRAINING_ARGS,
                            OUTPUT_DIR)

# 全局训练状态跟踪
training_status: dict = {}


def start_finetune(
    model_path: str,
    dataset_path: str,
    strategy: str = "lora",
    lora_config: Optional[dict] = None,
    training_args: Optional[dict] = None,
    output_name: Optional[str] = None,
    log_callback: Optional[Callable] = None,
) -> str:
    """
    启动微调任务（异步线程执行）
    Args:
        model_path: 本地模型路径
        dataset_path: 数据集文件路径
        strategy: 微调策略，可选 lora / qlora / full
        lora_config: LoRA配置参数，为None时使用默认配置
        training_args: 训练参数，为None时使用默认参数
        output_name: 输出目录名称
        log_callback: 日志回调函数，用于WebSocket推送
    Returns:
        任务ID
    """
    task_id = f"train_{int(time.time())}"
    lora_cfg = {**DEFAULT_LORA_CONFIG, **(lora_config or {})}
    train_args = {**DEFAULT_TRAINING_ARGS, **(training_args or {})}

    if output_name is None:
        output_name = task_id
    output_path = os.path.join(OUTPUT_DIR, output_name)

    training_status[task_id] = {
        "status": "initializing",
        "progress": 0,
        "current_epoch": 0,
        "current_step": 0,
        "loss": 0,
        "logs": [],
    }

    def _log(msg: str):
        """记录日志并通过回调推送"""
        training_status[task_id]["logs"].append(msg)
        if log_callback:
            log_callback(task_id, msg)

    def _train():
        try:
            _log(f"开始加载模型: {model_path}")
            _log(f"微调策略: {strategy}")

            from backend.model_manager import load_model_and_tokenizer
            load_in_4bit = strategy == "qlora"
            model, tokenizer = load_model_and_tokenizer(model_path, load_in_4bit=load_in_4bit)

            # 应用LoRA/QLoRA
            if strategy in ("lora", "qlora"):
                _log(f"应用PEFT LoRA配置: r={lora_cfg['r']}, alpha={lora_cfg['lora_alpha']}")
                from peft import LoraConfig, TaskType, get_peft_model
                peft_config = LoraConfig(
                    r=lora_cfg["r"],
                    lora_alpha=lora_cfg["lora_alpha"],
                    lora_dropout=lora_cfg["lora_dropout"],
                    target_modules=lora_cfg["target_modules"],
                    bias=lora_cfg["bias"],
                    task_type=TaskType.CAUSAL_LM,
                )
                model = get_peft_model(model, peft_config)
                model.print_trainable_parameters()

            # 加载数据集
            _log(f"加载数据集: {dataset_path}")
            dataset = _load_dataset(dataset_path, tokenizer, train_args["max_seq_length"])

            # 配置训练参数
            _log("配置训练参数...")
            from transformers import (DataCollatorForLanguageModeling, Trainer,
                                      TrainingArguments)

            args = TrainingArguments(
                output_dir=output_path,
                num_train_epochs=train_args["num_train_epochs"],
                per_device_train_batch_size=train_args["per_device_train_batch_size"],
                gradient_accumulation_steps=train_args["gradient_accumulation_steps"],
                learning_rate=train_args["learning_rate"],
                warmup_steps=train_args["warmup_steps"],
                logging_steps=train_args["logging_steps"],
                save_steps=train_args["save_steps"],
                fp16=train_args["fp16"],
                report_to="none",
                save_total_limit=2,
            )

            # 自定义回调追踪进度
            from transformers import TrainerCallback

            class ProgressCallback(TrainerCallback):
                """训练进度回调，用于更新状态和推送日志"""
                def on_log(self, cb_args, state, control, logs=None, **kwargs):
                    if logs:
                        training_status[task_id].update({
                            "current_step": state.global_step,
                            "current_epoch": round(state.epoch, 2) if state.epoch else 0,
                            "loss": logs.get("loss", 0),
                            "progress": round(state.global_step / state.max_steps * 100, 1) if state.max_steps else 0,
                        })
                        _log(f"Step {state.global_step}: loss={logs.get('loss', 'N/A')}")

            trainer = Trainer(
                model=model,
                args=args,
                train_dataset=dataset,
                data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
                callbacks=[ProgressCallback()],
            )

            _log("开始训练...")
            training_status[task_id]["status"] = "training"
            trainer.train()

            # 保存模型
            _log("保存模型...")
            trainer.save_model(output_path)
            tokenizer.save_pretrained(output_path)

            training_status[task_id]["status"] = "completed"
            training_status[task_id]["progress"] = 100
            _log("训练完成!")

        except Exception as e:
            training_status[task_id]["status"] = "error"
            _log(f"训练出错: {str(e)}")

    thread = threading.Thread(target=_train, daemon=True)
    thread.start()
    return task_id


def _load_dataset(dataset_path: str, tokenizer, max_seq_length: int):
    """
    加载并预处理数据集，将文本转换为模型输入格式
    支持JSON/JSONL格式，自动识别Alpaca instruction格式
    Args:
        dataset_path: 数据集文件路径
        tokenizer: 分词器实例
        max_seq_length: 最大序列长度
    Returns:
        处理后的HuggingFace Dataset对象
    """
    import json

    from datasets import Dataset

    # 读取数据
    if dataset_path.endswith(".jsonl"):
        data = []
        with open(dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
    else:
        with open(dataset_path, "r", encoding="utf-8") as f:
            data = json.load(f)

    # 转换为文本
    texts = []
    for item in data:
        if "instruction" in item:
            # Alpaca格式
            text = f"### Instruction:\n{item['instruction']}\n"
            if item.get("input"):
                text += f"### Input:\n{item['input']}\n"
            text += f"### Response:\n{item.get('output', '')}"
        elif "text" in item:
            text = item["text"]
        elif "content" in item:
            text = item["content"]
        else:
            text = str(item)
        texts.append(text)

    # Tokenize
    def tokenize_fn(examples):
        """对文本进行分词处理"""
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_seq_length,
            padding="max_length",
        )

    dataset = Dataset.from_dict({"text": texts})
    dataset = dataset.map(tokenize_fn, batched=True, remove_columns=["text"])
    return dataset


def get_training_status(task_id: str) -> dict:
    """
    获取指定训练任务的状态
    Args:
        task_id: 任务ID
    Returns:
        任务状态字典
    """
    return training_status.get(task_id, {"status": "not_found"})


def list_training_tasks() -> dict:
    """
    列出所有训练任务及其状态
    Returns:
        所有任务状态的字典
    """
    return training_status


def list_outputs() -> list[dict]:
    """
    列出所有微调输出结果
    Returns:
        输出目录信息列表
    """
    results = []
    if not os.path.exists(OUTPUT_DIR):
        return results
    for name in os.listdir(OUTPUT_DIR):
        path = os.path.join(OUTPUT_DIR, name)
        if os.path.isdir(path):
            size = sum(
                os.path.getsize(os.path.join(dp, f))
                for dp, _, filenames in os.walk(path)
                for f in filenames
            )
            results.append({
                "name": name,
                "path": path,
                "size_mb": round(size / (1024 * 1024), 2),
            })
    return results

