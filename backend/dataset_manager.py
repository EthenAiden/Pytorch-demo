"""
数据集管理模块
负责数据集上传、预览、格式转换和预处理
支持JSON、JSONL、CSV格式的数据集
"""

import csv
import json
import os
from typing import Optional

from backend.config import DATA_DIR


def list_datasets() -> list[dict]:
    """
    列出本地所有已上传的数据集
    Returns:
        数据集信息列表，包含名称、大小、行数等
    """
    datasets = []
    if not os.path.exists(DATA_DIR):
        return datasets
    for name in os.listdir(DATA_DIR):
        file_path = os.path.join(DATA_DIR, name)
        if os.path.isfile(file_path) and name.endswith((".json", ".jsonl", ".csv")):
            size = os.path.getsize(file_path)
            line_count = _count_lines(file_path)
            datasets.append({
                "name": name,
                "path": file_path,
                "size_mb": round(size / (1024 * 1024), 2),
                "lines": line_count,
                "format": name.rsplit(".", 1)[-1],
            })
    return datasets


def _count_lines(file_path: str) -> int:
    """
    统计文件行数
    Args:
        file_path: 文件路径
    Returns:
        文件行数
    """
    count = 0
    with open(file_path, "r", encoding="utf-8") as f:
        for _ in f:
            count += 1
    return count


def preview_dataset(name: str, rows: int = 10) -> list[dict]:
    """
    预览数据集前N行
    Args:
        name: 数据集文件名
        rows: 预览行数
    Returns:
        数据行列表
    """
    file_path = os.path.join(DATA_DIR, name)
    if not os.path.exists(file_path):
        return []

    ext = name.rsplit(".", 1)[-1].lower()
    result = []

    if ext == "json":
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, list):
                result = data[:rows]
    elif ext == "jsonl":
        with open(file_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= rows:
                    break
                line = line.strip()
                if line:
                    result.append(json.loads(line))
    elif ext == "csv":
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= rows:
                    break
                result.append(dict(row))
    return result


async def save_uploaded_file(filename: str, content: bytes) -> str:
    """
    保存上传的数据集文件
    Args:
        filename: 文件名
        content: 文件二进制内容
    Returns:
        保存后的文件路径
    """
    file_path = os.path.join(DATA_DIR, filename)
    with open(file_path, "wb") as f:
        f.write(content)
    return file_path


def delete_dataset(name: str) -> bool:
    """
    删除指定数据集
    Args:
        name: 数据集文件名
    Returns:
        是否删除成功
    """
    file_path = os.path.join(DATA_DIR, name)
    if os.path.exists(file_path):
        os.remove(file_path)
        return True
    return False


def convert_to_instruction_format(name: str, instruction_col: str,
                                   input_col: Optional[str],
                                   output_col: str) -> str:
    """
    将数据集转换为instruction微调格式（Alpaca格式）
    Args:
        name: 源数据集文件名
        instruction_col: instruction字段名
        input_col: input字段名（可选）
        output_col: output字段名
    Returns:
        转换后的文件路径
    """
    rows = preview_dataset(name, rows=999999)
    converted = []
    for row in rows:
        item = {
            "instruction": row.get(instruction_col, ""),
            "input": row.get(input_col, "") if input_col else "",
            "output": row.get(output_col, ""),
        }
        converted.append(item)

    out_name = f"converted_{name.rsplit('.', 1)[0]}.json"
    out_path = os.path.join(DATA_DIR, out_name)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(converted, f, ensure_ascii=False, indent=2)
    return out_name

