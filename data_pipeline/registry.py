# -*- coding: utf-8 -*-
"""Dataset registry and shared metadata for the Question Difficulty Prediction project.

All datasets are converted into a unified CSV schema:

    id, question, options, context, label, class_label, class_name, split, source

* ``question``   : the question stem (required)
* ``options``    : answer options joined by ``" || "`` (may be empty)
* ``context``    : optional passage / reference answer (may be empty)
* ``label``      : continuous target in [0, 1] (native 0-1 difficulty when available,
                   otherwise the class index normalized to [0, 1])
* ``class_label``: integer class index used for classification / ordinal tasks
* ``class_name`` : human-readable class name
* ``split``      : train / val / test
* ``source``     : dataset identifier (or "synthetic_demo" for the sample file)
"""

from __future__ import annotations

DATASET_ORDER = ["dtqdc", "racepp", "qdiff", "sample"]

DATASETS = {
    "dtqdc": {
        "display_name": "DT-QDC（中文驾考理论题）",
        "language": "zh",
        "task": "regression",
        "supported_tasks": ["regression", "ordinal"],
        "num_classes": 5,
        "class_names": ["1", "2", "3", "4", "5"],
        "class_names_zh": ["1 级", "2 级", "3 级", "4 级", "5 级"],
        "default_input_mode": "qo",
        "default_max_len": 128,
        "default_epochs": 12,
        "transformer_epochs": 4,
        "balance_train_default": False,
        "min_freq": 2,
        "default_encoder": "bert-base-chinese",
        "homepage": "https://github.com/wusj18/DT-QDC",
        "paper": "https://aclanthology.org/2020.coling-main.569/",
        "license": "仅限非商业研究用途；不得复制、再分发或商用（见原仓库 DATASET AGREEMENT）。",
        "citation": (
            "Sijin Wu, Yujiu Yang, Nicholas Yung, Zhengchen Shen, Zeyang Lei. "
            "DT-QDC: A Dataset for Question Comprehension in Online Test. COLING 2020."
        ),
        "description": (
            "中文驾考理论题，共 14,933 题（官方划分 train 11,944 / val 1,493 / test 1,496）。"
            "标签来自真实答题日志：wrongRate 为错误率（0–1 连续难度），difficulty 为 1–5 等级。"
        ),
        "sources": [
            {
                "name": "DT-QDC (GitHub wusj18/DT-QDC)",
                "url": "https://github.com/wusj18/DT-QDC",
            }
        ],
    },
    "racepp": {
        "display_name": "RACE++（英文阅读理解选择题）",
        "language": "en",
        "task": "classification",
        "supported_tasks": ["classification", "ordinal"],
        "num_classes": 3,
        "class_names": ["middle school", "high school", "college"],
        "class_names_zh": ["初中", "高中", "大学"],
        "default_input_mode": "qoc",
        "default_max_len": 256,
        "default_epochs": 8,
        "transformer_epochs": 3,
        "balance_train_default": True,
        "min_freq": 2,
        "default_encoder": "distilbert-base-uncased",
        "homepage": "https://huggingface.co/datasets/ehovy/race",
        "paper": "https://arxiv.org/abs/1704.04683",
        "license": (
            "RACE 数据集仅限非商业研究用途；RACE-C 遵循原数据集研究用途条款。"
            "本仓库不再分发原始数据，仅提供下载脚本。"
        ),
        "citation": (
            "Guokun Lai et al. RACE: Large-scale ReAding Comprehension Dataset From Examinations. EMNLP 2017; "
            "Yichan Liang et al. A New Multi-choice Reading Comprehension Dataset for Curriculum Learning. ACML 2019."
        ),
        "description": (
            "RACE（middle 28,293 + high 69,394 题）与 RACE-C（college 14,122 题）合并为 RACE++，"
            "难度等级为初中 0 / 高中 1 / 大学 2 三个有序等级。训练默认按类别平衡下采样。"
        ),
        "sources": [
            {"name": "RACE (Hugging Face ehovy/race)", "url": "https://huggingface.co/datasets/ehovy/race"},
            {"name": "RACE-C (Hugging Face tasksource/race-c)", "url": "https://huggingface.co/datasets/tasksource/race-c"},
        ],
        "race_files": {
            "race_middle_train.parquet": ("ehovy/race", "middle/train-00000-of-00001.parquet"),
            "race_middle_validation.parquet": ("ehovy/race", "middle/validation-00000-of-00001.parquet"),
            "race_middle_test.parquet": ("ehovy/race", "middle/test-00000-of-00001.parquet"),
            "race_high_train.parquet": ("ehovy/race", "high/train-00000-of-00001.parquet"),
            "race_high_validation.parquet": ("ehovy/race", "high/validation-00000-of-00001.parquet"),
            "race_high_test.parquet": ("ehovy/race", "high/test-00000-of-00001.parquet"),
            "race_c_train.jsonl": ("tasksource/race-c", "train.jsonl"),
            "race_c_dev.jsonl": ("tasksource/race-c", "dev.jsonl"),
            "race_c_test.jsonl": ("tasksource/race-c", "test.jsonl"),
        },
    },
    "qdiff": {
        "display_name": "QDIFF Science QA（英文科学问答）",
        "language": "en",
        "task": "classification",
        "supported_tasks": ["classification", "ordinal"],
        "num_classes": 3,
        "class_names": ["easy", "medium", "hard"],
        "class_names_zh": ["简单", "中等", "困难"],
        "default_input_mode": "q",
        "default_max_len": 128,
        "default_epochs": 12,
        "transformer_epochs": 5,
        "balance_train_default": False,
        "min_freq": 2,
        "default_encoder": "distilbert-base-uncased",
        "homepage": "https://github.com/VenkteshV/QDIFF_AIED_2022",
        "paper": "https://arxiv.org/abs/2207.01494",
        "license": (
            "原仓库未声明显式开源许可证；仅按论文/仓库引用用于研究，不将原始数据再分发。"
        ),
        "citation": (
            "Venktesh V, Md. Shad Akhtar, Mukesh Mohania, Vikram Goyal. "
            "Auxiliary Task Guided Interactive Attention Model for Question Difficulty Prediction. AIED 2022."
        ),
        "description": (
            "AIED 2022 QDIFF 仓库公开的科学问答子集（QA-data），共 3,418 条："
            "train 2,768 / val 308 / test 342，标签来自 DifficultyFromAnswerer（easy/medium/hard）。"
            "注：论文中的 45,766 条 QC-Science 并未在该仓库完整公开。"
        ),
        "sources": [
            {
                "name": "QDIFF AIED 2022 (GitHub VenkteshV/QDIFF_AIED_2022)",
                "url": "https://github.com/VenkteshV/QDIFF_AIED_2022",
            }
        ],
    },
    "sample": {
        "display_name": "Sample（合成样例，仅用于冒烟测试）",
        "language": "zh/en",
        "task": "regression",
        "supported_tasks": ["regression", "classification", "ordinal"],
        "num_classes": 3,
        "class_names": ["easy", "medium", "hard"],
        "class_names_zh": ["简单", "中等", "困难"],
        "default_input_mode": "qo",
        "default_max_len": 64,
        "default_epochs": 8,
        "transformer_epochs": 4,
        "balance_train_default": False,
        "min_freq": 1,
        "default_encoder": "hf-internal-testing/tiny-random-bert",
        "homepage": "",
        "paper": "",
        "license": "合成数据（本仓库自行生成，可自由使用）。",
        "citation": "",
        "description": (
            "约 30 条中英混合合成题目，标签为 0–1 难度值，仅用于验证数据格式、"
            "训练/推理/续训流程与 Web 演示，不代表真实分布。"
        ),
        "sources": [{"name": "Synthetic sample (generated by scripts/make_sample.py)", "url": ""}],
    },
}


def get_dataset_config(name: str) -> dict:
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset '{name}'. Available: {', '.join(DATASET_ORDER)}")
    return DATASETS[name]


def list_datasets(include_sample: bool = True) -> list:
    names = [n for n in DATASET_ORDER if include_sample or n != "sample"]
    return names
