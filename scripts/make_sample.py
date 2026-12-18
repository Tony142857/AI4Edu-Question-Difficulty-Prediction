# -*- coding: utf-8 -*-
"""Generate ``data/sample.csv``: a tiny synthetic dataset for smoke tests/demo.

The file contains 30 synthetic bilingual questions (10 per difficulty class)
with invented difficulty scores. It is NOT derived from any real dataset and is
only meant to validate the code pipeline and to serve as a format example.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sample.csv"

FIELDS = [
    "id",
    "question",
    "options",
    "context",
    "label",
    "class_label",
    "class_name",
    "split",
    "source",
]

POOLS = {
    0: {
        "zh": [
            ("一年有多少个月？", ["10 个月", "11 个月", "12 个月", "13 个月"]),
            ("水的沸点在标准大气压下是多少摄氏度？", ["80", "90", "100", "110"]),
            ("中国的首都是哪座城市？", ["上海", "北京", "广州", "深圳"]),
            ("一周有几天？", ["5 天", "6 天", "7 天", "8 天"]),
            ("太阳从哪个方向升起？", ["东", "南", "西", "北"]),
        ],
        "en": [
            ("What is the capital of France?", ["London", "Paris", "Berlin", "Rome"]),
            ("How many days are in a week?", ["Five", "Six", "Seven", "Eight"]),
            ("Which color do you get by mixing red and blue?", ["Green", "Purple", "Orange", "Yellow"]),
            ("What is 2 + 2?", ["3", "4", "5", "6"]),
            ("Which animal is known as the king of the jungle?", ["Tiger", "Lion", "Elephant", "Bear"]),
        ],
    },
    1: {
        "zh": [
            ("光合作用主要在植物细胞的哪个结构中发生？", ["线粒体", "叶绿体", "细胞核", "液泡"]),
            ("一次函数 y=2x+1 的图像与 y 轴交于点？", ["(0,1)", "(1,0)", "(0,2)", "(2,0)"]),
            ("历史上丝绸之路最早开通于哪个朝代？", ["秦朝", "西汉", "唐朝", "明朝"]),
            ("一个标准大气压下，冰的熔点是多少摄氏度？", ["0", "10", "-10", "100"]),
            ("牛顿第一定律又被称为？", ["惯性定律", "万有引力定律", "作用力与反作用力定律", "能量守恒定律"]),
        ],
        "en": [
            ("Which organelle is responsible for photosynthesis in plant cells?", ["mitochondrion", "chloroplast", "nucleus", "vacuole"]),
            ("What is the derivative of x^2 with respect to x?", ["x", "2x", "x^2", "2"]),
            ("Which gas is most abundant in Earth's atmosphere?", ["oxygen", "nitrogen", "carbon dioxide", "argon"]),
            ("What is the value of sin(30°)?", ["0", "0.5", "1", "√3/2"]),
            ("Which dynasty first opened the Silk Road?", ["Qin", "Han", "Tang", "Ming"]),
        ],
    },
    2: {
        "zh": [
            ("设函数 f(x)=x^3-3x，若方程 f(x)=a 有三个不同实根，则实数 a 的取值范围是？", ["(-2,2)", "[-2,2]", "(-∞,2)", "[2,+∞)"]),
            ("在量子力学中，描述粒子波函数随时间演化的基本方程是？", ["薛定谔方程", "麦克斯韦方程组", "纳维-斯托克斯方程", "欧拉方程"]),
            ("下列关于 DNA 复制的叙述，哪一项是错误的？", ["半保留复制", "需要 DNA 聚合酶", "需要 RNA 引物", "只发生在细胞核内"]),
            ("在热力学中，绝热可逆过程满足的关系式是？", ["PV^γ=常数", "PV=常数", "P+V=常数", "PV^2=常数"]),
            ("若矩阵 A 的特征值为 1,2,3，则 A^2+A 的特征值为？", ["1,2,3", "2,6,12", "2,5,10", "3,6,9"]),
        ],
        "en": [
            ("Which equation describes the time evolution of a quantum state?", ["Schrödinger equation", "Maxwell's equations", "Navier-Stokes equations", "Euler's equation"]),
            ("If matrix A has eigenvalues 1, 2, 3, what are the eigenvalues of A^2 + A?", ["1, 2, 3", "2, 6, 12", "2, 5, 10", "3, 6, 9"]),
            ("In thermodynamics, which relation holds for a reversible adiabatic process?", ["PV^γ = const", "PV = const", "P + V = const", "PV^2 = const"]),
            ("Which statement about DNA replication is FALSE?", ["It is semiconservative", "It requires DNA polymerase", "It requires an RNA primer", "It occurs only in the nucleus"]),
            ("What is the range of a such that x^3 - 3x = a has three distinct real roots?", ["(-2, 2)", "[-2, 2]", "(-∞, 2)", "[2, +∞)"]),
        ],
    },
}

CLASS_NAMES = ["easy", "medium", "hard"]
LABEL_RANGES = {0: (0.10, 0.22), 1: (0.42, 0.58), 2: (0.76, 0.90)}
SPLIT_PLAN = {
    # language, index -> split: 0-2 train, 3 val, 4 test
    0: ["train", "train", "train", "val", "test"],
    1: ["train", "train", "train", "val", "test"],
    2: ["train", "train", "train", "val", "test"],
}


def main() -> None:
    rng = random.Random(42)
    rows = []
    idx = 0
    for cls in [0, 1, 2]:
        lo, hi = LABEL_RANGES[cls]
        for lang in ["zh", "en"]:
            for i, (question, options) in enumerate(POOLS[cls][lang]):
                idx += 1
                split = SPLIT_PLAN[cls][i]
                label = round(rng.uniform(lo, hi), 4)
                rows.append(
                    {
                        "id": f"sample_{idx:04d}",
                        "question": question,
                        "options": " || ".join(options),
                        "context": "",
                        "label": label,
                        "class_label": cls,
                        "class_name": CLASS_NAMES[cls],
                        "split": split,
                        "source": "synthetic_demo",
                    }
                )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[ok] wrote {len(rows)} synthetic rows -> {OUT}")


if __name__ == "__main__":
    main()
