"""
古文字单字数据集。

输入格式 (与 generate_dataset.py 输出一致):
    {DATA_ROOT}/labels.txt   每行  "chars/xxx.png\\t<单字>"
    {DATA_ROOT}/chars/*.png

划分策略
--------
按字符做分层划分:
- 每个类样本数 >= MIN_SAMPLES_PER_CLASS 时，按比例分到 train/val/test
- 样本数过少的类全部进训练集 (val/test 上看不到，但不至于直接丢)

字表
----
- char2idx / idx2char 在第一次构建时基于训练集生成
- 保存到 vocab.json 以便推理时复用
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset


def read_labels(labels_file: Path) -> list[tuple[str, str]]:
    """读取 labels.txt，返回 [(rel_path, char), ...]。"""
    samples = []
    with open(labels_file, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.rstrip("\n").rstrip("\r")
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) != 2:
                print(f"[WARN] labels.txt 第 {line_no} 行格式异常，跳过: {line!r}")
                continue
            rel_path, char = parts[0].strip(), parts[1].strip()
            if not rel_path or not char:
                continue
            samples.append((rel_path, char))
    return samples


def stratified_split(samples: list[tuple[str, str]],
                     val_ratio: float, test_ratio: float,
                     min_per_class: int,
                     seed: int) -> tuple[list, list, list]:
    """按字符分层划分。"""
    rng = random.Random(seed)
    by_char: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for s in samples:
        by_char[s[1]].append(s)

    train, val, test = [], [], []
    for char, items in by_char.items():
        items = list(items)
        rng.shuffle(items)
        n = len(items)

        if n < min_per_class:
            train.extend(items)
            continue

        n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
        n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
        # 保证训练集至少有 1 个样本
        if n - n_test - n_val < 1:
            n_test = max(0, n - 1 - n_val)
            if n - n_test - n_val < 1:
                n_val = max(0, n - 1 - n_test)

        test.extend(items[:n_test])
        val.extend(items[n_test:n_test + n_val])
        train.extend(items[n_test + n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def build_vocab(samples: list[tuple[str, str]]) -> dict[str, int]:
    """根据样本字符集构建 char2idx (按字符串排序，确定性)。"""
    chars = sorted({c for _, c in samples})
    return {c: i for i, c in enumerate(chars)}


def save_vocab(vocab: dict[str, int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def load_vocab(path: Path) -> dict[str, int]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class GlyphDataset(Dataset):
    """单字图片数据集。"""

    def __init__(self, root: Path, samples: list[tuple[str, str]],
                 char2idx: dict[str, int], transform=None,
                 ignore_unknown: bool = True):
        self.root = Path(root)
        self.transform = transform
        self.char2idx = char2idx
        self.idx2char = {i: c for c, i in char2idx.items()}

        if ignore_unknown:
            self.samples = [(p, c) for p, c in samples if c in char2idx]
        else:
            self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        rel_path, char = self.samples[idx]
        path = self.root / rel_path
        # 灰度读入再转 RGB，避免拓片彩色通道差异
        img = Image.open(path).convert("L").convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = self.char2idx[char]
        return img, label

    @property
    def num_classes(self) -> int:
        return len(self.char2idx)


def build_datasets(cfg, train_transform=None, eval_transform=None):
    """读取 labels.txt，构建 train/val/test 三个数据集 + 字表。"""
    samples = read_labels(cfg.LABELS_FILE)
    if not samples:
        raise RuntimeError(f"labels.txt 为空或不存在: {cfg.LABELS_FILE}")

    train_samples, val_samples, test_samples = stratified_split(
        samples,
        val_ratio=cfg.VAL_RATIO,
        test_ratio=cfg.TEST_RATIO,
        min_per_class=cfg.MIN_SAMPLES_PER_CLASS,
        seed=cfg.SEED,
    )

    # 字表只基于训练集；val/test 中若出现未知字会被忽略
    char2idx = build_vocab(train_samples)
    save_vocab(char2idx, cfg.OUTPUT_DIR / "vocab.json")

    train_ds = GlyphDataset(cfg.DATA_ROOT, train_samples, char2idx, train_transform)
    val_ds = GlyphDataset(cfg.DATA_ROOT, val_samples, char2idx, eval_transform)
    test_ds = GlyphDataset(cfg.DATA_ROOT, test_samples, char2idx, eval_transform)

    return train_ds, val_ds, test_ds, char2idx
