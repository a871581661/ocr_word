"""
推理脚本。支持两种模式:

闭集 (closed-set) 分类
----------------------
    python infer.py --ckpt outputs/checkpoints/best.pth --image path/to/char.png

开集 (open-set / zero-shot) 匹配
-------------------------------
    # 1) 用一批"参考图"建库 (gallery)
    python infer.py --ckpt outputs/checkpoints/best.pth \\
                    --build-gallery gallery_root \\
                    --gallery-out outputs/gallery.pt
    # gallery_root 结构:  gallery_root/<char>/*.png   (一个字一个子目录, 1+ 张)

    # 2) 查询
    python infer.py --ckpt outputs/checkpoints/best.pth \\
                    --gallery outputs/gallery.pt \\
                    --image path/to/unknown.png --topk 5

如果同时提供 --image 和不提供 --gallery，默认走闭集分类；
提供 --gallery 时，输出与 gallery 的余弦相似度 Top-K。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from config import Config
from model import build_model
from transforms import get_eval_transform


def _load_model(ckpt_path: Path, num_classes: int, device: torch.device, cfg=Config):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(num_classes=num_classes, cfg=cfg).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


def _read_image(path: Path, transform) -> torch.Tensor:
    img = Image.open(path).convert("L").convert("RGB")
    return transform(img).unsqueeze(0)


@torch.no_grad()
def predict_closed_set(ckpt_path: Path, image_path: Path, topk: int = 5,
                       device: str = "cuda"):
    """闭集分类: argmax logits。"""
    cfg = Config
    device_t = torch.device(device if torch.cuda.is_available() else "cpu")

    state = torch.load(ckpt_path, map_location=device_t, weights_only=False)
    vocab: dict[str, int] = state["vocab"]
    idx2char = {i: c for c, i in vocab.items()}
    num_classes = len(vocab)

    model, _ = _load_model(ckpt_path, num_classes, device_t, cfg)
    transform = get_eval_transform(cfg.IMG_SIZE)

    x = _read_image(image_path, transform).to(device_t)
    logits, _ = model(x, labels=None)         # 推理时 labels=None
    probs = F.softmax(logits, dim=1).squeeze(0)
    topk = min(topk, probs.numel())
    vals, idxs = probs.topk(topk)
    return [(idx2char[int(i)], float(v)) for v, i in zip(vals.cpu(), idxs.cpu())]


@torch.no_grad()
def build_gallery(ckpt_path: Path, gallery_root: Path, out_path: Path,
                  device: str = "cuda"):
    """
    扫描 gallery_root/<char>/*.png，提取每张参考图的嵌入向量，
    每个字取平均向量再 L2 归一化作为该字的原型 (prototype)。
    """
    cfg = Config
    device_t = torch.device(device if torch.cuda.is_available() else "cpu")

    state = torch.load(ckpt_path, map_location=device_t, weights_only=False)
    vocab: dict[str, int] = state["vocab"]
    num_classes = len(vocab)
    model, _ = _load_model(ckpt_path, num_classes, device_t, cfg)
    transform = get_eval_transform(cfg.IMG_SIZE)

    embs_per_char: dict[str, list[torch.Tensor]] = defaultdict(list)
    for char_dir in sorted(Path(gallery_root).iterdir()):
        if not char_dir.is_dir():
            continue
        char = char_dir.name
        for img_path in sorted(char_dir.glob("*")):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            x = _read_image(img_path, transform).to(device_t)
            emb = model.extract_embedding(x).squeeze(0).cpu()
            embs_per_char[char].append(emb)

    if not embs_per_char:
        raise RuntimeError(f"未在 {gallery_root} 找到任何参考图。"
                           f"期望结构: {gallery_root}/<char>/*.png")

    chars = sorted(embs_per_char.keys())
    prototypes = []
    for c in chars:
        stacked = torch.stack(embs_per_char[c], dim=0)
        proto = stacked.mean(dim=0)
        proto = F.normalize(proto, dim=0)
        prototypes.append(proto)
    prototypes_tensor = torch.stack(prototypes, dim=0)   # (C, D)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"chars": chars, "prototypes": prototypes_tensor}, out_path)
    print(f"[OK] gallery 已构建: {len(chars)} 个字, 保存到 {out_path}")
    return chars, prototypes_tensor


@torch.no_grad()
def predict_open_set(ckpt_path: Path, gallery_path: Path, image_path: Path,
                     topk: int = 5, device: str = "cuda"):
    """开集匹配: 取嵌入向量与 gallery 原型的余弦相似度 Top-K。"""
    cfg = Config
    device_t = torch.device(device if torch.cuda.is_available() else "cpu")

    state = torch.load(ckpt_path, map_location=device_t, weights_only=False)
    vocab = state["vocab"]
    num_classes = len(vocab)
    model, _ = _load_model(ckpt_path, num_classes, device_t, cfg)
    transform = get_eval_transform(cfg.IMG_SIZE)

    gallery = torch.load(gallery_path, map_location="cpu", weights_only=False)
    chars: list[str] = gallery["chars"]
    prototypes: torch.Tensor = gallery["prototypes"].to(device_t)

    x = _read_image(image_path, transform).to(device_t)
    query_emb = model.extract_embedding(x)                # (1, D), 已归一化
    sims = (query_emb @ prototypes.T).squeeze(0)          # (C,)

    topk = min(topk, sims.numel())
    vals, idxs = sims.topk(topk)
    return [(chars[int(i)], float(v)) for v, i in zip(vals.cpu(), idxs.cpu())]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, default=Config.CKPT_DIR / "best.pth")
    p.add_argument("--image", type=Path, default=None,
                   help="待识别的单字图片")
    p.add_argument("--gallery", type=Path, default=None,
                   help="开集匹配用的 gallery .pt 文件")
    p.add_argument("--build-gallery", type=Path, default=None,
                   help="扫描该目录下 <char>/*.png 构建 gallery")
    p.add_argument("--gallery-out", type=Path,
                   default=Config.OUTPUT_DIR / "gallery.pt")
    p.add_argument("--topk", type=int, default=5)
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()

    if args.build_gallery is not None:
        build_gallery(args.ckpt, args.build_gallery, args.gallery_out, args.device)
        return

    if args.image is None:
        p.error("必须提供 --image 或 --build-gallery")

    if args.gallery is not None:
        results = predict_open_set(args.ckpt, args.gallery, args.image,
                                   topk=args.topk, device=args.device)
        print(f"[OPEN-SET] {args.image} →")
    else:
        results = predict_closed_set(args.ckpt, args.image,
                                     topk=args.topk, device=args.device)
        print(f"[CLOSED-SET] {args.image} →")

    for rank, (char, score) in enumerate(results, 1):
        print(f"  {rank}. {char}    score={score:.4f}")


if __name__ == "__main__":
    main()
