"""
从 XML 标注和 PNG 拓片生成字符级图像数据集。

输出:
    train/out_of_domain/chars/       # 裁剪后的单字图片 (*.png)
    train/out_of_domain/labels.txt   # 图片路径 \t 字符文本
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

BASE_DIR = Path(".")
DATA_DIR = BASE_DIR / "train/out_of_domain"
CHARS_DIR = DATA_DIR / "chars"
LABELS_FILE = DATA_DIR / "labels.txt"

_HANZI_PATTERN = re.compile(
    r"^[一-鿿"
    r"㐀-䶿"
    r"豈-﫿"
    r"\U00020000-\U0002a6df"
    r"\U0002a700-\U0002b73f"
    r"\U0002b740-\U0002b81f"
    r"\U0002b820-\U0002ceaf"
    r"\U0002ceb0-\U0002ebef"
    r"\U00030000-\U0003134f"
    r"\U00031350-\U000323af"
    r"\U0002ebf0-\U0002ee5f"
    r"\U0002f800-\U0002fa1f"
    r"]$"
)


def is_single_hanzi(text: str) -> bool:
    return bool(_HANZI_PATTERN.match(text))


def parse_position(pos_str: str) -> tuple[int, int, int, int]:
    pos_str = pos_str.strip()
    if ";" in pos_str:
        points = []
        for pt in pos_str.split(";"):
            pt = pt.strip()
            if not pt:
                continue
            x, y = pt.split(",")
            points.append((int(x), int(y)))
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        return (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
    else:
        x1, y1, x2, y2 = map(int, pos_str.split(","))
        return (x1, y1, x2 - x1, y2 - y1)


def parse_xml(filepath: Path) -> dict | None:
    try:
        tree = ET.parse(filepath)
        root = tree.getroot()
    except ET.ParseError:
        try:
            raw = filepath.read_bytes()
            if raw[:2] == b"\xff\xfe":
                raw = raw[2:]
            root = ET.fromstring(raw.decode("utf-16"))
        except Exception as e:
            print(f"[SKIP] XML 解析错误: {filepath} — {e}")
            return None

    page_img = root.get("id", "")
    page_w = int(root.get("width", 0))
    page_h = int(root.get("height", 0))

    chars = []
    for char_elem in root.iter("char"):
        text = (char_elem.text or "").strip()
        pos_str = (char_elem.get("position") or "").strip()
        if not text or not pos_str:
            continue
        if not is_single_hanzi(text):
            continue

        x, y, w, h = parse_position(pos_str)
        chars.append({
            "id": char_elem.get("no", ""),
            "text": text,
            "bbox": [x, y, w, h],
        })

    return {
        "image": page_img,
        "width": page_w,
        "height": page_h,
        "chars": chars,
    }


def generate_dataset():
    CHARS_DIR.mkdir(parents=True, exist_ok=True)

    xml_files = sorted(DATA_DIR.glob("*.xml"))
    if not xml_files:
        print(f"[INFO] {DATA_DIR} 目录下未找到 XML 文件")
        return

    label_lines = []
    total_chars = 0
    total_skipped = 0

    for xfp in xml_files:
        parsed = parse_xml(xfp)
        if not parsed:
            continue

        img_name = parsed["image"]
        png_path = DATA_DIR / img_name
        if not png_path.exists():
            # XML 中可能引用 .jpg，但实际文件是 .png（或反之）
            stem = Path(img_name).stem
            alt = None
            for ext in (".png", ".jpg", ".jpeg"):
                candidate = DATA_DIR / f"{stem}{ext}"
                if candidate.exists():
                    alt = candidate
                    break
            if alt:
                png_path = alt
            else:
                print(f"[SKIP] 图片不存在: {img_name}")
                continue

        img = Image.open(png_path)
        base_name = Path(parsed["image"]).stem

        for char in parsed["chars"]:
            x, y, w, h = char["bbox"]
            if w <= 0 or h <= 0:
                total_skipped += 1
                continue

            crop = img.crop((x, y, x + w, y + h))

            char_filename = f"{base_name}_{char['id']}.png"
            char_path = CHARS_DIR / char_filename
            crop.save(char_path)

            rel_path = f"chars/{char_filename}"
            label_lines.append(f"{rel_path}\t{char['text']}")
            total_chars += 1

        img.close()

    with open(LABELS_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(label_lines) + "\n")

    if total_skipped:
        print(f"[WARN] 跳过 {total_skipped} 个无效 bbox (w/h <= 0)")
    print(f"[DONE] 生成 {total_chars} 张单字图片")
    print(f"  chars/    → {CHARS_DIR}")
    print(f"  labels    → {LABELS_FILE}")


if __name__ == "__main__":
    generate_dataset()
