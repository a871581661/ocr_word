"""
解析跨域训练数据 XML 标注文件，将矩形/多边形坐标统一转换为 [x, y, w, h] 格式。

实际 XML 结构:
    <page id="..." width="..." height="..." extension="原始释文">
        <text direction="竖排">
            <text_row no="1">
                <chunk semantic="正文" rotation="0">
                    <char id="1" position="x1,y1,x2,y2" extension="key:val;...">字</char>
                    <char id="2" position="x1,y1;x2,y2;..." extension="...">字</char>

坐标转换:
    矩形: "x1,y1,x2,y2"          → [x1, y1, x2-x1, y2-y1]
    多边形: "x1,y1;x2,y2;..."    → [min(x), min(y), max(x)-min(x), max(y)-min(y)]

输出: train/out_of_domain/parsed_annotations.json
"""

import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path('.')
DATA_DIR = BASE_DIR / "train/out_of_domain"
OUTPUT_FILE = DATA_DIR / "parsed_annotations.json"


def parse_position(pos_str: str) -> tuple[int, int, int, int]:
    """解析坐标属性，自动判断矩形 (4个逗号分隔值) 或多边形 (分号分隔多组点)"""
    pos_str = pos_str.strip()
    if ";" in pos_str:
        # 多边形: x1,y1;x2,y2;... → bounding box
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
        # 矩形: x1,y1,x2,y2 → [x1, y1, w, h]
        x1, y1, x2, y2 = map(int, pos_str.split(","))
        return (x1, y1, x2 - x1, y2 - y1)


# 汉字 Unicode 区间（含扩展区，覆盖出土文献用字）
_HANZI_PATTERN = re.compile(
    r"^[一-鿿"          # CJK 基本区
    r"㐀-䶿"            # CJK Extension A
    r"豈-﫿"            # CJK 兼容区
    r"\U00020000-\U0002a6df"    # CJK Extension B
    r"\U0002a700-\U0002b73f"    # CJK Extension C
    r"\U0002b740-\U0002b81f"    # CJK Extension D
    r"\U0002b820-\U0002ceaf"    # CJK Extension E
    r"\U0002ceb0-\U0002ebef"    # CJK Extension F
    r"\U00030000-\U0003134f"    # CJK Extension G
    r"\U00031350-\U000323af"    # CJK Extension H
    r"\U0002ebf0-\U0002ee5f"    # CJK Extension I
    r"\U0002f800-\U0002fa1f"    # CJK 兼容补充
    r"]$"
)


def is_single_hanzi(text: str) -> bool:
    """是否为单个汉字（非编码ID、非多字串）"""
    return bool(_HANZI_PATTERN.match(text))


def parse_extension(ext_str: str) -> dict[str, str]:
    """解析 char/extension 属性中的 key:value;key:value;... 字段"""
    result = {}
    if not ext_str:
        return result
    for pair in ext_str.split(";"):
        pair = pair.strip()
        if ":" in pair:
            key, _, value = pair.partition(":")
            key = key.strip()
            value = value.strip()
            if key:
                result[key] = value
        elif pair:
            result[pair] = ""
    return result


def parse_xml(filepath: Path) -> dict | None:
    """解析单个 XML 标注文件（兼容 UTF-8 / UTF-16 编码）"""
    try:
        tree = ET.parse(filepath)
        root = tree.getroot()
    except ET.ParseError:
        # 声明编码与实际编码可能不一致，尝试用二进制方式读入并以 UTF-16 解析
        try:
            raw = filepath.read_bytes()
            # 跳过 BOM
            if raw[:2] == b"\xff\xfe":
                raw = raw[2:]
            content = raw.decode("utf-16")
            root = ET.fromstring(content)
        except Exception as e2:
            print(f"[SKIP] XML 解析错误: {filepath} — {e2}")
            return None

    page_img = root.get("id", "")
    page_w = int(root.get("width", 0))
    page_h = int(root.get("height", 0))
    page_ext = root.get("extension", "")

    chars = []
    skipped = 0
    for char_elem in root.iter("char"):
        text = (char_elem.text or "").strip()
        pos_str = (char_elem.get("position") or "").strip()
        if not text or not pos_str:
            continue

        if not is_single_hanzi(text):
            skipped += 1
            continue

        x, y, w, h = parse_position(pos_str)
        char_ext = parse_extension(char_elem.get("extension", ""))

        chars.append({
            "id": char_elem.get("no", ""),
            "text": text,
            "bbox": [x, y, w, h],
            "extension": char_ext,
        })

    return {
        "image": page_img,
        "width": page_w,
        "height": page_h,
        "transcription": page_ext,
        "chars": chars,
        "skipped": skipped,
    }


def main():
    xml_files = sorted(DATA_DIR.glob("*.xml"))
    if not xml_files:
        print(f"[INFO] {DATA_DIR} 目录下未找到 XML 文件")
        return

    results = []
    for xfp in xml_files:
        parsed = parse_xml(xfp)
        if parsed:
            results.append(parsed)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    total_chars = sum(len(r["chars"]) for r in results)
    total_skipped = sum(r.get("skipped", 0) for r in results)
    print(f"[DONE] 解析 {len(results)} 个 XML 文件，共 {total_chars} 个字符标注"
          f"（过滤 {total_skipped} 个非汉字）")
    print(f"[OUT] 输出: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
