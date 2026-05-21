"""集中管理路径、超参与训练配置。"""

from pathlib import Path


class Config:
    # ---------- 路径 ----------
    # 单字图片根目录（labels.txt 中的相对路径基于此）
    DATA_ROOT = Path(__file__).resolve().parent.parent / "train" / "out_of_domain"
    LABELS_FILE = DATA_ROOT / "labels.txt"

    # 训练产物输出目录
    OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
    CKPT_DIR = OUTPUT_DIR / "checkpoints"
    LOG_DIR = OUTPUT_DIR / "logs"

    # ---------- 模型 ----------
    # timm 主干名。可换：convnext_tiny / resnet50 / efficientnet_b0 / swin_tiny_patch4_window7_224
    BACKBONE = "convnext_tiny"
    PRETRAINED = True            # 用 ImageNet 预训练权重初始化主干
    EMBED_DIM = 512              # 嵌入向量维度（用于开集匹配）
    DROPOUT = 0.2

    # ---------- ArcFace ----------
    ARCFACE_S = 30.0             # scale，越大梯度越锐利
    ARCFACE_M = 0.50             # margin，越大判别性越强、训练越难收敛
    EASY_MARGIN = False

    # ---------- 数据 ----------
    IMG_SIZE = 96                # 输入边长。拓片小字 64-128 都合适；预训练主干友好的是 224
    IN_CHANS = 3                 # 用 3 通道以复用 ImageNet 预训练（灰度图会被复制到 3 通道）
    BATCH_SIZE = 128
    NUM_WORKERS = 4              # Windows 上若多进程报错可降到 0
    PIN_MEMORY = True

    # 划分比例（按字符分层划分）
    VAL_RATIO = 0.1
    TEST_RATIO = 0.1
    MIN_SAMPLES_PER_CLASS = 2    # 样本数低于此值的字直接放入训练集（无法划分验证/测试）

    # ---------- 训练 ----------
    EPOCHS = 100
    LR = 1e-3                    # AdamW 学习率，主干层会按 BACKBONE_LR_SCALE 缩放
    BACKBONE_LR_SCALE = 0.1      # 主干用更小的 lr 做微调
    WEIGHT_DECAY = 5e-4
    WARMUP_EPOCHS = 5
    LABEL_SMOOTHING = 0.1
    GRAD_CLIP = 5.0

    # ---------- 早停 / 保存 ----------
    SAVE_EVERY_EPOCHS = 0        # 0 表示只存 best 和 last
    EARLY_STOP_PATIENCE = 0      # 0 表示禁用

    # ---------- 其它 ----------
    SEED = 42
    DEVICE = "cuda"              # 自动 fallback 到 cpu
    AMP = True                   # 混合精度（FP16）训练，省显存提速度

    @classmethod
    def ensure_dirs(cls):
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.CKPT_DIR.mkdir(parents=True, exist_ok=True)
        cls.LOG_DIR.mkdir(parents=True, exist_ok=True)
