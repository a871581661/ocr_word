"""
拓片单字图像数据增强。

拓片图像的特点
--------------
- 大量灰度噪声、椒盐噪声 (墨迹/纸张瑕疵)
- 笔画粗细、亮度对比度跨样本差异大
- 字形偶有轻微倾斜、错位
- 部分笔画磨损、断裂

针对性增强
----------
- 几何: 小角度旋转 + 仿射 (字形不能反/不能镜像)
- 光度: 亮度、对比度、锐化
- 噪声: 高斯模糊、随机擦除 (模拟磨损)
- 不做 ColorJitter 的饱和度/色相 (拓片本质是灰度)
"""

from torchvision import transforms

# ImageNet 统计（用预训练主干时保持一致）
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform(img_size: int = 96):
    pad = max(4, img_size // 16)
    return transforms.Compose([
        transforms.Resize((img_size + pad * 2, img_size + pad * 2)),
        transforms.RandomCrop(img_size, padding=0),
        transforms.RandomAffine(
            degrees=8,
            translate=(0.05, 0.05),
            scale=(0.88, 1.12),
            shear=4,
            fill=255,
        ),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))],
            p=0.25,
        ),
        transforms.ColorJitter(brightness=0.3, contrast=0.4),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        transforms.RandomErasing(
            p=0.25,
            scale=(0.02, 0.12),
            ratio=(0.3, 3.3),
            value="random",
        ),
    ])


def get_eval_transform(img_size: int = 96):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
