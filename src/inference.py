"""推理/测试脚本"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent))

from model import create_resnet34


def get_transform(img_size: int = 64):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def predict(
    model: torch.nn.Module,
    image_path: str,
    class_names: list[str],
    device: torch.device,
    img_size: int = 64,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """单张图片推理

    Returns:
        [(class_name, probability), ...] 按概率降序
    """
    model.eval()
    transform = get_transform(img_size)

    image = Image.open(image_path).convert("L")  # 灰度图单通道
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = F.softmax(output, dim=1)

    top_probs, top_indices = probs.topk(top_k, dim=1)
    top_probs = top_probs.squeeze(0).cpu().tolist()
    top_indices = top_indices.squeeze(0).cpu().tolist()

    return [(class_names[idx], prob) for idx, prob in zip(top_indices, top_probs)]


def main() -> None:
    parser = argparse.ArgumentParser(description="DB1404 Inference")
    parser.add_argument("--image", type=str, required=True, help="测试图片路径")
    parser.add_argument("--checkpoint", type=str, default="results/best_model.pth",
                        help="模型检查点路径")
    parser.add_argument("--num-classes", type=int, default=1404, help="类别数")
    parser.add_argument("--img-size", type=int, default=64, help="输入尺寸")
    parser.add_argument("--top-k", type=int, default=5, help="返回前K个预测")
    parser.add_argument("--device", type=str, default="auto", help="设备")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else
        args.device if args.device != "auto" else "cpu"
    )

    # 加载模型
    model = create_resnet34(num_classes=args.num_classes, pretrained=False)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    # 类别名称 (从目录名推断)
    class_names = [f"{i:04d}" for i in range(1, args.num_classes + 1)]

    # 推理
    results = predict(
        model=model,
        image_path=args.image,
        class_names=class_names,
        device=device,
        img_size=args.img_size,
        top_k=args.top_k,
    )

    print(f"\n预测结果: {args.image}")
    print("-" * 30)
    for rank, (cls, prob) in enumerate(results, 1):
        print(f"  Top-{rank}: 类别 {cls}  |  置信度: {prob*100:.2f}%")


if __name__ == "__main__":
    main()
