"""DB1404 分类训练入口 - 支持 ResNet34 / VGG16 / AlexNet (正则化版)"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))

from dataset import get_dataloaders
from model import create_resnet34, create_vgg16, create_alexnet
from train import Trainer


MODEL_CREATORS = {
    "resnet34": create_resnet34,
    "vgg16": create_vgg16,
    "alexnet": create_alexnet,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DB1404 Classification")
    parser.add_argument(
        "--model", type=str, default="resnet34",
        choices=["resnet34", "vgg16", "alexnet"],
        help="选择模型架构 (默认: resnet34)",
    )
    parser.add_argument("--data-root", type=str, default="DB1404/DB1404",
                        help="数据集根目录")
    parser.add_argument("--batch-size", type=int, default=128,
                        help="批次大小")
    parser.add_argument("--epochs", type=int, default=30,
                        help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="学习率")
    parser.add_argument("--img-size", type=int, default=64,
                        help="输入图片尺寸")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="数据加载线程数")
    parser.add_argument("--val-ratio", type=float, default=0.2,
                        help="验证集比例")
    parser.add_argument("--no-augment", action="store_true",
                        help="禁用数据增强")
    parser.add_argument("--clean-ratio", type=float, default=0.2,
                        help="保留原始干净图像的比例 (0~1, 默认0.2)")
    parser.add_argument("--no-pretrained", action="store_true",
                        help="不使用预训练权重")
    parser.add_argument("--save-dir", type=str, default="results",
                        help="模型保存目录")
    parser.add_argument("--device", type=str, default="auto",
                        help="设备 (auto/cpu/cuda)")

    # ---------- 正则化参数 ----------
    parser.add_argument("--dropout", type=float, default=0.5,
                        help="Dropout 概率 (默认: 0.5, 0 表示关闭)")
    parser.add_argument("--label-smoothing", type=float, default=0.1,
                        help="标签平滑系数 (默认: 0.1, 0 表示关闭)")
    parser.add_argument("--weight-decay", type=float, default=1e-4,
                        help="L2 正则化系数 (AdamW weight_decay, 默认: 1e-4)")

    return parser.parse_args()


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def main() -> None:
    args = parse_args()

    device = get_device(args.device)
    print(f"使用设备: {device}")

    # 加载数据
    print("\n[1/3] 加载数据集...")
    train_loader, val_loader, num_classes = get_dataloaders(
        root=args.data_root,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_ratio=args.val_ratio,
        img_size=args.img_size,
        augment=not args.no_augment,
        clean_ratio=args.clean_ratio,
    )
    print(f"类别数: {num_classes}")

    # 创建模型
    print(f"\n[2/3] 创建模型: {args.model} ...")
    model_creator = MODEL_CREATORS[args.model]
    model = model_creator(
        num_classes=num_classes,
        pretrained=not args.no_pretrained,
        dropout=args.dropout,
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")

    # 训练
    print("\n[3/3] 开始训练...")
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        num_classes=num_classes,
        lr=args.lr,
        weight_decay=args.weight_decay,
        save_dir=args.save_dir,
        label_smoothing=args.label_smoothing,
    )
    history = trainer.train(epochs=args.epochs)

    print(f"\n训练历史已保存至: {args.save_dir}/")
    print(f"最佳模型: {args.save_dir}/best_model.pth")


if __name__ == "__main__":
    main()
