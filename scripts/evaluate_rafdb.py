"""
评估表情识别模型在 RAF-DB 数据集上的性能
"""

import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.append(str(Path(__file__).resolve().parents[1]))

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from src.models.expression_resnet import ExpressionResNet50

def evaluate_model(model_path, dataset_root):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 检查数据集是否存在
    if not Path(dataset_root).exists():
        print(f"错误: RAF-DB 数据集不存在于 {dataset_root}")
        print("请先下载 RAF-DB 数据集并解压到指定目录")
        return

    # 数据预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 加载数据集
    dataset = datasets.ImageFolder(root=dataset_root, transform=transform)
    print("RAF-DB 数据集类别:", dataset.classes)
    print("数据集大小:", len(dataset))

    # 创建数据加载器
    data_loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    # 创建模型
    model = ExpressionResNet50(num_classes=len(dataset.classes), pretrained=False).to(device)

    # 加载模型权重
    if Path(model_path).exists():
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"✅ 已加载模型权重: {model_path}")
    else:
        print(f"❌ 未找到模型权重: {model_path}")
        return

    # 评估模型
    model.eval()
    correct = 0
    total = 0
    class_correct = {cls: 0 for cls in dataset.classes}
    class_total = {cls: 0 for cls in dataset.classes}

    print("\n开始评估模型...")

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()

            # 按类别统计
            for i in range(len(labels)):
                label = labels[i].item()
                pred = preds[i].item()
                class_name = dataset.classes[label]
                class_total[class_name] += 1
                if pred == label:
                    class_correct[class_name] += 1

    # 计算准确率
    accuracy = 100.0 * correct / total
    print(f"\n模型在 RAF-DB 数据集上的准确率: {accuracy:.2f}%")

    # 按类别输出准确率
    print("\n按类别准确率:")
    for class_name in dataset.classes:
        if class_total[class_name] > 0:
            class_acc = 100.0 * class_correct[class_name] / class_total[class_name]
            print(f"{class_name}: {class_acc:.2f}% ({class_correct[class_name]}/{class_total[class_name]})")

    # 检查是否达到要求
    if accuracy >= 75.0:
        print("\n✅ 表情识别准确率超过 75%，满足毕设要求！")
    else:
        print("\n❌ 表情识别准确率未达到 75%，需要调整模型或训练参数。")

    return accuracy

def main():
    # 默认模型路径
    default_model_path = "expression_resnet50_rafdb_finetuned.pth"
    # 默认数据集路径
    default_dataset_root = "data/RAF-DB"

    # 解析命令行参数
    import argparse
    parser = argparse.ArgumentParser(description="评估表情识别模型在 RAF-DB 数据集上的性能")
    parser.add_argument("--model", type=str, default=default_model_path, help="模型权重文件路径")
    parser.add_argument("--dataset", type=str, default=default_dataset_root, help="RAF-DB 数据集路径")
    args = parser.parse_args()

    # 评估模型
    evaluate_model(args.model, args.dataset)


if __name__ == "__main__":
    main()