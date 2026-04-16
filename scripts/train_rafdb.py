"""
在 RAF-DB 数据集上训练表情识别模型
"""

import sys
from pathlib import Path

# 添加项目根目录到 Python 路径
sys.path.append(str(Path(__file__).resolve().parents[1]))

import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

from src.models.expression_resnet import ExpressionResNet50

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # RAF-DB 数据集路径
    # 注意：需要先下载并解压 RAF-DB 数据集
    # 下载地址：http://www.whdeng.cn/RAF/model1.html
    dataset_root = "data/RAF-DB"
    
    # 检查数据集是否存在
    if not Path(dataset_root).exists():
        print(f"错误: RAF-DB 数据集不存在于 {dataset_root}")
        print("请先下载 RAF-DB 数据集并解压到指定目录")
        return

    # 数据预处理
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # 加载数据集
    full_dataset = datasets.ImageFolder(root=dataset_root)
    print("RAF-DB 数据集类别:", full_dataset.classes)
    print("类别映射:", full_dataset.class_to_idx)
    print("数据集大小:", len(full_dataset))

    # 划分训练集和验证集
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    train_indices, val_indices = random_split(
        range(len(full_dataset)),
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_dataset = datasets.ImageFolder(root=dataset_root, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=dataset_root, transform=val_transform)

    train_subset = torch.utils.data.Subset(train_dataset, train_indices.indices)
    val_subset = torch.utils.data.Subset(val_dataset, val_indices.indices)

    # 创建数据加载器
    train_loader = DataLoader(
        train_subset,
        batch_size=16,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=16,
        shuffle=False,
        num_workers=0
    )

    # 创建模型
    model = ExpressionResNet50(num_classes=len(full_dataset.classes), pretrained=True).to(device)

    # 冻结前面层，只微调高层和分类层
    for param in model.stem.parameters():
        param.requires_grad = False
    for param in model.layer1.parameters():
        param.requires_grad = False
    for param in model.layer2.parameters():
        param.requires_grad = False

    for param in model.layer3.parameters():
        param.requires_grad = True
    for param in model.layer4.parameters():
        param.requires_grad = True
    for param in model.se.parameters():
        param.requires_grad = True
    for param in model.fc.parameters():
        param.requires_grad = True

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4, weight_decay=1e-5
    )

    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.1)

    # 训练参数
    epochs = 30
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    best_model_path = "expression_resnet50_rafdb_finetuned.pth"

    print("\n开始在 RAF-DB 数据集上训练表情识别模型...")

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        # ===== 训练阶段 =====
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (preds == labels).sum().item()

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = 100.0 * train_correct / train_total

        # ===== 验证阶段 =====
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (preds == labels).sum().item()

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = 100.0 * val_correct / val_total

        # 更新学习率
        scheduler.step(epoch_val_loss)

        print(
            f"Train Loss: {epoch_train_loss:.4f} | "
            f"Train Acc: {epoch_train_acc:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f} | "
            f"Val Acc: {epoch_val_acc:.2f}%"
        )

        # 保存最佳模型
        if epoch_val_acc > best_acc:
            best_acc = epoch_val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(best_model_wts, best_model_path)
            print(f"✅ 保存当前最佳模型到: {best_model_path}")

            # 检查是否达到目标准确率
            if best_acc >= 75.0:
                print(f"🎉 达到目标准确率 {best_acc:.2f}%，超过 75%！")

    print(f"\nRAF-DB 数据集训练完成，最佳验证准确率: {best_acc:.2f}%")

    # 加载最佳模型并保存
    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), "expression_resnet50_rafdb_finetuned_last.pth")
    print("最终模型已保存到: expression_resnet50_rafdb_finetuned_last.pth")

    # 验证最佳模型
    print("\n使用最佳模型进行最终验证...")
    model.eval()
    final_correct = 0
    final_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            final_total += labels.size(0)
            final_correct += (preds == labels).sum().item()

    final_acc = 100.0 * final_correct / final_total
    print(f"最终验证准确率: {final_acc:.2f}%")

    if final_acc >= 75.0:
        print("✅ 表情识别准确率超过 75%，满足毕设要求！")
    else:
        print("❌ 表情识别准确率未达到 75%，需要调整模型或训练参数。")


if __name__ == "__main__":
    main()