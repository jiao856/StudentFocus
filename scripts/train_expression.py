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

    dataset_root = "data/expression_dataset"
    pretrained_path = "expression_resnet50_fer.pth"

    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor()
    ])

    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    full_dataset = datasets.ImageFolder(root=dataset_root)
    print("Classes:", full_dataset.classes)
    print("Class to idx:", full_dataset.class_to_idx)
    print("Dataset size:", len(full_dataset))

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

    train_loader = DataLoader(
        train_subset,
        batch_size=8,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=8,
        shuffle=False,
        num_workers=0
    )

    model = ExpressionResNet50(num_classes=len(full_dataset.classes), pretrained=False).to(device)

    # 加载 FER 训练好的基础模型
    if Path(pretrained_path).exists():
        state_dict = torch.load(pretrained_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        print(f"✅ 已加载 FER 基础模型: {pretrained_path}")
    else:
        print(f"⚠ 未找到预训练模型: {pretrained_path}")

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

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-4
    )

    epochs = 15
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    best_model_path = "expression_resnet50_fer_finetuned.pth"

    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")

        # ===== Train =====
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

        # ===== Val =====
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

        print(
            f"Train Loss: {epoch_train_loss:.4f} | "
            f"Train Acc: {epoch_train_acc:.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f} | "
            f"Val Acc: {epoch_val_acc:.2f}%"
        )

        if epoch_val_acc > best_acc:
            best_acc = epoch_val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            torch.save(best_model_wts, best_model_path)
            print(f"✅ 保存当前最佳模型到: {best_model_path}")

    print(f"\n微调完成，最佳验证准确率: {best_acc:.2f}%")

    model.load_state_dict(best_model_wts)
    torch.save(model.state_dict(), "expression_resnet50_fer_finetuned_last.pth")
    print("最终模型已保存到: expression_resnet50_fer_finetuned_last.pth")


if __name__ == "__main__":
    main()