import torch

# 检查PyTorch版本
print(f"PyTorch版本: {torch.__version__}")

# 检查CUDA是否可用
print(f"CUDA可用: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    # 检查CUDA版本
    print(f"CUDA版本: {torch.version.cuda}")
    # 检查GPU设备
    print(f"GPU设备数: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
else:
    print("当前使用的是CPU版本PyTorch")

# 检查cuDNN版本
if hasattr(torch.backends, 'cudnn'):
    print(f"cuDNN可用: {torch.backends.cudnn.is_available()}")
    if torch.backends.cudnn.is_available():
        print(f"cuDNN版本: {torch.backends.cudnn.version()}")

print("\n检查完成！")