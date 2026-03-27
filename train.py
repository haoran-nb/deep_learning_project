import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import os

# --------------------------
# 1. 配置参数
# --------------------------
# 使用原始字符串 (r"...") 来确保 Windows 反斜杠不被错误地解释为转义字符
DATA_DIR = r'D:\dataset\train'  # 您的图片数据路径
BATCH_SIZE = 32  # 每批处理的图片数量
LEARNING_RATE = 0.001  # 学习率
EPOCHS = 10  # 训练轮数
IMG_SIZE = 128  # 图片统一缩放大小 (128x128)
MODEL_PATH = 'cat_dog_model.pth'  # 模型保存路径

# ❗ 修改点 2: 强制使用 CPU
# 强制将设备设置为 CPU，以避免 DLL 加载错误 (WinError 1114)
device = torch.device("cpu")
print(f"使用设备: {device}")


# --------------------------
# 2. 数据预处理与加载
# --------------------------
# 定义图片变换：调整大小 -> 转为Tensor -> 归一化
#
data_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# 加载数据集
try:
    # 确保 DATA_DIR 包含 'cats' 和 'dogs' 子文件夹
    full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=data_transform)
    # 类别索引将根据文件夹名称自动分配，例如：{'cats': 0, 'dogs': 1}
    print(f"类别索引: {full_dataset.class_to_idx}")
except Exception as e:
    print(f"错误: 找不到数据集路径 '{DATA_DIR}' 或文件夹结构不正确。请确认路径下有 'cats' 和 'dogs' 子文件夹。")
    print(f"原始错误信息: {e}")
    exit()

# 划分训练集和加载器
train_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=True)


# --------------------------
# 3. 定义 CNN 模型
# --------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        # 卷积层提取特征
        self.features = nn.Sequential(
            # Conv1: 输入3通道(RGB)，输出16通道
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 图片变 64x64
            # Conv2: 输入16通道，输出32通道
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),  # 图片变 32x32
            # Conv3: 输入32通道，输出64通道
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 图片变 16x16
        )
        # 全连接层分类
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (IMG_SIZE // 8) * (IMG_SIZE // 8), 128),  # 计算扁平化后的维度
            nn.ReLU(),
            nn.Linear(128, 2) ) # 输出2个类别 (猫, 狗)
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# 初始化模型
model = SimpleCNN().to(device)

# --------------------------
# 4. 定义损失函数和优化器
# --------------------------
# 损失函数使用交叉熵
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# --------------------------
# 5. 开始训练循环
# --------------------------
print("开始训练...")
for epoch in range(EPOCHS):
    model.train() # 设置为训练模式
    running_loss = 0.0
    for i, data in enumerate(train_loader, 0):
        inputs, labels = data
        # 将数据移动到 CPU
        inputs, labels = inputs.to(device), labels.to(device)

        # 梯度清零
        optimizer.zero_grad()

        # 前向传播 + 计算损失 + 反向传播
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    # 打印每轮的平均损失
    print(f"[Epoch {epoch + 1}/{EPOCHS}] Loss: {running_loss / len(train_loader):.4f}")

print("训练完成！")

# --------------------------
# 6. 保存模型
# --------------------------
# 保存模型的权重字典
torch.save(model.state_dict(), MODEL_PATH)
print(f"模型已保存至: {MODEL_PATH}")