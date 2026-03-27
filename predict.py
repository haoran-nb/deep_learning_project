import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import matplotlib.pyplot as plt  # 引入绘图库

# --------------------------
# 1. 配置参数
# --------------------------
MODEL_PATH = 'cat_dog_model.pth'
IMG_SIZE = 128
CLASSES = {0: 'Cat', 1: 'Dog'}  # 修改一下显示名称，方便阅读

# ❗ 测试图片路径
IMG_PATH = '222.png'


# --------------------------
# 2. 定义模型 (保持不变)
# --------------------------
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * (IMG_SIZE // 8) * (IMG_SIZE // 8), 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# --------------------------
# 3. 新增：展示结果的函数
# --------------------------
def show_image_result(img_path, prediction_text, confidence):
    """
    使用 Matplotlib 弹窗显示图片和预测结果
    """
    # 读取原始图片用于展示
    img = Image.open(img_path)

    # 创建一个图表
    plt.figure(figsize=(6, 6))
    plt.imshow(img)

    # 设置标题：显示预测结果和置信度
    plt.title(f"Result: {prediction_text}\nConfidence: {confidence:.2f}%",
              fontsize=14, color='blue', fontweight='bold')

    # 隐藏坐标轴
    plt.axis('off')

    # 显示弹窗 (这会阻塞程序，直到你关闭窗口)
    plt.show()


# --------------------------
# 4. 主预测逻辑
# --------------------------
def predict():
    if not os.path.exists(IMG_PATH):
        print(f"❌ 找不到图片: {IMG_PATH}")
        return

    device = torch.device("cpu")

    # 加载模型
    try:
        model = SimpleCNN().to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    # 预处理
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    image = Image.open(IMG_PATH).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)

    # 推理
    with torch.no_grad():
        output = model(input_tensor)
        predicted_idx = torch.argmax(output, dim=1).item()
        probs = torch.softmax(output, dim=1)
        confidence = probs[0][predicted_idx].item() * 100

    result_text = CLASSES[predicted_idx]

    # 控制台打印文本信息
    print("-" * 30)
    print(f"🖼️  图片: {IMG_PATH}")
    print(f"🤖 预测: {result_text}")
    print(f"📊 确信: {confidence:.2f}%")
    print("-" * 30)
    print("正在打开图片窗口...")

    # ✅ 调用展示函数 (弹窗显示图片)
    show_image_result(IMG_PATH, result_text, confidence)


if __name__ == '__main__':
    predict()