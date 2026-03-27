'''
对于李沐的softmax回归，我的理解是，比如识别猫鸡狗三个类别，首先用独热编码，将其分别表示为[1,0,0],[0,1,0],[0,0,1]，
然后通过特征与w和b的计算，分别算出，三个类别的oi，然后这个oi作为一个列向量输入到softmax函数，不管这个列向量的元素正负，
softmax都会使其变为正数，然后输出为一个预测值列向量，预测值最大的就是该模型的识别结果，然后计算交叉熵损失，
计算真实值与预测值的差值，可以使用梯度下降优化损失‘
'''

import torch
import torchvision
from torch.utils import data
from torchvision import transforms



# ==========================================
# 步骤 1：定义一个“格式转换器”
# ==========================================
# 电脑上的图片默认是 PIL 格式，像素值是 0~255。
# ToTensor() 会把图片变成 PyTorch 认识的张量（Tensor），并且自动把像素值缩小到 0~1 之间（方便模型消化）。
trans = transforms.ToTensor()

# ==========================================
# 步骤 2：下载“历年真题”和“期末考卷”
# ==========================================
# train=True  表示这是拿来给模型平时练习的题库（6万张）
# train=False 表示这是为了最后期末考试防作弊用的测试卷（1万张）
# download=True 表示如果电脑上没有，就自动去网上下载（第一次运行需要稍微等一会儿）
mnist_train = torchvision.datasets.FashionMNIST(
    root="../data", train=True, transform=trans, download=True)
mnist_test = torchvision.datasets.FashionMNIST(
    root="../data", train=False, transform=trans, download=True)

# ==========================================
# 步骤 3：把题库塞进 DataLoader 打包机
# ==========================================
# 之前算房价每次拿 10 个，现在是算图片，GPU 算力强，我们每次拿 256 个（batch_size 一般设为 2 的 n 次方）
batch_size = 256

train_iter = data.DataLoader(mnist_train, batch_size, shuffle=True)
test_iter = data.DataLoader(mnist_test, batch_size, shuffle=False) # 考试不需要打乱顺序

# ==========================================
# 步骤 4：抽出一批题来“验货”！（非常关键的一步）
# ==========================================
for X, y in train_iter:
    print(f"X (图片特征) 的形状: {X.shape}")
    print(f"y (真实标签) 的形状: {y.shape}")
    print(f"y (真实标签) 长这样: {y}")
    break # 摸底结束，赶紧打断，只看第一批 256 个就行











