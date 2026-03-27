import torch
from torch import nn
import torchvision
from torchvision import transforms
from torch.utils import data


# ==========================================
# 1. 备弹：原汁原味的 PyTorch 数据加载 (踢开 d2l)
# ==========================================
def load_data_fashion_mnist(batch_size):#封装数据获取逻辑，形参是一个批次的大小
    trans = transforms.ToTensor()#变换格式和归一化，将图片转为张量，将像素值缩放到0.0到1.0之间
    mnist_train = torchvision.datasets.FashionMNIST(
        root="../data", train=True, transform=trans, download=True)#下载/加载数据集
    mnist_test = torchvision.datasets.FashionMNIST(
        root="../data", train=False, transform=trans, download=True)
    return (data.DataLoader(mnist_train, batch_size, shuffle=True),
            data.DataLoader(mnist_test, batch_size, shuffle=False))#返回迭代器，训练时要打乱顺序，测试时不打乱


batch_size = 300#一批处理300张图片
train_iter, test_iter = load_data_fashion_mnist(batch_size)#就是上面函数返回的两个迭代器

# ==========================================
# 2. 架炮：PyTorch 降维打击 (十行代码抵百行)
# ==========================================
# 极其优雅的流水线：拍扁 -> 算 10 个得分

'''两层隐藏层的多层感知机'''
net = nn.Sequential(
    nn.Flatten(),#将28像素*28像素的图片拍扁为784个元素的行向量
    #nn.Linear(a,b),a,b形参分别表示我接收到了多少报告，我要向下一层发送多少报告
    nn.Linear(784, 256),#第一层w1(784*256)，b1是256个元素的行向量，256是该层的经理数
    nn.ReLU(),#激活函数
    nn.Dropout(p=0.5),#暂退法，该层会有随机的一半神经元不工作
    #如果所有经理都在岗，他们可能会形成某种“小团体依赖”（共适应性）。比如经理 A 总是依赖经理 B 的判断

    nn.Linear(256,128),#第二层w2(256*128)，b2,这一层有128个经理数
    nn.ReLU(),
    nn.Dropout(p=0.2),#该层会有随机的20%神经元不工作
    nn.Linear(128,10)#输出层，输出原始评分，进入损失函数评估，然后优化
)

# 给网络塞一点初始随机数，对初始的权重矩阵w随机赋值，然后保证是方差为0.01均值为0
def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.normal_(m.weight, std=0.01)

net.apply(init_weights)

# 终极魔法滤镜 (把 Softmax 和对数惩罚完美融合，防死机防报错)
loss = nn.CrossEntropyLoss()

# 现成的包工头
trainer = torch.optim.SGD(net.parameters(), lr=0.1)

# ==========================================
# 3. 阅卷：咱们自己写的人类计分板 (极简版)
# ==========================================
def accuracy(y_hat, y):
    if len(y_hat.shape) > 1 and y_hat.shape[1] > 1:
        y_hat = y_hat.argmax(axis=1)  # 选出得分最高的那件衣服
    cmp = y_hat.type(y.dtype) == y
    return float(cmp.type(y.dtype).sum())

def evaluate_accuracy(net, data_iter):
    net.eval()  # 开启考试模式 (防作弊)
    correct, total = 0.0, 0.0
    with torch.no_grad():  # 拔掉监控探头，不更新参数
        for X, y in data_iter:
            correct += accuracy(net(X), y)
            total += y.numel()
    return correct / total

# ==========================================
# 4. 点火：PyTorch 标准训练大循环
# ==========================================
num_epochs = 30
print("🚀 纯血 PyTorch 工业炼丹炉启动！全自动框架发车...")

for epoch in range(num_epochs):
    net.train()  # 开启训练模式
    total_loss, total_acc, total_samples = 0.0, 0.0, 0.0

    for X, y in train_iter:
        trainer.zero_grad()  # 1. 掏空旧口袋
        y_hat = net(X)  # 2. 开炮算得分
        l = loss(y_hat, y)  # 3. 裁判给惩罚
        l.backward()  # 4. 算责任 (反向传播)
        trainer.step()  # 5. 挨打长记性 (更新旋钮)

        # 记录战况 (.item() 防止内存泄漏)
        # 注意：这里的 l 是这一批 256 个数据的平均损失，所以要乘以 y.numel() 还原成总损失
        total_loss += l.item() * y.numel()
        total_acc += accuracy(y_hat, y)
        total_samples += y.numel()

    # 算这一遍的平均分
    train_loss = total_loss / total_samples
    train_acc = total_acc / total_samples
    test_acc = evaluate_accuracy(net, test_iter)  # 期末考试

    print(f'第 {epoch + 1} 遍看完 | '
          f'训练集 Loss: {train_loss:.3f} | '
          f'训练集准确率: {train_acc:.3f} | '
          f'🎉 期末考试准确率: {test_acc:.3f}')