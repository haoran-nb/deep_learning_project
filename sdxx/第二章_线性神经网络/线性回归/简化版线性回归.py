import  torch
from torch.utils import data


true_w=torch.tensor([3.88,-2.33])
true_b=0.98

#生成1000个随机的特征样本x(比如1000套房子的面积和房龄)，1000行2列
features=torch.randn(1000,2)


#按照真实规律计算出完美的y=wx+b,matmul会把每一套房子的面积乘以 $w_1$，房龄乘以 $w_2$，然后加起来。这 1000 套房子是同时并发计算的！
labels=(torch.matmul(features,true_w)+true_b).reshape(-1,1)

#加入正态分布噪音(模拟现实不可控因素),让数据不要太完美
labels+=torch.randn(labels.shape)*0.01


'''把特征和标签打包成一个“数据集”'''
dataset = data.TensorDataset(features, labels)
# 扔进 DataLoader，告诉它每次拿 10 个，并且打乱顺序 (shuffle=True)
data_iter = data.DataLoader(dataset, batch_size=10, shuffle=True)


'''这一行代码不仅把w和b给你建好了，连梯度追踪都默认打开了，前向传播Xw+b的公式也缝在里面了'''
from torch import nn
# nn.Linear(输入特征数, 输出结果数)
# 2 代表输入面积和房龄，1 代表输出一个房价
net = nn.Sequential(nn.Linear(2, 1))


'''定义损失：MSELoss 就是咱们刚才写的均方误差（平方损失）'''
loss = nn.MSELoss()


'''定义优化器：直接掏出 SGD 现成算法'''
# net.parameters() 就是告诉优化器：“去模型里把 w 和 b 揪出来归你管”
trainer = torch.optim.SGD(net.parameters(), lr=0.03)


''''训练大循环的“神级重构”'''
num_epochs = 3
for epoch in range(num_epochs):
    for X, y in data_iter:
        # 1. 算预测值和损失 (前向传播)
        l = loss(net(X), y)

        # 2. 梯度清零 (极其重要！对应你之前的 param.grad.zero_())
        trainer.zero_grad()

        # 3. 反向传播算梯度 (对应你之前的 l.sum().backward())
        l.backward()

        # 4. 优化器迈步更新参数 (对应你之前写的那个挨打长记性的 sgd 函数)
        trainer.step()

    # 期末考试摸底
    l = loss(net(features), labels)
    print(f'epoch {epoch + 1}, loss {l:f}')

# ==========================================
# 终极开箱验货时刻！
# ==========================================
print("\n--- 见证奇迹的时刻 ---")
print(f"真实 w: {true_w}")
print(f"学到 w: {net[0].weight.data.reshape(true_w.shape)}")
print(f"真实 b: {true_b}")
print(f"学到 b: {net[0].bias.data.item()}")