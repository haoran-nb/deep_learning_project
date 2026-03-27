import torch
from torch import nn
from torch.utils import data
import os
import pandas as pd
import torch


url='https://raw.githubusercontent.com/ddm3114/anaylsis-on-second-hand-houseing-price-from-anjvke/refs/heads/main/anjvke/house_data.csv'
df = pd.read_csv(url)
#打印全部列
pd.set_option('display.max_columns', None)
# 告诉 Pandas：把控制台当成一个很宽的屏幕，不要随便换行
pd.set_option('display.width', 1000)
print(df.head())

# ==========================================
# 开始硬核数据预处理
# ==========================================

# 1. 拆分目标变量 (标签 y) 和 预测线索 (特征 X)
# 技巧：真实的房价动辄几百万，算均方误差时平方一下会变成天文数字，极易导致梯度爆炸（nan）。
# 所以我们把 Price 单独提出来，并且除以 10000，让模型预测目标变成“多少万元”。
labels_raw = df['Price'].values.reshape(-1, 1) / 10000.0
features_raw = df.drop('Price', axis=1) # 把 Price 这一列扔掉，剩下的全当特征

# 2. 魔法翻译：处理汉字/拼音和布尔值 (One-Hot 独热编码)
# 神经网络只懂数字。这行代码会自动把文字（比如不同区）拆分成独立的特征列，并把 True/False 转换掉。
features_processed = pd.get_dummies(features_raw, dummy_na=False)
features_processed = features_processed.astype(float) # 强制把所有内容洗成浮点数 (1.0 和 0.0)

# 3. 救命绝招：特征标准化 (Standardization)
# 极其致命的问题：你的数据里，Year是2011级别的大数，Floor是1级别的小数。如果直接乘权重，大数会彻底掩盖小数的作用。
# 这行代码用公式 (x - 均值)/标准差，把所有特征强行压缩到 0 附近，确保它们都在同一个起跑线上！
features_processed = features_processed.apply(lambda x: (x - x.mean()) / (x.std() + 1e-8))

# 4. 移交军权：变身 PyTorch 张量
features = torch.tensor(features_processed.values, dtype=torch.float32)
labels = torch.tensor(labels_raw, dtype=torch.float32)

# ==========================================
# 验收预处理成果
# ==========================================
print("\n=== 预处理大功告成 ===")
print(f"特征张量 X 的形状: {features.shape} (即 {features.shape[0]} 套房子，每套 {features.shape[1]} 个数字特征)")
print(f"标签张量 y 的形状: {labels.shape}")
print(f"看！第一套房子的特征全变成纯数字了:\n{features[0]}")
# 打印出裂变后的所有列名（特征名字）
print("裂变后的 25 个特征分别是：")
print(features_processed.columns.tolist())




'''数据打包'''
dataset=data.TensorDataset(features,labels)
data_iter=data.DataLoader(dataset,batch_size=20,shuffle=True)

"前向传播"
net=nn.Sequential(nn.Linear(features.shape[1],1))

'''损失函数'''#拿机器刚算出来的预测值y^，和现实世界中真正的标准答案y碰一碰，算出一个差距（比如均方误差 MSE）
loss=nn.MSELoss()#计算均方误差使用的是MSELoss类，也称为平方l2范数。 默认情况下，它返回所有样本损失的平均值

'''优化器SGD算法'''
trainer=torch.optim.SGD(net.parameters(),lr=0.01)

'''训练'''
epoches=10
for epoch in range(epoches):
    for X,y in data_iter:
        #计算预测值与真实值的损失值,数据X从输入端进去，顺着网络一层层往下流，
# 模型拿着目前的进行一连串的矩阵运算，最终在输出端吐出一个预测结果y^。这就是机器在“盲猜”
        l=loss(net(X),y)
        #梯度清零
        trainer.zero_grad()
        #反向传播,精准地算出：在这个巨大的损失值里，w贡献了多少错误，b贡献了多少错误（这就是梯度）
        l.backward()
        #优化,优化参数，学习新的 $w$ 和 $b$
        # 此时，梯度已经悄悄写进了参数的 .grad 属性里
        trainer.step()
    l=loss(net(features),labels)
    print(f'epoch: {epoch+1:02d}, 误差(万元/平米的平方): {l:f}')


print(f"{'-'*50}完成训练{'-'*50}")
# 现实中没有 true_w 和 true_b 了，我们直接看看模型自己摸索出的规律！
print(f"模型学到的基础起步价 b: {net[0].bias.data.item():.4f} 万元")
print(f"模型学到的 25 个特征的定价 w: \n{net[0].weight.data}")

# # 最好玩的一步：随便抽第 1 套房子，让它现场估价！
# print(f"\n第一套房子真实成交价：{labels[0].item():.2f} 万元")
# print(f"AI 估算的第一套房价：{net(features[0]).item():.2f} 万元")

