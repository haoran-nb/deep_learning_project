import torch
from torch import nn
from torch.utils import data
import pandas as pd
import numpy as np
import os

# ==========================================
# 💥 架构师级细节说明：
# 1. torch / nn：不需要多解释了，咱们要用它搭网络、算 Loss。
# 2. pandas：**今日主角！** 处理 CSV 表格、填充缺失值、处理文字特征全是它干。
# 3. numpy：Pandas 的底层依赖，用来做一些基础的数学计算（比如算 Loss）。
# 4. os：用来处理文件路径，让代码在不同电脑上都能跑通。
# ==========================================


# 1. 设定训练集和测试集的数据地址 (这里直接引用李沐老师放在 AWS 上的原始 CSV 数据)
DATA_URL_TRAIN = 'http://d2l-data.s3-accelerate.amazonaws.com/kaggle_house_pred_train.csv'
DATA_URL_TEST = 'http://d2l-data.s3-accelerate.amazonaws.com/kaggle_house_pred_test.csv'

# 2. 💥 降维打击！使用 Pandas 一句话读取 CSV 数据，并存储为 DataFrame 格式
print("🚀 正在从 AWS 原始地址读取 CSV 数据，请稍候...")
try:
    # **核心 API：pd.read_csv()**。它能自动把 CSV 里的每一列都分得明明白白。
    train_data = pd.read_csv(DATA_URL_TRAIN)
    test_data = pd.read_csv(DATA_URL_TEST)
    print("✅ 数据读取成功！")
except Exception as e:
    print(f"❌ 读取数据失败，请检查网络连接！错误信息：{e}")
    exit()




# 1. 先看一眼训练集和测试集的“身材 (Shape)”
# **核心 API: .shape** print(f'\n📊 训练集身材：{train_data.shape}') # 应该输出类似 (1460, 81)
print(f'📊 测试集身材：{test_data.shape}')   # 应该输出类似 (1459, 80)

# 💥 灵魂总结：
# 训练集有 1460 房子（行），81 个特征（列）。
# 测试集有 1459 房子（行），80 个特征（列）。
# **为什么少一列？** 因为测试集里没有最后一列神圣的“SalePrice（房价目标）”！那是我们要预测的东西！

# 2. 再看一眼具体长什么样（看前 4 间房子）
# **核心 API: .iloc[行, 列]**。我们取 0-3 行，0-3 列和倒数 3-倒数 1 列看看。
print("\n👀 看一眼训练集前 4 间房子的开头和结尾：")
# iloc 是基于位置索引切片，这里取 (前 4 行, 开头 4 列 和 结尾 3 列)
print(train_data.iloc[0:4, [0, 1, 2, 3, -3, -2, -1]])

# 💥 灵魂总结：
# 第一列是无用的 'Id'，我们必须删掉它，绝不能让模型记住 'Id' 来作弊。
# 数据里既有数字（'LotFrontage'），又有文字（'MSZoning'），机器听不懂文字！
# 最后一列是我们要预测的 'SalePrice'（房价）。

# 3. 再看一眼数据类型（dtypes）和缺失值
# **核心 API: .info()**
print("\n📜 看看训练集的数据结构：")
# print(train_data.info()) # 这一句输出太多，咱们简化一下

# 💥 灵魂总结：
# 你会在输出里看到 `float64`（小数）、`int64`（整数）和 `object`（纯文字/字符串）。
# 你还会看到很多列的 Non-Null Count 并不是 1460。这就意味着**大量的缺失值（NaN）出现了！** 比如很多房子的 Alley（小巷类型）都是空的，因为大部分房子压根没有小巷。神经网络听到 NaN 就会死机，我们必须治好它！



# 1. 剔除毒药：把训练集的第 1 列 (Id) 到倒数第 2 列取出（不带 SalePrice）
#    把测试集的第 1 列 (Id) 到最后一列取出。
# 2. 上下拼接：用 pd.concat 把它们拼成一个超级大表。
all_features = pd.concat((train_data.iloc[:, 1:-1], test_data.iloc[:, 1:]))

print(f"🔗 拼合后的数据大表身材：{all_features.shape}")
# 应该输出类似 (2919, 79)。你看，Id 和 SalePrice 都没了，只剩下纯粹的 79 个特征！





# 1. 找出所有“是数字”的列名 (剔除纯文字的 object 类型)
numeric_features = all_features.dtypes[all_features.dtypes != 'object'].index

# 2. 核心数学魔法：标准化！(当前值 - 均值) / 标准差
all_features[numeric_features] = all_features[numeric_features].apply(
    lambda x: (x - x.mean()) / (x.std()))

# 3. 填补黑洞：数据里有些数字是空的 (NaN)。
# 因为我们刚刚把数据的均值变成了 0，所以对于缺失值，我们直接填 0，这是极其科学的“中庸之道”。
all_features[numeric_features] = all_features[numeric_features].fillna(0)

print("⚖️ 数值特征标准化并填补完毕！所有数字现在都乖乖地在 0 附近了。")





# 核心 API：pd.get_dummies() 独热编码神器！
# dummy_na=True 的意思是：如果有个格子是空的(NaN)，我们不报错，而是把它也当成一种“特殊类别”！
all_features = pd.get_dummies(all_features, dummy_na=True)

# 强制将 True/False 布尔值转换为 1.0/0.0 的浮点数（PyTorch 只吃数字）
all_features = all_features.astype(float)

print(f"🔥 独热编码完毕！看看现在的身材：{all_features.shape}")
# 惊呆了吧！原来的 79 列，因为把文字拆成了很多列，瞬间膨胀到了 331 列！


# 获取原来训练集的行数 (1460 行)
n_train = train_data.shape[0]

# 把上半截切下来，变成 PyTorch 训练集特征矩阵 (1460, 331)
train_features = torch.tensor(all_features[:n_train].values, dtype=torch.float32)

# 把下半截切下来，变成 PyTorch 测试集特征矩阵 (1459, 331)
test_features = torch.tensor(all_features[n_train:].values, dtype=torch.float32)

# 把真正的房价答案 (SalePrice) 单独提出来，变成标签矩阵 (1460, 1)
train_labels = torch.tensor(
    train_data.SalePrice.values.reshape(-1, 1), dtype=torch.float32)

print("🎯 手术大功告成！Pandas 矩阵已完美转换为 PyTorch Tensors，准备进入神经网络炼丹炉！")





# 获取输入特征的维度 (咱们刚才辛苦洗出来的 331 列)
in_features = train_features.shape[1]

# 定义一个函数来生成网络 (为什么要用函数？因为等会做 K折交叉验证时，需要不断地重新生成新模型)
def get_net():
    # 极其大道至简：没有隐藏层，没有 ReLU，直接 331 个特征怼出 1 个房价！
    net = nn.Sequential(
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(256,128),
        nn.ReLU(),
        nn.Dropout(p=0.1),
        nn.Linear(128,1)

    )
    return net

# 裁判 1 号：平时训练用的“平方损失 (MSE)”
# 为什么不用之前衣服分类的 CrossEntropyLoss？因为现在是算具体的多少钱（回归问题），不是做分类！
loss = nn.MSELoss()


# 裁判 2 号：Kaggle 比赛专用的评估函数 (计算相对误差)
def log_rmse(net, features, labels):
    net.eval()
    # 💥 救命稻草：torch.clamp() 夹逼函数
    # 咱们现在用的是简单的线性网络，这玩意儿有时候脑子抽风，会预测出“房价是负数（比如 -5万）”！
    # 在数学上，对负数取对数 log(-5) 会直接爆炸变成 NaN！模型当场死亡！
    # 所以我们强行规定：只要你预测的房价小于 1，我就统统按 1 来算。
    clipped_preds = torch.clamp(net(features), 1, float('inf'))

    # 极其冷酷的 Kaggle 公式：预测值和真实值都取对数 (log)，然后再算差距 (loss)，最后开根号 (sqrt)
    rmse = torch.sqrt(loss(torch.log(clipped_preds), torch.log(labels)))


    net.train()
    # .item() 是为了把 PyTorch 的 Tensor 变成普通的 Python 数字，防止内存泄漏
    return rmse.item()

print("⚖️ 炼丹炉组装完毕，Kaggle 毒舌裁判已就位！")


# ==========================================
# 4.1 核心训练引擎
# ==========================================
def train(net, train_features, train_labels, test_features, test_labels,
          num_epochs, learning_rate, weight_decay, batch_size):
    # 记录每一遍的成绩
    train_ls, test_ls = [], []

    # 把特征和标签打包成迭代器 (一次吐出 batch_size 个)
    dataset = data.TensorDataset(train_features, train_labels)
    train_iter = data.DataLoader(dataset, batch_size, shuffle=True)

    # 💥 鸟枪换炮：使用极其智能的 Adam 优化器，并引入税务局 (weight_decay)
    optimizer = torch.optim.Adam(net.parameters(),
                                 lr=learning_rate,
                                 weight_decay=weight_decay)

    for epoch in range(num_epochs):
        for X, y in train_iter:
            optimizer.zero_grad()  # 掏空口袋
            l = loss(net(X), y)  # 裁判算误差 (MSE)
            l.backward()  # 追责求导
            optimizer.step()  # 挨打更新

        # 每一遍考完，用咱们手写的 Kaggle 毒舌裁判 (Log-RMSE) 算一下真实百分比误差
        train_ls.append(log_rmse(net, train_features, train_labels))
        # 如果有模拟考卷 (test_labels)，也顺便测一下
        if test_labels is not None:
            test_ls.append(log_rmse(net, test_features, test_labels))

    return train_ls, test_ls


# ==========================================
# 4.2 K折交叉验证切卷子器 (切分数据的底层逻辑，不需要死抠每一行)
# ==========================================
def get_k_fold_data(k, i, X, y):
    assert k > 1
    fold_size = X.shape[0] // k
    X_train, y_train = None, None
    for j in range(k):
        # 切出一块 slice
        idx = slice(j * fold_size, (j + 1) * fold_size)
        X_part, y_part = X[idx, :], y[idx]
        if j == i:
            X_valid, y_valid = X_part, y_part  # 留作期末考试
        elif X_train is None:
            X_train, y_train = X_part, y_part
        else:
            X_train = torch.cat([X_train, X_part], 0)  # 剩下的拼起来当平时作业
            y_train = torch.cat([y_train, y_part], 0)
    return X_train, y_train, X_valid, y_valid


def k_fold(k, X_train, y_train, num_epochs, learning_rate, weight_decay, batch_size):
    train_l_sum, valid_l_sum = 0, 0
    for i in range(k):
        data = get_k_fold_data(k, i, X_train, y_train)
        net = get_net()  # ⚠️ 极其关键：每次切完卷子，都要换一台全新的干净机器！

        # 丢进炼丹炉
        train_ls, valid_ls = train(net, *data, num_epochs, learning_rate,
                                   weight_decay, batch_size)

        # 记录最后一遍的成绩
        train_l_sum += train_ls[-1]
        valid_l_sum += valid_ls[-1]

        print(f'第 {i + 1} 折 | '
              f'平时作业误差 (Log-RMSE): {float(train_ls[-1]):f} | '
              f'模拟考误差 (Log-RMSE): {float(valid_ls[-1]):f}')

    return train_l_sum / k, valid_l_sum / k



# ==========================================
# 4.3 终极点火指令
# ==========================================
k, num_epochs, lr, weight_decay, batch_size = 5, 100, 0.01, 0.01, 64

print(f"\n🔥 启动 {k} 折交叉验证炼丹大阵！")
print(f"⚙️ 超参数配置：Epochs={num_epochs}, 学习率={lr}, 扣税率={weight_decay}, 批大小={batch_size}")

train_l, valid_l = k_fold(k, train_features, train_labels, num_epochs, lr,
                          weight_decay, batch_size)

print(f'\n🏆 终极成绩单：{k}-折 平均平时误差: {float(train_l):f}, 平均模拟考误差: {float(valid_l):f}')