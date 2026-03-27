import torch
from torch import nn
from torch.utils import data


true_w=torch.tensor([3.0,-6.0])
true_b=5.0
features=torch.randn(5000,2)
labels=(torch.matmul(features,true_w)+true_b).reshape(-1,1)
labels+=torch.randn(labels.shape)*0.01

"处理数据"
dataset=data.TensorDataset(features,labels)
data_iter=data.DataLoader(dataset,batch_size=10,shuffle=True)

"前向传播"
net=nn.Sequential(nn.Linear(2,1))

'''损失函数'''#拿机器刚算出来的预测值y^，和现实世界中真正的标准答案y碰一碰，算出一个差距（比如均方误差 MSE）
loss=nn.MSELoss()#计算均方误差使用的是MSELoss类，也称为平方l2范数。 默认情况下，它返回所有样本损失的平均值

'''优化器SGD算法'''
trainer=torch.optim.SGD(net.parameters(),lr=0.01)

'''训练'''
epoches=1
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
        print("w 的当前梯度:", net[0].weight.grad)
        print("b 的当前梯度:", net[0].bias.grad)
        trainer.step()
    l=loss(net(features),labels)
    print(f'epoch:{epoch+1},loss:{l:f}')


print(f"{'-'*50}完成训练{'-'*50}")
print(f"真实的w：{true_w},学习到的w：{net[0].weight.data.reshape(true_w.shape)}")
print(f"真实的b：{true_b},学习到的b：{net[0].bias.data.item()}")


