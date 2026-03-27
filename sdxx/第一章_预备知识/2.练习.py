import torch
from torch.utils import data
from torch import nn

true_w=torch.tensor([5.0,-3.0])
true_b=0.88
features=torch.randn(2000,2)
labels=(torch.matmul(features,true_w)+true_b).reshape(-1,1)
labels+=torch.randn(labels.shape)*0.01

'''打包数据'''
dataset=data.TensorDataset(features,labels)
data_iter=data.DataLoader(dataset,batch_size=20,shuffle=True)

'''前向传播'''
net=nn.Sequential(nn.Linear(2,1))

'''损失函数'''
loss=nn.MSELoss()

'''优化器SGD算法'''
trainer=torch.optim.SGD(net.parameters(),lr=0.03)

'''训练'''
epochs=3
for epoch in range(epochs):
    for X,y in data_iter:
        #计算损失值
        l=loss(net(X),y)

        #梯度清零
        trainer.zero_grad()

        #反向传播
        l.backward()

        #优化
        trainer.step()
    #结束一轮训练，对模型准确度评估
    l=loss(net(features),labels)
    print(f'epoch:{epoch+1},loss:{l:f}')

print(f"{'-'*50}完成训练{'-'*50}")
print(f"真实的w：{true_w},学习到的w：{net[0].weight.data.reshape(true_w.shape)}")
print(f"真实的b：{true_b},学习到的b：{net[0].bias.data.item()}")











