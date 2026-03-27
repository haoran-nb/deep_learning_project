import torch,random

'''生成带有噪音的随机'''
#真实规律
true_w=torch.tensor([3.88,-2.33])
true_b=0.98

#生成1000个随机的特征样本x(比如1000套房子的面积和房龄)，1000行2列
features=torch.randn(1000,2)

#按照真实规律计算出完美的y=wx+b,matmul会把每一套房子的面积乘以 $w_1$，房龄乘以 $w_2$，然后加起来。这 1000 套房子是同时并发计算的！
labels=torch.matmul(features,true_w)+true_b

#加入正态分布噪音(模拟现实不可控因素),让数据不要太完美
labels+=torch.randn(labels.shape)*0.01

print("随机生成的数据长这样:\n特征:",features[0],"\n标签:",labels[0])


'''分批次读取数据，小批量随机梯度下降'''
def data_iter(batch_size,features,labels):

    num_examples = len(features)
    #生成0-999的随机索引列表，打乱数据顺序
    indices=list(range(num_examples))#indices是0-999的列表顺序还没乱
    random.shuffle(indices)

    #每次挑选batch_size个数据出来
    for i in range(0,num_examples,batch_size):
        batch_indinces=torch.tensor(indices[i: min(i+batch_size,num_examples)])
        yield features[batch_indinces],labels[batch_indinces]#函数在这里暂停，并向外吐出10行用来学习的特征X，
        # 以及这10行对应的正确答案y。等你下次循环再来要数据时，我再接着吐下 10 行
batch_size=10


'''初始化白痴模型，给w，b随机赋值'''
w=torch.normal(0,0.01,size=(2,1),requires_grad=True)
b=torch.zeros(1,requires_grad=True)

'''定义核心公式（正向传播与损失）'''
#定义线性回归模型y=Xw+b
def linreg(X,w,b):
    return torch.matmul(X,w)+b

#定义平方损失函数L=0.5*（y_hat-y)^2
def squared_loss(y_hat,y):
    return ((y_hat-y.reshape(y_hat.shape))**2 )/ 2#注意把y变成和y_hat一样的形状再相减

#定义优化算法：小批量随机梯度下降SGD
def sgd(params,lr,batch_size):
    with torch.no_grad():#用 torch.no_grad() 是告诉 PyTorch，这几步只是在修改数值，不要把这几步也记入求导的账本里
        for param in params:#将参数打包到param内
            param-=lr*param.grad/batch_size#对一次的十个数据求平均梯度，避免极端值影响
            param.grad.zero_()#每次更新都要将梯度重置，防止累加

'''开始训练'''
lr=0.03#设置学习率（步子迈多大)
num_epochs=3#把数据多看几遍

for epoch in range(num_epochs):
    for X,y in data_iter(batch_size,features,labels):
        l=squared_loss(linreg(X,w,b),y)#前向传播，算预测值
        l.sum().backward()#反向传播
        sgd([w,b],lr,batch_size)#更新参数
    with torch.no_grad():
        train_1=squared_loss(linreg(features,w,b),labels)
        print(f'epoch{epoch+1},loss{float(train_1.mean()):f}')

print(f'\n真实 w: {true_w}, 学习到的 w: {w.reshape(true_w.shape)}')
print(f'真实 b: {true_b}, 学习到的 b: {b.item()}')















