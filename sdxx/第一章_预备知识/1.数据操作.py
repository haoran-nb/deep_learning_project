import torch

x = torch.arange(12)# arange 创建一个行向量 x,这个行向量包含以0开始的前12个整数，它们默认创建为整数,张量里的每一个值叫张量的元素
print(x)
print(x.numel())#张量大小，就是张量的元素个数，不论几维
print(x.shape)#张量格式，比如[2,6],[3],[3,3,3]

x1=x.reshape(2,6)#对张量x变形
print(x1)
x1=x.reshape(3,-1)#-1是让程序自己计算列的大小,（-1，6）也是自动计算行的大小
print(x1.sum())#对张量求和，会产生一个大小为一的张量


x2=torch.zeros(2,3,5)#创建全0张量
x3=torch.ones(2,3,5)#创建全一张量

x4=torch.randn(2,2)#randn是默认创建每个元素都从均值为0、标准差为1的标准高斯分布（正态分布），均值表示这些数的平均值，标准差表示这些数离均值的平均距离

x5=torch.tensor([[1,5,2],[5,3,8]])#指定张量内元素大小


#运算
print('-'*50)
x6=torch.tensor([6.0,4,2])#只要列表里有一个数是浮点数，PyTorch 为了保证精度统一，会把该张量所有的数都强行转换成浮点数
x7=torch.tensor([3,1,2])
print(x6+x7)
print(x6-x7)
print(x6*x7)
print(x6/x7)
print(x6 ** x7)
print(torch.exp(x7))#求e的次方
print(x6 > x7)#判断对应位置元素大小关系
print(x6 < x7)
print('-'*100)

#张量拼接
X = torch.arange(12, dtype=torch.float32).reshape((3,4))
Y = torch.tensor([[2.0, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
print(torch.cat((X, Y), dim=0) )
print(torch.cat((X, Y), dim=1))#dim=0,-1分别表示纵向和横向拼接
print(X==Y)#判断两个张量对应位置是否相等
