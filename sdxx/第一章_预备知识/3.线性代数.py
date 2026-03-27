
'''
0维张量 = 标量  (一个孤零零的数字。它只有大小，没有方向)

1维张量 = 向量  (比如x = [180, 70, 25]$（比如一个人的身高、体重、年龄）)

2维张量 = 矩阵

3维及以上 = 高维张量

他们全都是张量
'''

import torch,numpy as np
from sympy import shape

#标量由只有一个元素的张量表示
x = torch.tensor(3.0)
y = torch.tensor(2.0)

print(x + y, x * y, x / y, x**y)
print('__'*50)


#向量
x1=np.arange(4)
print(x1,x1[2])
x2=torch.arange(4)
print(x2,x2[2],len(x2),shape(x2),x2.shape)#对于任意维度大于等于1的张量X,Python的内置函数len(X)总是固定对应于它的第0轴（axis=0)的长度,对标量会报错
print('__'*50)

#矩阵
A=torch.arange(20).reshape(4,5)
print(A)
print(A.T)#A的转置矩阵

B=A.clone()
print(A*B)#两个矩阵相乘是对应位置相乘，叫Hadamard积
print(2+A)
print(0*A)
print(1/A)#张量乘以或加上一个标量不会改变张量的形状，其中张量的每个元素都将与标量相加或相乘
print(A.sum())#求和，返回标量
print(A)
print(A.sum(axis=1))#沿着列求和，保留行数
print(A.sum(axis=0))#沿着行求和，保留列数
print(A.sum(axis=[0,1]))#同时沿着行和列求和，等价于sum()
print(A.float().mean())#计算平均值
print(A/A.sum(axis=1))
print('---'*50)

C=torch.tensor([1,1,1,1])
D=torch.tensor([2,2,2,2])
print(sum(C*D))#点积，对应位置相乘然后求和
print(C*D)
print('---'*50)


#范数
#1.l2范数，表示n维向量，各个元素平方和的平方根
x3=torch.tensor([3.,-4.])
print(x3.norm())
print(torch.norm(x3))#这两种方法求l2范数是一个效果
#2.l1范数，表示n维向量，各个元素绝对值之和
print(x3.abs().sum())
#3.f范数，对于矩阵，对矩阵元素求和后在开方
print(torch.tensor([[2.,2.,2.],[1,1,1]]).norm())