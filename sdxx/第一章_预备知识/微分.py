
'''绘制y=x^3-1/x和在x=1处的切线'''

import numpy as np
import torch

# 导入 d2l 包中针对 PyTorch 优化的部分，并简写为 d2l
from d2l import torch as d2l

import matplotlib.pyplot as plt

# 然后直接调用里面的各种工具，比如画图：
# d2l.plot(x, y, xlabel='x', ylabel='y')

def f(x):#定义原方程
    return x*x*x-1/x

def tangent_line(x):#定义x=1处的切线方程
    return 4*x-4

x=np.arange(0.1,3.0,0.1)#生成x的取值范围

d2l.plot(x, [f(x), tangent_line(x)], 'x', 'y', legend=['f(x)', 'Tangent line (x=1)'])

#plt.show()

print('---'*50)


#梯度，就是多元函数每个自变量的偏导组成的向量


#自动微分
#标量对向量求导结果是向量
x=torch.tensor([0.,1,2,3])

print(x)

x.requires_grad_(True)  # 等价于x=torch.arange(4.0,requires_grad=True)，申请一块空间去存储函数的梯度
# x.requires_grad_这种带下划线的方法一般都是原地操作，直接修改x,无需再x=x.什么
 # 默认值是None
print(x.grad)

y=2*torch.dot(x,x)
print(y)

y.backward()#让pytorch去返回计算偏导
print(x.grad)

y=x.sum()
print(y)

x.grad.zero_()#对改容器清空，pytorch会默认累加该容器，累加梯度
y.backward()
print(x.grad)

x.grad.zero_()


#向量对向量求导，结果是矩阵（雅可比矩阵）
y=x*x
print(y)

y.sum().backward()
print(x.grad)
print('--'*50)

#分离计算

x.grad.zero_()

y=x*x

u=y.detach()#使u来接收y，将其变成一个常量，而不让pytorch根据链式法则和复合函数来找y
print(u)
z=u*x

print(z)

z.sum().backward()

print(x.grad)

print(u==x.grad)

