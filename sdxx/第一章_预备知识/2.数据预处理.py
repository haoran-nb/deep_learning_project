import os
import pandas as pd
import torch

'''创建自己的数据'''
os.makedirs(os.path.join('..', 'data'), exist_ok=True)#确保上级目录有 data 文件夹，没有就创建，有就不做任何操作,..表示上一级目录
data_file=os.path.join('..', 'data', 'house_data.csv')
with open(data_file,'w') as f:
    f.write('NumRooms,Alley,Price\n')  # 列名,房间数量（“NumRooms”）、巷子类型（“Alley”）和房屋价格（“Price”）
    f.write('NA,Pave,127500\n')  # 每行表示一个数据样本，pave表示该房子是铺切的，Alley表示
    f.write('2,NA,106000\n')
    f.write('4,NA,178100\n')
    f.write('NA,NA,140000\n')

#从创建的CSV文件中加载原始数据集，我们导入pandas包并调用read_csv函数
data=pd.read_csv(data_file)
print(data)

'''处理缺失值NaN'''
#通过位置索引iloc，我们将data分成inputs(NumRooms和Alley)和outputs(房价)， 其中前者为data的前两列，而后者为data的最后一列。
# 对于inputs中缺少的数值，我们用同一列的均值替换“NaN”项,用inputs预测outputs
inputs,outputs=data.iloc[:,0:2],data.iloc[:,2:3]
inputs = inputs.fillna(inputs.mean(numeric_only=True))
print(inputs)
print(outputs)

'''处理Alley列'''
# 由于“巷子类型”（“Alley”）列只接受两种类型的类别值“Pave”和“NaN”， pandas可以自动将此列转换为两列“Alley_Pave”和“Alley_nan”。
# 巷子类型为“Pave”的行会将“Alley_Pave”的值设置为1，“Alley_nan”的值设置为0。 缺少巷子类型的行会将“Alley_Pave”和“Alley_nan”分别设置为0和1。
#既然 Alley 有两种可能的状态（Pave 或 NaN），get_dummies 就会把它拆成两列：Alley_Pave 和 Alley_nan
inputs = pd.get_dummies(inputs, dummy_na=True)
print(inputs)

'''将pandas数据转为张量'''
#由于 pandas 和 torch 是两套不同的系统，它们之间通常需要一个“中间人”来传话，这个中间人就是 NumPy
x = torch.tensor(inputs.to_numpy(dtype=float))#输入张量
y = torch.tensor(outputs.to_numpy(dtype=float))#预测输出张量
print(x)
print(y)