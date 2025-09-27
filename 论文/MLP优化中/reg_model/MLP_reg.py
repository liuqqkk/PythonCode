import torch
from torch.nn import Linear, ReLU, ModuleList, Sequential, Dropout, Softmax, Tanh
import torch.nn.functional as F

class MLP(torch.nn.Module): # 定义MLP类，它继承自torch.nn.Module，Module是所有神经网络模块的基类。
    def __init__(self, input_n, output_n, num_layer=1, layer_list=[19], dropout=0.1):
        # 类的初始化方法，定义模型的基本结构。
        # input_n：输入层大小
        # output_n：输出层大小
        # num_layer：隐藏层的数量
        # layer_list：每个隐藏层的神经元数量
        # dropout：Dropout层的丢弃比率
        super(MLP, self).__init__()# 调用父类的构造函数来初始化继承自torch.nn.Module的部分。
        self.num_embeddings = [5, 5, 5, 4, 5]
        self.embedding_dims = [3, 3, 3, 2, 3]
        self.input_n = input_n
        self.output_n = output_n
        self.num_layer = num_layer
        self.layer_list = layer_list
        # 将传入的参数赋值给类的实例变量。
        self.input_layer = Sequential(
            Linear(input_n, layer_list[0], bias=False),
            ReLU()
        )
        # 定义输入层，使用Sequential容器包装一个线性层和一个ReLU激活函数。
        # 线性层将输入大小从input_n转换为layer_list[0]。
        self.hidden_layer = Sequential()
        # 初始化隐藏层，开始时为空的Sequential容器。
        for index in range(num_layer-1):
            self.hidden_layer.extend([Linear(layer_list[index], layer_list[index+1], bias=False), ReLU()])
        # 循环添加隐藏层，每一层都是一个线性层后跟一个ReLU激活函数。
        # extend方法用于在Sequential容器中添加更多的层。
        self.dropout = Dropout(dropout)
        # 定义一个Dropout层，以指定的丢弃率来减少过拟合
        self.output_layer = Sequential(
            Linear(layer_list[-1], output_n, bias=False),
            #ReLU()
            #Softmax(dim=1),
        )
    # 定义输出层，将最后一个隐藏层的输出转换为最终的输出大小。这里只有一个线性层，没有激活函数。
    def forward(self, x):# 定义模型的前向传播路径。
        input = self.input_layer(x)# 输入数据通过输入层。
        hidden = self.hidden_layer(input)# 然后通过所有的隐藏层。
        hidden = self.dropout(hidden)# 应用Dropout。
        output = self.output_layer(hidden)# 通过输出层得到最终的输出。
        output = output.view(-1)# 调整输出的形状，确保它是正确的一维形式。
        return output# 返回模型的输出。
