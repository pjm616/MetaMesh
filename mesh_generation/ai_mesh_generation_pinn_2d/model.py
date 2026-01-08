import torch
from collections import OrderedDict


# --------------DNN---------------------------------------
class DNN(torch.nn.Module):
    def __init__(self, layers):
        """
        初始化深度神经网络 (DNN)

        参数：
        layers (list of int): 定义每一层神经网络的神经元个数。
            - layers[0]: 输入层的神经元个数（即输入数据的维度）。
            - layers[1:-1]: 隐藏层的神经元个数，每一层可以有不同的神经元数量。
            - layers[-1]: 输出层的神经元个数（即输出数据的维度）。

        示例：
        如果layers = [3, 10, 10, 1]，则表示：
            - 输入层有3个神经元（表示输入数据有3个特征）。
            - 两个隐藏层，每个隐藏层有10个神经元。
            - 输出层有1个神经元（输出一个值）。
        """
        super(DNN, self).__init__()

        # parameters
        # 计算网络的深度，即神经网络的总层数减1
        # 例如，对于layers=[3, 10, 10, 1]，self.depth = 3，表示有3层线性映射
        self.depth = len(layers) - 1

        # set up layer order dict
        self.activation = torch.nn.Tanh

        layer_list = list()
        for i in range(self.depth - 1):
            #  循环从输入层到倒数第二层创建线性层和激活函数，具体为：
            #  创建Linear层：torch.nn.Linear(layers[i], layers[i + 1])
            #  表示输入维度为layers[i]，输出维度为layers[i+1]
            #  添加激活函数：self.activation()，在这里是tanh激活函数
            layer_list.append(
                ('layer_%d' % i, torch.nn.Linear(layers[i], layers[i + 1]))
            )
            layer_list.append(('activation_%d' % i, self.activation()))

        layer_list.append(
            ('layer_%d' % (self.depth - 1),
             torch.nn.Linear(layers[-2], layers[-1]))
        )
        layer_dict = OrderedDict(layer_list)

        # 使用torch.nn.Sequential将所有层封装为按顺序执行的神经网络
        self.layers = torch.nn.Sequential(layer_dict)

    def forward(self, x):
        """
        前向传播函数

        参数：
        x (torch.Tensor): 输入数据张量，维度应与输入层的神经元数量一致
        返回：
        out (torch.Tensor): 经过所有层后的输出张量

        示例：
        如果输入x的维度为[N, 3]（即N个样本，每个样本有3个特征），
        则输出out的维度为[N, 1]（即每个样本经过神经网络后的输出值）。
        """

        out = self.layers(x)
        return out


# --------------PINN---------------------------------------
class PhysicsInformedNN():
    #
    def __init__(self, uv_layers):
        # 定义输入层与输出层的维度
        self.uv_layers = uv_layers
        self.device = torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu')
        # 初始化深度神经网络，传入层的结构并将模型加载到指定设备
        self.dnn = DNN(uv_layers).to(self.device)

        # RBA initialization
        # self.rba == 1
    def net_u(self, x):
        # 前向传播，计算输入x的输出y
        y = self.dnn(x)
        return y

    def save_model(self, file_str, epoch='best'):
        # 保存模型的权重参数到指定路径，文件名为"epoch_model_base.pth"
        torch.save(self.dnn.state_dict(),
                   file_str + '/' + str(epoch) + '_model_base.pth')






