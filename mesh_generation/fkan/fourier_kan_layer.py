import torch as th
import numpy as np


# 这受到Kolmogorov-Arnold网络的启发，但使用的是一维傅里叶系数，而不是样条系数。
# 傅里叶比样条更容易优化，因为傅里叶是全局的，而样条是局部的。
# 一旦收敛，你可以用样条近似替换一维函数，以加速评估，并且几乎可以得到相同的结果。
# 使用傅里叶代替样条的另一个优势是，傅里叶函数是周期性的，因此在数值上更具界限性，
# 避免了超出网格范围的问题。


class NaiveFourierKANLayer(th.nn.Module):
    def __init__(self, input_dim, outdim, grid_size, add_bias=True, smooth_initialization=False):
        # 初始化函数，定义输入、输出的维度、网格大小等参数
        super(NaiveFourierKANLayer, self).__init__()
        self.grid_size = grid_size  # 傅里叶基函数的网格大小
        self.add_bias = add_bias  # 是否添加偏置
        self.input_dim = input_dim  # 输入的维度
        self.outdim = outdim  # 输出的维度

        # 如果smooth_initialization为True，则通过频率的平方来衰减傅里叶系数，使得网络在初始化时平滑
        # 如果为False，则高网格大小会导致高频率的标量函数，导致较高的导数和较低的输入之间的相关性
        grid_norm_factor = (th.arange(grid_size) + 1) ** 2 if smooth_initialization else np.sqrt(grid_size)

        # 傅里叶系数是一个可训练的参数，大小为(2, outdim, input_dim, grid_size)
        # 前两个维度代表正弦和余弦项的系数（分别是 [cos, sin]），输入维度和网格大小则分别表示坐标维度和傅里叶基函数的数量
        # 为了保持初始化时的方差一致，使用输入维度和网格大小的归一化因子
        self.fourier_coeffs = th.nn.Parameter(th.randn(2, outdim, input_dim, grid_size) /
                                              (np.sqrt(input_dim) * grid_norm_factor))
        if self.add_bias:
            # 如果加偏置项，则初始化一个全零的偏置参数
            self.bias = th.nn.Parameter(th.zeros(1, outdim))

    # 前向传播函数
    def forward(self, x):
        x_shp = x.shape  # 获取输入张量的形状
        out_shape = x_shp[0:-1] + (self.outdim,)  # 输出的形状，最后一个维度变为outdim

        # 将输入张量展平，保留最后一维为input_dim
        x = th.reshape(x, (-1, self.input_dim))

        # 创建一个包含频率从1到grid_size的序列，形状为(1, 1, 1, grid_size)
        k = th.reshape(th.arange(1, self.grid_size + 1, device=x.device), (1, 1, 1, self.grid_size))

        # 将输入的每个坐标展平为一个3D张量，以便与频率序列相乘
        x_r_shp = th.reshape(x, (x.shape[0], 1, x.shape[1], 1))

        # 计算余弦和正弦函数，作为傅里叶基函数的组成部分
        c = th.cos(k * x_r_shp)  # 余弦部分
        s = th.sin(k * x_r_shp)  # 正弦部分

        # 将傅里叶系数应用于每个坐标，分别对余弦和正弦部分进行加权求和
        y = th.sum(c * self.fourier_coeffs[0:1], (-2, -1))  # 余弦项加权和
        y += th.sum(s * self.fourier_coeffs[1:2], (-2, -1))  # 正弦项加权和

        if self.add_bias:
            # 如果添加偏置项，则加上偏置
            y += self.bias

        # 展平输出张量，恢复到原始的形状加上输出维度
        y = th.reshape(y, out_shape)

        return y
