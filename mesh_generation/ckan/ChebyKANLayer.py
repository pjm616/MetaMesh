import torch
import torch.nn as nn


# This is inspired by Kolmogorov-Arnold Networks but using Chebyshev polynomials instead of splines coefficients
# class ChebyKANLayer(nn.Module):
#     def __init__(self, input_dim, output_dim, degree):
#         super(ChebyKANLayer, self).__init__()
#         self.inputdim = input_dim
#         self.outdim = output_dim
#         self.degree = degree
#
#         self.cheby_coeffs = nn.Parameter(torch.empty(input_dim, output_dim, degree + 1))
#         nn.init.normal_(self.cheby_coeffs, mean=0.0, std=1 / (input_dim * (degree + 1)))
#         self.register_buffer("arange", torch.arange(0, degree + 1, 1))
#
#     def forward(self, x):
#         # Since Chebyshev polynomial is defined in [-1, 1]
#         # We need to normalize x to [-1, 1] using tanh
#         x = torch.tanh(x)
#         # View and repeat input degree + 1 times
#         x = x.view((-1, self.inputdim, 1)).expand(
#             -1, -1, self.degree + 1
#         )  # shape = (batch_size, inputdim, self.degree + 1)
#         # Apply acos
#         x = x.acos()
#         # Multiply by arange [0 .. degree]
#         x *= self.arange
#         # Apply cos
#         x = x.cos()
#         # Compute the Chebyshev interpolation
#         y = torch.einsum(
#             "bid,iod->bo", x, self.cheby_coeffs
#         )  # shape = (batch_size, outdim)
#         y = y.view(-1, self.outdim)
#         return y


import torch
import torch.nn as nn


# 该层受 Kolmogorov-Arnold 网络 (KAN) 启发，但使用了切比雪夫多项式代替样条系数。
class ChebyKANLayer(nn.Module):
    def __init__(self, input_dim, output_dim, degree):
        """
        初始化 ChebyKANLayer 层。

        :param input_dim: 输入特征的维度。
        :param output_dim: 输出特征的维度。
        :param degree: 切比雪夫多项式的次数。
        """
        super(ChebyKANLayer, self).__init__()

        # 设置输入维度、输出维度和多项式的次数（degree）。
        self.inputdim = input_dim
        self.outdim = output_dim
        self.degree = degree

        # 初始化切比雪夫多项式系数（形状为 [input_dim, output_dim, degree+1]）。
        # 每对输入输出都有 (degree+1) 个切比雪夫多项式系数。
        self.cheby_coeffs = nn.Parameter(torch.empty(input_dim, output_dim, degree + 1))
        # 使用正态分布初始化系数，标准差为 1 / (input_dim * (degree + 1))，以保持系数较小。
        nn.init.normal_(self.cheby_coeffs, mean=0.0, std=1 / (input_dim * (degree + 1)))

        # 注册一个缓冲区 arange，它存储一个从 0 到 `degree` 的数组（包含 degree）。
        # 这个数组用于将每个切比雪夫多项式项乘以它的次数（degree）。
        self.register_buffer("arange", torch.arange(0, degree + 1, 1))

    def forward(self, x):
        """
        ChebyKANLayer 的前向传播。输入 x 通过切比雪夫多项式进行转换。

        :param x: 输入张量，形状为 [batch_size, input_dim]。
        :return: 输出张量，形状为 [batch_size, output_dim]。
        """
        # 使用 tanh 函数将输入 `x` 归一化到 [-1, 1] 的范围。
        # 切比雪夫多项式在区间 [-1, 1] 上定义，因此需要将输入归一化。
        x = torch.tanh(x)

        # 将输入 `x` 重新形状为 [batch_size, inputdim, 1]，然后扩展到 [batch_size, inputdim, degree+1]。
        # 这样每个特征就会被重复 degree+1 次，处理所有多项式次数（从 0 到 `degree`）。
        x = x.view((-1, self.inputdim, 1)).expand(-1, -1, self.degree + 1)  # 形状: [batch_size, inputdim, degree + 1]

        # 对每个值应用反余弦（acos）操作。
        # 这个步骤是为了准备切比雪夫多项式，作为标准操作。
        x = x.acos()

        # 将结果乘以 arange 数组，它包含从 0 到 `degree` 的整数，表示每个多项式的次数。
        x *= self.arange

        # 对每个值应用余弦（cos）函数，得到切比雪夫多项式的各项。
        # 这将返回切比雪夫多项式的基函数 T_0, T_1, ..., T_degree。
        x = x.cos()

        # 使用 `cheby_coeffs` 和输入 `x` 计算切比雪夫插值。
        # einsum 操作计算所有多项式项与相应系数的加权和。
        # 该操作对每个输入值计算切比雪夫多项式项的线性组合。
        y = torch.einsum("bid,iod->bo", x, self.cheby_coeffs)  # 形状: [batch_size, output_dim]

        # 将输出形状调整为 [batch_size, output_dim]。
        y = y.view(-1, self.outdim)

        return y
