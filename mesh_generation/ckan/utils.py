import numpy as np
import torch
from torch import nn

from mesh_generation.ai_mesh_generation_pinn_2d import loss_save
from mesh_generation.ckan.ChebyKANLayer import ChebyKANLayer
from mesh_generation.utility.automatic_weighted_loss import AutomaticWeightedLoss
from mesh_generation.utility.pcgrad import PCGrad
from mesh_generation.utility.utility_2d import net_f_Hyperbolic, \
    net_f_navier_lame, net_f_monge_ampere, net_f_poisson


# class ChebyKAN(nn.Module):
#     def __init__(self):
#         super(ChebyKAN, self).__init__()
#         self.chebykan1 = ChebyKANLayer(2, 16, 8)
#         self.chebykan2 = ChebyKANLayer(16, 16, 4)
#         self.chebykan3 = ChebyKANLayer(16, 2, 2)
#
#     def forward(self, x):
#         x = self.chebykan1(x)
#         x = self.chebykan2(x)
#         x = self.chebykan3(x)
#         return x

class ChebyKAN(nn.Module):
    def __init__(self, layer_sizes, degree=3):
        """
        初始化 ChebyKAN 网络。

        :param layer_sizes: 一个整数列表，表示每一层的神经元个数。例如：[2, 20, 20, 2]。
        :param degree: 切比雪夫多项式的次数，默认为 3。
        """
        super(ChebyKAN, self).__init__()

        self.layers = nn.ModuleList()

        # 遍历 layer_sizes 列表，动态创建每一层。
        for i in range(len(layer_sizes) - 1):
            input_dim = layer_sizes[i]
            output_dim = layer_sizes[i + 1]
            # 创建每个 ChebyKANLayer 层，并添加到 layers 列表中。
            self.layers.append(ChebyKANLayer(input_dim, output_dim, degree))

    def forward(self, x):
        """
        前向传播，通过所有层进行计算。

        :param x: 输入张量，形状为 [batch_size, input_dim]。
        :return: 输出张量，形状为 [batch_size, output_dim]。
        """
        for layer in self.layers:
            x = layer(x)
        return x


def train_adam_ckan(net, its, x_c, x_bc, u_bc, testdata_x, testdata_y,
                    log_dir, device, use_point_weight, optimizer_choice,
                    use_awl, use_equ, lamda, mu, s):
    """
    使用Adam优化器训练神经网络的函数。

    :param its: 运行轮数
    :param s: 使用双曲方程的时候需要传入面积
    :param mu: net_f_navier_lame方程所需要的参数
    :param lamda: net_f_navier_lame方程所需要的参数
    :param use_equ: 使用什么方程进行训练
    :param use_awl: 是否使用自适应权重机制
    :param optimizer_choice: 选择使用什么优化器
    :param use_point_weight: 是否使用加权方法
    :param net: 待训练的神经网络。
    :param x_c: 内部点的输入数据。
    :param x_bc: 边界条件输入数据。
    :param u_bc: 边界条件目标值。
    :param testdata_x: 测试数据的输入张量。
    :param testdata_y: 测试数据的目标张量。
    :param log_dir: 保存模型和损失记录的目录。
    :param device: 训练设备（如'cpu'或'cuda'）。
    """

    # 初始化损失记录列表
    loss_f_list = []  # PDE损失
    loss_bc_list = []  # 边界条件损失
    loss_list = []  # 总损失
    iter_list = []  # 迭代次数记录
    loss_val_list = []  # 验证损失记录

    # optimizer = PCGrad(net.dnn.parameters(), lr=0.0001)

    if optimizer_choice == 'GP' and use_awl:
        # 创建Adam优化器
        awl = AutomaticWeightedLoss(2)  # we have 2 losses
        optimizer = PCGrad([
            {'params': net.parameters(), 'lr': 1e-3},
            {'params': awl.parameters(), 'lr': 1e-4}
        ])
    elif optimizer_choice == 'GP' and not use_awl:
        optimizer = PCGrad(net.parameters())
    elif optimizer_choice == 'Plain' and use_awl:
        awl = AutomaticWeightedLoss(2)  # we have 2 losses
        optimizer = torch.optim.Adam([
            {'params': net.parameters(), 'lr': 1e-3},
            {'params': awl.parameters(), 'lr': 1e-4}
        ])
    else:
        optimizer = torch.optim.Adam(net.parameters(), lr=0.0001)

    # 将输入数据移动到指定设备
    x_c = x_c.to(device)
    x_bc = x_bc.to(device)
    u_bc = u_bc.to(device)

    for epoch in range(its):  # 训练12000个epoch
        optimizer.step()  # 执行优化步骤
        optimizer.zero_grad()  # 清空梯度

        # 计算内部点的损失
        # e1 = net_f_poisson(net=net, input_data=x_c)  # 计算PDE损失

        # pt_all_zeros = torch.zeros((len(x_i), 1), device=train_device)
        if use_equ == "Hyperbolic":
            e1 = net_f_Hyperbolic(net=net, input_data=x_c, s=s)
        elif use_equ == "navier_lame":
            e1 = net_f_navier_lame(net=net, input_data=x_c)
        elif use_equ == 'monge_ampere':
            e1 = net_f_monge_ampere(net=net, input_data=x_c)
        else:
            e1 = net_f_poisson(net=net, input_data=x_c)

        loss_f = torch.mean(e1 ** 2)  # 均方损失

        # 计算边界条件损失
        u_bc_prediction = net(x_bc)  # 预测边界条件
        loss_bc = torch.mean((u_bc - u_bc_prediction) ** 2)  # 边界条件损失

        # 使用点加权（仅在训练的后期）
        if use_point_weight and epoch > 1000:
            x = u_bc.cpu().detach().numpy()  # 转移边界目标到CPU并转换为numpy数组
            y = u_bc_prediction.cpu().detach().numpy()  # 转移边界输出到CPU并转换为numpy数组
            # 计算每个x和对应的y之间的欧氏距离
            distance = np.linalg.norm(y - x, axis=1) + 1
            # 权重是给距离加1
            weights = torch.from_numpy(distance).to(device)  # 转换为tensor并转移到设备
            loss_bc = torch.sum(loss_bc * weights)  # 加权计算损失

        # 总损失：PDE损失和边界条件损失的加权和
        if use_awl:
            loss = awl(loss_f, 1000 * loss_bc, optTest=optimizer_choice)
        else:
            loss = loss_f + 1000 * loss_bc

        # 记录损失值
        loss_f_list.append(loss_f.item())
        loss_bc_list.append(loss_bc.item())
        loss_list.append(loss.item())

        loss.backward()  # 反向传播计算梯度
        epoch += 1  # 增加epoch计数
        iter_list.append(epoch)  # 记录当前epoch

        # 每1000个epoch打印损失
        if epoch % 1000 == 0:
            print('Iter %d, Loss: %.5e, Loss_f: %.5e, Loss_BC: %.5e' % (
                epoch, loss.item(), loss_f.item(), loss_bc.item()))

        # 计算测试数据的预测值
        pred = net(testdata_x[:, :2])

        # 计算归一化均方根误差（nRMSE）
        nrmse = torch.mean((testdata_y[:, :2] - pred) ** 2)
        loss_val_list.append(nrmse.item())  # 记录验证损失

        # 每1000个epoch打印nRMSE并保存模型
        if epoch % 1000 == 0:
            print('Iter %d, nrmse: %.5e' % (epoch, nrmse.item()))
            torch.save(net.state_dict(), log_dir + '/' + str(epoch) + 'model.pth')

    # 保存最终模型
    # torch.save(log_dir + '/' + net.dnn.state_dict(), 'model_adam.pth')

    # 保存损失记录
    loss_save(log_dir, iter_list=iter_list, loss_list=loss_list, loss_f_list=loss_f_list,
              loss_bc_list=loss_bc_list, loss_val_list=loss_val_list, filename='result')


