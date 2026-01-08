import numpy as np
import pandas as pd
import torch
from torch import nn

from mesh_generation.utility.automatic_weighted_loss import AutomaticWeightedLoss
from mesh_generation.utility.pcgrad import PCGrad
from mesh_generation.utility.utility_2d import net_f_Hyperbolic, net_f_navier_lame, net_f_monge_ampere, net_f_poisson


def loss_save(logdir, iter_list, loss_list, loss_f_list,
              loss_bc_list, loss_val_list, filename):
    """
    保存训练过程中的损失数据到CSV文件。

    :param logdir: 保存文件的目录路径。
    :param iter_list: 迭代次数列表。
    :param loss_list: 总损失列表。
    :param loss_f_list: PDE损失列表。
    :param loss_bc_list: 边界条件损失列表。
    :param loss_val_list: 验证损失列表。
    :param filename: 输出文件的名称（不包含扩展名）。
    """

    # 将损失数据转换为NumPy数组，行表示每个迭代的损失信息
    loss_data = np.array(
        [iter_list, loss_list, loss_f_list, loss_bc_list, loss_val_list])

    # 转置数组，使得每一列代表一个变量
    loss_data = np.transpose(loss_data)

    # 将损失数据转换为Pandas DataFrame，以便更容易处理和保存
    df_loss_data = pd.DataFrame(
        loss_data,
        columns=['iter', 'loss', 'loss_f', 'loss_bc', 'loss_val'])

    # 将DataFrame保存为CSV文件，文件名为指定的filename，且不包含索引列
    df_loss_data.to_csv(logdir + '/' + filename + '.csv', index=False)


def train_adam(net, its, x_c, x_bc, u_bc, testdata_x, testdata_y,
               log_dir, device, use_point_weight, optimizer_choice,
               use_awl, use_equ, s):
    """
    使用Adam优化器训练神经网络的函数。

    :param its:
    :param s: 使用双曲方程的时候需要传入面积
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
            {'params': net.dnn.parameters(), 'lr': 1e-3},
            {'params': awl.parameters(), 'lr': 1e-4}
        ])
    elif optimizer_choice == 'GP' and not use_awl:
        optimizer = PCGrad(net.dnn.parameters())
    elif optimizer_choice == 'Plain' and use_awl:
        awl = AutomaticWeightedLoss(2)  # we have 2 losses
        optimizer = torch.optim.Adam([
            {'params': net.dnn.parameters(), 'lr': 1e-3},
            {'params': awl.parameters(), 'lr': 1e-4}
        ])
    else:
        optimizer = torch.optim.Adam(net.dnn.parameters(), lr=1e-4)

    # 将输入数据移动到指定设备
    x_c = x_c.to(device)
    x_bc = x_bc.to(device)
    u_bc = u_bc.to(device)

    for epoch in range(its):  # 训练12000个epoch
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
        u_bc_prediction = net.net_u(x_bc)  # 预测边界条件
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
        optimizer.step()  # 执行优化步骤
        epoch += 1  # 增加epoch计数
        iter_list.append(epoch)  # 记录当前epoch

        # 每1000个epoch打印损失
        if epoch % 1000 == 0:
            print('Iter %d, Loss: %.5e, Loss_f: %.5e, Loss_BC: %.5e' % (
                epoch, loss.item(), loss_f.item(), loss_bc.item()))

        # 计算测试数据的预测值
        pred = net.net_u(testdata_x[:, :2])

        # 计算归一化均方根误差（nRMSE）
        nrmse = torch.mean((testdata_y[:, :2] - pred) ** 2)
        loss_val_list.append(nrmse.item())  # 记录验证损失

        # 每1000个epoch打印nRMSE并保存模型
        if epoch % 500 == 0:
            print('Iter %d, nrmse: %.5e' % (epoch, nrmse.item()))
            torch.save(net.dnn.state_dict(), log_dir + '/' + str(epoch) + 'model.pth')

    # 保存最终模型
    # torch.save(log_dir + '/' + net.dnn.state_dict(), 'model_adam.pth')

    # 保存损失记录
    loss_save(log_dir, iter_list=iter_list, loss_list=loss_list, loss_f_list=loss_f_list,
              loss_bc_list=loss_bc_list, loss_val_list=loss_val_list, filename='result')


import torch.optim as optim





def train_bfgs(net, its, x_c, x_bc, u_bc, testdata_x, testdata_y,
               log_dir, device, use_point_weight, optimizer_choice,
               use_awl, use_equ, s):
    # 初始化损失记录列表
    loss_f_list = []  # PDE损失
    loss_bc_list = []  # 边界条件损失
    loss_list = []  # 总损失
    iter_list = []  # 迭代次数记录
    loss_val_list = []  # 验证损失记录

    optimizer = optim.LBFGS(net.dnn.parameters(), lr=1.0, max_iter=100000,
                            max_eval=100000, tolerance_grad=1e-5, tolerance_change=1e-9)
    # 将输入数据移动到指定设备
    x_c = x_c.to(device)
    x_bc = x_bc.to(device)
    u_bc = u_bc.to(device)

    for epoch in range(its):
        # 定义闭包（closure）计算损失和梯度
        def closure():
            optimizer.zero_grad()

            # 计算内部点的损失
            if use_equ == "Hyperbolic":
                e1 = net_f_Hyperbolic(net=net, input_data=x_c, s=s)
            elif use_equ == "navier_lame":
                e1 = net_f_navier_lame(net=net, input_data=x_c)
            elif use_equ == 'monge_ampere':
                e1 = net_f_monge_ampere(net=net, input_data=x_c)
            else:
                e1 = net_f_poisson(net=net, input_data=x_c)

            # 计算边界条件损失
            u_bc_prediction = net.net_u(x_bc)
            loss_bc = torch.mean((u_bc - u_bc_prediction) ** 2)  # 边界条件损失

            # 使用点加权（仅在训练的后期）
            if use_point_weight and epoch > 1000:
                x = u_bc.cpu().detach().numpy()
                y = u_bc_prediction.cpu().detach().numpy()
                distance = np.linalg.norm(y - x, axis=1) + 1
                weights = torch.from_numpy(distance).to(device)
                loss_bc = torch.sum(loss_bc * weights)

            # 计算总损失：PDE损失和边界条件损失的加权和
            r_norm = net.eta * torch.abs(e1) / torch.max(torch.abs(e1))
            net.rsum = (net.rsum * net.gamma + r_norm).detach()
            loss_f = torch.mean((net.rsum * e1) ** 2)

            loss = loss_f + 1000 * loss_bc  # 总损失

            loss.backward()  # 反向传播计算梯度

            # 记录损失
            loss_f_list.append(loss_f.item())
            loss_bc_list.append(loss_bc.item())
            loss_list.append(loss.item())
            iter_list.append(epoch)

            # 每1000个epoch打印损失
            if epoch % 1000 == 0:
                print(f"Epoch {epoch:4d}, Total Loss: {loss.item():.5e}, "
                      f"Loss_f: {loss_f.item():.5e}, Loss_BC: {loss_bc.item():.5e}")

            # 计算测试数据的预测值
            pred = net.net_u(testdata_x[:, :2])

            # 计算归一化均方根误差（nRMSE）
            nrmse = torch.mean((testdata_y[:, :2] - pred) ** 2)
            loss_val_list.append(nrmse.item())

            # 每1000个epoch打印nRMSE并保存模型
            if epoch % 1000 == 0:
                print(f"Epoch {epoch:4d}, nRMSE: {nrmse.item():.5e}")
                torch.save(net.dnn.state_dict(), f"{log_dir}/{epoch}model.pth")

            return loss

        # 执行一次优化步骤
        optimizer.step(closure)

    # 保存损失记录
    loss_save(log_dir, iter_list=iter_list, loss_list=loss_list, loss_f_list=loss_f_list,
              loss_bc_list=loss_bc_list, loss_val_list=loss_val_list, filename='result')



