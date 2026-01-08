from matplotlib import pyplot as plt
from sklearn.preprocessing import MinMaxScaler

from mesh_generation.utility.utility_2d import *


# def f_ellipse2d(net, x_i):
#     """
#     使用椭圆方程计算残差。
#
#     :param net: 神经网络模型，用于计算输入 x_i 的输出
#     :param x_i: 计算域内部的坐标点，形状为 (N, 2)，N 为点的数量
#     :return: 返回满足椭圆控制方程的残差，包含两个部分
#     """
#     # 使用模型计算输出
#     temp = net(x_i)
#     x, y = temp[:, 0], temp[:, 1]  # 解包 x 和 y 值
#
#     # 计算 x 对 x_i 的一阶偏导数
#     x_xi = torch.autograd.grad(x.sum(), x_i, create_graph=True)[0][:, 0]
#     # 计算 x 对 y_i 的一阶偏导数
#     x_eta = torch.autograd.grad(x.sum(), x_i, create_graph=True)[0][:, 1]
#
#     # 计算 x 对 x_i 的二阶偏导数
#     x_xi_xi = torch.autograd.grad(x_xi.sum(), x_i, create_graph=True)[0][:, 0]
#     # 计算 y 对 x_i 的一阶偏导数
#     x_eta_eta = torch.autograd.grad(
#         x_eta.sum(), x_i, create_graph=True)[0][:, 1]
#     # 计算 x 对 y_i 的一阶偏导数
#     x_xi_eta = torch.autograd.grad(
#         x_xi.sum().sum(), x_i, create_graph=True)[0][:, 1]
#
#     # 计算 y 对 x_i 的一阶偏导数
#     y_xi = torch.autograd.grad(y.sum(), x_i, create_graph=True)[0][:, 0]
#     # 计算 y 对 x_i 的二阶偏导数
#     y_xi_xi = torch.autograd.grad(y_xi.sum(), x_i, create_graph=True)[0][:, 0]
#     # 计算 y 对 y_i 的一阶偏导数
#     y_eta = torch.autograd.grad(y.sum(), x_i, create_graph=True)[0][:, 1]
#     # 计算 y 对 y_i 的二阶偏导数
#     y_eta_eta = torch.autograd.grad(
#         y_eta.sum(), x_i, create_graph=True)[0][:, 1]
#     # 计算 y 对 y_i 的一阶偏导数
#     y_xi_eta = torch.autograd.grad(y_xi.sum(), x_i, create_graph=True)[0][:, 1]
#
#     # 计算系数 a、b 和 c
#     a = x_eta ** 2 + y_eta ** 2  # 计算 a
#     b = x_eta * x_xi + y_xi * y_eta  # 计算 b
#     c = x_xi ** 2 + y_xi ** 2  # 计算 c
#
#     # 返回两个残差，分别对应于 x 和 y 的控制方程
#     return [a * x_xi_xi - 2 * b * x_xi_eta + c * x_eta_eta,
#             a * y_xi_xi - 2 * b * y_xi_eta + c * y_eta_eta]


def train_kan_mesh_net(net, steps, optimizer_lbs, x_i, train_device, model_path,
                       data_bcx, data_bc_y, testdata_x, testdata_y, data_name,
                       use_equ, s=1, lamda=1, mu=1):
    """
    训练 KANMesh 网络的函数

    参数：
    net (torch.nn.Module): 待训练的KANMesh网络。
    steps (int): 训练步骤的总数。
    optimizer_lbs (torch.optim.Optimizer): 用于优化网络的优化器。
    x_i (torch.Tensor): 内部点的输入张量（用于计算PDE损失）。
    train_device (torch.device): 训练设备（例如，'cpu' 或 'cuda'）。
    model_path (str): 保存模型的路径。
    data_bcx (torch.Tensor): 边界条件输入张量。
    data_bc_y (torch.Tensor): 边界条件标签张量（边界条件的目标值）。
    testdata_x (torch.Tensor): 测试数据的输入张量（用于计算L2损失）。
    testdata_y (torch.Tensor): 测试数据的标签张量（测试集的目标值）。
    data_name (str): 数据名称，用于保存损失图。

    返回：
    无返回值。模型会在训练过程中保存，同时会生成和保存损失图。
    """

    # 存储每个训练步骤的PDE损失、边界条件损失和L2损失
    pde_loss_list = []
    bc_loss_list = []
    l2_loss_list = []
    cost_func = torch.nn.MSELoss()
    x_i = x_i.to(train_device)
    data_bcx = data_bcx.to(train_device)
    data_bc_y = data_bc_y.to(train_device)
    testdata_x = testdata_x.to(train_device)
    testdata_y = testdata_y.to(train_device)
    from tqdm import tqdm
    # tqdm用于显示训练进度条
    pbar = tqdm(range(steps), desc='description')

    for step in pbar:
        # 使用lbfgs优化器的优化过程
        def closure():
            global pde_loss, bc_loss
            optimizer_lbs.zero_grad()

            # pt_all_zeros = torch.zeros((len(x_i), 1), device=train_device)
            if use_equ == "Hyperbolic":
                e1 = net_f_Hyperbolic(net=net, input_data=x_i, s=s)
            if use_equ == "navier_lame":
                e1 = net_f_navier_lame(net=net, input_data=x_i)
            if use_equ == 'monge_ampere':
                e1 = net_f_monge_ampere(net=net, input_data=x_i)
            else:
                # e1 = net_f_poisson(net=net, input_data=x_i)
                e1 = net_f_poisson_general(net=net, input_data=x_i)

            pde_loss = torch.mean(e1 ** 2)  # 均方损失

            bc_pred = net(data_bcx[:, :2])
            bc_loss = torch.mean((bc_pred - data_bc_y[:, :2]) ** 2)

            loss = 0.001 * pde_loss + bc_loss
            # 损失反向传播
            loss.backward()
            return loss

        # KAN更新格子
        if step % 50 == 0 and step < 150:
            net.update_grid_from_samples(x_i)

        optimizer_lbs.step(closure)

        sol = testdata_y
        l2 = torch.mean((net(testdata_x[:, :2]) - sol[:, :2]) ** 2)

        pde_loss_list.append(pde_loss.item())
        bc_loss_list.append(bc_loss.item())
        l2_loss_list.append(l2.item())
        # 输出各项loss
        if step % 1 == 0:
            pbar.set_description("Step: %d |  loss: %.2e | BC loss: %.2e | L2: %.2e" % (
                step,
                pde_loss.cpu().detach().numpy(),
                bc_loss.cpu().detach().numpy(),
                l2.cpu().detach().numpy()
            ))

        if step % 50 == 0:
            net.save_ckpt(name=f'model_step_{step}', folder=model_path)
    #   画出loss
    plot_loss(
        data_name=data_name,
        pde_loss_list=pde_loss_list,
        bc_loss_list=bc_loss_list,
        l2_loss_list=l2_loss_list)
    # loss数据保存
    save_loss(model_path, data_name=data_name, steps=steps, pde_loss_list=pde_loss_list, bc_loss_list=bc_loss_list,
              l2_loss_list=l2_loss_list)


def plot_loss(data_name, pde_loss_list, bc_loss_list, l2_loss_list):
    """
    绘制不同损失值的变化曲线。

    :param data_name: 数据集名称，用于图形标题
    :param pde_loss_list: 存储 PDE.x 损失的列表
    :param bc_loss_list: 存储边界条件损失的列表
    :param l2_loss_list: 存储 L2 损失的列表
    :return: None
    """
    # 创建一个新的图形
    plt.figure()
    # 绘制 PDE.x 损失、边界条件损失和 L2 损失
    plt.plot(pde_loss_list, label='pde_loss')  # 绘制 PDE.x 损失曲线
    plt.plot(bc_loss_list, label='bc_loss')  # 绘制边界条件损失曲线
    plt.plot(l2_loss_list, label='l2_loss')  # 绘制 L2 损失曲线
    # 添加图例，标识各曲线
    plt.legend()
    # 设置 y 轴标签
    plt.ylabel('RMSE')  # RMSE 表示均方根误差
    # 设置 x 轴标签
    plt.xlabel('step')  # 表示迭代步骤
    # 设置 y 轴为对数尺度，以便更好地显示损失变化
    plt.yscale('log')
    # 设置图形标题为数据集名称
    plt.title(data_name)
    # 显示图形
    plt.show()


def save_loss(dir, data_name, steps, pde_loss_list,
              bc_loss_list, l2_loss_list):
    """
    将损失列表保存到文件中。

    :param dir: 保存文件的目录路径
    :param data_name: 数据集名称，用于生成文件名
    :param steps: 当前迭代步数，用于生成文件名
    :param pde_loss_list: 存储 PDE.x 损失的列表
    :param bc_loss_list: 存储边界条件损失的列表
    :param l2_loss_list: 存储 L2 损失的列表
    :return: None
    """

    # 将 PDE.x 损失列表保存到文件，文件名包含数据集名称和当前步数
    np.savetxt(dir + '/' + data_name + '-pde_loss_list' + str(steps) + '.txt', pde_loss_list)

    # 将边界条件损失列表保存到文件，文件名包含数据集名称和当前步数
    np.savetxt(dir + '/' + data_name + '-bc_loss_list' + str(steps) + '.txt', bc_loss_list)

    # 将 L2 损失列表保存到文件，文件名包含数据集名称和当前步数
    np.savetxt(dir + '/' + data_name + '-l2_loss_list' + str(steps) + '.txt', l2_loss_list)


def gen_mesh_file_2d(net, testdata_x, scale, databc_y,
                     data_name, steps, mx1, my1, standard_y_path):
    # 直接生成最后的.x文件
    data = net(testdata_x[:, :2])  # 使用网络生成数据
    data_array = data.cpu().detach().numpy()  # 将数据转换为NumPy数组

    # 创建一个形状为 (len(data), 1) 的全零数组
    zero_array = np.zeros((len(data_array), 1))

    # ------------------------
    predicted_numpy = data.cpu().detach().numpy()  # 预测结果转为NumPy数组
    # 是否进行了scale
    if scale:
        scaler = MinMaxScaler()  # 创建Min-Max归一化器
        databc_y = scaler.fit_transform(databc_y)  # 归一化目标数据
        temp = scaler.inverse_transform(np.concatenate(
            [predicted_numpy, np.zeros([len(predicted_numpy), 1])], axis=1))  # 反归一化预测结果
    else:
        temp = np.concatenate(
            [predicted_numpy, np.zeros([len(predicted_numpy), 1])], axis=1)  # 不进行归一化，直接拼接

    dir_path = create_logs_dir(base_dir_name='output', data_name='HUA')  # 创建日志目录

    # 保存生成的数据到指定路径
    saveto_org_data(
        temp,
        dir_path + '/' + data_name + 'output' + str(steps) + '.x', mx1 + 1, my1 + 1)

    # 更新边界条件文件
    change_bc_with_num(standard_filepath=standard_y_path,
                       need_replace_filepath=dir_path + '/' + data_name + 'output' + str(steps) + '.x', num=1)

# def gen_mesh_file_2d(net, testdata_x, scale, databc_y,
#                      data_name, steps, mx1, my1, standard_y_path):
#     # 直接生成最后的.x文件
#     data = net(testdata_x[:, :2])  # 使用网络生成数据
#     data_array = data.cpu().detach().numpy()  # 将数据转换为NumPy数组
#
#     # 创建一个形状为 (len(data), 1) 的全零数组
#     zero_array = np.zeros((len(data_array), 1))
#
#     # ------------------------
#     predicted_numpy = data.cpu().detach().numpy()  # 预测结果转为NumPy数组
#     # 是否进行了scale
#     if scale:
#         scaler = MinMaxScaler()  # 创建Min-Max归一化器
#         databc_y = scaler.fit_transform(databc_y)  # 归一化目标数据
#         temp = scaler.inverse_transform(np.concatenate(
#             [predicted_numpy, np.zeros([len(predicted_numpy), 1])], axis=1))  # 反归一化预测结果
#     else:
#         temp = np.concatenate(
#             [predicted_numpy, np.zeros([len(predicted_numpy), 1])], axis=1)  # 不进行归一化，直接拼接
#
#     dir_path = create_logs_dir(base_dir_name='output')  # 创建日志目录
#
#     # 保存生成的数据到指定路径
#     saveto_org_data(
#         temp,
#         dir_path + '/' + data_name + 'output' + str(steps) + '.x', mx1 + 1, my1 + 1)
#
#     # 更新边界条件文件
#     change_bc_with_num(standard_filepath=standard_y_path,
#                        need_replace_filepath=dir_path + '/' + data_name + 'output' + str(steps) + '.x', num=1)
