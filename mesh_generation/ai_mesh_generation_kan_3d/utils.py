from sklearn.preprocessing import MinMaxScaler

from mesh_generation.utility.utility_2d import *
from mesh_generation.utility.utility_3d import f_elliptic_3d


# def f_elliptic_3d(data_in, net):
#     """
#     该函数计算三维数据的导数和相关的公式。
#
#     :param data_in: 输入数据，通常是一个包含三维坐标的张量。
#     :param net: 神经网络模型，用于对输入数据进行前向传播。
#     :return: 返回三个计算结果，分别对应于 f1, f2, f3。
#     """
#     # 使用神经网络对输入数据进行前向传播
#     temp = net(data_in)
#     x, y, z = temp[:, 0], temp[:, 1], temp[:, 2]
#
#     # 计算 x 对输入数据的梯度（偏导数）
#     x_xi = torch.autograd.grad(x.sum(), data_in, create_graph=True)[0][:, 0]
#     x_xi_xi = torch.autograd.grad(
#         x_xi.sum(), data_in, create_graph=True)[0][:, 0]
#     x_eta = torch.autograd.grad(x.sum(), data_in, create_graph=True)[0][:, 1]
#     x_eta_eta = torch.autograd.grad(
#         x_eta.sum(), data_in, create_graph=True)[0][:, 1]
#     x_xi_eta = torch.autograd.grad(
#         x_xi.sum().sum(), data_in, create_graph=True)[0][:, 1]
#     x_zeta = torch.autograd.grad(x.sum(), data_in, create_graph=True)[0][:, 2]
#     x_eta_zeta = torch.autograd.grad(
#         x_eta.sum(), data_in, create_graph=True)[0][:, 2]
#     x_zeta_xi = torch.autograd.grad(
#         x_zeta.sum(), data_in, create_graph=True)[0][:, 0]
#     x_zeta_zeta = torch.autograd.grad(
#         x_zeta.sum(), data_in, create_graph=True)[0][:, 2]
#
#     # 计算 y 对输入数据的梯度（偏导数）
#     y_xi = torch.autograd.grad(y.sum(), data_in, create_graph=True)[0][:, 0]
#     y_xi_xi = torch.autograd.grad(
#         y_xi.sum(), data_in, create_graph=True)[0][:, 0]
#     y_eta = torch.autograd.grad(y.sum(), data_in, create_graph=True)[0][:, 1]
#     y_eta_eta = torch.autograd.grad(
#         y_eta.sum(), data_in, create_graph=True)[0][:, 1]
#     y_xi_eta = torch.autograd.grad(
#         y_xi.sum(), data_in, create_graph=True)[0][:, 1]
#     y_zeta = torch.autograd.grad(y.sum(), data_in, create_graph=True)[0][:, 2]
#     y_zeta_zeta = torch.autograd.grad(
#         y_zeta.sum(), data_in, create_graph=True)[0][:, 2]
#     y_eta_zeta = torch.autograd.grad(
#         y_eta.sum(), data_in, create_graph=True)[0][:, 2]
#     y_zeta_xi = torch.autograd.grad(
#         y_zeta.sum(), data_in, create_graph=True)[0][:, 0]
#
#     # 计算 z 对输入数据的梯度（偏导数）
#     z_xi = torch.autograd.grad(z.sum(), data_in, create_graph=True)[0][:, 0]
#     z_xi_xi = torch.autograd.grad(
#         z_xi.sum(), data_in, create_graph=True)[0][:, 0]
#     z_eta = torch.autograd.grad(z.sum(), data_in, create_graph=True)[0][:, 1]
#     z_eta_eta = torch.autograd.grad(
#         z_eta.sum(), data_in, create_graph=True)[0][:, 1]
#     z_xi_eta = torch.autograd.grad(
#         z_xi.sum(), data_in, create_graph=True)[0][:, 1]
#     z_zeta = torch.autograd.grad(z.sum(), data_in, create_graph=True)[0][:, 2]
#     z_zeta_zeta = torch.autograd.grad(
#         z_zeta.sum(), data_in, create_graph=True)[0][:, 2]
#     z_eta_zeta = torch.autograd.grad(
#         z_eta.sum(), data_in, create_graph=True)[0][:, 2]
#     z_zeta_xi = torch.autograd.grad(
#         z_zeta.sum(), data_in, create_graph=True)[0][:, 0]
#
#     g11 = x_xi ** 2 + y_xi ** 2 + z_xi ** 2
#     g22 = x_eta ** 2 + y_eta ** 2 + z_eta ** 2
#     g33 = x_zeta ** 2 + y_zeta ** 2 + z_zeta ** 2
#     g12 = x_xi * x_eta + y_xi * y_eta + z_xi * z_eta
#     g31 = x_zeta * x_xi + y_zeta * y_xi + z_zeta * z_xi
#     g23 = x_eta * x_zeta + y_eta * y_zeta + z_eta * z_zeta
#     g21 = g12  # g21 和 g12 相等（对称性）
#
#     # 计算某些特定的值用于后续的公式
#     a1 = g22 * g33 - g23 ** 2
#     a2 = g33 * g11 - g31 ** 2
#     a3 = g11 * g22 - g12 ** 2
#
#     b12 = g23 * g31 - g21 * g33
#     b23 = g31 * g12 - g23 * g11
#     b31 = g12 * g23 - g31 * g22
#
#     # 计算最终的结果 f1, f2, f3
#     f1 = a1 * x_xi_xi + a2 * x_eta_eta + a3 * x_zeta_zeta + 2 * \
#          (b12 * x_xi_eta + b23 * x_eta_zeta + b31 * x_zeta_xi)
#     f2 = a1 * y_xi_xi + a2 * y_eta_eta + a3 * y_zeta_zeta + 2 * \
#          (b12 * y_xi_eta + b23 * y_eta_zeta + b31 * y_zeta_xi)
#     f3 = a1 * z_xi_xi + a2 * z_eta_eta + a3 * z_zeta_zeta + 2 * \
#          (b12 * z_xi_eta + b23 * z_eta_zeta + b31 * z_zeta_xi)
#
#     return [f1, f2, f3]  # 返回计算得到的结果


def train_3d_kan_mesh_net(net, steps, taring_domain_data_loader,
                          train_boundary_dataloader, device, data_name,
                          testdata_x, testdata_y, dir_path, optimizer):
    """
    训练3D KANMesh网络的函数。

    :param optimizer: 使用什么优化器
    :param net: 待训练的KANMesh网络。
    :param steps: 训练的总步骤数。
    :param taring_domain_data_loader: 用于训练域的输入数据加载器。
    :param train_boundary_dataloader: 用于训练边界条件的输入数据加载器。
    :param device: 训练设备（如'cpu'或'cuda'）。
    :param data_name: 数据集名称，用于保存模型。
    :param testdata_x: 测试数据的输入张量。
    :param testdata_y: 测试数据的目标张量。
    :param dir_path: 模型保存的目录路径。
    """

    # 使用LBFGS优化器进行训练

    # 存储损失列表
    pde_loss_list = []  # 存储PDE损失
    bc_loss_list = []  # 存储边界条件损失
    l2_loss_list = []  # 存储L2损失
    cost_function = torch.nn.MSELoss()  # 均方误差损失函数

    from tqdm import tqdm  # 导入进度条模块

    pbar = tqdm(range(steps), desc='description')  # 初始化进度条
    for _ in pbar:

        def closure():
            global pde_loss, bc_loss, loss

            # 遍历训练域数据加载器和边界条件数据加载器
            for i, (data_in, data_bc) in enumerate(
                    zip(taring_domain_data_loader, train_boundary_dataloader)):
                optimizer.zero_grad()  # 清空梯度

                # 获取边界条件输入和目标
                boundary_inputs, boundary_targets = data_bc
                boundary_inputs = boundary_inputs.to(device)  # 移动到指定设备
                boundary_targets = boundary_targets.to(device)  # 移动到指定设备

                # 通过网络计算边界条件输出
                net_bc_out = net(boundary_inputs)
                # 计算边界条件损失
                bc_loss = cost_function(net_bc_out, boundary_targets)

                # 获取域数据输入和目标
                domain_inputs, domain_targets = data_in
                domain_inputs = domain_inputs.to(device).requires_grad_()  # 移动到设备并启用梯度
                domain_targets = domain_targets.to(device).requires_grad_()  # 移动到设备并启用梯度

                # 通过网络计算域数据输出
                domain_outputs1, domain_outputs2, domain_outputs3 = f_elliptic_3d(
                    domain_inputs, net)

                # 计算PDE损失
                mse_f1 = cost_function(domain_outputs1, domain_targets)
                mse_f2 = cost_function(domain_outputs2, domain_targets)
                mse_f3 = cost_function(domain_outputs3, domain_targets)
                pde_loss = mse_f1 + mse_f2 + mse_f3  # 总PDE损失

                # 计算总损失，边界条件损失权重为300，PDE损失权重为0.001
                loss = 0.001 * pde_loss + 300 * bc_loss

            loss.backward()  # 反向传播损失
            return loss

        # 每45步更新网格
        if _ % 45 == 0 and _ < 50:
            net.update_grid_from_samples(testdata_x)

        optimizer.step(closure)  # 执行优化步骤

        # 计算L2损失
        l2 = torch.mean((net(testdata_x) - testdata_y) ** 2)

        # 保存损失值
        pde_loss_list.append(pde_loss.cpu().detach().numpy())
        bc_loss_list.append(bc_loss.cpu().detach().numpy())
        l2_loss_list.append(l2.cpu().detach().numpy())

        # 更新进度条描述
        if _ % 1 == 0:
            pbar.set_description("pde loss: %.2e | bc loss: %.2e | l2: %.2e " % (
                pde_loss.cpu().detach().numpy(),
                bc_loss.cpu().detach().numpy(),
                l2.cpu().detach().numpy()))

        # 每50步保存模型
        if _ % 50 == 0:
            net.save_ckpt(os.path.join(data_name + f"model_step_{_}"), folder=dir_path)


def plot_loss(datagram, pde_loss_list, bc_loss_list, l2_loss_list):
    """
    绘制不同损失值的变化曲线。

    :param datagram: 数据集名称，用于图形标题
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
    plt.title(datagram)
    # 显示图形
    plt.show()


def save_loss(data_name, steps, pde_loss_list, bc_loss_list, l2_loss_list):
    """
    将损失列表保存到文件中。

    :param data_name: 数据集名称，用于生成文件名
    :param steps: 当前迭代步数，用于生成文件名
    :param pde_loss_list: 存储 PDE.x 损失的列表
    :param bc_loss_list: 存储边界条件损失的列表
    :param l2_loss_list: 存储 L2 损失的列表
    :return: None
    """

    # 将 PDE.x 损失列表保存到文件，文件名包含数据集名称和当前步数
    np.savetxt(
        data_name +
        '-pde_loss_list' +
        str(steps) +
        '.txt',
        pde_loss_list)

    # 将边界条件损失列表保存到文件，文件名包含数据集名称和当前步数
    np.savetxt(data_name + '-bc_loss_list' + str(steps) + '.txt', bc_loss_list)

    # 将 L2 损失列表保存到文件，文件名包含数据集名称和当前步数
    np.savetxt(data_name + '-l2_loss_list' + str(steps) + '.txt', l2_loss_list)


def gen_mesh_dile_3d(net, testdata_x, scale, data_bc_y,
                     data_name, steps, mx1, my1, stand_y_file):
    # 直接生成最后的.x文件
    data = net(testdata_x[:, :2])
    data_array = data.cpu().detach().numpy()

    # 创建一个形状为 (len(data), 1) 的全零数组
    zero_array = np.zeros((len(data_array), 1))

    # ------------------------
    predicted_numpy = data.cpu().detach().numpy()
    # 是否进行了scale
    if scale:
        scaler = MinMaxScaler()
        data_bc_y = scaler.fit_transform(data_bc_y)
        temp = scaler.inverse_transform(np.concatenate(
            [predicted_numpy, np.zeros([len(predicted_numpy), 1])], axis=1))
    else:
        temp = np.concatenate(
            [predicted_numpy, np.zeros([len(predicted_numpy), 1])], axis=1)

    saveto_org_data(temp, data_name + 'output' + str(steps) + '.x',
                    mx1 + 1, my1 + 1)

    change_bc_with_num(standard_filepath=stand_y_file,
                       need_replace_filepath=data_name + 'output' + str(steps) + '.x', num=1)


def savemodel(data_name):
    # 保存模型
    model_path = data_name + "saved_models"
    if not os.path.exists(model_path):
        os.makedirs(model_path)
