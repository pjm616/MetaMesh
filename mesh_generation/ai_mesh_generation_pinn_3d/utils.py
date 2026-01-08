import mesh_generation.utility.utility_2d

import torch
import numpy as np

from mesh_generation.utility.utility_3d import f_elliptic_3d_fd, f_elliptic_3d





def train_3d_mesh(taring_domain_data_loader, train_boundary_data_loader,
                  test_filepath_x, test_file_pathy, it, use_point_weight,
                  net, file_str, optimizer, device, args, use_fd=False):
    """
    训练3D网格生成模型。

    参数:
    taring_domain_data_loader (DataLoader): 用于训练的领域数据加载器。
    train_boundary_data_loader (DataLoader): 用于训练的边界数据加载器。
    test_filepath_x (str): 测试数据的x坐标文件路径。
    test_file_pathy (str): 测试数据的y坐标文件路径。
    it (int): 总训练迭代次数。
    use_point_weight (bool): 是否使用点加权策略。
    net (nn.Module): 要训练的神经网络模型。
    file_str (str): 模型保存路径的文件名。
    optimizer (Optimizer): 用于优化模型的优化器。
    device (torch.device): 训练所用的设备（如CPU或GPU）。
    args (Namespace): 存储训练参数的对象。
    use_fd (bool): 是否使用有限差分方法进行训练。

    """
    cost_function = torch.nn.MSELoss()  # 定义均方误差损失函数

    last_epochs = it - 1000  # 记录最后1000个epoch的开始
    import time
    min_test_loss = 99  # 初始化最小测试损失为一个较大的数
    start_time = time.time()  # 记录开始时间

    for epoch in range(it):  # 迭代训练次数
        for i, (data_in, data_bc) in enumerate(
                zip(taring_domain_data_loader, train_boundary_data_loader)):
            optimizer.zero_grad()  # 清除之前的梯度

            # 提取边界数据
            boundary_inputs, boundary_targets = data_bc
            boundary_inputs = boundary_inputs.to(device).requires_grad_()  # 转移数据到设备并开启梯度计算
            boundary_targets = boundary_targets.to(device).requires_grad_()  # 转移目标数据到设备并开启梯度计算

            # 前向传播，计算网络输出
            net_bc_out = net.net_u(boundary_inputs)

            # 计算边界损失
            mse_u = cost_function(net_bc_out, boundary_targets)

            # 使用点加权（仅在训练的后期）
            if use_point_weight and epoch > 1000:
                x = boundary_targets.cpu().detach().numpy()  # 转移边界目标到CPU并转换为numpy数组
                y = net_bc_out.cpu().detach().numpy()  # 转移边界输出到CPU并转换为numpy数组
                # 计算每个x和对应的y之间的欧氏距离
                distance = np.linalg.norm(y - x, axis=1)+1
                # 权重是给距离加1
                weights = torch.from_numpy(distance).to(device)  # 转换为tensor并转移到设备
                mse_u = torch.sum(mse_u * weights)  # 加权计算损失

            # 使用DomainDataset类的数据进行训练
            domain_inputs, domain_targets = data_in
            domain_inputs = domain_inputs.to(device).requires_grad_()  # 转移域输入数据到设备并开启梯度计算

            # 进行训练
            domain_inputs = domain_inputs.requires_grad_()
            if use_fd:
                mse_f1, mse_f2, mse_f3 = f_elliptic_3d_fd(domain_inputs, net)  # 使用有限差分
            else:
                mse_f1, mse_f2, mse_f3 = f_elliptic_3d(domain_inputs, net)  # 使用其他方法

            # 加权损失
            if 'PCGrad' in args.optTest:
                loss = [mse_f1 + mse_f2 + mse_f3, 800 * mse_u]  # 使用PCGrad策略
            else:
                loss = (mse_f1 + mse_f2 + mse_f3) + 800 * mse_u  # 普通加权

            # 反向传播和优化
            if args.optTest == 'PCGrad':
                losses = loss
                optimizer.pc_backward(losses)  # 使用PCGrad反向传播
                optimizer.step()  # 更新模型参数
            elif args.optTest == 'Plain':
                loss.backward()  # 普通反向传播
                optimizer.step()  # 更新模型参数

        # 每50个epoch输出损失信息
        if epoch % 50 == 0:
            with torch.autograd.no_grad():
                print(epoch, "lossall", (lambda x: sum(x) if isinstance(x, list) else x)(loss).item(),
                      " mse_u:", mse_u.item(),
                      " mse_f1:", mse_f1.item(), " mse_f2:", mse_f2.item())

        # 每50个epoch进行测试
        if epoch % 50 == 0:
            with torch.no_grad():
                test_data_x = mesh_generation.utility.utility_2d.read_org_data(test_filepath_x)  # 读取测试数据
                test_data_y = mesh_generation.utility.utility_2d.read_org_data(test_file_pathy)  # 读取测试目标
                from sklearn.preprocessing import MinMaxScaler
                scaler = MinMaxScaler()
                test_data_y = scaler.fit_transform(test_data_y)

                test_data_x = torch.from_numpy(test_data_x).float().to(device)  # 转换为tensor并转移到设备
                test_data_y = torch.from_numpy(test_data_y).float().to(device)  # 转换为tensor并转移到设备
                test_net_pre = net.net_u(test_data_x)  # 进行前向传播

                # save_to_org_data(test_net_pre.cpu().detach().numpy(), args.data_name + 'test.x', mx=60, my=40, mz=30)

                test_loss = cost_function(test_data_y, test_net_pre)  # 计算测试损失

                print("epoch_loss: ", test_loss.item())  # 输出测试损失
                end_time = time.time()
                execution_time = end_time - start_time  # 计算程序运行时间
                print("程序运行时间：", execution_time, "秒")

            # 如果当前测试损失小于最小测试损失，则保存模型
            if test_loss < min_test_loss:
                min_test_loss = test_loss  # 更新最小损失
                net.save_model(file_str, 'best')  # 保存最佳模型


        # 在训练后期每100个epoch保存模型
        if epoch > last_epochs and (epoch % 100 == 0):
            net.save_model(file_str, epoch)  # 保存当前模型


