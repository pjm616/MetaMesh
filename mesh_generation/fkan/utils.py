import glob
import time

import numpy as np
import torch
from matplotlib import pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from typing import List, Tuple

from mesh_generation.ai_mesh_generation_pinn_2d import loss_save
from mesh_generation.utility.automatic_weighted_loss import AutomaticWeightedLoss
from mesh_generation.utility.pcgrad import PCGrad
from mesh_generation.utility.utility_2d import net_f_Hyperbolic, net_f_navier_lame, net_f_monge_ampere, net_f_poisson, \
    net_f_poisson_withbc, saveto_org_data, change_bc_with_num, read_mx_my_mz, \
    read_org_data_with_mx
import os

from mesh_generation.utility.utility_3d import f_elliptic_3d, save_to_org_data, change_Bc3dBLockSurface_use_tolerance


def train_adam_fkan(net, its, x_c, x_bc, u_bc, testdata_x, testdata_y,
                    log_dir, device, use_point_weight, optimizer_choice,
                    use_awl, use_equ, lamda, mu, s):
    """
    使用Adam优化器训练神经网络的函数。

    :param its:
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


def train_adam_fkan_meta(net, its, x_c, x_bc, u_bc, testdata_x, testdata_y,
                         log_dir, device,  experiment_idx_map, train_id=None,
                         test_id=None, input_size=2):
    """
    使用Adam优化器训练神经网络的函数。

    :param its:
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
    loss_f_list, loss_bc_list, loss_list, iter_list, loss_val_list = [], [], [], [], []

    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)

    if train_id == None:
        train_id = [exp_name for exp_name in experiment_idx_map]
        test_id = [exp_name for exp_name in experiment_idx_map]
    else:
        train_id = train_id
        test_id = test_id

    loss_threshold = 6e-5
    for epoch in range(its):  # 训练12000个epoch
        for exp_name in train_id:

            optimizer.step()  # 执行优化步骤
            optimizer.zero_grad()  # 清空梯度

            x_c_i = torch.tensor(x_c[experiment_idx_map[exp_name]]).to(net.device).float().requires_grad_()
            x_b_i = x_bc[experiment_idx_map[exp_name]].to(net.device).float()
            u_b_i = u_bc[experiment_idx_map[exp_name]].to(net.device).float()

            if input_size == 2:
                e1 = net_f_poisson_withbc(net=net, input_data=x_c_i, epx_id=experiment_idx_map[exp_name])
            elif input_size == 3:
                e1 = f_elliptic_3d(net=net, data_in=x_c_i, epx_id=experiment_idx_map[exp_name])

            if input_size == 2:
                loss_f = torch.mean(e1 ** 2)  # 均方损失
            elif input_size == 3:
                # loss_f = torch.mean(e1 ** 2, dim=0)  # 对每一列求 MSE
                # 如果 e1 是一个列表，先转换为 Tensor
                e1 = torch.tensor(e1, dtype=torch.float32)
                # 对每一列求 MSE
                loss_f = torch.mean(e1 ** 2, dim=0)

            # === Boundary Loss ===

            u_bc_prediction = net.net_u(x_b_i, epx_id=experiment_idx_map[exp_name])

            loss_bc = torch.mean((u_b_i - u_bc_prediction) ** 2)


            # === L2 Regularization on latent vector ===

            latent_vec = net.latent_vectors[experiment_idx_map[exp_name]]
            l2_reg = torch.norm(latent_vec, p=2) ** 2

            # === Total Loss ===
            loss = loss_f + 1000 * loss_bc + l2_reg

            # === Backprop ===
            loss.backward()
            optimizer.step()

            # === Logging ===
            loss_f_list.append(loss_f.item())
            loss_bc_list.append(loss_bc.item())
            loss_list.append(loss.item())
            iter_list.append(epoch)

            # -----------------------------------
        # === Eval + Save ===
        if epoch % 100 == 0:
            print(
                f'Iter {epoch}, Loss: {loss.item():.5e}, Loss_f: {loss_f.item():.5e}, Loss_BC: {loss_bc.item():.5e}')
            if epoch % 1000 == 0:
                torch.save(net.state_dict(), os.path.join(log_dir, f'{epoch}_model_full.pth'))

            nrmse = 0
            # 假设 testdata 全是同一个实验（lab1），或你可以拓展为多个实验
            # for exp_name in experiment_idx_map:
            for exp_name_test in test_id:
                test_pred = net.net_u(
                    torch.from_numpy(testdata_x[experiment_idx_map[exp_name_test]][:, :input_size]).float().to(
                        device),
                    epx_id=experiment_idx_map[exp_name_test])  # 假设 lab1

                nrmse += torch.mean(
                    (torch.from_numpy(testdata_y[experiment_idx_map[exp_name_test]][:, :input_size]).float().to(device)
                     - test_pred) ** 2)
            loss_val_list.append(nrmse.item() / len(exp_name_test))

            print(f'Iter {epoch}, nrmse: {nrmse.item() / len(exp_name_test):.5e}')
            # 如果达到阈值，保存并停止
            if nrmse.item() <= loss_threshold:
                print(f'Loss reached {loss.item():.5e} <= {loss_threshold:.1e}, saving and stopping training!')
                torch.save(net.state_dict(), os.path.join(log_dir, f'{epoch}_model_full.pth'))
                break

            # torch.save(net.state_dict(), os.path.join(log_dir, f'{epoch}_model_full.pth'))

    # 保存损失记录
    # loss_save(log_dir, iter_list=iter_list, loss_list=loss_list, loss_f_list=loss_f_list,
    #           loss_bc_list=loss_bc_list, loss_val_list=loss_val_list, filename='result')


# def train_lbfgs_fkan_meta(net, its, x_c, x_bc, u_bc, testdata_x, testdata_y,
#                           log_dir, device, experiment_idx_map, input_size=2):
#     """基于 L-BFGS 的微调训练（聚合式闭包）。
#
#     关键修复点：
#     - 使用“单个聚合闭包”对所有实验求和再 backward，便于 L-BFGS 线搜索与收敛。
#     - 3D 残差不再通过 torch.tensor(list) 断开梯度，改为 torch.stack(e_list).mean()。
#     - 补充 net.train() 且仅优化 requires_grad 参数。
#     """
#     net.train()
#
#     loss_f_hist, loss_bc_hist, loss_total_hist, iter_hist, loss_val_hist = [], [], [], [], []
#     loss_threshold = 9e-5
#
#     params = [p for p in net.parameters() if p.requires_grad]
#     if len(params) == 0:
#         print('[WARN] 没有可训练参数（可能冻结了所有主干且 latent 不可训练）')
#
#     optimizer = torch.optim.LBFGS(
#         params,
#         lr=1.0,
#         max_iter=500,
#         history_size=50,
#         line_search_fn='strong_wolfe',
#         tolerance_grad=1e-6,
#     )
#
#     start_wall = time.perf_counter()
#
#     # 将 exp_map 变为稳定的 items 列表，避免 dict 迭代顺序不稳定
#     exp_items: List[Tuple[str, int]] = list(experiment_idx_map.items())
#
#     for epoch in range(its):
#         def closure():
#             optimizer.zero_grad()
#             total_f = 0.0
#             total_bc = 0.0
#             total_l2 = 0.0
#
#             for exp_name, idx in exp_items:
#                 # 域点（需要二阶导数，输入需 requires_grad）
#                 x_c_i = torch.as_tensor(x_c[idx], dtype=torch.float32, device=device).requires_grad_()
#                 # 边界点
#                 x_b_i = x_bc[idx].to(device).float()
#                 u_b_i = u_bc[idx].to(device).float()
#
#                 # PDE 残差
#                 if input_size == 2:
#                     e_res = net_f_poisson_withbc(net=net, input_data=x_c_i, epx_id=idx)
#                     loss_f_i = (e_res ** 2).mean()
#                 else:  # 3D
#                     e_list = f_elliptic_3d(data_in=x_c_i, net=net, epx_id=idx)  # list[Tensor]
#                     # 每个元素本身已是具有梯度的 Tensor，直接 stack 再取均值保持计算图
#                     loss_f_i = torch.stack(e_list).mean()
#
#                 # 边界条件 MSE
#                 u_pred = net.net_u(x_b_i, epx_id=idx)
#                 loss_bc_i = ((u_b_i - u_pred) ** 2).mean()
#
#                 # latent 正则（若存在）
#                 if hasattr(net, 'latent_vectors'):
#                     latent_vec = net.latent_vectors[idx]
#                     l2_reg_i = torch.norm(latent_vec, p=2) ** 2
#                 else:
#                     l2_reg_i = 0.0
#
#                 total_f = total_f + loss_f_i
#                 total_bc = total_bc + loss_bc_i
#                 total_l2 = total_l2 + l2_reg_i
#
#             total_loss = total_f + 1000.0 * total_bc + total_l2
#             # 挂到闭包对象上供外部读取日志
#             closure.loss_f = total_f.detach().item()
#             closure.loss_bc = total_bc.detach().item()
#             closure.total_loss = total_loss.detach().item()
#
#             total_loss.backward()
#             return total_loss
#
#         optimizer.step(closure)
#
#         # 日志记录
#         loss_f_hist.append(closure.loss_f)
#         loss_bc_hist.append(closure.loss_bc)
#         loss_total_hist.append(closure.total_loss)
#         iter_hist.append(epoch)
#
#         print(f"[Iter {epoch}] Loss: {closure.total_loss:.5e} | Loss_f: {closure.loss_f:.5e} | Loss_bc: {closure.loss_bc:.5e}")
#
#         # 验证 NRMSE（这里用 MSE 作为 proxy，按实验求均值）
#         with torch.no_grad():
#             nrmse = 0.0
#             for _, idx in exp_items:
#                 test_x = torch.from_numpy(testdata_x[idx][:, :input_size]).float().to(device)
#                 test_y = torch.from_numpy(testdata_y[idx][:, :input_size]).float().to(device)
#                 pred = net.net_u(test_x, epx_id=idx)
#                 nrmse += ((test_y - pred) ** 2).mean().item()
#             nrmse /= max(1, len(exp_items))
#             loss_val_hist.append(nrmse)
#         print(f"[Iter {epoch}] NRMSE: {nrmse:.5e}")
#
#         # 保存快照
#         torch.save(net.state_dict(), os.path.join(log_dir, f'{epoch}_model_full.pth'))
#
#         # 早停（去掉固定 15 的限制，仅按阈值）
#         if nrmse <= loss_threshold:
#             print(f"NRMSE reached {nrmse:.5e} <= {loss_threshold:.1e}, saving and stopping.")
#             torch.save(net.state_dict(), os.path.join(log_dir, f'{epoch}_model_full.pth'))
#             print("运行时间是：", time.perf_counter() - start_wall)
#
#             # 可选：后处理（保留原逻辑），此处略；如需恢复，可将原块迁回
#             break
#
#     # 保存损失历史
#     loss_save(log_dir, iter_list=iter_hist, loss_list=loss_total_hist,
#               loss_f_list=loss_f_hist, loss_bc_list=loss_bc_hist,
#               loss_val_list=loss_val_hist, filename='result')



def train_lbfgs_fkan_meta(net, its, x_c, x_bc, u_bc, testdata_x, testdata_y,
                          log_dir, device, experiment_idx_map, input_size=2, patience=10, tolerance=None):
    """基于 L-BFGS 的微调训练（聚合式闭包），返回训练摘要。

    :param patience: NRMSE 未改进时允许的连续 epoch 数。
    :param tolerance: 若提供，当 NRMSE 低于该阈值时立即停止。
    """

    net.train()

    loss_f_hist: List[float] = []
    loss_bc_hist: List[float] = []
    loss_total_hist: List[float] = []
    iter_hist: List[int] = []
    loss_val_hist: List[float] = []

    params = [p for p in net.parameters() if p.requires_grad]
    if len(params) == 0:
        print('[WARN] 没有可训练参数（可能冻结了所有主干且 latent 不可训练）')

    optimizer = torch.optim.LBFGS(
        params,
        lr=1.0,
        max_iter=500,
        history_size=50,
        line_search_fn='strong_wolfe',
        tolerance_grad=1e-6,
    )

    start_wall = time.perf_counter()
    exp_items: List[Tuple[str, int]] = list(experiment_idx_map.items())

    best_nrmse = float('inf')
    patience_counter = 0

    summary = {
        'final_loss': None,
        'final_nrmse': None,
        'epochs': 0,
        'duration_s': None,
        'log_dir': log_dir,
        'tolerance': tolerance,
    }

    for epoch in range(its):
        def closure():
            optimizer.zero_grad()
            total_f = 0.0
            total_bc = 0.0
            total_l2 = 0.0

            for _, idx in exp_items:
                x_c_i = torch.as_tensor(x_c[idx], dtype=torch.float32, device=device).requires_grad_()
                x_b_i = x_bc[idx].to(device).float()
                u_b_i = u_bc[idx].to(device).float()

                if input_size == 2:
                    e_res = net_f_poisson_withbc(net=net, input_data=x_c_i, epx_id=idx)
                    loss_f_i = (e_res ** 2).mean()
                else:
                    e_list = f_elliptic_3d(data_in=x_c_i, net=net, epx_id=idx)
                    loss_f_i = torch.stack(e_list).mean()

                u_pred = net.net_u(x_b_i, epx_id=idx)
                loss_bc_i = ((u_b_i - u_pred) ** 2).mean()

                if hasattr(net, 'latent_vectors'):
                    latent_vec = net.latent_vectors[idx]
                    l2_reg_i = torch.norm(latent_vec, p=2) ** 2
                else:
                    l2_reg_i = 0.0

                total_f += loss_f_i
                total_bc += loss_bc_i
                total_l2 += l2_reg_i

            total_loss = total_f + 10.0 * total_bc + total_l2
            closure.loss_f = total_f.detach().item()
            closure.loss_bc = total_bc.detach().item()
            closure.total_loss = total_loss.detach().item()

            total_loss.backward()
            return total_loss

        optimizer.step(closure)

        loss_f_hist.append(closure.loss_f)
        loss_bc_hist.append(closure.loss_bc)
        loss_total_hist.append(closure.total_loss)
        iter_hist.append(epoch)

        print(f"[Iter {epoch}] Loss: {closure.total_loss:.5e} | Loss_f: {closure.loss_f:.5e} | Loss_bc: {closure.loss_bc:.5e}")

        with torch.no_grad():
            nrmse = 0.0
            for _, idx in exp_items:
                test_x = torch.from_numpy(testdata_x[idx][:, :input_size]).float().to(device)
                test_y = torch.from_numpy(testdata_y[idx][:, :input_size]).float().to(device)
                pred = net.net_u(test_x, epx_id=idx)
                nrmse += ((test_y - pred) ** 2).mean().item()
            nrmse /= max(1, len(exp_items))
            loss_val_hist.append(nrmse)

        print(f"[Iter {epoch}] NRMSE: {nrmse:.5e}")

        summary['final_loss'] = closure.total_loss
        summary['final_nrmse'] = nrmse
        summary['epochs'] = epoch + 1

        torch.save(net.state_dict(), os.path.join(log_dir, f'{epoch}_model_full.pth'))

        if tolerance is not None and nrmse <= tolerance:
            print(f"NRMSE 达到阈值 {tolerance:.5e}，提前停止。")
            break

        if nrmse < best_nrmse:
            best_nrmse = nrmse
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"NRMSE 未再改善，达到耐心阈值 {patience}，提前停止。")
                break

    summary['duration_s'] = time.perf_counter() - start_wall

    loss_save(log_dir, iter_list=iter_hist, loss_list=loss_total_hist,
              loss_f_list=loss_f_hist, loss_bc_list=loss_bc_hist,
              loss_val_list=loss_val_hist, filename='result')

    return summary
