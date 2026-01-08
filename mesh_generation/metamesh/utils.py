import os
import time

from mesh_generation.utility.utility_2d import net_f_poisson_withbc, net_f_Hyperbolic, net_f_navier_lame, \
    net_f_monge_ampere, net_f_poisson_encoder_decoder
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ======= modularized_train_adam.py =======

import torch

import os



def train_adam(net, its, x_c, x_bc, u_bc, testdata_x,
               testdata_y, log_dir, use_point_weight,
               optimizer_choice, use_equ, experiment_idx_map):
    loss_f_list, loss_bc_list, loss_list, iter_list, loss_val_list = [], [], [], [], []
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-5)

    for epoch in range(its):
        for exp_name in experiment_idx_map:
            optimizer.zero_grad()

            # 加载该实验数据
            x_c_i = torch.tensor(x_c[experiment_idx_map[exp_name]]).to(net.device).float().requires_grad_()
            x_b_i = x_bc[experiment_idx_map[exp_name]].to(net.device).float()
            u_b_i = u_bc[experiment_idx_map[exp_name]].to(net.device).float()


            # === PDE Residual ===
            if use_equ == "Hyperbolic":
                e1 = net_f_Hyperbolic(net=net, input_data=x_c_i, s=0)
            elif use_equ == "navier_lame":
                e1 = net_f_navier_lame(net=net, input_data=x_c_i)
            elif use_equ == 'monge_ampere':
                e1 = net_f_monge_ampere(net=net, input_data=x_c_i)
            else:
                e1 = net_f_poisson_withbc(net=net, input_data=x_c_i, epx_id=experiment_idx_map[exp_name])
            loss_f = torch.mean(e1 ** 2)

            # === Boundary Loss ===
            u_bc_prediction = net.net_u(x_b_i, epx_id=experiment_idx_map[exp_name])
            loss_bc = torch.mean((u_b_i - u_bc_prediction) ** 2)

            # === Point Weighted Loss ===
            if use_point_weight and epoch > 1000:
                distance = torch.norm(u_b_i - u_bc_prediction, dim=1) + 1
                loss_bc = torch.sum(loss_bc * distance)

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

        # === Eval + Save ===
        if epoch % 1000 == 0:
            print(f'Iter {epoch}, Loss: {loss.item():.5e}, Loss_f: {loss_f.item():.5e}, Loss_BC: {loss_bc.item():.5e}')

            nrmse = 0
            # 假设 testdata 全是同一个实验（lab1），或你可以拓展为多个实验
            for exp_name in experiment_idx_map:
                test_pred = net.net_u(torch.from_numpy(testdata_x[experiment_idx_map[exp_name]][:, :2]).float().to(device),
                                      epx_id=experiment_idx_map[exp_name])  # 假设 lab1
                nrmse += torch.mean((torch.from_numpy(testdata_y[experiment_idx_map[exp_name]][:, :2]).float().to(device)
                                     - test_pred) ** 2)
            loss_val_list.append(nrmse.item())

            print(f'Iter {epoch}, nrmse: {nrmse.item():.5e}')
            torch.save(net.state_dict(), os.path.join(log_dir, f'{epoch}_model_full.pth'))







# def train_adam_encoder_decoder(net, its, x_c, x_bc, u_bc, testdata_x,
#                testdata_y, log_dir, use_point_weight, use_equ, experiment_idx_map):
#     loss_f_list, loss_bc_list, loss_list, iter_list, loss_val_list = [], [], [], [], []
#     optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
#
#     for epoch in range(its):
#         for exp_name in experiment_idx_map:
#             optimizer.zero_grad()
#
#             # 加载该实验数据
#             x_c_i = torch.tensor(x_c[experiment_idx_map[exp_name]]).to(net.device).float().requires_grad_()
#             x_b_i = x_bc[experiment_idx_map[exp_name]].to(net.device).float()
#             u_b_i = u_bc[experiment_idx_map[exp_name]].to(net.device).float()
#
#             latent = net.get_encoder(u_b_i)
#
#
#             # === PDE Residual ===
#             if use_equ == "Hyperbolic":
#                 e1 = net_f_Hyperbolic(net=net, input_data=x_c_i, s=0)
#             elif use_equ == "navier_lame":
#                 e1 = net_f_navier_lame(net=net, input_data=x_c_i)
#             elif use_equ == 'monge_ampere':
#                 e1 = net_f_monge_ampere(net=net, input_data=x_c_i)
#             else:
#                 e1 = net_f_poisson_encoder_decoder(net=net, input_data=x_c_i, latent=latent)
#             loss_f = torch.mean(e1 ** 2)
#             u_bc_prediction = net.net_u(x_b_i, latent)
#             loss_bc = torch.mean((u_b_i - u_bc_prediction) ** 2)
#
#             # === Point Weighted Loss ===
#             if use_point_weight and epoch > 500:
#                 distance = torch.norm(u_b_i - u_bc_prediction, dim=1) + 1
#                 loss_bc = torch.sum(loss_bc * distance)
#
#             # === L2 Regularization on latent vector ===
#             l2_reg = torch.norm(latent, p=2) ** 2
#
#             # === Total Loss ===
#             loss = loss_f + 1000 * loss_bc + l2_reg
#
#             # === Backprop ===
#             loss.backward()
#             optimizer.step()
#
#             # === Logging ===
#             loss_f_list.append(loss_f.item())
#             loss_bc_list.append(loss_bc.item())
#             loss_list.append(loss.item())
#             iter_list.append(epoch)
#
#         # === Eval + Save ===
#         if epoch % 200 == 0:
#             print(f'Iter {epoch}, Loss: {loss.item():.5e}, Loss_f: {loss_f.item():.5e}, Loss_BC: {loss_bc.item():.5e}')
#
#             nrmse = 0
#             # 假设 testdata 全是同一个实验（lab1），或你可以拓展为多个实验
#             for exp_name in experiment_idx_map:
#                 latent = net.get_encoder(u_bc[experiment_idx_map[exp_name]].to(net.device).float())
#
#                 test_pred = net.net_u(torch.from_numpy(testdata_x[experiment_idx_map[exp_name]][:, :2]).float().to(device),
#                                       latent)  # 假设 lab1
#                 nrmse += torch.mean((torch.from_numpy(testdata_y[experiment_idx_map[exp_name]][:, :2]).float().to(device)
#                                      - test_pred) ** 2)
#             loss_val_list.append(nrmse.item())
#
#             print(f'Iter {epoch}, nrmse: {nrmse.item():.5e}')
#             torch.save(net.state_dict(), os.path.join(log_dir, f'{epoch}_model_full.pth'))



