import matplotlib.pyplot as plt
import numpy as np
import torch

'''
本文档是对pointwise导出数据的读取，处理（可视化等），保存的使用文件
pointwise种使用2d和3d导出的数据是一样的；只是2d的z维度的数据全为0；
'''


def read_block_org_data(filename):
    """
    # 读取原始数据
    :param filename: 输入文件路径
    :return: 输出三列的数据x，y，z  按照列进行拼接
    """
    data = []
    data_grop = []
    with open(filename, 'r', encoding='ascii') as f:
        num_lines = int(f.readline().strip())
        # 读取数据的前几行信息
        # 读取文件的头部信息
        for i in range(num_lines):
            line = list(map(int, f.readline().strip().split()))
            num_rows = line[0]
            num_cols = line[1]
            # num_dim = line[2]
            data_grop.append([num_rows, num_cols])
        # 读取数据
        for line in f:
            temp = list(map(float, line.split()))
            for i in temp:
                data.append(i)

    f.close()
    data = torch.from_numpy(np.array(data))
    data = data.flatten()
    # 将数据平均分成三份
    tensor_size = len(data)

    if tensor_size % 3 == 0:
        split_size = tensor_size // 3  # 向下取整
        # 分成三部分x，y，z
        x = data[:split_size]
        y = data[split_size:split_size * 2]
        z = data[split_size * 2:]
        return np.concatenate(
            [x.reshape(-1, 1), y.reshape(-1, 1), z.reshape(-1, 1)], axis=1)
    else:
        raise ValueError('文件格式有误')


def read_block_org_data_with_mx(filename):
    """
    # 读取原始数据
    :param filename: 输入文件路径
    :return: 输出三列的数据x，y，z  按照列进行拼接
    """
    data = []
    num_rows = 0
    with open(filename, 'r', encoding='ascii') as f:
        num_lines = int(f.readline().strip())
        # 读取数据的前几行信息
        # 读取文件的头部信息
        for i in range(num_lines):
            line = list(map(int, f.readline().strip().split()))
            mx = line[0]
            my = line[1]
            mz = line[2]
            # data_grop.append([num_rows, num_cols])
        # 读取数据
        for line in f:
            temp = list(map(float, line.split()))
            for i in temp:
                data.append(i)

    f.close()
    data = torch.from_numpy(np.array(data))
    data = data.flatten()
    # 将数据平均分成三份
    tensor_size = len(data)

    if tensor_size % 3 == 0:
        split_size = tensor_size // 3  # 向下取整
        # 分成三部分x，y，z
        x = data[:split_size]
        y = data[split_size:split_size * 2]
        z = data[split_size * 2:]
        return np.concatenate(
            [x.reshape(-1, 1), y.reshape(-1, 1), z.reshape(-1, 1)], axis=1), mx, my, mz
    else:
        raise ValueError('文件格式有误')


# 保存为原始的数据
def save_to_org_data(data, out_filename, mx, my, mz):
    """
    把数据保存为三维的.x网格文件

    :param data: 要保存的数据
    :param out_filename: 要保存的文件名
    :param mx: 第一个维度上的网格规模
    :param my:第二个维度上的网格规模
    :param mz:第三个维度上的网格规模
    """

    x = data[:, 0]
    y = data[:, 1]
    z = data[:, 2]
    net_bc_out_np = np.concatenate([x, y, z], axis=0)
    net_bc_out_np = net_bc_out_np.reshape(-1, 1)
    with open(out_filename, "w") as file:
        # 写入头部信息
        file.write("       " + str(1) + '\n')
        file.write("     " + str(mx) +
                   "      " + str(my) + '        ' + str(mz) + '\n')
        for i, item in enumerate(net_bc_out_np):
            # for datawl in item:
            if i % 4 == 3:
                file.write("      {:.17f}\n".format(item[0]))
            else:
                file.write("      {:.17f}".format(item[0]))
        if (i + 1) % 4 != 0:
            file.write("\n")


# ----------------------------！！！下面这三个是配套的----------------------------------
def extract_head_info(f, row):  # 坐标开始前面几行的读取
    x_num_list = []
    for i in range(row):
        t_str = f.readline().strip()
        t_str = t_str.replace(' ', ',')
        t_list = t_str.split(',')
        # print(t_list)
        for index in t_list:
            if index != '':
                x_num_list.append(int(index))

    return x_num_list


def read_file(filepath, flg):
    with open(filepath, 'r') as f:
        t_str = f.readline().strip()  # 读第一行
        # print(t_str)
        t_str = t_str.replace(' ', '')  # 取出头部文件有多少行,第一行的数字
        row = int(t_str)  # 转换为整数
        # print(row)
        # 处理头部信息
        x_num_list = extract_head_info(f, row)

        x_list = []
        y_list = []
        z_list = []
        all_list = []

        x_row = 0
        # for x in range(x_num_list[0]*x_num_list[1]-1):
        x = x_num_list[0] * x_num_list[1]
        if x % 4 == 0:
            x_row = int(x / 4)
        else:
            x_row = int(x / 4) + 1
        # print(x_row)
        # 先读x坐标
        for i in range(x_row):
            t_str = f.readline().strip()
            if not t_str:
                break
            t_str = t_str.replace('\n', '')
            t_str = t_str.replace(' ', ',')
            templist = t_str.split(',')
            for index in templist:
                if index != '':
                    x_list.append(float(index))
        # 读y坐标
        for i in range(x_row):
            t_str = f.readline().strip()
            if not t_str:
                break
            t_str = t_str.replace('\n', '')
            t_str = t_str.replace(' ', ',')
            templist = t_str.split(',')
            for index in templist:
                if index != '':
                    y_list.append(float(index))
        # 读z坐标
        if flg:
            for i in range(x_row):
                t_str = f.readline().strip()
                if not t_str:
                    break
                t_str = t_str.replace('\n', '')
                t_str = t_str.replace(' ', ',')
                templist = t_str.split(',')
                for index in templist:
                    if index != '':
                        z_list.append(float(index))

        if flg:
            for i in range(len(x_list)):
                temp_list = [(x_list[i]), (y_list[i]), (z_list[i])]
                # temp_list = [(x_list[i]), (y_list[i])]
                all_list.append(temp_list)
        else:
            for i in range(len(x_list)):
                # temp_list=[(x_list[i]),(y_list[i]),(z_list[i])]
                temp_list = [(x_list[i]), (y_list[i])]
                all_list.append(temp_list)
        return all_list, x_list, y_list, z_list, x_num_list


def extract_data(filename):
    """

    提取.x文件中的数据
    :param filename:  文件路径
    :return: [x:x坐标, y：坐标, z：z坐标, mx：x方向的区间格式（节点数需要再+1）,
    my（y方向的区间个数，节点数要+1）, list1（各种信息的交汇）]
    """
    list1 = read_file(filename, True)
    node_number = list1[4]  # x,y方向的节点数
    x_number = node_number[0]
    y_number = node_number[1]
    my = x_number - 1  # 剖分区间个数
    mx = y_number - 1
    x_axi = np.array(list1[1])
    y_axi = np.array(list1[2])
    z_axi = np.array(list1[3])

    # 这里返回的是二维的x y z坐标
    x = x_axi.reshape(mx + 1, my + 1)
    y = y_axi.reshape(mx + 1, my + 1)
    z = z_axi.reshape(mx + 1, my + 1)
    # 返回二维的x y z坐标相当于那种三通道一样的感觉
    return [x, y, z, mx, my, list1]


def createFiles(filepath):
    """
    如果没有这个文件，就创建这个文件路径
    :param filepath:
    """
    import os

    # 定义目录路径
    dir_path = filepath

    # 判断目录是否存在，如果不存在则创建
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)


# def changeBC3dSurface(standard_filepath, replace_filepath):
#     """
#     改变原来的边界的形状
#     :param standard_filepath:  标准边界的 .x 数据的路径
#     :param replace_filepath:  需要替换的 .x 数据的路径
#     """
#     # 读取标准数据和待替换数据
#     data_standard, row1, row2, row3 = read_block_org_data_with_mx(
#         filename=standard_filepath)
#     data_no_standard, _, _, _ = read_block_org_data_with_mx(
#         filename=replace_filepath)
#
#     # 将数据重塑为三维数组 [row1, row2, row3, 3] 表示三维坐标点
#     data_standard_x = data_standard[:, 0].reshape(row1, row2, row3)
#     data_standard_y = data_standard[:, 1].reshape(row1, row2, row3)
#     data_standard_z = data_standard[:, 2].reshape(row1, row2, row3)
#
#     data_no_standard_x = data_no_standard[:, 0].reshape(row1, row2, row3)
#     data_no_standard_y = data_no_standard[:, 1].reshape(row1, row2, row3)
#     data_no_standard_z = data_no_standard[:, 2].reshape(row1, row2, row3)
#
#     # 替换数据边界
#     # 替换最后一列 (z = 0 的面)
#     for i in range(0, row1):
#         for j in range(0, row2):
#             data_no_standard_x[i, j, 0] = data_standard_x[i, j, 0]
#             data_no_standard_y[i, j, 0] = data_standard_y[i, j, 0]
#             data_no_standard_z[i, j, 0] = data_standard_z[i, j, 0]
#
#             data_no_standard_x[i, j, row3 - 1] = data_standard_x[i, j, row3 - 1]
#             data_no_standard_y[i, j, row3 - 1] = data_standard_y[i, j, row3 - 1]
#             data_no_standard_z[i, j, row3 - 1] = data_standard_z[i, j, row3 - 1]
#
#     # 替换最后一行 (y = row2 - 1 的面)
#     for i in range(0, row2):
#         for k in range(0, row3):
#             data_no_standard_x[row1 - 1, i, k] = data_standard_x[row1 - 1, i, k]
#             data_no_standard_y[row1 - 1, i, k] = data_standard_y[row1 - 1, i, k]
#             data_no_standard[row1 - 1, i, k] = data_standard[row1 - 1, i, k]
#
#             data_no_standard_x[0, i, k] = data_standard_x[0, i, k]
#             data_no_standard_y[0, i, k] = data_standard_y[0, i, k]
#             data_no_standard[0, i, k] = data_standard[0, i, k]
#
#     # 侧面 (y = 0)
#     for j in range(0, row1):
#         for k in range(0, row3):
#             data_no_standard_x[j, 0, k] = data_standard_x[j, 0, k]
#             data_no_standard_y[j, 0, k] = data_standard_y[j, 0, k]
#             data_no_standard_z[j, 0, k] = data_standard_z[j, 0, k]
#
#             data_no_standard_x[j, row2 - 1, k] = data_standard_x[j, row2 - 1, k]
#             data_no_standard_y[j, row2 - 1, k] = data_standard_y[j, row2 - 1, k]
#             data_no_standard_z[j, row2 - 1, k] = data_standard_z[j, row2 - 1, k]
#
#     # 将数据重塑为二维数组以返回
#     # data_no_standard = data_no_standard.reshape(-1, 3)
#     data_no_standard = np.concatenate([data_no_standard_x, data_no_standard_y, data_no_standard_z], axis=1)
#
#     return data_no_standard


# def extract_Bc3dBLockSurface(filename):
#     """
#     提取三维网格所有表面的点（6个面上的点）
#     :param filename: 文件名称
#     """
#     # 读取文件数据
#     data1, row1, row2, row3 = read_block_org_data_with_mx(filename=filename)
#     data1 = data1.reshape(row1, row2, row3, 3)  # 重塑为 3D 坐标数据
#
#     data = []  # 存放表面点
#
#     # 提取 z=0 的平面（前面）
#     for i in range(0, row1):
#         for j in range(0, row2):
#             data.append(data1[i, j, 0])
#
#     # 提取 z=row3-1 的平面（后面）
#     for i in range(0, row1):
#         for j in range(0, row2):
#             data.append(data1[i, j, row3 - 1])
#
#     # 提取 y=0 的平面（左侧）
#     for i in range(0, row1):
#         for k in range(0, row3):
#             data.append(data1[i, 0, k])
#
#     # 提取 y=row2-1 的平面（右侧）
#     for i in range(0, row1):
#         for k in range(0, row3):
#             data.append(data1[i, row2 - 1, k])
#
#     # 提取 x=0 的平面（下方）
#     for j in range(0, row2):
#         for k in range(0, row3):
#             data.append(data1[0, j, k])
#
#     # 提取 x=row1-1 的平面（上方）
#     for j in range(0, row2):
#         for k in range(0, row3):
#             data.append(data1[row1 - 1, j, k])
#
#     # 转换为 numpy 数组返回
#     data = np.array(data)
#     # drawData(data,'a')
#     return data
def extract_bc_index(file_x_name):
    """
    提取三维网格所有表面的点（6个面上的点）
    :param filename: 文件名称
    """
    # 读取文件数据
    data_x = read_block_org_data(filename=file_x_name)
    # data_y = read_block_org_data(filename=file_y_name)

    # 找到满足条件的索引
    tolerance = 1e-5

    indices = np.argwhere(
        np.isclose(data_x[:, 0], 0, atol=tolerance) | np.isclose(data_x[:, 0], 1, atol=tolerance) |
        np.isclose(data_x[:, 1], 0, atol=tolerance) | np.isclose(data_x[:, 1], 1, atol=tolerance) |
        np.isclose(data_x[:, 2], 0, atol=tolerance) | np.isclose(data_x[:, 2], 1, atol=tolerance)
    )

    return indices


def change_Bc3dBLockSurface_use_tolerance(datax_filepath, pre_datay_filepath, gt_datay_filepath):
    """
    提取三维网格所有表面的点（6个面上的点）
    :param filename: 文件名称
    """
    # 读取文件数据
    data_x = read_block_org_data(filename=datax_filepath)
    data_y_pre, _, _, _ = read_block_org_data_with_mx(filename=pre_datay_filepath)
    data_y_gt, _, _, _ = read_block_org_data_with_mx(filename=gt_datay_filepath)

    # 找到满足条件的索引
    tolerance = 1e-5

    indices = np.argwhere(
        np.isclose(data_x[:, 0], 0, atol=tolerance) | np.isclose(data_x[:, 0], 1, atol=tolerance) |
        np.isclose(data_x[:, 1], 0, atol=tolerance) | np.isclose(data_x[:, 1], 1, atol=tolerance) |
        np.isclose(data_x[:, 2], 0, atol=tolerance) | np.isclose(data_x[:, 2], 1, atol=tolerance)
    )

    data_y_pre[indices] = data_y_gt[indices]
    return data_y_pre


def change_con3dBLockSurface_use_tolerance(datax_filepath, pre_datay_filepath, gt_datay_filepath):
    """
    :param filename: 文件名称
    """
    # 读取文件数据
    data_x = read_block_org_data(filename=datax_filepath)
    data_y_pre, _, _, _ = read_block_org_data_with_mx(filename=pre_datay_filepath)
    data_y_gt, _, _, _ = read_block_org_data_with_mx(filename=gt_datay_filepath)

    # 找到满足条件的索引
    tolerance = 1e-8

    # 找到立方体的12条棱上的点
    indices = np.argwhere(
        (np.isclose(data_x[:, 0], 0, atol=tolerance) & np.isclose(data_x[:, 1], 0, atol=tolerance)) |  # y=0, z=0
        (np.isclose(data_x[:, 0], 1, atol=tolerance) & np.isclose(data_x[:, 1], 0, atol=tolerance)) |  # y=0, z=1
        (np.isclose(data_x[:, 1], 0, atol=tolerance) & np.isclose(data_x[:, 2], 0, atol=tolerance)) |  # x=0, y=0
        (np.isclose(data_x[:, 1], 1, atol=tolerance) & np.isclose(data_x[:, 2], 0, atol=tolerance)) |  # x=1, y=0
        (np.isclose(data_x[:, 0], 0, atol=tolerance) & np.isclose(data_x[:, 2], 0, atol=tolerance)) |  # z=0, y=0
        (np.isclose(data_x[:, 2], 1, atol=tolerance) & np.isclose(data_x[:, 0], 0, atol=tolerance)) |  # z=0, y=0
        (np.isclose(data_x[:, 2], 1, atol=tolerance) & np.isclose(data_x[:, 1], 1, atol=tolerance)) |  # z=0, y=0
        (np.isclose(data_x[:, 0], 1, atol=tolerance) & np.isclose(data_x[:, 2], 0, atol=tolerance)) |  # z=0, y=1
        (np.isclose(data_x[:, 0], 0, atol=tolerance) & np.isclose(data_x[:, 2], 1, atol=tolerance)) |  # z=1, y=0
        (np.isclose(data_x[:, 0], 1, atol=tolerance) & np.isclose(data_x[:, 2], 1, atol=tolerance)) |  # z=1, y=1
        (np.isclose(data_x[:, 0], 0, atol=tolerance) & np.isclose(data_x[:, 1], 1, atol=tolerance)) |  # z=1, y=1
        (np.isclose(data_x[:, 0], 1, atol=tolerance) & np.isclose(data_x[:, 1], 1, atol=tolerance)) |
        (np.isclose(data_x[:, 1], 0, atol=tolerance) & np.isclose(data_x[:, 2], 1, atol=tolerance))
    )

    data_y_pre[indices] = data_y_gt[indices]

    # # 设置绘图
    # fig = plt.figure()
    # ax = fig.add_subplot(111, projection='3d')
    #
    # tesmp = data_x[indices]
    # # 去除大小为1的维度
    # data_y_pre = data_y_pre.squeeze(1)  # 指定维度1
    #
    # # 确保正确的坐标轴
    # ax.scatter(tesmp[:, 0], tesmp[:, 1], tesmp[:, 2], color='r', label='Predicted')
    #
    # # 添加标签和图例
    # ax.set_xlabel('X Label')
    # ax.set_ylabel('Y Label')
    # ax.set_zlabel('Z Label')
    # ax.legend()
    #
    # # 显示图形
    # plt.show()

    return data_y_pre


def genFilePath(model_name,  opt_test, useawl=False,use_point_weight=False,use_fd=False):
    """
    给模型和日志创建目录名字并进行区分
    :param use_fd: 是否使用FD方法
    :param model_name: 使用的是那种类型的神经网络
    :param useGradup:是否使用了梯度上升
    :param sign:是否使用梯度上升中的符号函数
    :param use_point_weight:是否使用点加权
    :param opt_test:优化器选项，是一个字符串
    :param lr:初始学习率
    :return:返回创建好的路径名字
    """
    # model_name = net1.__class__.__name__
    # print(model_name)
    file_str = ''
    # 使用的是那种网络把名字作为开头
    file_str += model_name
    if use_point_weight:
        file_str += 'PointWeight'
    file_str += opt_test
    if use_fd:
        file_str += 'FD'
    else:
        file_str += 'AD'
    if useawl:
        file_str += 'awl'

    return file_str


def f_elliptic_3d_fd(domain_inputs, combined_model, length=1):
    """
    计算三维椭圆方程的损失，使用有限差分法进行离散化。

    :param domain_inputs: 输入的三维坐标数据，包含 xi, eta, zeta。
    :param combined_model: 包含网络模型的对象，用于预测函数值。
    :param length: 定义的长度尺度，用于生成网格点。
    :return: 返回三个损失值，分别对应于 x, y, z 方向的 PDE.x 损失。
    """
    xi, eta, zeta = domain_inputs[:, 0], domain_inputs[:, 1], domain_inputs[:, 2]
    temp1 = np.linspace(0, length, 400)
    dx = abs(temp1[0] - temp1[1]) / 3
    xi_e, xi_w = xi + dx, xi - dx  # 东邻和西邻的kexi坐标
    eta_n, eta_s = eta + dx, eta - dx  # 北邻和南邻的yita坐标
    zeta_u, zeta_d = zeta + dx, zeta - dx  # 北邻和南邻的yita坐标

    # 计算东邻、西邻、北邻、南邻和上下邻的坐标
    xi_e = xi_e.reshape(-1, 1)
    xi_w = xi_w.reshape(-1, 1)
    eta_n = eta_n.reshape(-1, 1)
    eta_s = eta_s.reshape(-1, 1)
    zeta_u = zeta_u.reshape(-1, 1)
    zeta_d = zeta_d.reshape(-1, 1)
    xi = xi.reshape(-1, 1)
    eta = eta.reshape(-1, 1)
    zeta = zeta.reshape(-1, 1)

    # 使用网络模型预测不同邻居的值
    xyz = combined_model.net_u(torch.cat((xi, eta, zeta), dim=1))
    xyz_e = combined_model.net_u(torch.cat((xi_e, eta, zeta), dim=1))
    xyz_w = combined_model.net_u(torch.cat((xi_w, eta, zeta), dim=1))
    xyz_n = combined_model.net_u(torch.cat((xi, eta_n, zeta), dim=1))
    xyz_s = combined_model.net_u(torch.cat((xi, eta_s, zeta), dim=1))
    xyz_u = combined_model.net_u(torch.cat((xi, eta, zeta_u), dim=1))
    xyz_d = combined_model.net_u(torch.cat((xi, eta, zeta_d), dim=1))

    # 计算对角线邻居的值
    xe_yn_z = combined_model.net_u(torch.cat((xi_e, eta_n, zeta), dim=1))
    xw_ys_z = combined_model.net_u(torch.cat((xi_w, eta_s, zeta), dim=1))
    xw_yn_z = combined_model.net_u(torch.cat((xi_w, eta_n, zeta), dim=1))
    xe_ys_z = combined_model.net_u(torch.cat((xi_e, eta_s, zeta), dim=1))

    xyn_zu = combined_model.net_u(torch.cat((xi, eta_n, zeta_u), dim=1))
    xys_zu = combined_model.net_u(torch.cat((xi, eta_s, zeta_u), dim=1))
    xyn_zd = combined_model.net_u(torch.cat((xi, eta_n, zeta_d), dim=1))
    xys_zd = combined_model.net_u(torch.cat((xi, eta_s, zeta_d), dim=1))
    xw_yz_u = combined_model.net_u(torch.cat((xi_w, eta, zeta_u), dim=1))
    xw_yzd = combined_model.net_u(torch.cat((xi_w, eta, zeta_d), dim=1))
    xe_yzu = combined_model.net_u(torch.cat((xi_e, eta, zeta_u), dim=1))
    xe_yzd = combined_model.net_u(torch.cat((xi_e, eta, zeta_d), dim=1))

    # 解构 xyz 和邻居的值
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    x_e, y_e, z_e = xyz_e[:, 0], xyz_e[:, 1], xyz_e[:, 2]
    x_w, y_w, z_w = xyz_w[:, 0], xyz_w[:, 1], xyz_w[:, 2]
    x_n, y_n, z_n = xyz_n[:, 0], xyz_n[:, 1], xyz_n[:, 2]
    x_s, y_s, z_s = xyz_s[:, 0], xyz_s[:, 1], xyz_s[:, 2]
    x_u, y_u, z_u = xyz_u[:, 0], xyz_u[:, 1], xyz_u[:, 2]
    x_d, y_d, z_d = xyz_d[:, 0], xyz_d[:, 1], xyz_d[:, 2]

    x_en, y_en, z_en = xe_yn_z[:, 0], xe_yn_z[:, 1], xe_yn_z[:, 2]
    x_ws, y_ws, z_ws = xw_ys_z[:, 0], xw_ys_z[:, 1], xw_ys_z[:, 2]
    x_wn, y_wn, z_wn = xw_yn_z[:, 0], xw_yn_z[:, 1], xw_yn_z[:, 2]
    x_es, y_es, z_es = xe_ys_z[:, 0], xe_ys_z[:, 1], xe_ys_z[:, 2]

    x_nu, y_nu, z_nu = xyn_zu[:, 0], xyn_zu[:, 1], xyn_zu[:, 2]
    x_su, y_su, z_su = xys_zu[:, 0], xys_zu[:, 1], xys_zu[:, 2]
    x_nd, y_nd, z_nd = xyn_zd[:, 0], xyn_zd[:, 1], xyn_zd[:, 2]
    x_sd, y_sd, z_sd = xys_zd[:, 0], xys_zd[:, 1], xys_zd[:, 2]
    x_wu, y_wu, z_wu = xw_yz_u[:, 0], xw_yz_u[:, 1], xw_yz_u[:, 2]
    x_wd, y_wd, z_wd = xw_yzd[:, 0], xw_yzd[:, 1], xw_yzd[:, 2]
    x_eu, y_eu, z_eu = xe_yzu[:, 0], xe_yzu[:, 1], xe_yzu[:, 2]
    x_ed, y_ed, z_ed = xe_yzd[:, 0], xe_yzd[:, 1], xe_yzd[:, 2]

    # 计算中心坐标
    xe_cd2 = (x + x_e) / 2.0
    xw_cd2 = (x_w + x) / 2.0
    xn_cd2 = (x + x_n) / 2.0
    xs_cd2 = (x_s + x) / 2.0
    xu_cd2 = (x + x_u) / 2.0
    xd_cd2 = (x_d + x) / 2.0
    x_xi = (xe_cd2 - xw_cd2) / dx
    x_eta = (xn_cd2 - xs_cd2) / dx
    x_zeta = (xu_cd2 - xd_cd2) / dx

    # 计算有限差分法导数
    ye_cd2 = (y + y_e) / 2.0
    yw_cd2 = (y_w + y) / 2.0
    yn_cd2 = (y + y_n) / 2.0
    ys_cd2 = (y_s + y) / 2.0
    yu_cd2 = (y + y_u) / 2.0
    yd_cd2 = (y_d + y) / 2.0
    y_xi = (ye_cd2 - yw_cd2) / dx
    y_eta = (yn_cd2 - ys_cd2) / dx
    y_zeta = (yu_cd2 - yd_cd2) / dx

    ze_cd2 = (z + z_e) / 2.0
    zw_cd2 = (z_w + z) / 2.0
    zn_cd2 = (z + z_n) / 2.0
    zs_cd2 = (z_s + z) / 2.0
    zu_cd2 = (z + z_u) / 2.0
    zd_cd2 = (z_d + z) / 2.0
    z_xi = (ze_cd2 - zw_cd2) / dx
    z_eta = (zn_cd2 - zs_cd2) / dx
    z_zeta = (zu_cd2 - zd_cd2) / dx

    # 计算在 xi 方向上的二阶导数
    x_xi_xi = (x_w - 2 * x + x_e) / (dx ** 2)
    y_xi_xi = (y_w - 2 * y + y_e) / (dx ** 2)
    z_xi_xi = (z_w - 2 * z + z_e) / (dx ** 2)

    # 计算在 eta 方向上的二阶导数
    x_eta_eta = (x_s - 2 * x + x_n) / (dx ** 2)
    y_eta_eta = (y_s - 2 * y + y_n) / (dx ** 2)
    z_eta_eta = (z_s - 2 * z + z_n) / (dx ** 2)

    # 计算在 zeta 方向上的二阶导数
    x_zeta_zeta = (x_u - 2 * x + x_d) / (dx ** 2)
    y_zeta_zeta = (y_u - 2 * y + y_d) / (dx ** 2)
    z_zeta_zeta = (z_u - 2 * z + z_d) / (dx ** 2)

    # 计算在 xi 和 eta 方向上的混合导数
    x_xi_eta = (x_en - x_wn - x_es + x_ws) / ((dx ** 2) * 4)
    y_xi_eta = (y_en - y_wn - y_es + y_ws) / ((dx ** 2) * 4)
    z_xi_eta = (z_en - z_wn - z_es + z_ws) / ((dx ** 2) * 4)

    x_eta_zeta = (x_nu + x_sd - x_su - x_nd) / ((dx ** 2) * 4)
    y_eta_zeta = (y_nu + y_sd - y_su - y_nd) / ((dx ** 2) * 4)
    z_eta_zeta = (z_nu + z_sd - z_su - z_nd) / ((dx ** 2) * 4)

    # 计算在 zeta 和 xi 方向上的混合导数
    x_zeta_xi = (x_eu + x_wd - x_ed - x_wu) / ((dx ** 2) * 4)
    y_zeta_xi = (y_eu + y_wd - y_ed - y_wu) / ((dx ** 2) * 4)
    z_zeta_xi = (z_eu + z_wd - z_ed - z_wu) / ((dx ** 2) * 4)

    # g11 = x_k ** 2 + y_k ** 2 + z_k ** 2
    # g22 = x_yita ** 2 + y_yita ** 2 + z_yita ** 2
    # g33 = x_zata ** 2 + y_zata ** 2 + z_zata ** 2
    # g12 = x_k * x_yita + y_k * y_yita + z_k * z_yita
    # g31 = x_zata * x_k + y_zata * y_k + z_zata * z_k
    # g23 = x_yita * x_zata + y_yita * y_zata + z_yita * z_zata
    # g21 = g12

    g11 = x_xi ** 2 + y_xi ** 2 + z_xi ** 2
    g22 = x_eta ** 2 + y_eta ** 2 + z_eta ** 2
    g33 = x_zeta ** 2 + y_zeta ** 2 + z_zeta ** 2
    g12 = x_xi * x_eta + y_xi * y_eta + z_xi * z_eta
    g31 = x_zeta * x_xi + y_zeta * y_xi + z_zeta * z_xi
    g23 = x_eta * x_zeta + y_eta * y_zeta + z_eta * z_zeta
    g21 = g12  # g21 和 g12 相等（对称性）

    a1 = g22 * g33 - g23 ** 2
    a2 = g33 * g11 - g31 ** 2
    a3 = g11 * g22 - g12 ** 2

    b12 = g23 * g31 - g21 * g33
    b23 = g31 * g12 - g23 * g11
    b31 = g12 * g23 - g31 * g22

    f1 = a1 * x_xi_xi + a2 * x_eta_eta + a3 * x_zeta_zeta + 2 * \
         (b12 * x_xi_eta + b23 * x_eta_zeta + b31 * x_zeta_xi)
    f2 = a1 * y_xi_xi + a2 * y_eta_eta + a3 * y_zeta_zeta + 2 * \
         (b12 * y_xi_eta + b23 * y_eta_zeta + b31 * y_zeta_xi)
    f3 = a1 * z_xi_xi + a2 * z_eta_eta + a3 * z_zeta_zeta + 2 * \
         (b12 * z_xi_eta + b23 * z_eta_zeta + b31 * z_zeta_xi)

    zero_vec = torch.zeros_like(f1)
    cost_function = torch.nn.MSELoss()

    loss_f1 = cost_function(f1, zero_vec)
    loss_f2 = cost_function(f2, zero_vec)
    loss_f3 = cost_function(f3, zero_vec)

    return [loss_f1, loss_f2, loss_f3]


def f_elliptic_3d(data_in, net,epx_id=None,latent_in=None):
    """
    该函数计算三维数据的导数和相关的公式。

    :param data_in: 输入数据，通常是一个包含三维坐标的张量。
    :param net: 神经网络模型，用于对输入数据进行前向传播。
    :return: 返回三个计算结果，分别对应于 f1, f2, f3。
    """

    if hasattr(net, 'net_u') and net.net_u is not None:
        # temp = net.net_u(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1).unsqueeze(2))
        if epx_id is not None:
            temp = net.net_u(data_in, epx_id=epx_id)
        if latent_in is not None:
            temp = net.net_u(data_in, latent_in=latent_in)
    else:
        temp = net(data_in)

    # --------------------------------------
    x, y, z = temp[:, 0], temp[:, 1], temp[:, 2]
    # 计算 x 对输入数据的梯度（偏导数）
    # 计算 x 对输入数据的梯度（偏导数）
    x_xi = torch.autograd.grad(x.sum(), data_in, create_graph=True)[0][:, 0]
    x_xi_xi = torch.autograd.grad(
        x_xi.sum(), data_in, create_graph=True)[0][:, 0]
    x_eta = torch.autograd.grad(x.sum(), data_in, create_graph=True)[0][:, 1]
    x_eta_eta = torch.autograd.grad(
        x_eta.sum(), data_in, create_graph=True)[0][:, 1]
    x_xi_eta = torch.autograd.grad(
        x_xi.sum().sum(), data_in, create_graph=True)[0][:, 1]
    x_zeta = torch.autograd.grad(x.sum(), data_in, create_graph=True)[0][:, 2]
    x_eta_zeta = torch.autograd.grad(
        x_eta.sum(), data_in, create_graph=True)[0][:, 2]
    x_zeta_xi = torch.autograd.grad(
        x_zeta.sum(), data_in, create_graph=True)[0][:, 0]
    x_zeta_zeta = torch.autograd.grad(
        x_zeta.sum(), data_in, create_graph=True)[0][:, 2]

    # 计算 y 对输入数据的梯度（偏导数）
    y_xi = torch.autograd.grad(y.sum(), data_in, create_graph=True)[0][:, 0]
    y_xi_xi = torch.autograd.grad(
        y_xi.sum(), data_in, create_graph=True)[0][:, 0]
    y_eta = torch.autograd.grad(y.sum(), data_in, create_graph=True)[0][:, 1]
    y_eta_eta = torch.autograd.grad(
        y_eta.sum(), data_in, create_graph=True)[0][:, 1]
    y_xi_eta = torch.autograd.grad(
        y_xi.sum(), data_in, create_graph=True)[0][:, 1]
    y_zeta = torch.autograd.grad(y.sum(), data_in, create_graph=True)[0][:, 2]
    y_zeta_zeta = torch.autograd.grad(
        y_zeta.sum(), data_in, create_graph=True)[0][:, 2]
    y_eta_zeta = torch.autograd.grad(
        y_eta.sum(), data_in, create_graph=True)[0][:, 2]
    y_zeta_xi = torch.autograd.grad(
        y_zeta.sum(), data_in, create_graph=True)[0][:, 0]

    # 计算 z 对输入数据的梯度（偏导数）
    z_xi = torch.autograd.grad(z.sum(), data_in, create_graph=True)[0][:, 0]
    z_xi_xi = torch.autograd.grad(
        z_xi.sum(), data_in, create_graph=True)[0][:, 0]
    z_eta = torch.autograd.grad(z.sum(), data_in, create_graph=True)[0][:, 1]
    z_eta_eta = torch.autograd.grad(
        z_eta.sum(), data_in, create_graph=True)[0][:, 1]
    z_xi_eta = torch.autograd.grad(
        z_xi.sum(), data_in, create_graph=True)[0][:, 1]
    z_zeta = torch.autograd.grad(z.sum(), data_in, create_graph=True)[0][:, 2]
    z_zeta_zeta = torch.autograd.grad(
        z_zeta.sum(), data_in, create_graph=True)[0][:, 2]
    z_eta_zeta = torch.autograd.grad(
        z_eta.sum(), data_in, create_graph=True)[0][:, 2]
    z_zeta_xi = torch.autograd.grad(
        z_zeta.sum(), data_in, create_graph=True)[0][:, 0]

    g11 = x_xi ** 2 + y_xi ** 2 + z_xi ** 2
    g22 = x_eta ** 2 + y_eta ** 2 + z_eta ** 2
    g33 = x_zeta ** 2 + y_zeta ** 2 + z_zeta ** 2
    g12 = x_xi * x_eta + y_xi * y_eta + z_xi * z_eta
    g31 = x_zeta * x_xi + y_zeta * y_xi + z_zeta * z_xi
    g23 = x_eta * x_zeta + y_eta * y_zeta + z_eta * z_zeta
    g21 = g12  # g21 和 g12 相等（对称性）

    # 计算某些特定的值用于后续的公式
    a1 = g22 * g33 - g23 ** 2
    a2 = g33 * g11 - g31 ** 2
    a3 = g11 * g22 - g12 ** 2

    b12 = g23 * g31 - g21 * g33
    b23 = g31 * g12 - g23 * g11
    b31 = g12 * g23 - g31 * g22

    # 计算最终的结果 f1, f2, f3
    f1 = a1 * x_xi_xi + a2 * x_eta_eta + a3 * x_zeta_zeta + 2 * \
         (b12 * x_xi_eta + b23 * x_eta_zeta + b31 * x_zeta_xi)
    f2 = a1 * y_xi_xi + a2 * y_eta_eta + a3 * y_zeta_zeta + 2 * \
         (b12 * y_xi_eta + b23 * y_eta_zeta + b31 * y_zeta_xi)
    f3 = a1 * z_xi_xi + a2 * z_eta_eta + a3 * z_zeta_zeta + 2 * \
         (b12 * z_xi_eta + b23 * z_eta_zeta + b31 * z_zeta_xi)

    zero_vec = torch.zeros_like(f1)
    cost_function = torch.nn.MSELoss()

    loss_f1 = cost_function(f1, zero_vec)
    loss_f2 = cost_function(f2, zero_vec)
    loss_f3 = cost_function(f3, zero_vec)

    return [loss_f1, loss_f2, loss_f3]  # 返回计算得到的结果
