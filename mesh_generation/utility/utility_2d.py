from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from torch import nn
from typing import List, Tuple, Dict

from mesh_generation.utility.dataset_2d import read_all_lab_data_norm
from mesh_generation.utility.dataset_3d import read_all_lab_data_norm_3d

'''
本文档是对pointwise导出数据的读取，处理（可视化等），保存的使用文件
pointwise种使用2d和3d导出的数据是一样的；只是2d的z维度的数据全为0；
'''


def read_org_data(filename):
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
            # num_dim = 3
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
        all_list, x_list, y_list, z_list, x_num_list = readFile(filename,
                                                                flg=False)
        x_list = np.array(x_list)
        y_list = np.array(y_list)
        x_list = x_list.reshape(-1, 1)
        z = np.zeros_like(x_list.reshape(-1, 1))
        return np.concatenate(
            [x_list.reshape(-1, 1), y_list.reshape(-1, 1), z], axis=1)
        # raise ValueError('文件格式有误')


def extractHeadInfo(f, row):  # 坐标开始前面几行的读取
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


def readFile(filepath, flg):
    with open(filepath, 'r') as f:
        t_str = f.readline().strip()  # 读第一行
        # print(t_str)
        t_str = t_str.replace(' ', '')  # 取出头部文件有多少行,第一行的数字
        row = int(t_str)  # 转换为整数
        # print(row)
        # 处理头部信息
        x_num_list = extractHeadInfo(f, row)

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


def get_internal_points(x_list, y_list, x_num_list):
    x_number = x_num_list[0]
    y_number = x_num_list[1]

    interior_points = []
    boundary_points = []
    for i in range(y_number):
        for j in range(x_number):
            if i == 0 or i == y_number - 1 or j == 0 or j == x_number - 1:
                # 如果是边界点，跳过
                continue
                # 提取上边界点
            else:
                # 如果是内部点
                interior_points.append((x_list[i * x_number + j], y_list[i * x_number + j]))

    # 将内部点转换为 NumPy 数组
    interior_points_tensor = np.array(interior_points)

    for j in range(x_number):
        # 上边界点对应 y = 1 的点
        boundary_points.append(
            (x_list[(y_number - 1) * x_number + j], y_list[(y_number - 1) * x_number + j]))
        # 提取左边界点 (对应 x = 0 的点)
    for i in range(y_number):
        boundary_points.append((x_list[i * x_number], y_list[i * x_number]))

        # 提取下边界点 (对应 y = 0 的点)
    for j in range(x_number):
        boundary_points.append((x_list[j], y_list[j]))

        # 提取右边界点 (对应 x = 1 的点)
    for i in range(y_number):
        boundary_points.append(
            (x_list[i * x_number + (x_number - 1)], y_list[i * x_number + (x_number - 1)]))
    boundary_points = np.array(boundary_points)

    return interior_points_tensor, boundary_points


def read_org_data_with_mx(filename):
    """
    读取原始数据并将其分成三列（x, y, z），同时返回数据的行数和列数。

    参数:
    - filename: 输入文件的路径

    返回:
    - data: 拼接后的三列数据，形状为 (num_rows * num_cols, 3)
    - num_rows: 数据的行数
    - num_cols: 数据的列数
    """
    data = []  # 用于存储文件中的数据
    data_grop = []  # 用于存储文件头部信息中的行和列数

    with open(filename, 'r', encoding='ascii') as f:
        # 读取文件的第一行，表示头部信息的行数
        num_lines = int(f.readline().strip())

        # 读取头部信息，提取 num_rows 和 num_cols
        for i in range(num_lines):
            line = list(map(int, f.readline().strip().split()))
            num_rows = line[0]  # 行数
            num_cols = line[1]  # 列数
            data_grop.append([num_rows, num_cols])

        # 读取剩余的数据部分
        for line in f:
            temp = list(map(float, line.split()))  # 将每一行的数据转换为浮点数
            for i in temp:
                data.append(i)  # 将数据添加到 data 列表中

    f.close()  # 关闭文件

    # 将 data 列表转换为 PyTorch 张量并展平为一维
    data = torch.from_numpy(np.array(data))
    data = data.flatten()

    # 获取数据的总大小
    tensor_size = len(data)

    # 检查数据能否平均分为三部分（x, y, z）
    if tensor_size % 3 == 0:
        split_size = tensor_size // 3  # 计算每一列的大小

        # 分割数据为三列: x, y, z
        x = data[:split_size]
        y = data[split_size:split_size * 2]
        z = data[split_size * 2:]

        # 将 x, y, z 数据拼接在一起并转换为 NumPy 数组，形状为 (split_size, 3)
        return np.concatenate(
            [x.reshape(-1, 1), y.reshape(-1, 1), z.reshape(-1, 1)], axis=1), num_rows, num_cols,
    else:
        all_list, x_list, y_list, z_list, x_num_list = readFile(filename,
                                                                flg=False)
        x_list = np.array(x_list)
        y_list = np.array(y_list)
        x_list = x_list.reshape(-1, 1)
        z = np.zeros_like(x_list.reshape(-1, 1))
        return np.concatenate(
            [x_list.reshape(-1, 1), y_list.reshape(-1, 1), z], axis=1), x_num_list[0], x_num_list[1]
        # interior_points_tensor, boundary_points = get_internal_points(x_list, y_list, x_num_list)

        # 如果数据不能被平均分成三份，则抛出错误
        # raise ValueError('文件格式有误')


# 保存为原始的数据
def saveto_org_data(data, filename, mx1, my1):
    """
    保存为原始格式的数据，在其他方法中调用了 应该不直接调用了
    如果运用到三维还需要改一些参数
    :param data: 要保存的数据x，y，z横向拼接
    :param filename: 输出文件名字
    :param mx1: 网格点数  这里不再+1  给入的时候直接给最大即可 用于写入文件的头部信息
    """
    x = data[:, 0]
    y = data[:, 1]
    z = data[:, 2]
    net_bc_out_np = np.concatenate([x, y, z], axis=0)
    net_bc_out_np = net_bc_out_np.reshape(-1, 1)

    with open(filename, "w") as file:
        # 写入头部信息
        file.write("       " + str(1) + '\n')
        file.write("     " + str(mx1) +
                   "      " + str(my1) + '        ' + str(1) + '\n')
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


def extractHeadInfo(f, row):  # 坐标开始前面几行的读取
    x_num_list = []
    for i in range(row):
        t_str = f.readline().strip()
        t_str = t_str.replace(' ', ',')
        t_list = t_str.split(',')
        # print(t_list)
        for index in t_list:
            if index != '':
                x_num_list.append(int(index))
        # x_num = int(t_list[0])  # x坐标数量
        # x_num_list.append(x_num)
        # x_num = int(t_list[7])  # y坐标数量
        # x_num_list.append(x_num)
        # print(x_num_list)
    return x_num_list


def readFile(filepath, flg):
    with open(filepath, 'r') as f:
        t_str = f.readline().strip()  # 读第一行
        # print(t_str)
        t_str = t_str.replace(' ', '')  # 取出头部文件有多少行,第一行的数字
        row = int(t_str)  # 转换为整数
        # print(row)
        # 处理头部信息
        x_num_list = extractHeadInfo(f, row)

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
    data, x_number, y_number = read_org_data_with_mx(filename)
    # _, x_list, y_list, z_list, x_num_list = readFile(filename, flg=False)
    # x_number=x_num_list[0]
    # y_number=x_num_list[1]
    # z_number=x_num_list[2]

    my = x_number - 1  # 剖分区间个数
    mx = y_number - 1
    x_axi = data[:, 0]
    y_axi = data[:, 1]
    z_axi = data[:, 2]
    # x_axi = np.array(x_list)
    # y_axi = np.array(y_list)
    # z_axi = np.array(z_list)

    # 这里返回的是二维的x y z坐标
    x = x_axi.reshape(mx + 1, my + 1)
    y = y_axi.reshape(mx + 1, my + 1)
    z = z_axi.reshape(mx + 1, my + 1)
    # 返回二维的x y z坐标相当于那种三通道一样的感觉
    return [x, y, z, mx, my, data]


def extract_bc(file_path):
    """
    提取外形的边界
    :param file_path: 文件的路径
    :return:提取外形的边界   mx：网格点的数量(-1)  my  网格点数量（少一个） list1不用管
    """
    # 先把x y z数据提取出来  再去提取边界
    x, y, z, mx, my, list1 = extract_data(file_path)

    databc = []

    # 第一行和最后一行
    databc.extend([[x[0, i], y[0, i], z[0, i]] for i in range(my + 1)])
    databc.extend([[x[mx, i], y[mx, i], z[mx, i]] for i in range(my + 1)])

    # 第一列和最后一列（排除第一行和最后一行）
    for i in range(1, mx):
        databc.append([x[i, 0], y[i, 0], z[i, 0]])
        databc.append([x[i, my], y[i, my], z[i, my]])
    # 添加四个角点
    databc.append([x[0, 0], y[0, 0], z[0, 0]])
    databc.append([x[0, my], y[0, my], z[0, my]])
    databc.append([x[mx, 0], y[mx, 0], z[mx, 0]])
    databc.append([x[mx, my], y[mx, my], z[mx, my]])

    return databc, mx, my


def change_bc_with_num(standard_filepath, need_replace_filepath, num):
    """
    :param standard_filepath:
    :param need_replace_filepath:
    :param num:
    :return:
    """

    # 提取标准边界文件的数据
    x1, y1, z1, mx1, my1, list1 = extract_data(filename=standard_filepath)

    # 提取需要替换的文件数据
    x2, y2, z2, mx2, my2, list2 = extract_data(filename=need_replace_filepath)

    # 将数据转换为 NumPy 数组，便于操作
    x1 = np.array(x1)
    y1 = np.array(y1)
    z1 = np.array(z1)

    x2 = np.array(x2)
    y2 = np.array(y2)
    z2 = np.array(z2)

    # 当标准边界的行数和列数相等时，进行矩形区域的替换操作
    if mx1 == my1:
        for n in range(num):
            temp1 = 0 + n  # 从第 n 行开始替换
            temp2 = mx1 - n  # 从第 mx1 - n 行开始替换

            for i in range(temp2 + 1):
                # 替换第 n 行和第 mx1 - n 行
                x2[temp1, i] = x1[temp1, i]
                y2[temp1, i] = y1[temp1, i]
                z2[temp1, i] = z1[temp1, i]

                x2[temp2, i] = x1[temp2, i]
                y2[temp2, i] = y1[temp2, i]
                z2[temp2, i] = z1[temp2, i]

                # 替换第 n 列和第 mx1 - n 列，排除第 n 行和第 mx1 - n 行
                if i != temp1 and i != temp2:
                    x2[i, temp1] = x1[i, temp1]
                    y2[i, temp1] = y1[i, temp1]
                    z2[i, temp1] = z1[i, temp1]

                    x2[i, temp2] = x1[i, temp2]
                    y2[i, temp2] = y1[i, temp2]
                    z2[i, temp2] = z1[i, temp2]

            # 替换四个角点数据
            x2[temp1, temp1] = x1[temp1, temp1]
            y2[temp1, temp1] = y1[temp1, temp1]
            z2[temp1, temp1] = z1[temp1, temp1]

            x2[temp1, temp2] = x1[temp1, temp2]
            y2[temp1, temp2] = y1[temp1, temp2]
            z2[temp1, temp2] = z1[temp1, temp2]

            x2[temp2, temp1] = x1[temp2, temp1]
            y2[temp2, temp1] = y1[temp2, temp1]
            z2[temp2, temp1] = z1[temp2, temp1]

            x2[temp2, temp2] = x1[temp2, temp2]
            y2[temp2, temp2] = y1[temp2, temp2]
            z2[temp2, temp2] = z1[temp2, temp2]

    else:  # 当行数和列数不相等时，分别处理行和列
        for n in range(num + 1):
            for i in range(n):  # 替换前 n 行
                x2[i, :] = x1[i, :]
                y2[i, :] = y1[i, :]
                z2[i, :] = z1[i, :]

                x2[mx1 - i, :] = x1[mx1 - i, :]
                y2[mx1 - i, :] = y1[mx1 - i, :]
                z2[mx1 - i, :] = z1[mx1 - i, :]

            for i in range(n):  # 替换前 n 列
                x2[:, i] = x1[:, i]
                y2[:, i] = y1[:, i]
                z2[:, i] = z1[:, i]

                x2[:, my1 - i] = x1[:, my1 - i]
                y2[:, my1 - i] = y1[:, my1 - i]
                z2[:, my1 - i] = z1[:, my1 - i]

    # 将替换后的数据保存到目标文件
    saveto_org_data(
        np.concatenate([
            np.array(x2).reshape(-1, 1),
            np.array(y2).reshape(-1, 1),
            np.array(z2).reshape(-1, 1)
        ], axis=1),
        need_replace_filepath,
        mx1=my1 + 1,
        my1=mx1 + 1
    )


def read_connector(filepath):
    """
    读取连接器数据文件，解析头部信息并根据指定维度对数据进行切分。
    每个数据点包含 x, y, z 坐标，最后返回拼接后的完整数据张量。

    参数:
    - filepath: 文件路径

    返回:
    - concatenated_tensor: 包含所有连接器点的 x, y, z 坐标的拼接张量
    """
    with open(filepath, 'r') as file:
        # 读取文件的第一行，获取头部信息行数
        num_headers = int(file.readline().strip())

        # 读取头部信息
        headers = []
        for _ in range(num_headers):
            line = file.readline().strip()
            # 将每行头部信息转换为整数列表，包含 [num_rows, num_cols, num_depths]
            dimensions = list(map(int, line.split()))
            headers.append(dimensions)

        # 初始化数据容器
        data = []
        # 读取剩余的坐标数据，并将其逐行添加到 data 列表中
        for line in file:
            temp = list(map(float, line.split()))
            data.extend(temp)

        # 将 data 转换为 PyTorch 张量，并展平为一维
        data = torch.from_numpy(np.array(data)).flatten()

        # 初始化用于存储各个连接器的列表
        connectors = []
        start_idx = 0  # 起始索引

        # 根据头部信息中的维度 (num_rows, num_cols, num_depths) 切分数据
        for dim in headers:
            # 计算当前连接器数据的大小: 每个点有 3 个坐标 (x, y, z)
            size = dim[0] * dim[1] * dim[2] * 3  # 每个点有 x, y, z 三个坐标
            end_idx = start_idx + size

            # 提取当前连接器的数据
            connectors.append(data[start_idx:end_idx])
            start_idx = end_idx  # 更新下一个连接器的起始索引

        # 初始化存储每个连接器数据的列表
        data_connector = []
        for connector in connectors:
            # 检查连接器的数据长度能否被 3 整除（x, y, z 坐标）
            if len(connector) % 3 == 0:
                split_size = len(connector) // 3  # 计算每个坐标 (x, y, z) 的大小

                # 分别提取 x, y, z 坐标
                x = connector[:split_size]
                y = connector[split_size:split_size * 2]
                z = connector[split_size * 2:]

                # 将 x, y, z 坐标列拼接为 (n, 3) 形状的张量，并添加到 data_connector 列表中
                data_connector.append(
                    torch.cat([x.reshape(-1, 1), y.reshape(-1, 1), z.reshape(-1, 1)], dim=1))

    # 将所有连接器数据沿着行方向拼接为一个完整张量
    concatenated_tensor = torch.cat(data_connector, dim=0)

    return concatenated_tensor


def create_logs_dir(base_dir_name='logs', model_name='PINN2D', data_name='HUA', use_equ='possion', base_path: str = ""):
    if base_path:
        root_dir = base_path
    else:
        root_dir = os.getcwd()

    dir_path = os.path.join(root_dir, base_dir_name, model_name, data_name, use_equ)

    os.makedirs(dir_path, exist_ok=True)

    return dir_path


def net_f_monge_ampere(net, input_data):
    """
    Monge-Ampere equation（Monge-Ampère 方程 是一种非线性偏微分方程，广泛应用于几何学、物理学和最优传输等领域。）

    :param net: 待计算的神经网络。
    :param input_data: 输入数据，包含xi和eta。
    :return: 计算出的PDE损失。
    """

    # 从输入数据中提取xi和eta坐标
    xi, eta = input_data[:, 0], input_data[:, 1]

    # 使xi和eta可求导
    xi = xi.requires_grad_()
    eta = eta.requires_grad_()

    # 通过网络获取(x, y)的输出
    temp = net.net_u(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1))
    x, y = temp[:, 0], temp[:, 1]  # 分别获取x和y的值

    # 计算x对xi的一阶导数
    x_xi = torch.autograd.grad(x.sum(), xi, create_graph=True)[0]
    # 计算x对xi的二阶导数
    x_xi_xi = torch.autograd.grad(x_xi.sum(), xi, create_graph=True)[0]

    # 计算x对eta的一阶导数
    x_eta = torch.autograd.grad(x.sum(), eta, create_graph=True)[0]
    # 计算x对eta的二阶导数
    x_eta_eta = torch.autograd.grad(x_eta.sum(), eta, create_graph=True)[0]
    # 计算x对xi和eta的混合导数
    x_xi_eta = torch.autograd.grad(x_xi.sum().sum(), eta, create_graph=True)[0]

    x_eta_xi = torch.autograd.grad(x_eta.sum().sum(), xi, create_graph=True)[0]

    # 计算y对xi的一阶导数
    y_xi = torch.autograd.grad(y.sum(), xi, create_graph=True)[0]
    # 计算y对xi的二阶导数
    y_xi_xi = torch.autograd.grad(y_xi.sum(), xi, create_graph=True)[0]

    # 计算y对eta的一阶导数
    y_eta = torch.autograd.grad(y.sum(), eta, create_graph=True)[0]
    # 计算y对eta的二阶导数
    y_eta_eta = torch.autograd.grad(y_eta.sum(), eta, create_graph=True)[0]
    # 计算y对xi和eta的混合导数
    y_xi_eta = torch.autograd.grad(y_xi.sum(), eta, create_graph=True)[0]

    y_eta_xi = torch.autograd.grad(y_eta.sum(), xi, create_graph=True)[0]

    f = torch.cat([(x_xi_xi * x_eta_eta - x_xi_eta * x_eta_xi - x_xi ** 2 + x_eta ** 2).unsqueeze(1),
                   (y_xi_xi * y_eta_eta - y_xi_eta * y_eta_xi - y_xi ** 2 + y_eta ** 2).unsqueeze(1)], dim=1)

    return f


def net_f_Hyperbolic(net, input_data, s=1):
    """
    双曲方程损失

    :param s: 双曲方程里面的面积
    :param net: 待计算的神经网络。
    :param input_data: 输入数据，包含xi和eta。
    :return: 计算出的PDE损失。
    """

    # 从输入数据中提取xi和eta坐标
    xi, eta = input_data[:, 0], input_data[:, 1]

    # 使xi和eta可求导
    xi = xi.requires_grad_()
    eta = eta.requires_grad_()

    # 通过网络获取(x, y)的输出
    temp = net.net_u(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1))
    x, y = temp[:, 0], temp[:, 1]  # 分别获取x和y的值

    # 计算x对xi的一阶导数
    x_xi = torch.autograd.grad(x.sum(), xi, create_graph=True)[0]
    # 计算x对eta的一阶导数
    x_eta = torch.autograd.grad(x.sum(), eta, create_graph=True)[0]
    x_eta_xi = torch.autograd.grad(x_eta.sum().sum(), xi, create_graph=True)[0]
    # 计算y对xi的一阶导数
    y_xi = torch.autograd.grad(y.sum(), xi, create_graph=True)[0]
    # 计算y对eta的一阶导数
    y_eta = torch.autograd.grad(y.sum(), eta, create_graph=True)[0]
    f = torch.cat([(x_xi * x_eta + y_xi * y_eta).unsqueeze(1),
                   (x_xi * y_eta - y_xi * x_eta_xi - s).unsqueeze(1)], dim=1)

    # 定义均方误差损失函数
    func = nn.MSELoss()
    # 返回PDE损失，目标值为零
    return func(f, torch.zeros_like(f))


def net_f_navier_lame(net, input_data):
    """
    计算神经网络输出的PDE损失。

    :param net: 待计算的神经网络。
    :param input_data: 输入数据，包含xi和eta。
    :return: 计算出的PDE损失。
    """

    # 从输入数据中提取xi和eta坐标
    xi, eta = input_data[:, 0], input_data[:, 1]

    # 使xi和eta可求导
    xi = xi.requires_grad_()
    eta = eta.requires_grad_()

    # 通过网络获取(x, y)的输出
    temp = net.net_u(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1))
    x, y = temp[:, 0], temp[:, 1]  # 分别获取x和y的值

    # 计算x对xi的一阶导数
    x_xi = torch.autograd.grad(x.sum(), xi, create_graph=True)[0]
    # 计算x对xi的二阶导数
    x_xi_xi = torch.autograd.grad(x_xi.sum(), xi, create_graph=True)[0]

    # 计算x对eta的一阶导数
    x_eta = torch.autograd.grad(x.sum(), eta, create_graph=True)[0]
    # 计算x对eta的二阶导数
    x_eta_eta = torch.autograd.grad(x_eta.sum(), eta, create_graph=True)[0]
    # 计算x对xi和eta的混合导数
    x_xi_eta = torch.autograd.grad(x_xi.sum().sum(), eta, create_graph=True)[0]

    # 计算y对xi的一阶导数
    y_xi = torch.autograd.grad(y.sum(), xi, create_graph=True)[0]
    # 计算y对xi的二阶导数
    y_xi_xi = torch.autograd.grad(y_xi.sum(), xi, create_graph=True)[0]

    # 计算y对eta的一阶导数
    y_eta = torch.autograd.grad(y.sum(), eta, create_graph=True)[0]
    # 计算y对eta的二阶导数
    y_eta_xi = torch.autograd.grad(y_eta.sum(), xi, create_graph=True)[0]
    # 计算y对xi和eta的混合导数
    y_eta_eta = torch.autograd.grad(y_eta.sum(), eta, create_graph=True)[0]

    E, nu = 0.1e3, 0.2  # Young's modulus and Poisson's ratio

    mu_0, lambda_0 = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))  # Lame parameters
    h = 1
    mu, la = mu_0 * h, lambda_0 * h

    # 计算PDE损失
    f = torch.cat([(la * (x_xi_xi + y_eta_xi + mu * (2 * x_xi_xi + x_eta_eta + y_eta_xi))).unsqueeze(1),
                   (mu * (x_xi_eta + y_xi_xi + 2 * y_eta_eta) + la * (x_xi_eta + y_eta_eta)).unsqueeze(1)], dim=1)

    return f


def compute_second_order_pde_residual(temp, xi, eta):
    """
    计算二维坐标变换下的二阶 PDE 残差项。
    输入:
        temp: Tensor [N, 2]，表示坐标变换后的 x 和 y。
        xi, eta: 坐标张量，需开启 requires_grad=True。
    输出:
        f: Tensor [N, 2]，表示两个方向上的 PDE 残差项。
    """
    x, y = temp[:, 0], temp[:, 1]

    # 一阶和二阶导数
    x_xi = torch.autograd.grad(x.sum(), xi, create_graph=True)[0]
    x_xi_xi = torch.autograd.grad(x_xi.sum(), xi, create_graph=True)[0]

    x_eta = torch.autograd.grad(x.sum(), eta, create_graph=True)[0]
    x_eta_eta = torch.autograd.grad(x_eta.sum(), eta, create_graph=True)[0]
    x_xi_eta = torch.autograd.grad(x_xi.sum().sum(), eta, create_graph=True)[0]

    y_xi = torch.autograd.grad(y.sum(), xi, create_graph=True)[0]
    y_xi_xi = torch.autograd.grad(y_xi.sum(), xi, create_graph=True)[0]

    y_eta = torch.autograd.grad(y.sum(), eta, create_graph=True)[0]
    y_eta_eta = torch.autograd.grad(y_eta.sum(), eta, create_graph=True)[0]
    y_xi_eta = torch.autograd.grad(y_xi.sum(), eta, create_graph=True)[0]

    # PDE 系数项
    a = x_eta ** 2 + y_eta ** 2
    b = x_eta * x_xi + y_eta * y_xi
    c = x_xi ** 2 + y_xi ** 2

    # PDE 残差
    f_x = a * x_xi_xi - 2 * b * x_xi_eta + c * x_eta_eta
    f_y = a * y_xi_xi - 2 * b * y_xi_eta + c * y_eta_eta

    f = torch.cat([f_x.unsqueeze(1), f_y.unsqueeze(1)], dim=1)
    return f


def net_f_poisson_encoder_decoder(net, input_data, latent):
    """
    计算神经网络输出的PDE损失。

    :param net: 待计算的神经网络。
    :param input_data: 输入数据，包含xi和eta。
    :return: 计算出的PDE损失。
    """

    # 从输入数据中提取xi和eta坐标
    xi, eta = input_data[:, 0], input_data[:, 1]

    # 使xi和eta可求导
    xi = xi.requires_grad_()
    eta = eta.requires_grad_()

    if hasattr(net, 'net_u') and net.net_u is not None:

        temp = net.net_u(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1), latent)
    else:
        temp = net(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1))

    return compute_second_order_pde_residual(temp, xi, eta)


def net_f_poisson(net, input_data):
    """
    计算神经网络输出的PDE损失。

    :param net: 待计算的神经网络。
    :param input_data: 输入数据，包含xi和eta。
    :return: 计算出的PDE损失。
    """

    # 从输入数据中提取xi和eta坐标
    xi, eta = input_data[:, 0], input_data[:, 1]

    # 使xi和eta可求导
    xi = xi.requires_grad_()
    eta = eta.requires_grad_()

    # 通过网络获取(x, y)的输出
    # temp = net.net_u(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1))
    if hasattr(net, 'net_u') and net.net_u is not None:
        temp = net.net_u(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1))
    else:
        temp = net(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1))

    return compute_second_order_pde_residual(temp, xi, eta)

    # return f


def net_f_poisson_withbc(net, input_data, epx_id=None, latent_in=None):
    """
    计算神经网络输出的PDE损失。

    :param net: 待计算的神经网络。
    :param input_data: 输入数据，包含xi和eta。
    :return: 计算出的PDE损失。
    """

    # 从输入数据中提取xi和eta坐标
    xi, eta = input_data[:, 0], input_data[:, 1]
    zeros = torch.zeros_like(xi)

    # 使xi和eta可求导
    xi = xi.requires_grad_()
    eta = eta.requires_grad_()
    # 通过网络获取(x, y)的输出
    # temp = net.net_u(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1))
    if hasattr(net, 'net_u') and net.net_u is not None:
        # temp = net.net_u(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1).unsqueeze(2))
        if epx_id is not None:
            temp = net.net_u(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1), epx_id=epx_id)
        if latent_in is not None:
            temp = net.net_u(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1), latent_in=latent_in)

    else:
        temp = net(torch.cat([xi.unsqueeze(1), eta.unsqueeze(1)], dim=1))

    return compute_second_order_pde_residual(temp, xi, eta)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total:,}")


def read_mx_my_mz(filepath,input_dim=2):
    with open(filepath, 'r') as file:
        # 读取文件的第一行，获取头部信息行数
        num_headers = int(file.readline().strip())

        # 读取头部信息

        for _ in range(num_headers):
            line = file.readline().strip()
            # 将每行头部信息转换为整数列表，包含 [num_rows, num_cols, num_depths]
            dimensions = list(map(int, line.split()))
        if input_dim == 2:
            return dimensions[0], dimensions[1]
        elif input_dim == 3:
            return dimensions[0], dimensions[1], dimensions[2]


def set_seed(seed: int):
    """设置全局随机种子，保证结果可复现。

    注意：开启 cudnn.deterministic 可能导致性能下降；如追求速度可关闭 benchmark 控制。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(choice: str) -> torch.device:
    """根据用户选择与系统可用情况返回 torch.device。

    choice = 'auto' 时优先使用 GPU（如果可用），否则回退 CPU。"""
    if choice == 'cpu':
        return torch.device('cpu')
    if choice == 'cuda':
        if torch.cuda.is_available():
            return torch.device('cuda')
        print('[WARN] 指定了 cuda 但不可用，自动回退 cpu')
        return torch.device('cpu')
    # auto
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def parse_int_list(spec: str, *, base_in: int | None = None, base_out: int | None = None) -> List[int]:
    """将 '80,80' 解析为 [80,80]; 忽略空格。

    参数 base_in / base_out 用于在解析结果前后自动加上输入与输出维度（如果需要）。
    当前脚本中 build_model 自己手动拼接，更灵活。"""
    if not spec.strip():
        return []
    arr = [int(x.strip()) for x in spec.split(',') if x.strip()]
    if base_in is not None:
        arr = [base_in] + arr
    if base_out is not None:
        arr = arr + [base_out]
    return arr


def load_datasets(args: argparse.Namespace, experiment_name_to_idx: Dict[str, int]):
    """根据输入维度选择 2D / 3D 数据读取函数。

    experiment_name_to_idx: 传入是为了在读取时对实验名进行顺序映射，确保 latent 索引一致。
    返回五元组: (all_bc_x, all_bc_y, testdataXlist, testdataYlist, data_domain_list)
    """
    data_dir = Path(f'data/{args.input_size}d/{args.data_name}/')
    if not data_dir.exists():
        raise FileNotFoundError(f"数据目录不存在: {data_dir}")

    if args.input_size == 2:
        return read_all_lab_data_norm(data_dir=str(data_dir), experiment_name_to_idx=experiment_name_to_idx)
    return read_all_lab_data_norm_3d(data_dir=str(data_dir), experiment_name_to_idx=experiment_name_to_idx)

def save_config(config_dir: Path, args: argparse.Namespace):
    """将当前运行参数保存为 config.json，便于实验复现与对比。"""
    config_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = config_dir / 'config.json'
    with cfg_path.open('w', encoding='utf-8') as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)