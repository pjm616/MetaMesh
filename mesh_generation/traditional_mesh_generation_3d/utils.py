
from mesh_generation.utility.utility_3d import read_block_org_data_with_mx
from mesh_generation.traditional_mesh_generation_3d.pde_3d import *
from mesh_generation.traditional_mesh_generation_3d.tfi_3d import *
# import sys
#
# sys.path.append("../..")


def data_prepare(filepath):
    # 读取原始数据文件，返回数据数组以及数据的三个维度大小
    data, mx, my, mz = read_block_org_data_with_mx(filepath)

    # 将数据数组的前三列分别赋值给x, y, z，并重塑成三维数组
    x = data[:, 0].reshape(mx, my, mz)
    y = data[:, 1].reshape(mx, my, mz)
    z = data[:, 2].reshape(mx, my, mz)

    # 遍历三维数组的每个元素，除了边界元素外，将内部元素的值设置为0
    for i in range(1, mx - 1):
        for j in range(1, my - 1):
            for k in range(1, mz - 1):
                x[i, j, k] = 0
                y[i, j, k] = 0
                z[i, j, k] = 0

    # 返回处理后的x, y, z数组以及它们的维度大小
    return x, y, z, mx, my, mz


