from mesh_generation.traditional_mesh_generation_2d.tfi_2d import tfi
from mesh_generation.utility.utility_2d import *
import time
from mesh_generation.traditional_mesh_generation_2d.pde_2d import solve


def prepare_data(datapath):
    # 读取原始数据文件，返回数据数组以及数据的两个维度大小my和mx
    data, my, mx = read_org_data_with_mx(datapath)

    # 从数据数组中提取x轴、y轴和z轴的数据
    x_axi = data[:, 0]
    y_axi = data[:, 1]
    z_axi = data[:, 2]

    # 将提取的x轴、y轴和z轴的数据重塑成二维数组
    x = x_axi.reshape(mx, my)
    y = y_axi.reshape(mx, my)
    z = z_axi.reshape(mx, my)

    # 遍历二维数组的每个元素，除了边界元素外，将内部元素的值设置为0
    for i in range(1, mx - 1):
        for j in range(1, my - 1):
            x[i, j] = 0
            y[i, j] = 0

    # 返回处理后的x, y, z数组以及它们的维度大小mx和my
    return x, y, z, mx, my

def tfi_iterate(x, y, z, mx, my):
    start = time.perf_counter()
    x, y = tfi(x, y, mx, my)
    elapsed = (time.perf_counter() - start)
    print("TFI插值时间是：", elapsed)
    return x, y, z


def pde_iterate(x, y, z, mx, my,its):
    #  运行三次TFI求平均值
    start = time.perf_counter()
    x, y = solve(its, mx, my, x, y)
    elapsed = (time.perf_counter() - start)
    print("Laplace求解时间是：", elapsed)
    return x, y, z



