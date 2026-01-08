def tfi(x, y, m, n):
    """
    该函数使用二维跨有限插值（Transfinite Interpolation, TFI）方法来计算网格的内点坐标。

    :param x: 2D数组，表示网格中所有点的 x 坐标，边界点坐标已给定
    :param y: 2D数组，表示网格中所有点的 y 坐标，边界点坐标已给定
    :param m: 网格沿 x 方向的点数
    :param n: 网格沿 y 方向的点数
    :return: 返回插值后的网格点的 x 坐标和 y 坐标
    """
    m = m - 1
    n = n - 1

    # 计算沿 x 方向和 y 方向每个单元的步长（增量），即网格点之间的距离
    dx = 1 / (m - 1)
    dy = 1 / (n - 1)

    # 循环遍历内点（不包含边界上的点）
    for i in range(1, m + 1):  # y 方向，从第 1 个点到第 n-1 个点
        for j in range(1, n + 1):  # x 方向，从第 1 个点到第 m-1 个点
            # 计算当前点的 ksi 和 eta，用于插值计算
            ksi = i * dx  # 当前点在 x 方向上的比例坐标
            eta = j * dy  # 当前点在 y 方向上的比例坐标

            # 通过 TFI 公式插值计算内点的 x 坐标
            x[i, j] = (
                    (1 - ksi) * x[0, j] + ksi * x[m, j] +  # 沿 x 方向的插值，考虑左边和右边边界
                    (1 - eta) * x[i, 0] + eta * x[i, n] -  # 沿 y 方向的插值，考虑上下边界
                    (1 - ksi) * (1 - eta) * x[0, 0] -
                    (1 - ksi) * eta * x[0, n] -
                    ksi * (1 - eta) * x[m, 0] -
                    ksi * eta * x[m, n]
            )

            # 通过 TFI 公式插值计算内点的 y 坐标，原理与 x 坐标类似
            y[i, j] = (
                    (1 - ksi) * y[0, j] + ksi * y[m, j] +  # 沿 x 方向的插值，考虑左右边界
                    (1 - eta) * y[i, 0] + eta * y[i, n] -  # 沿 y 方向的插值，考虑上下边界
                    (1 - ksi) * (1 - eta) * y[0, 0] -  # 去除重复计算的左下角点
                    (1 - ksi) * eta * y[0, n] -
                    ksi * (1 - eta) * y[m, 0] -
                    ksi * eta * y[m, n]
            )

    # 返回插值后的 x 和 y 坐标数组
    return x, y
