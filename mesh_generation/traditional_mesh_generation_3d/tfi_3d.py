def TFI(x, y, z, i, j, k):
    """
    使用Transfinite Interpolation (TFI) 进行三维插值。

    参数:
        x (ndarray): 表示x坐标网格点的3D数组。
        y (ndarray): 表示y坐标网格点的3D数组。
        z (ndarray): 表示z坐标网格点的3D数组。
        i (int): x方向的网格点数量。
        j (int): y方向的网格点数量。
        k (int): z方向的网格点数量。

    返回:
        x, y, z: 插值后的x, y, z坐标数组。
    """
    # 计算每个方向的步长
    dx = 1 / i  # 在x方向的步长
    dy = 1 / j  # 在y方向的步长
    dz = 1 / k  # 在z方向的步长

    # 遍历内部网格点（不包括边界）
    for i in range(1, i - 1):
        for j in range(1, j - 1):
            for k in range(1, k - 1):
                # 计算归一化坐标
                ksi = i * dx
                eta = j * dy
                zeta = k * dz

                # 计算x方向的插值
                p_xi_x = (1 - ksi) * x[0, j, k] + \
                    ksi * x[i - 1, j, k]  # 在x方向的插值
                p_eta_x = (1 - eta) * x[i, 0, k] + \
                    eta * x[i, j - 1, k]  # 在y方向的插值
                p_zeta_x = (1 - zeta) * x[i, j, 0] + \
                    zeta * x[i, j, k - 1]  # 在z方向的插值

                # 计算y方向的插值
                p_xi_y = (1 - ksi) * y[0, j, k] + \
                    ksi * y[i - 1, j, k]  # 在x方向的插值
                p_eta_y = (1 - eta) * y[i, 0, k] + \
                    eta * y[i, j - 1, k]  # 在y方向的插值
                p_zeta_y = (1 - zeta) * y[i, j, 0] + \
                    zeta * y[i, j, k - 1]  # 在z方向的插值

                # 计算z方向的插值
                p_xi_z = (1 - ksi) * z[0, j, k] + \
                    ksi * z[i - 1, j, k]  # 在x方向的插值
                p_eta_z = (1 - eta) * z[i, 0, k] + \
                    eta * z[i, j - 1, k]  # 在y方向的插值
                p_zeta_z = (1 - zeta) * z[i, j, 0] + \
                    zeta * z[i, j, k - 1]  # 在z方向的插值

                # 更新x的值
                x[i, j, k] = (p_xi_x + p_eta_x + p_zeta_x -
                              p_eta_x * p_zeta_x -
                              p_xi_x * p_eta_x -
                              p_xi_x * p_zeta_x +
                              p_xi_x * p_eta_x * p_zeta_x)

                # 更新y的值
                y[i, j, k] = (p_xi_y + p_eta_y + p_zeta_y -
                              p_eta_y * p_zeta_y -
                              p_xi_y * p_eta_y -
                              p_xi_y * p_zeta_y +
                              p_xi_y * p_eta_y * p_zeta_y)

                # 更新z的值
                z[i, j, k] = (p_xi_z + p_eta_z + p_zeta_z -
                              p_eta_z * p_zeta_z -
                              p_xi_z * p_eta_z -
                              p_xi_z * p_zeta_z +
                              p_xi_z * p_eta_z * p_zeta_z)

    return x, y, z  # 返回更新后的x、y、z



def TFI1(x, y, z, i, j, k):
    # 计算每个方向的步长
    dx = 1 / (i - 1)  # 在x方向的步长
    dy = 1 / (j - 1)  # 在y方向的步长
    dz = 1 / (k - 1)  # 在z方向的步长

    # 遍历内部网格点（不包括边界）
    for i in range(1, i - 1):
        for j in range(1, j - 1):
            for k in range(1, k - 1):
                # 计算归一化坐标
                xi = i * dx
                eta = j * dy
                zeta = k * dz

                # 更新x的值
                x[i, j, k] = (
                    # (0,0,0)点的贡献
                    (1 - xi) * (1 - eta) * (1 - zeta) * x[0, 0, 0] +
                    # (i-1,0,0)点的贡献
                    xi * (1 - eta) * (1 - zeta) * x[i - 1, 0, 0] +
                    # (0,j,0)点的贡献
                    (1 - xi) * eta * (1 - zeta) * x[0, j, 0] +
                    # (0,0,k)点的贡献
                    (1 - xi) * (1 - eta) * zeta * x[0, 0, k] +
                    xi * eta * (1 - zeta) * x[i - 1, j, 0] +  # (i-1,j,0)点的贡献
                    xi * (1 - eta) * zeta * x[i - 1, 0, k] +  # (i-1,0,k)点的贡献
                    (1 - xi) * eta * zeta * x[0, j, k] +  # (0,j,k)点的贡献
                    xi * eta * zeta * x[i, j, k]  # (i,j,k)点的贡献
                )

                # 更新y的值
                y[i, j, k] = (
                    # (0,0,0)点的贡献
                    (1 - xi) * (1 - eta) * (1 - zeta) * y[0, 0, 0] +
                    # (i-1,0,0)点的贡献
                    xi * (1 - eta) * (1 - zeta) * y[i - 1, 0, 0] +
                    # (0,j,0)点的贡献
                    (1 - xi) * eta * (1 - zeta) * y[0, j, 0] +
                    # (0,0,k)点的贡献
                    (1 - xi) * (1 - eta) * zeta * y[0, 0, k] +
                    xi * eta * (1 - zeta) * y[i - 1, j, 0] +  # (i-1,j,0)点的贡献
                    xi * (1 - eta) * zeta * y[i - 1, 0, k] +  # (i-1,0,k)点的贡献
                    (1 - xi) * eta * zeta * y[0, j, k] +  # (0,j,k)点的贡献
                    xi * eta * zeta * y[i, j, k]  # (i,j,k)点的贡献
                )

                # 更新z的值
                z[i, j, k] = (
                    # (0,0,0)点的贡献
                    (1 - xi) * (1 - eta) * (1 - zeta) * z[0, 0, 0] +
                    # (i-1,0,0)点的贡献
                    xi * (1 - eta) * (1 - zeta) * z[i - 1, 0, 0] +
                    # (0,j,0)点的贡献
                    (1 - xi) * eta * (1 - zeta) * z[0, j, 0] +
                    # (0,0,k)点的贡献
                    (1 - xi) * (1 - eta) * zeta * z[0, 0, k] +
                    xi * eta * (1 - zeta) * z[i - 1, j, 0] +  # (i-1,j,0)点的贡献
                    xi * (1 - eta) * zeta * z[i - 1, 0, k] +  # (i-1,0,k)点的贡献
                    (1 - xi) * eta * zeta * z[0, j, k] +  # (0,j,k)点的贡献
                    xi * eta * zeta * z[i, j, k]  # (i,j,k)点的贡献
                )

    return x, y, z  # 返回更新后的x、y、z
