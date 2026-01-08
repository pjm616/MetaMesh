import numpy as np


def solve_pde_3d(step, x, y, z, mx, my, mz):
    """
    使用迭代方法求解3D偏微分方程（PDE.x）。

    参数:
        step (int): 迭代的时间步数。
        x (ndarray): 表示x坐标网格点的3D数组。
        y (ndarray): 表示y坐标网格点的3D数组。
        z (ndarray): 表示z坐标网格点的3D数组。
        mx (int): x方向的网格点数量。
        my (int): y方向的网格点数量。
        mz (int): z方向的网格点数量。

    返回:
        x, y, z: 更新后的x, y, z坐标数组。
    """
    w = 1.5  # 更新解的权重因子

    # 循环每个时间步
    for t in range(step):
        # 遍历内部网格点（不包括边界）
        for i in range(1, mx - 1):
            for j in range(1, my - 1):
                for k in range(1, mz - 1):
                    # 计算x、y、z的偏导数
                    par_x = partial_3d(i, j, k, x)
                    par_y = partial_3d(i, j, k, y)
                    par_z = partial_3d(i, j, k, z)

                    # 提取x的偏导数
                    x_xi = par_x[0]  # ∂x/∂ξ
                    x_eta = par_x[1]  # ∂x/∂η
                    x_zeta = par_x[2]  # ∂x/∂ζ

                    x_xi_eta = par_x[3]  # ∂²x/∂ξ∂η
                    x_xi_zeta = par_x[4]  # ∂²x/∂ξ∂ζ
                    x_eta_zeta = par_x[5]  # ∂²x/∂η∂ζ

                    # 提取y的偏导数
                    y_xi = par_y[0]  # ∂y/∂ξ
                    y_eta = par_y[1]  # ∂y/∂η
                    y_zeta = par_y[2]  # ∂y/∂ζ

                    y_xi_eta = par_y[3]  # ∂²y/∂ξ∂η
                    y_xi_zeta = par_y[4]  # ∂²y/∂ξ∂ζ
                    y_eta_zeta = par_y[5]  # ∂²y/∂η∂ζ

                    # 提取z的偏导数
                    z_xi = par_z[0]  # ∂z/∂ξ
                    z_eta = par_z[1]  # ∂z/∂η
                    z_zeta = par_z[2]  # ∂z/∂ζ

                    z_xi_eta = par_z[3]  # ∂²z/∂ξ∂η
                    z_xi_zeta = par_z[4]  # ∂²z/∂ξ∂ζ
                    z_eta_zeta = par_z[5]  # ∂²z/∂η∂ζ

                    # 计算PDE更新方程中的系数
                    g11 = x_xi ** 2 + y_xi ** 2 + z_xi ** 2
                    g22 = x_eta ** 2 + y_eta ** 2 + z_eta ** 2
                    g33 = x_zeta ** 2 + y_zeta ** 2 + z_zeta ** 2

                    g12 = x_xi * x_eta + y_xi * y_eta + z_xi * z_eta
                    g31 = x_zeta * x_xi + y_zeta * y_xi + z_zeta * z_xi
                    g23 = x_eta * x_zeta + y_eta * y_zeta + z_eta * z_zeta
                    g21 = g12  # g21与g12是对称的

                    # 计算更新方程的行列式
                    a1 = g22 * g33 - g23 ** 2
                    a2 = g33 * g11 - g31 ** 2
                    a3 = g11 * g22 - g12 ** 2

                    b12 = g23 * g31 - g21 * g33
                    b23 = g31 * g12 - g23 * g11
                    b31 = g12 * g23 - g31 * g22

                    # 更新x、y、z的临时变量
                    _temp = 1 / (2 * (a1 + a2 + a3))

                    # 更新x的方程
                    _temp_x1 = a1 * (x[i - 1, j, k] + x[i + 1, j, k])
                    _temp_x2 = a2 * (x[i, j - 1, k] + x[i, j + 1, k])
                    _temp_x3 = a3 * (x[i, j, k - 1] + x[i, j, k + 1])
                    _temp_x4 = 2 * (b12 * x_xi_eta + b23 * x_eta_zeta + b31 * x_xi_zeta)
                    _temp_X = _temp * (_temp_x1 + _temp_x2 + _temp_x3 + _temp_x4)

                    # 更新y的方程
                    _temp_y1 = a1 * (y[i - 1, j, k] + y[i + 1, j, k])
                    _temp_y2 = a2 * (y[i, j - 1, k] + y[i, j + 1, k])
                    _temp_y3 = a3 * (y[i, j, k - 1] + y[i, j, k + 1])
                    _temp_y4 = 2 * (b12 * y_xi_eta + b23 * y_eta_zeta + b31 * y_xi_zeta)
                    _temp_Y = _temp * (_temp_y1 + _temp_y2 + _temp_y3 + _temp_y4)

                    # 更新z的方程
                    _temp_z1 = a1 * (z[i - 1, j, k] + z[i + 1, j, k])
                    _temp_z2 = a2 * (z[i, j - 1, k] + z[i, j + 1, k])
                    _temp_z3 = a3 * (z[i, j, k - 1] + z[i, j, k + 1])
                    _temp_z4 = 2 * (b12 * z_xi_eta + b23 * z_eta_zeta + b31 * z_xi_zeta)
                    _temp_Z = _temp * (_temp_z1 + _temp_z2 + _temp_z3 + _temp_z4)

                    # 更新x、y、z的值
                    x[i, j, k] = w * _temp_X + (1 - w) * x[i, j, k]
                    y[i, j, k] = w * _temp_Y + (1 - w) * y[i, j, k]
                    z[i, j, k] = w * _temp_Z + (1 - w) * z[i, j, k]

    return x, y, z  # 返回更新后的x、y、z


def partial_3d(i, j, k, u):
    """
    在二维平面上求偏导，具体公式见P148页
    :param i:
    :param j:
    :param u: 物理量u
    :return: 三个偏导值
    """
    u_x = (u[i + 1, j, k] - u[i - 1, j, k]) * 0.5
    u_y = (u[i, j + 1, k] - u[i, j - 1, k]) * 0.5
    u_z = (u[i, j, k + 1] - u[i, j, k - 1]) * 0.5

    u_xy = 0.25 * (u[i + 1, j + 1, k] - u[i + 1, j - 1, k] -
                   u[i - 1, j + 1, k] + u[i - 1, j - 1, k])
    u_xz = 0.25 * (u[i + 1, j, k + 1] - u[i + 1, j, k - 1] -
                   u[i - 1, j, k + 1] + u[i - 1, j, k - 1])
    u_yz = 0.25 * (u[i, j + 1, k + 1] - u[i, j - 1, k + 1] -
                   u[i, j + 1, k - 1] + u[i, j - 1, k - 1])

    return u_x, u_y, u_z, u_xy, u_xz, u_yz
