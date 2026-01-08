import os
from sklearn.preprocessing import MinMaxScaler
import mesh_generation.utility.utility_2d as ut
import torch
import numpy as np
from torch.utils.data import Dataset
import fnmatch


class DomainDataset(Dataset):
    def __init__(self, start, end, numpoint=30,
                 non_uniform=False, edge_density=0.1):
        """
        :param start: 计算域的网格的起点，一般是0
        :param end: 计算域网格的终点，一般是1
        :param numpoint: 生成点的数量
        :param non_uniform: 是否使用不均匀采样
        :param edge_density: 表示边缘区域的点占总采样点的比例。
        例如，如果 edge_density=0.2，则边缘区域的点将占 20% 的总点数，剩余的 60% 为均匀分布在中间区域。
        """
        self.numpoint = numpoint
        self.start = start
        self.end = end

        # 根据是否使用不均匀采样来生成坐标
        if non_uniform:
            xi = self.non_uniform_sampling(start, end, numpoint, edge_density)
            yi = self.non_uniform_sampling(start, end, numpoint, edge_density)
        else:
            xi, yi = np.mgrid[start:end:numpoint * 1j, start:end:numpoint * 1j]

        # 将生成的网格展平
        self.data = torch.from_numpy(
            np.stack([xi.ravel(), yi.ravel()], axis=1)).float().requires_grad_()

        # 标签初始化为零
        self.labels = torch.from_numpy(np.zeros(len(self.data))).float()

    @staticmethod
    def non_uniform_sampling(start, end, steps, edge_density):
        """
        生成不均匀采样的点。
        :param start: 起点
        :param end: 终点
        :param steps: 总采样点数
        :param edge_density: 边界区域的密度
        :return: 全部采样点的数组
        """
        edge_samples = int(steps * edge_density)  # 边缘点数
        uniform_samples = steps - 2 * edge_samples  # 内部均匀采样点数

        # 生成边缘区域的采样点
        edge_points_1 = torch.linspace(
            start, start + (end - start) * 0.2, steps=edge_samples)
        edge_points_2 = torch.linspace(
            end - (end - start) * 0.2, end, steps=edge_samples)

        # 生成内部区域的均匀采样点
        uniform_points = torch.linspace(
            start + (end - start) * 0.2, end - (end - start) * 0.2, steps=uniform_samples)

        # 将边缘和内部点拼接起来
        samples = torch.cat((edge_points_1, uniform_points, edge_points_2))

        return samples

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        """
        获取数据和标签
        :param index: 数据索引
        :return: x: 数据, y: 标签
        """
        x = self.data[index, :2]
        y = self.labels[index]
        return x, y


class BoundaryDataset(Dataset):
    """
    PyTorch 数据集类，用于从给定的文件路径中读取边界条件 (BC) 数据。
    根据输入路径中的数据，判断是否是从域 (Domain) 或连接器 (Connector) 中读取边界条件。
    """

    def __init__(self, datapath_x, datapath_y):
        """
        初始化数据集，判断给定路径的数据类型，读取边界条件数据并转换为 PyTorch Tensor。

        参数:
        - datapathX: 边界条件 X 的文件路径
        - datapathY: 边界条件 Y 的文件路径
        """
        # 根据文件的头部信息判断是否为域数据，若为域数据则从域中读取 BC，否则从连接器中读取 BC
        if self.judge_domain_or_bc(
                datapath_x) == 1 and self.judge_domain_or_bc(datapath_y) == 1:
            # 如果两个路径都对应域数据，调用 readBCfromDomain 函数从域文件中提取边界条件
            data_bc_x, data_bc_y = self.read_bc_from_domain(
                datapath_x=datapath_x, datapath_y=datapath_y)
        else:
            # 如果路径对应连接器数据，调用 readBCfromConnector 函数从连接器文件中提取边界条件
            data_bc_x, data_bc_y = self.read_bc_from_connector(
                datapath_x=datapath_x, datapath_y=datapath_y)

        from sklearn.preprocessing import MinMaxScaler
        scaler = MinMaxScaler()
        data_bc_y = scaler.fit_transform(data_bc_y)

        # 检查数据类型并将其转换为 PyTorch 张量（Tensor）
        # 若 data_bc_x 和 data_bc_y 是 NumPy 数组，则转换为 PyTorch 张量，并取前两列的数据
        self.databcX = torch.from_numpy(data_bc_x).float()[
                       :, :2] if isinstance(
            data_bc_x, np.ndarray) else data_bc_x

        self.databcY = torch.from_numpy(data_bc_y).float()[
                       :, :2] if isinstance(
            data_bc_y, np.ndarray) else data_bc_y

    def __len__(self):
        """
        返回数据集的长度，即边界条件 X 的行数。
        """
        return len(self.databcX)

    def __getitem__(self, index):
        """
        返回给定索引处的数据点 (x, y)，其中 x 和 y 分别为 databcX 和 databcY 对应的行。

        参数:
        - index: 数据的索引

        返回:
        - x: 边界条件 X 对应的前两列数据
        - y: 边界条件 Y 对应的前两列数据
        """
        self.x = self.databcX[index, :2]  # 获取第 index 行的 X 数据，取前两列
        self.y = self.databcY[index, :2]  # 获取第 index 行的 Y 数据，取前两列

        return self.x, self.y

    @staticmethod
    def read_bc_from_domain(datapath_x, datapath_y):
        """
        从域文件中读取边界条件 (BC) 数据。

        参数:
        - datapathX: 边界条件 X 的文件路径
        - datapathY: 边界条件 Y 的文件路径

        返回:
        - databc_x: 从域中读取并重塑的边界条件 X 数据 (形状为 [-1, 3])
        - databc_y: 从域中读取并重塑的边界条件 Y 数据 (形状为 [-1, 3])

        若文件未找到，则打印错误信息并返回 None。
        """
        try:
            # 提取边界条件数据并转换为 NumPy 数组，重塑为 [-1, 3] 形状
            databc1, mx1, my1 = ut.extract_bc(datapath_x)
            databc2, mx2, my2 = ut.extract_bc(datapath_y)
            databc_x = np.array(databc1).reshape(-1, 3)
            databc_y = np.array(databc2).reshape(-1, 3)
            # -------------------------------------

            # import matplotlib.pyplot as plt
            # #
            # # 可视化内部点和边界点
            # plt.figure(figsize=(8, 6))
            # plt.scatter(databc_y[:, 0], databc_y[:, 1], color='blue', s=5)
            # plt.show()
            # plt.scatter(databc_x[:, 0], databc_x[:, 1], color='red', s=5)
            # plt.legend()
            # plt.title("Visualization of Interior and Boundary Points")
            # plt.xlabel("X Coordinate")
            # plt.ylabel("Y Coordinate")
            # plt.grid(True)
            # plt.show()
            # ------------------------------
            return databc_x, databc_y
        except FileNotFoundError:
            # 如果找不到文件，打印错误信息
            print("未找到文件")
            return None

    @staticmethod
    def read_bc_from_connector(datapath_x, datapath_y):
        """
        从连接器文件中读取边界条件 (BC) 数据。

        参数:
        - datapathX: 边界条件 X 的文件路径
        - datapathY: 边界条件 Y 的文件路径

        返回:
        - databc_x: 读取的边界条件 X 数据
        - databc_y: 读取的边界条件 Y 数据
        """
        # 使用工具函数从连接器文件中读取边界条件数据
        databc_x = ut.read_connector(datapath_x)
        databc_y = ut.read_connector(datapath_y)

        return databc_x, databc_y

    @staticmethod
    def judge_domain_or_bc(filepath):
        """
        通过读取文件的头部信息来判断文件是域数据还是连接器数据。

        参数:
        - filepath: 要判断的文件路径

        返回:
        - 如果头部信息中的数值为 1，则返回 1，表示为域数据；否则返回其他值，表示为连接器数据。
        """
        with open(filepath, 'r') as file:
            # 读取文件的第一行，作为判断依据
            num_headers = int(file.readline().strip())
            return num_headers


class BoundaryDatasetWithOutNorm(Dataset):
    """
    PyTorch 数据集类，用于从给定的文件路径中读取边界条件 (BC) 数据。
    根据输入路径中的数据，判断是否是从域 (Domain) 或连接器 (Connector) 中读取边界条件。
    """

    def __init__(self, datapath_x, datapath_y):
        """
        初始化数据集，判断给定路径的数据类型，读取边界条件数据并转换为 PyTorch Tensor。

        参数:
        - datapathX: 边界条件 X 的文件路径
        - datapathY: 边界条件 Y 的文件路径
        """
        # 根据文件的头部信息判断是否为域数据，若为域数据则从域中读取 BC，否则从连接器中读取 BC
        if self.judge_domain_or_bc(
                datapath_x) == 1 and self.judge_domain_or_bc(datapath_y) == 1:
            # 如果两个路径都对应域数据，调用 readBCfromDomain 函数从域文件中提取边界条件
            data_bc_x, data_bc_y = self.read_bc_from_domain(
                datapath_x=datapath_x, datapath_y=datapath_y)
        else:
            # 如果路径对应连接器数据，调用 readBCfromConnector 函数从连接器文件中提取边界条件
            data_bc_x, data_bc_y = self.read_bc_from_connector(
                datapath_x=datapath_x, datapath_y=datapath_y)

        # from sklearn.preprocessing import MinMaxScaler
        # scaler = MinMaxScaler()
        # data_bc_y = scaler.fit_transform(data_bc_y)

        # 检查数据类型并将其转换为 PyTorch 张量（Tensor）
        # 若 data_bc_x 和 data_bc_y 是 NumPy 数组，则转换为 PyTorch 张量，并取前两列的数据
        self.databcX = torch.from_numpy(data_bc_x).float()[
                       :, :2] if isinstance(
            data_bc_x, np.ndarray) else data_bc_x

        self.databcY = torch.from_numpy(data_bc_y).float()[
                       :, :2] if isinstance(
            data_bc_y, np.ndarray) else data_bc_y

    def __len__(self):
        """
        返回数据集的长度，即边界条件 X 的行数。
        """
        return len(self.databcX)

    def __getitem__(self, index):
        """
        返回给定索引处的数据点 (x, y)，其中 x 和 y 分别为 databcX 和 databcY 对应的行。

        参数:
        - index: 数据的索引

        返回:
        - x: 边界条件 X 对应的前两列数据
        - y: 边界条件 Y 对应的前两列数据
        """
        self.x = self.databcX[index, :2]  # 获取第 index 行的 X 数据，取前两列
        self.y = self.databcY[index, :2]  # 获取第 index 行的 Y 数据，取前两列

        return self.x, self.y

    @staticmethod
    def read_bc_from_domain(datapath_x, datapath_y):
        """
        从域文件中读取边界条件 (BC) 数据。

        参数:
        - datapathX: 边界条件 X 的文件路径
        - datapathY: 边界条件 Y 的文件路径

        返回:
        - databc_x: 从域中读取并重塑的边界条件 X 数据 (形状为 [-1, 3])
        - databc_y: 从域中读取并重塑的边界条件 Y 数据 (形状为 [-1, 3])

        若文件未找到，则打印错误信息并返回 None。
        """
        try:
            # 提取边界条件数据并转换为 NumPy 数组，重塑为 [-1, 3] 形状
            databc1, mx1, my1 = ut.extract_bc(datapath_x)
            databc2, mx2, my2 = ut.extract_bc(datapath_y)
            databc_x = np.array(databc1).reshape(-1, 3)
            databc_y = np.array(databc2).reshape(-1, 3)
            return databc_x, databc_y
        except FileNotFoundError:
            # 如果找不到文件，打印错误信息
            print("未找到文件")
            return None

    @staticmethod
    def read_bc_from_connector(datapath_x, datapath_y):
        """
        从连接器文件中读取边界条件 (BC) 数据。

        参数:
        - datapathX: 边界条件 X 的文件路径
        - datapathY: 边界条件 Y 的文件路径

        返回:
        - databc_x: 读取的边界条件 X 数据
        - databc_y: 读取的边界条件 Y 数据
        """
        # 使用工具函数从连接器文件中读取边界条件数据
        databc_x = ut.read_connector(datapath_x)
        databc_y = ut.read_connector(datapath_y)

        return databc_x, databc_y

    @staticmethod
    def judge_domain_or_bc(filepath):
        """
        通过读取文件的头部信息来判断文件是域数据还是连接器数据。

        参数:
        - filepath: 要判断的文件路径

        返回:
        - 如果头部信息中的数值为 1，则返回 1，表示为域数据；否则返回其他值，表示为连接器数据。
        """
        with open(filepath, 'r') as file:
            # 读取文件的第一行，作为判断依据
            num_headers = int(file.readline().strip())
            return num_headers


class DomainDatasetFromFile(Dataset):
    def __init__(self, filepath):
        """
        :param start: 计算域的网格的起点，一般是0
        :param end: 计算域网格的终点，一般是1
        :param numpoint: 生成点的数量
        例如，如果 edge_density=0.2，则边缘区域的点将占 20% 的总点数，剩余的 60% 为均匀分布在中间区域。
        """
        self.data = ut.read_org_data(filepath)

        # 标签初始化为零
        self.labels = torch.from_numpy(np.zeros(len(self.data))).float()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        """
        获取数据和标签
        :param index: 数据索引
        :return: x: 数据, y: 标签
        """
        x = self.data[index, :2]
        y = self.labels[index]
        return x, y


def read_all_lab_data(data_dir, experiment_dirs):
    all_bc_x = []
    all_bc_y = []
    data_domain_list = []
    testdata_x_list = []
    testdata_y_list = []

    for exp_dir in experiment_dirs:
        exp_dir_path = os.path.join(data_dir, exp_dir)

        if os.path.exists(exp_dir_path):
            files = sorted(os.listdir(exp_dir_path))
            file_pairs = {}

            for file in files:

                if file.endswith('-x.x'):
                    pair_id = file.split('-')[0]  # ?????????
                    file_pairs[pair_id] = {'x': file}  # ??????????'x'??????

                elif file.endswith('-y.x'):
                    pair_id = file.split('-')[0]  # ?????????
                    if pair_id in file_pairs:
                        file_pairs[pair_id]['y'] = file  # ???????? 'x' ????? 'y' ??
                    else:
                        file_pairs[pair_id] = {'y': file}  # ???? 'x' ?????? 'y' ??

            for pair_id, pair_files in file_pairs.items():
                # ???????? 'x' ? 'y' ???
                file_x = pair_files.get('x')
                file_y = pair_files.get('y')

                # ?????????
                if file_x and file_y:
                    file_path_x = os.path.join(exp_dir_path, file_x)
                    file_path_y = os.path.join(exp_dir_path, file_y)

                    # ????????
                    if os.path.exists(file_path_x) and os.path.exists(file_path_y):
                        # ??BoundaryDataset??
                        data_bc = BoundaryDatasetWithOutNorm(datapath_x=file_path_x, datapath_y=file_path_y)

                        # ??????????
                        all_bc_x.append(data_bc.databcX)  # ?? x ??
                        all_bc_y.append(data_bc.databcY)  # ?? y ??

                        # ??????
                        testdata_X = ut.read_org_data(file_path_x)
                        testdata_Y = ut.read_org_data(file_path_y)

                        # ?????????
                        testdata_x_list.append(testdata_X)
                        testdata_y_list.append(testdata_Y)

                        # ????????
                        data_domaini = ut.read_org_data(file_path_x)
                        # ----------------------------------------------------

                        # 假设 data_domaini 是一个二维数组
                        min_col_0 = np.min(data_domaini[:, 0])  # 第一列最小值
                        max_col_0 = np.max(data_domaini[:, 0])  # 第一列最大值

                        min_col_1 = np.min(data_domaini[:, 1])  # 第二列最小值
                        max_col_1 = np.max(data_domaini[:, 1])  # 第二列最大值

                        # 使用 np.linspace 获取新的均匀采样点
                        num_samples = 60  # 你可以指定新的采样点数

                        x = np.linspace(min_col_0, max_col_0, num_samples, endpoint=False)
                        y = np.linspace(min_col_1, max_col_1, num_samples, endpoint=False)
                        # 使用 np.meshgrid 生成新的网格
                        X, Y = np.meshgrid(x, y)
                        data_domaini = np.stack([X.ravel(), Y.ravel()], axis=1)

                        # ----------------------------------------------------------

                        data_domain_list.append(data_domaini)

    return all_bc_x, all_bc_y, testdata_x_list, testdata_y_list, data_domain_list


def read_all_lab_data_norm(data_dir, experiment_name_to_idx):
    all_bc_x = []
    all_bc_y = []
    data_domain_list = []
    testdata_x_list = []
    testdata_y_list = []

    for exp_dir in experiment_name_to_idx:
        exp_dir_path = os.path.join(data_dir, exp_dir)

        if os.path.exists(exp_dir_path):
            files = sorted(os.listdir(exp_dir_path))

            # file_pairs = {}

            for file in files:
                if fnmatch.fnmatch(file, '*x.x'):
                    # file_x = pair_files.get('x')
                    file_path_x = os.path.join(exp_dir_path, file)

                if fnmatch.fnmatch(file, '*y.x'):
                    # file_y = pair_files.get('y')
                    file_path_y = os.path.join(exp_dir_path, file)

            # ????????
            if os.path.exists(file_path_x) and os.path.exists(file_path_y):
                # ??BoundaryDataset??
                data_bc = BoundaryDataset(datapath_x=file_path_x, datapath_y=file_path_y)

                # ??????????
                all_bc_x.append(data_bc.databcX)  # ?? x ??
                all_bc_y.append(data_bc.databcY)  # ?? y ??

                # ??????
                testdata_X = ut.read_org_data(file_path_x)
                testdata_Y = ut.read_org_data(file_path_y)

                scaler = MinMaxScaler()
                testdata_Y = scaler.fit_transform(testdata_Y)

                # ?????????
                testdata_x_list.append(testdata_X)
                testdata_y_list.append(testdata_Y)

                # ????????
                data_domaini = ut.read_org_data(file_path_x)
                # ----------------------------------------------------

                # 假设 data_domaini 是一个二维数组
                min_col_0 = np.min(data_domaini[:, 0])  # 第一列最小值
                max_col_0 = np.max(data_domaini[:, 0])  # 第一列最大值

                min_col_1 = np.min(data_domaini[:, 1])  # 第二列最小值
                max_col_1 = np.max(data_domaini[:, 1])  # 第二列最大值

                # 使用 np.linspace 获取新的均匀采样点
                num_samples = 60  # 你可以指定新的采样点数
                x = np.linspace(min_col_0, max_col_0, num_samples)
                y = np.linspace(min_col_1, max_col_1, num_samples)

                # 使用 np.meshgrid 生成新的网格
                X, Y = np.meshgrid(x, y)
                data_domaini = np.stack([X.ravel(), Y.ravel()], axis=1)

                # ----------------------------------------------------------

                data_domain_list.append(data_domaini)
            else:
                print('file read error')

    return all_bc_x, all_bc_y, testdata_x_list, testdata_y_list, data_domain_list
