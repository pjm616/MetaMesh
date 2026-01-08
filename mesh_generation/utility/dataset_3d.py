import fnmatch
import os

from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset
from mesh_generation.utility.utility_3d import *


class DomainDataset(Dataset):
    """
    PyTorch 数据集类，用于生成三维网格点数据。
    支持非均匀采样和随机选择数据子集。
    """

    def __init__(self, start, end, num_point=30,
                 edge_density=0.35, num_samples=8000):
        """
        初始化函数，生成三维网格点，并根据需要随机选择一个子集。

        参数:
        - start: 采样起始坐标
        - end: 采样结束坐标
        - numPoint: 每个轴上的采样点数量
        - edge_density: 边缘密度，用于控制非均匀采样时靠近边缘的点数
        - num_samples: 随机选择的数据点数量。如果为 None，则使用所有点。
        """
        # 沿 x、y 和 z 轴生成非均匀采样点
        x_mesh = self.non_uniform_sampling(
            start, end, steps=num_point, edge_density=edge_density)
        y_mesh = self.non_uniform_sampling(
            start, end, steps=num_point, edge_density=edge_density)
        z_mesh = self.non_uniform_sampling(
            start, end, steps=num_point, edge_density=edge_density)

        # 使用 meshgrid 生成三维网格坐标
        # 'ij' 索引方式确保生成的是网格索引，而不是笛卡尔索引
        x, y, z = torch.meshgrid(x_mesh, y_mesh, z_mesh, indexing='ij')

        # 将 x, y, z 三个网格的坐标点堆叠在一起，并将每个维度的数据展平为一维
        # 然后进行维度变换，将形状从 (3, num_points) 转换为 (num_points, 3)
        self.data = torch.stack(
            [x.reshape(-1, ), y.reshape(-1, ), z.reshape(-1, )]).permute(1, 0).float()

        # 如果指定了 num_samples，则从数据集中随机选择 num_samples 个数据点
        if num_samples is not None:
            if num_samples > len(self.data):
                raise ValueError(
                    "num_samples cannot be greater than the length of the data.")
            # 生成 num_samples 个不重复的随机索引
            indices = np.random.choice(
                len(self.data), num_samples, replace=False)

            # 使用这些索引选择数据子集
            self.data = self.data[indices]

        # 创建与数据对应的标签，这里全部初始化为 0
        self.labels = torch.zeros(len(self.data))

    def __len__(self):
        """
        返回数据集的长度，即数据点的数量。
        """
        return len(self.data)

    def __getitem__(self, idx):
        """
        根据给定索引返回对应的 (data, label) 对。

        参数:
        - idx: 数据的索引

        返回:
        - data[idx]: 选择的网格点数据
        - labels[idx]: 对应的标签（此处为 0）
        """
        return self.data[idx], self.labels[idx]

    @staticmethod
    def non_uniform_sampling(start, end, steps, edge_density):
        """
        执行非均匀采样的方法，在边缘区域采样更多的点，而在中间区域采样较少的点。

        参数:
        - start: 采样起始坐标
        - end: 采样结束坐标
        - steps: 采样点的总数
        - edge_density: 边缘密度，定义靠近边缘的采样点所占比例

        返回:
        - samples: 非均匀采样后的点的集合
        """
        # 计算在边缘和中间区域分别采样的点数
        edge_samples = int(steps * edge_density)  # 边缘采样点的数量
        uniform_samples = steps - 2 * edge_samples  # 中间均匀采样点的数量

        # 在靠近 start 和 end 的区域进行边缘采样
        edge_points = torch.linspace(
            start, start + (end - start) * 0.2, steps=edge_samples)
        edge_points = torch.cat((edge_points, torch.linspace(
            end - (end - start) * 0.2, end, steps=edge_samples)))

        # 在中间区域进行均匀采样
        uniform_points = torch.linspace(
            start + (end - start) * 0.2, end - (end - start) * 0.2, steps=uniform_samples)

        # 将边缘点和中间点组合在一起
        samples = torch.cat((edge_points, uniform_points))

        return samples


class BoundaryDataset(Dataset):
    """
    PyTorch 数据集类，用于加载边界条件数据并进行随机采样和转换。
    """

    def __init__(self, data_x_path, data_y_path,
                 transform=None, n_samples=None):
        """
        初始化函数，加载指定路径的数据，进行随机抽样并转换为 PyTorch 张量。

        参数:
        - data_x_path: 边界条件 X 数据文件路径
        - data_y_path: 边界条件 Y 数据文件路径
        - transform: 应用到数据 x 上的可选变换
        - n_samples: 随机抽取的样本数量，若为 None 则使用全部数据
        """
        self.transform = transform  # 数据变换方式（如归一化）
        self.n_samples = n_samples  # 随机采样的样本数量

        # 从文件中读取 X 和 Y 的边界条件数据
        index = extract_bc_index(file_x_name=data_x_path)
        datay = read_block_org_data(filename=data_y_path)
        datax = read_block_org_data(filename=data_x_path)

        # 归一化 Y 数据
        from sklearn.preprocessing import MinMaxScaler
        self.scaler = MinMaxScaler()
        data_y_normalized = self.scaler.fit_transform(datay)

        data_bc_x = datax[index]
        data_bc_y_normalized = data_y_normalized[index]

        data_bc_y_normalized = data_bc_y_normalized.squeeze(1)  # 去掉中间维度
        data_bc_x = data_bc_x.squeeze(1)  # 去掉中间维度

        # 如果指定了 n_samples，则从数据集中随机选择 n_samples 个样本
        if n_samples is not None and n_samples < len(data_bc_x):
            indices = np.random.choice(len(data_bc_x), n_samples, replace=False)
            data_bc_x = data_bc_x[indices]
            data_bc_y_normalized = data_bc_y_normalized[indices]

        # 将 X 和归一化后的 Y 数据合并，并转换为 PyTorch 张量
        self.data = torch.from_numpy(np.column_stack(
            (data_bc_x[:, :], data_bc_y_normalized[:, :]))).float()

    def __len__(self):
        """
        返回数据集的长度，即样本的数量。
        """
        return len(self.data)

    def __getitem__(self, index):
        """
        根据索引返回对应的 (x, y) 数据。

        参数:
        - index: 数据的索引

        返回:
        - x: 边界条件 X 数据的前 3 列
        - y: 边界条件 Y 数据的后 3 列
        """
        # 将数据分割为 x（前 3 列）和 y（后 3 列）
        x = self.data[index, :3]
        y = self.data[index, 3:]

        # 如果指定了 transform，则对 x 数据进行变换
        if self.transform:
            x = self.transform(x)

        return x, y

    # @staticmethod
    # def read_test_data_surface_one_file(data_x_path, data_y_path):
    #     """
    #     从文件中读取边界条件数据，并将其重塑为适当的形状。
    #
    #     参数:
    #     - data_x_path: 边界条件 X 数据文件路径
    #     - data_y_path: 边界条件 Y 数据文件路径
    #
    #     返回:
    #     - data_bc_x: 读取并重塑后的边界条件 X 数据
    #     - data_bc_y: 读取并重塑后的边界条件 Y 数据
    #     """
    #     # 调用函数 TiQuBc3dBLockSurface 读取 X 和 Y 的数据
    #     index = extract_Bc3dBLockSurface_x_and_y_index(file_x_name=data_x_path)
    #     data_bc_y = read_block_org_data(data_y_path)[index]
    #     data_bc_x = read_block_org_data(data_x_path)[index]
    #
    #     # 将数据转换为 NumPy 数组，并重塑为 [-1, 3] 形状
    #     data_bc_x = np.array(data_bc_x).reshape(-1, 3)
    #     data_bc_y = np.array(data_bc_y).reshape(-1, 3)
    #
    #     return data_bc_x, data_bc_y,index



def read_all_lab_data_norm_3d(data_dir, experiment_name_to_idx):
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
                data_bc = BoundaryDataset(data_x_path=file_path_x, data_y_path=file_path_y)

                # ??????????
                all_bc_x.append(data_bc.data[:,:3])  # ?? x ??
                all_bc_y.append(data_bc.data[:,3:])  # ?? y ??

                # ??????
                # testdata_X = read_org_data(file_path_x)
                # testdata_Y = read_org_data(file_path_y)
                testdata_X, mx, my, mz = read_block_org_data_with_mx(file_path_x)
                testdata_Y, mx, my, mz = read_block_org_data_with_mx(file_path_y)

                # # 将数据数组的前三列分别赋值给x, y, z，并重塑成三维数组
                # x = data[:, 0].reshape(mx, my, mz)
                # y = data[:, 1].reshape(mx, my, mz)
                # z = data[:, 2].reshape(mx, my, mz)



                scaler = MinMaxScaler()
                testdata_Y = scaler.fit_transform(testdata_Y)

                # ?????????
                testdata_x_list.append(testdata_X)
                testdata_y_list.append(testdata_Y)

                # ????????
                data_domaini = DomainDataset(start=0,end=1,num_point=30)


                data_domain_list.append(data_domaini.data)
            else:
                print('file read error')

    return all_bc_x, all_bc_y, testdata_x_list, testdata_y_list, data_domain_list
