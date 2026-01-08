import torch

from mesh_generation.fkan.fourier_kan_layer import NaiveFourierKANLayer
from torch import nn
from collections import OrderedDict
import torch
import torch.nn as nn


class FourierKAN(nn.Module):
    def __init__(self, layers, gridsize):
        """
        layers: List[int], e.g. [input_dim, hidden_dim, ..., output_dim]
        gridsize: Fourier grid size for all layers
        """
        super(FourierKAN, self).__init__()

        self.depth = len(layers) - 1  # 层数 = 线性连接层数量
        layer_list = []

        for i in range(self.depth):
            layer_list.append(
                (f'fkan_layer_{i}', NaiveFourierKANLayer(layers[i], layers[i + 1], gridsize))
            )

        self.layers = nn.Sequential(OrderedDict(layer_list))

    def forward(self, x):
        return self.layers(x)


class FourierKAN_MetaDecoder(nn.Module):
    def __init__(self, latent_size, num_experiments, layers, gridsize):
        super(FourierKAN_MetaDecoder, self).__init__()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.fkan = FourierKAN(layers=layers, gridsize=gridsize)
        self.latent_size = latent_size
        self.latent_vectors = nn.Parameter(torch.randn(num_experiments, latent_size))

    def net_u(self, x, latent_in=None,epx_id=None):
        if epx_id is not None:
            if isinstance(epx_id, int):  # 单个实验编号
                latent = self.latent_vectors[epx_id].unsqueeze(0).repeat(x.shape[0], 1)
            elif len(epx_id.shape) == 1:  # 批量 experiment_id，长度 = batch_size
                latent = self.latent_vectors[epx_id]  # shape: [batch_size, latent_size]
            else:
                raise ValueError("Invalid experiment index shape: expected int or 1D tensor")

            input_combined = torch.cat([latent, x], dim=1)
            y = self.fkan(input_combined)
        if latent_in is not None:
            if latent_in.dim() == 1:
                latent_in = latent_in.unsqueeze(0)  # [1, latent_size]
            latent_in = latent_in.repeat(x.shape[0], 1)  # [batch_size, latent_size]

            input_combined = torch.cat([latent_in, x], dim=1)
            y = self.fkan(input_combined)

        return y

    def save_model(self, file_str, epoch='best'):
        torch.save(self.state_dict(), f'{file_str}/{epoch}_model_full.pth')








