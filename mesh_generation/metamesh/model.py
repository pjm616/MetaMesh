import torch

from mesh_generation.ai_mesh_generation_pinn_2d import DNN
import torch.nn as nn



class PhysicsInformedNN_MetaDecoder(torch.nn.Module):
    def __init__(self, uv_layers, latent_size, num_experiments):
        super(PhysicsInformedNN_MetaDecoder, self).__init__()
        self.latent_size = latent_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        # print(device)
        self.dnn = DNN(uv_layers).to(self.device)
        self.latent_vectors = nn.Parameter(torch.randn(num_experiments, latent_size))

    def net_u(self, x, epx_id):
        if isinstance(epx_id, int):  # 单个实验编号
            latent = self.latent_vectors[epx_id].unsqueeze(0).repeat(x.shape[0], 1)
        elif len(epx_id.shape) == 1:  # 批量 experiment_id，长度 = batch_size
            latent = self.latent_vectors[epx_id]  # shape: [batch_size, latent_size]
        else:
            raise ValueError("Invalid experiment index shape: expected int or 1D tensor")

        input_combined = torch.cat([latent, x], dim=1)
        y = self.dnn(input_combined)
        return y

    def save_model(self, file_str, epoch='best'):
        torch.save(self.state_dict(), f'{file_str}/{epoch}_model_full.pth')
