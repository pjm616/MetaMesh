import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import pdb
import numpy as np
import copy
import random


class PCGrad():
    def __init__(self, optimizer, reduction='mean'):
        self._optim, self._reduction = optimizer, reduction
        # self.lr = lr
        return

    @property
    def optimizer(self):
        return self._optim

    def zero_grad(self):
        """
        clear the gradient of the parameters
        """

        return self._optim.zero_grad(set_to_none=True)

    def step(self):
        """
        update the parameters with the gradient
        """

        return self._optim.step()

    def pc_backward(self, objectives):
        """
        calculate the gradient of the parameters

        input:
        - objectives: a list of objectives
        """

        grads, shapes, has_grads = self._pack_grad(objectives)
        pc_grad = self._project_conflicting(grads, has_grads)
        pc_grad = self._unflatten_grad(pc_grad, shapes[0])
        self._set_grad(pc_grad)
        return



    def _project_conflicting(self, grads, has_grads, shapes=None):
        """
        处理梯度冲突并合并梯度。

        参数：
        grads (list): 包含各个任务的梯度列表，每个梯度为一个张量。
        has_grads (list): 布尔列表，指示每个任务的梯度是否有效（有更新）。
        shapes (optional): 可选参数，表示各个任务的梯度形状（未使用）。

        返回：
        merged_grad (torch.Tensor): 合并后的梯度张量。
        """
        # 检查哪些梯度有更新
        shared = torch.stack(has_grads).prod(0).bool()  # 计算所有任务中共享的梯度
        pc_grad, num_task = copy.deepcopy(grads), len(grads)  # 深拷贝梯度并获取任务数量

        # 遍历每个梯度
        for g_i in pc_grad:
            random.shuffle(grads)  # 随机打乱梯度顺序
            for g_j in grads:
                g_i_g_j = torch.dot(g_i, g_j)  # 计算两个梯度的点积
                if g_i_g_j < 0:  # 如果点积小于0，表示方向相反
                    # 进行投影，调整g_i的方向
                    g_i -= (g_i_g_j) * g_j / (g_j.norm() ** 2)

        # 初始化合并梯度
        merged_grad = torch.zeros_like(grads[0]).to(grads[0].device)

        # 根据不同的归约方式合并共享的梯度
        if self._reduction:
            merged_grad[shared] = torch.stack([g[shared] for g in pc_grad]).mean(dim=0)  # 取均值
        elif self._reduction == 'sum':
            merged_grad[shared] = torch.stack([g[shared] for g in pc_grad]).sum(dim=0)  # 取和
        else:
            exit('invalid reduction method')  # 如果归约方式无效，则退出

        # 合并未共享的梯度
        merged_grad[~shared] = torch.stack([g[~shared] for g in pc_grad]).sum(dim=0)
        return merged_grad  # 返回合并后的梯度

    def _set_grad(self, grads):
        """
        set the modified gradients to the network
        """

        idx = 0
        for group in self._optim.param_groups:
            for p in group['params']:
                # if p.grad is None: continue
                p.grad = grads[idx]
                idx += 1
        return



    def _pack_grad(self, objectives):
        """
        收集网络每个目标的参数梯度。

        参数：
        objectives (list): 包含各个目标的列表，每个目标应具有 `backward` 方法。

        返回：
        - grads (list): 参数梯度的列表，包含每个目标的梯度。
        - shapes (list): 参数形状的列表，包含每个目标的参数形状。
        - has_grads (list): 布尔列表，表示每个参数是否有梯度（是否有效）。
        """

        grads, shapes, has_grads = [], [], []  # 初始化梯度、形状和有效梯度列表
        for obj in objectives:  # 遍历每个目标
            self._optim.zero_grad(set_to_none=True)  # 清空当前梯度
            obj.backward(retain_graph=True)  # 反向传播，保留计算图以供后续使用
            grad, shape, has_grad = self._retrieve_grad()  # 获取梯度、形状和有效性信息
            grads.append(self._flatten_grad(grad, shape))  # 将梯度展平并添加到列表
            has_grads.append(self._flatten_grad(has_grad, shape))  # 将有效性信息展平并添加到列表
            shapes.append(shape)  # 添加参数形状到列表
        return grads, shapes, has_grads  # 返回收集的梯度、形状和有效性信息

    def _unflatten_grad(self, grads, shapes):
        unflatten_grad, idx = [], 0
        for shape in shapes:
            length = np.prod(shape)
            unflatten_grad.append(grads[idx:idx + length].view(shape).clone())
            idx += length
        return unflatten_grad

    def _flatten_grad(self, grads, shapes):
        flatten_grad = torch.cat([g.flatten() for g in grads])
        return flatten_grad

    def _retrieve_grad(self):
        """
        get the gradient of the parameters of the network with specific
        objective

        output:
        - grad: a list of the gradient of the parameters
        - shape: a list of the shape of the parameters
        - has_grad: a list of mask represent whether the parameter has gradient
        """
        # 应该是loss对网络参数的梯度
        # 这段代码实现了获取神经网络参数的梯度的功能。
        # 具体来说，这个函数会遍历神经网络的所有参数，获取它们的梯度，
        # 如果某个参数没有梯度，则将它的形状记录下来，并用全零张量代替梯度，同时记录该参数没有梯度的信息。
        # 最终，函数返回一个包含所有参数梯度、形状和是否有梯度信息的列表。
        # 这段代码主要用于优化器的更新过程中，获取参数梯度是优化器进行梯度下降的必要步骤。在函数中，
        # 通过遍历优化器的参数组和参数，获取参数的梯度并保存在 grad 列表中，同时记录参数的形状和是否有梯度信息。
        # 如果某个参数没有梯度，则使用全零张量代替该参数的梯度，以便后续的计算。
        grad, shape, has_grad = [], [], []
        for group in self._optim.param_groups:
            for p in group['params']:
                # if p.grad is None: continue
                # tackle the multi-head scenario
                if p.grad is None:
                    shape.append(p.shape)
                    grad.append(torch.zeros_like(p).to(p.device))
                    has_grad.append(torch.zeros_like(p).to(p.device))
                    continue
                shape.append(p.grad.shape)
                grad.append(p.grad.clone())
                has_grad.append(torch.ones_like(p).to(p.device))
        return grad, shape, has_grad

    @property
    def optim(self):
        return self._optim


