# Meta Mesh Agent

面向 AI4Sci LLM 智能体平台的 Meta-Mesh 元解码器模块，提供统一的训练与测试入口 `meta_mesh_train_and_test`，可在无 GPU 环境下完成快速验证。本 README 依据 AI4Sci LLM 智能体开发规范整理。

## 1. 环境依赖

| 依赖 | 版本 | 说明 |
| --- | --- | --- |
| python | 3.10.16 | 运行时环境 |
| torch | 2.7.0 | 元解码器核心框架 |
| torchvision | 0.22.0 | Torch 生态依赖 |
| torchmetrics | 0.11.0 | 评价指标 |
| torch_geometric | 2.6.1 | 图网络扩展（如需） |
| numpy | 2.3.2 | 数值计算 |
| scipy | 1.16.1 | 科学计算 |
| pandas | 2.3.1 | 数据处理 |
| scikit_learn | 1.7.1 | 归一化与统计 |
| matplotlib | 3.10.3 | 可视化依赖 |
| seaborn | 0.13.2 | 可视化辅助 |
| Pillow | 11.3.0 | 图像处理 |
| pyvista | 0.45.2 | 三维可视化（可选） |
| meshio | 5.3.5 | 网格 IO |
| meshpy | 2025.1.1 | 网格生成 |
| sympy | 1.13.3 | 符号计算 |
| pyDOE | 0.3.8 | 设计实验 |
| tqdm | 4.67.1 | 进度条 |
| loguru | 0.7.3 | 日志 |
| python-dotenv | 1.1.1 | 环境变量 |
| PyYAML | 6.0.2 | 配置解析 |
| wandb | 0.21.0 | 可选实验追踪 |
| streamlit | 1.44.1 | 可选 UI |
| 其余依赖 | 见根目录 `requirements` 文档 | 与 AI4Sci 规范保持一致 |

> 注意：本项目未使用tensorflow。

## 2. 智能体需求分析

### 2.1 功能描述

Meta Mesh Agent 聚焦于复杂工况下的二维/三维变结构网格生成与变形问题。基于 FourierKAN 与 Physics-Informed PINN 元解码器主干，利用历史多实验数据学习潜在表示，实现：

- **训练阶段**：在已有实验集上进行 L-BFGS 微调，使新实验的潜向量迅速适配。
- **测试阶段**：加载指定权重，批量预测目标实验的位移场，并返回均方误差指标。

模块既包含训练又包含测试，可通过入口参数拆分执行。

### 2.2 输入参数

#### 训练模块（`meta_mesh_train_and_test(train=True, test=False, ...)`）

```json
{
  "description": "Meta Mesh 元解码器训练模块",
  "parameters": {
    "type": "object",
    "properties": {
      "model_name": {
        "type": "string",
        "description": "主干模型名称，可选 'ATfkanDecoder-lite-fun', 'PINN-decoder-fun', 'PINN-decoder-lite' 等",
        "default": "PINN-decoder-fun"
      },
      "input_size": {
        "type": "number",
        "description": "输入维度，2 表示二维，3 表示三维",
        "default": 3,
        "minimum": 2,
        "maximum": 3
      },
      "iterations": {
        "type": "number",
        "description": "L-BFGS 迭代次数，建议 5~200 之间，CPU 默认 50",
        "default": 50,
        "minimum": 1,
        "maximum": 500
      },
      "latent_size": {
        "type": "number",
        "description": "潜向量维度，控制每个实验的隐空间大小",
        "default": 6,
        "minimum": 4,
        "maximum": 32
      },
      "freeze_backbone": {
        "type": "boolean",
        "description": "是否冻结主干网络，仅训练潜向量",
        "default": false
      },
      "data_name": {
        "type": "string",
        "description": "新增实验数据文件夹名称，例如 '3d-11' 或 'data0421（仅在二维训练的时候使用）'",
        "default": "3d-11"
      },
      "use_equ": {
        "type": "string",
        "description": "目标 PDE 方程名称，当前默认使用 'possion'",
        "default": "possion"
      },
      "patience": {
        "type": "number",
        "description": "NRMSE 未提升的耐心窗口，超过即提前停止",
        "default": 5,
        "minimum": 1,
        "maximum": 20
      },
      "stop_tolerance": {
        "type": "number",
        "description": "可选的 NRMSE 绝对阈值，低于该值立即停止训练，默认 1e-6",
        "default": 1e-6,
        "minimum": 0
      }
    }
  }
}
```


#### 测试模块（`meta_mesh_train_and_test(train=False, test=True, ...)`）

```json
{
  "description": "Meta Mesh 元解码器测试模块",
  "parameters": {
    "type": "object",
    "properties": {
      "model_name": {
        "type": "string",
        "description": "待评估模型名称，需与训练阶段保持一致",
        "default": "ATfkanDecoder-lite-fun"
      },
      "input_size": {
        "type": "number",
        "description": "输入维度，需与训练阶段一致",
        "default": 3,
        "minimum": 2,
        "maximum": 3
      },
      "checkpoint": {
        "type": "string",
        "description": "可选的模型权重相对路径，默认读取最新训练权重",
        "default": ""
      },
      "base_path": {
        "type": "string",
        "description": "根路径前缀，适配无 GPU 环境的相对路径",
        "default": ""
      },
      "device": {
        "type": "string",
        "description": "运行设备，可选 'cpu' 或 'cuda:0'，默认自动检测",
        "default": ""
      }
    }
  }
}
```

> 参数通过 `config_overrides` 字典注入至 `MetaMeshConfig`，其余布尔开关如 `train/test` 控制执行流程。

### 2.3 参数配置页面设计

- 训练模块：建议在 UI 中提供模型名称、维度、迭代次数、耐心窗口等输入框或下拉框，并提示默认配置可在 1 分钟内完成 CPU 微调。
- 测试模块：重点展示 checkpoint 选择与输入维度，确保与训练阶段一致。

### 2.4 输出结果

| 模块 | 输出字段 | 说明 |
| --- | --- | --- |
| 训练模块 | `total training time` | 训练总耗时（秒） |
| 训练模块 | `train loss` | 训练结束时的总损失 |
| 测试模块 | `MSE` | 所有实验的预测均方误差平均值 |

### 2.5 输出结果展示

- 训练阶段：返回文本消息 `total training time(s): X，train loss: Y` 并在 `logs/...` 下生成模型权重及损失曲线文件。
- 测试阶段：返回文本消息 `N个实验的预测结果MSE平均值为Z`，如需可扩展为对话式展示或图像渲染。

## 3. 智能体文件结构

```text
meta_mesh_agent/
├── README.md
├── __init__.py                       # 暴露 meta_mesh_train_and_test
├── meta_decoder/
│   ├── __init__.py                   # 导出配置及核心函数
│   └── functions.py                  # 配置、模型构建、训练、评估
├── test_case_meta_mesh.py            # AI4Sci 入口脚本
├── data/                             # 示例数据（可选）
├── logs/                             # 训练日志目录（可配置 base_path）
└── docs/
    └── ai4sci_agent_template.md      # 规范文档
```

## 4. 代码说明

### 4.1 入口脚本 `meta_mesh_agent/test_case_meta_mesh.py`

- **Device 设置**：`device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")`。
- **函数式封装**：`meta_mesh_train_and_test` 通过形参接收配置，返回包含训练与测试结果的字典。
- **路径前缀**：定义 `base_path_for_AI = ""`，所有数据与日志路径均通过 `_normalize_base_path` 拼接，适配无 GPU 环境的相对路径调用。
- **训练/测试切换**：`train`、`test` 布尔开关控制执行阶段，默认两者均启用，可单独运行。

### 4.2 元解码器核心 `meta_mesh_agent/meta_decoder/functions.py`

- `MetaMeshConfig`：集中管理模型名称、数据目录、潜向量维度、迭代次数、预训练路径等字段，可被 `config_overrides` 动态覆盖。
- `prepare_meta_mesh`：解析 `base_path`，加载数据集，构建模型并统计参数量，同时创建日志目录。
- `train_model`：调用重构后的 `train_lbfgs_fkan_meta`，返回耗时、最终损失以及完整的 summary 指标。
- `evaluate_model`：批量遍历实验集合，计算 MSE 平均值，必要时加载指定 checkpoint。

### 4.3 原始工具链

- `mesh_generation/fkan/utils.py::train_lbfgs_fkan_meta`：实现聚合式 L-BFGS 闭包与耐心机制，供 Agent 调用。
- `mesh_generation/utility/utility_2d.py::create_logs_dir`：支持 `base_path`，保障日志路径可控。

## 5. 快速验证

```python
from meta_mesh_agent import meta_mesh_train_and_test

result = meta_mesh_train_and_test(train=False, test=False)
print(result)
```

默认仅初始化配置与目录，确保环境正确加载；根据需要开启训练或测试。

也可以使用命令行入口：

```powershell
python -m meta_mesh_agent --train --override iterations=5
```

上述示例将在当前目录执行 5 次训练迭代，更多选项可通过 `python -m meta_mesh_agent -h` 查看。

## 6. 训练与微调指引

### 6.1 预训练（多实验联合）

#### 2D 预训练示例

```powershell
python 2D_3D_train.py `
  --input_size 2 `
  --data_name data0421 `
  --model_name PINN-decoder `
  --iterations 800 `
  --latent_size 6 `
  --kan_layers 32,32 `
  --use_equ possion `
  --device cuda
```

#### 3D 预训练示例

```powershell
python 2D_3D_train.py `
  --input_size 3 `
  --data_name 3ddata `
  --model_name PINN-decoder `
  --iterations 800 `
  --latent_size 6 `
  --kan_layers 32,32 `
  --use_equ possion `
  --device cuda
```

> 以上命令会在 `logs/<model>/<data_name>/` 下生成预训练模型，可根据硬件情况调整 `--iterations`、`--device`。

### 6.2 微调（面向新实验）

#### 2D 微调示例

```powershell
python run-funtune.py `
  --input_size 2 `
  --data_name_2d lab-chuizi-8 `
  --data_name_old_2d data0421 `
  --model_name PINN-decoder-fun `
  --iterations 100 `
  --latent_size 6 `
  --kan_layers 32,32 `
  --pretrained_kan_path_2d logs\PINN-decoder_2D\data0421\possion\PINN-decoder_2DadamAD\7000_model_full.pth `
  --stop_tolerance 1e-5 `
  --device cuda
```

#### 3D 微调示例

```powershell
python run-funtune.py `
  --input_size 3 `
  --data_name_3d 3d-11 `
  --data_name_old_3d 3ddata `
  --model_name PINN-decoder-fun `
  --iterations 200 `
  --latent_size 6 `
  --kan_layers 32,32 `
  --pretrained_kan_path_3d logs\PINN-decoder_3D\3ddata\possion\PINN-decoder_3DadamAD\8000_model_full.pth `
  --stop_tolerance 1e-5 `
  --device cuda
```

> `--stop_tolerance` 控制 NRMSE 达到阈值时提前停止，可结合 `--freeze_backbone`、`--iterations` 做进一步加速。

### 6.3 Agent 入口快速微调

```powershell
python -m meta_mesh_agent --train --override iterations=20 --override stop_tolerance=5e-6 --override freeze_backbone=false
```

执行后会在 `logs/<model_tag>/<data_name>/<use_equ>/` 下保存最新权重和指标，`extra_info` 字段会返回实际路径。





![image-20251013213635883](C:\Users\admin\AppData\Roaming\Typora\typora-user-images\image-20251013213635883.png)



![image-20251013213649861](C:\Users\admin\AppData\Roaming\Typora\typora-user-images\image-20251013213649861.png)



![image-20251013213704664](C:\Users\admin\AppData\Roaming\Typora\typora-user-images\image-20251013213704664.png)

