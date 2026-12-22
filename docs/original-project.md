Qwen3-8B 减层草稿模型 Adapter 训练任务

一、任务目标

请在当前 Qwen3-8B 目录下完成一个基于 Adapter 的自投机解码训练、评估及可视化监控系统，并实际启动训练。

使用 Qwen3-8B 的前 15 层作为冻结的浅层网络，在其输出后增加一个可训练的轻量级 Adapter，弥补减层模型与完整模型之间的特征表征和输出分布差异，使其能够作为草稿模型进行投机解码。

核心目标是尽可能提高草稿 Token 被完整 Target 模型连续接受的长度，同时控制 Adapter 的参数量和推理开销，并尽可能缩短训练时间。

不要仅给出设计方案或示例代码，需要实际完成代码实现、环境配置、数据处理、正确性测试及训练启动。

二、模型及数据配置

工作目录：当前 Qwen3-8B 目录。

Target 模型权重：/data/share/Qwen3-8B，如果实际目录名称存在差异，请自行检查。

Target 模型：完整 Qwen3-8B，共 36 层。

Draft 模型：Qwen3-8B 前 15 层，即原始 Transformer Layer 0～14，加上 Adapter、Final Norm 和 LM Head。

投机长度：15 个草稿 Token，不包括奖励 Token 和校正 Token。

训练数据集：/data/share/train-00000-of-00001.parquet。

验证数据集：GSM8K test 数据集中固定随机抽取 100 条，随机种子设为 42，并将样本保存至本地。

推理温度：0。

校验方式：Target Top-1 严格校验。

训练监控页面访问地址：http://127.0.0.1:8865。

开始前检查当前服务器的 GPU/NPU 类型、数量、显存容量、CUDA/CANN、PyTorch、Transformers 及相关训练框架版本，根据实际环境选择合适的训练方式，充分利用空闲计算资源，不干扰其他正在运行的任务。

三、模型架构设计

Target 模型结构：

Input Tokens
    ↓
Embedding
    ↓
Transformer Layer 0～14
    ↓
Transformer Layer 15～35
    ↓
Target Final Norm
    ↓
Target LM Head
    ↓
Target Logits

Draft 模型结构：

Input Tokens
    ↓
Frozen Embedding
    ↓
Frozen Transformer Layer 0～14
    ↓
Trainable Adapter
    ↓
Frozen Target Final Norm
    ↓
Frozen Target LM Head
    ↓
Draft Logits

具体要求：

冻结原始 Qwen3-8B 的所有参数，包括 Embedding、Transformer Layers、Final Norm 和 LM Head，仅训练新增 Adapter。

Adapter 输入为第 15 层 Transformer 的输出，即进入第 16 层之前的原始 Hidden States。

Adapter 输出维度与 Qwen3-8B 的 Hidden Size 一致。

草稿模型推理不得依赖 Target 后 21 层的 Hidden States，保证能够独立生成草稿。

Adapter 不应改变原始 Target 模型的计算流程及输出结果。

正确处理 RMSNorm、RoPE、Attention Mask、Position IDs 和 KV Cache，避免重复执行 Final Norm。

Adapter 结构至少支持以下几种可配置方案：

mlp：轻量级残差 Bottleneck MLP。

attention：包含因果 Self-Attention 的轻量级 Adapter，参考 Kangaroo。

transformer：由 1～2 个轻量级 Transformer Block 构成的 Adapter。

优先实现残差 MLP Adapter：

h = h15 + W_up(SiLU(W_down(RMSNorm(h15))))

其中 Bottleneck Dimension 支持配置，例如 512、1024、2048。

建议先使用较轻的 MLP Adapter 完成基线训练，再根据接受长度和训练效率判断是否需要尝试 Attention Adapter 或 Transformer Adapter。

Adapter 应采用合理的残差初始化方式，避免初始化时严重破坏浅层特征。

所有架构均需输出可训练参数量、总参数量、参数占比及推理计算开销。

四、参考开源方案及训练框架

调研并参考以下开源项目：

DeepSpec

https://github.com/deepseek-ai/DeepSpec

重点参考：

Online Training 和 Offline Training。

Target Hidden States 提取与缓存。

草稿模型蒸馏训练。

多卡并行训练。

高效数据处理及 Loss 计算。

投机解码评估流程。

Kangaroo

https://github.com/Equationliu/Kangaroo

重点参考：

浅层模型与 Adapter 的组合方式。

Adapter 训练方法。

草稿模型与 Target 的参数共享。

自投机解码实现。

KV Cache 复用机制。

DFlash

https://github.com/z-lab/dflash

重点参考：

面向连续接受长度的训练目标。

随机 Anchor Position 采样。

不同草稿位置的 Loss 加权。

Target 模型输出分布对齐。

高效训练及数据组织方式。

LayerSkip

https://github.com/facebookresearch/LayerSkip

重点参考：

Early Exit 实现。

Self-Speculative Decoding。

浅层与深层模型之间的 KV Cache 复用。

草稿生成与 Target 校验流程。

Speculators

https://github.com/vllm-project/speculators

参考草稿模型训练、在线蒸馏、离线特征缓存及评估实现。

优先尝试基于 DeepSpec 的训练框架进行适配，但不要为了使用框架而增加不必要的复杂性。

如果 DeepSpec 当前实现不支持这种减层 Adapter 结构，或者存在硬件、算子、依赖兼容性问题，可以复用其核心思想，基于 PyTorch、Transformers、Accelerate、DDP 等实现独立高效训练框架。

当前 Draft 模型默认采用自回归方式生成 15 个草稿 Token。不要直接将其替换为 DFlash 的并行扩散草稿模型，DFlash 主要作为训练策略参考。

五、训练数据处理

首先检查 Parquet 文件的实际结构，包括：

数据集大小及样本数量。

Column Names。

Prompt、Question、Response、Messages 等字段。

样本 Token 长度分布。

是否已经包含模型生成的推理过程和回答。

根据实际数据格式自动完成数据预处理。

要求：

使用 Qwen3-8B 原始 Tokenizer 和 Chat Template。

正确区分 Prompt 和 Response，并构建 Loss Mask。

默认仅在回答及推理过程对应的 Token 上计算主要训练 Loss。

对长度异常、内容为空及格式错误的样本进行过滤。

支持动态 Padding、Sequence Packing 或其他高效批处理方式。

支持配置最大序列长度，优先尝试 1024，根据硬件及数据分布调整。

将 Tokenization 结果缓存到本地，避免重复预处理。

验证数据不得参与训练，并检查训练集与 GSM8K 验证集是否存在重复问题。

训练可以使用原始数据集提供的回答作为上下文，但主要蒸馏监督信号应来自完整 Qwen3-8B，而不是简单拟合数据集中的标准答案。

如果数据分布与 Target 自生成文本存在明显差异，可以进一步尝试使用 Target 生成的推理轨迹进行蒸馏，但应评估生成数据所需时间，不要默认对整个训练集重新生成答案。

六、训练目标与 Loss 设计

本任务的主要目标不是单纯降低 Loss，而是提高严格投机校验下的连续接受长度。

至少实现以下训练目标，并支持通过配置文件调整权重。

6.1 Logits 蒸馏损失

使用完整 Target 模型的概率分布作为 Teacher，训练 Draft 模型逼近 Target 输出分布。

L_KD = T² × KL(P_target || P_draft)

其中：

Target 参数冻结，不参与反向传播。

蒸馏温度 T 可配置。

默认 T=1.0。

KL Loss 使用 FP32 进行必要的数值稳定计算。

正确处理 Padding 和 Response Loss Mask。

使用正确的 Next-Token Shift，保证 Target 和 Draft 的 Logits 在相同 Token 位置上对齐。

6.2 Target Top-1 交叉熵损失

将 Target 的 Top-1 Token 作为硬标签：

y_target = argmax(Target Logits)

L_CE = CrossEntropy(Draft Logits, y_target)

由于实际采用温度为 0 的严格校验，应重点优化 Draft 和 Target 的 Top-1 一致性。

不要只使用数据集原始 Token 作为蒸馏标签。

6.3 Hidden States 对齐损失

对 Adapter 输出与 Target 最后一层 Transformer 输出进行特征对齐：

L_hidden = MSE(Adapter Output, Target Final Hidden States)

也可以尝试：

归一化后的 MSE Loss。

Cosine Similarity Loss。

Smooth L1 Loss。

保证对齐的 Hidden States 均处于 Final Norm 之前，或者均处于 Final Norm 之后，不能混用。

Hidden States Loss 作为辅助训练目标，不应主导整个训练过程。

6.4 面向连续接受长度的位置加权损失

参考 DFlash 的训练方法，在回答序列中随机采样 Anchor Position，构建最大长度为 15 的训练窗口。

对窗口内不同位置设置权重：

w_i = exp(-(i - 1) / gamma)

其中：

i = 1, 2, ..., 15。

gamma 为可配置的衰减系数。

对有效位置进行权重归一化。

投机解码中，前部 Token 被拒绝后，后续草稿 Token 将全部丢弃，因此应提高前部 Token 的训练权重。

支持以下策略：

Uniform Weight。

Exponential Decay Weight。

Prefix Acceptance Probability Weight。

对于自回归模型，需要明确区分 teacher forcing 下的窗口训练与实际自回归草稿生成，不能将前者直接等同于真实投机接受长度。

6.5 连续接受长度代理损失

可以进一步尝试直接优化期望连续接受长度的可微代理目标。

设：

q_i = P_draft(y_target_i)

定义：

Expected_Acceptance =
    q_1
    + q_1 × q_2
    + ...
    + q_1 × q_2 × ... × q_15

L_accept = 1 - Expected_Acceptance / 15

该目标仅作为 teacher forcing 条件下的可微训练代理，不代表严格贪心校验下的真实期望接受长度。

实现时注意梯度稳定性、有效 Token Mask 和累积乘积下溢问题，并通过实际验证结果判断其有效性。

6.6 总体训练损失

支持如下组合：

L_total =
    alpha × L_KD
    + beta × L_CE
    + gamma_hidden × L_hidden
    + delta × L_accept

初始可以尝试：

loss:
  kd_weight: 1.0
  ce_weight: 1.0
  hidden_weight: 0.1
  acceptance_weight: 0.0
  temperature: 1.0
  position_weight_strategy: exponential
  position_decay_gamma: 5.0

先建立稳定的 KD + CE 训练基线，再根据真实接受长度尝试开启 Hidden States Loss 和 Acceptance Loss。

所有 Loss 权重必须可配置，并分别记录各项 Loss，便于后续消融实验。

七、训练加速要求

尽可能缩短训练时间，避免重复计算完整 Target 模型。

7.1 单次 Target Forward

优先使用一次完整 Target Forward 同时获得：

第 15 层输出 Hidden States。

第 36 层输出 Hidden States。

Target Logits 或压缩后的蒸馏监督信息。

使用第 15 层 Hidden States 直接进入 Adapter。

不要在每个训练 Step 中分别执行一次完整 Target Forward 和一次前 15 层 Draft Forward。

确保冻结网络使用 torch.no_grad()，并且不保存不必要的反向传播激活。

7.2 Online 与 Offline Training

至少支持两种训练模式：

Online Training

每个训练 Batch 执行一次 Target Forward，实时获取监督信号并训练 Adapter。

优先使用该模式完成正确性验证及初始训练。

Offline Training

提前提取并缓存：

第 15 层 Hidden States。

Target 最后一层 Hidden States。

Target Top-1 Token。

Target Top-k Logits 或其他可重建蒸馏信息。

Attention Mask。

Loss Mask。

Position IDs。

离线训练阶段只加载必要的特征、Adapter 和冻结的 Final Norm、LM Head，不重复执行原始 36 层 Transformer。

由于 Qwen3 的词表较大，不要默认缓存所有样本的全量 Logits。

如果使用 Top-k 蒸馏，需要正确处理剩余概率质量，并明确其与全量 KL 蒸馏之间的差异。不能将截断后重新归一化的 KL 直接当作完整分布 KL。

根据实际训练集规模、磁盘空间、显存及计算资源，估算 Online 和 Offline Training 的总耗时，并选择更快的方式。

7.3 其他训练优化

根据硬件环境尽可能采用：

BF16 或其他受支持的混合精度。

高效 Attention 实现。

Fused Optimizer。

多卡 DDP 数据并行。

动态 Padding 和 Sequence Packing。

高效 DataLoader 和 Prefetch。

梯度累积。

分块 LM Head 计算及分块蒸馏。

合理的 Batch Size 自动调整。

避免不必要的 Host-Device Synchronization。

异步日志记录。

周期验证与训练解耦。

如果是 NPU 环境，应使用兼容的 torch_npu 和 HCCL 实现，不要强制依赖 CUDA 专属算子。

如果发现某项优化会导致数值错误、训练不稳定或兼容性问题，优先保证训练正确性。

八、投机解码实现与接受长度评估

实现独立的真实投机解码评估模块。

完整流程如下：

当前已确认上下文
        ↓
Draft 自回归生成最多 15 个 Token
        ↓
完整 Target 一次校验草稿序列
        ↓
从第一个草稿 Token 开始逐个比较
        ↓
遇到第一个不匹配 Token 时停止接受
        ↓
提交连续接受的草稿 Token
        ↓
生成校正 Token 或奖励 Token
        ↓
更新或回退 KV Cache
        ↓
进入下一轮投机

严格校验条件：

draft_token_i == argmax(target_logits_i)

必须正确实现：

草稿 Token 与 Target Logits 的位置对齐。

第一个拒绝位置判断。

连续前缀接受。

校正 Token。

全部接受时的奖励 Token。

EOS 停止条件。

KV Cache 提交及回退。

Batch 内不同请求的独立状态管理。

首先完成正确的独立 Draft/Target 校验实现，然后在条件允许时参考 Kangaroo 和 LayerSkip，实现前 15 层 Hidden States 及 KV Cache 共享，减少重复计算。

必须验证严格投机解码与原始 Target 贪心解码生成结果的一致性。

8.1 平均接受长度定义

Average Accepted Length =
    Total Accepted Draft Tokens / Total Speculative Rounds

对于投机长度 15，平均接受长度理论范围为 0～15。

注意：

不包括 Target 奖励 Token。

不包括 Target 校正 Token。

必须统计首个拒绝之前连续接受的草稿 Token。

不能使用单 Token 一致率乘以 15 代替。

因 EOS 或最大生成长度而提前结束的草稿块需要单独记录。

额外统计包含奖励或校正 Token 的每轮平均提交长度，但必须与平均接受长度区分。

8.2 训练平均接受长度

训练过程中需要记录两类接受长度。

Teacher-Forced Acceptance Length

在训练 Batch 中随机采样多个长度为 15 的窗口，比较 Draft 与 Target Top-1 Token，并统计连续匹配前缀长度。

该指标可以高频计算，用于观察训练趋势。

Real Train Acceptance Length

周期性地从训练数据中抽取一组固定或可复现的样本，执行真实的 15 Token 自回归草稿生成及 Target 严格校验，计算实际平均接受长度。

该指标必须作为训练监控页面中的主要训练平均接受长度。

不得将 teacher forcing 指标伪装为真实投机接受长度。

8.3 验证平均接受长度

使用固定的 GSM8K 100 条验证样本，进行真实投机解码。

要求：

固定数据集、Prompt、Chat Template、生成参数。

固定 Thinking Mode 配置。

固定最大生成长度。

温度为 0。

投机长度为 15。

使用严格 Top-1 校验。

不通过放宽校验条件提高接受长度。

每次验证使用相同的统计口径。

训练开始前执行一次未训练基线验证。

训练过程中可以使用较小的固定验证子集进行快速验证，并周期性执行完整 GSM8K 100 条验证。

完整验证指标与快速验证指标必须分别记录，不能混合绘制。

九、训练指标

训练过程中至少记录以下指标。

核心指标

train/loss：训练总 Loss。

train/avg_accepted_length：真实训练平均接受长度。

val/avg_accepted_length：GSM8K 验证平均接受长度。

模型对齐指标

train/kd_loss

train/ce_loss

train/hidden_loss

train/acceptance_loss

train/teacher_forced_accepted_length

train/top1_agreement

train/kl_target_to_draft

val/top1_agreement

val/kl_target_to_draft

投机解码指标

草稿 Token 接受率。

首 Token 接受率。

15 Token 全部接受比例。

每个草稿位置的 Token 匹配率。

每个草稿位置的连续前缀接受率。

首次拒绝位置分布。

接受长度分布直方图。

平均每轮提交 Token 数。

GSM8K 答案准确率。

与原始 Target 贪心解码的一致率。

训练性能指标

当前 Epoch。

当前 Global Step。

已处理样本数。

训练完成百分比。

Training Tokens/s。

Samples/s。

单 Step 耗时。

Target Forward 耗时。

Adapter Forward 耗时。

Backward 耗时。

Optimizer Step 耗时。

Learning Rate。

Gradient Norm。

GPU/NPU 利用率。

显存使用量。

已训练时间。

预计剩余训练时间。

对于所有指标，应注明实际计算方式和更新频率。

十、实时训练监控界面

实现一个可以从外部浏览器实时访问的训练监控 Dashboard。

访问地址：

http://127.0.0.1:8865

服务监听：

host: 0.0.0.0
port: 8865

可以使用 TensorBoard，也可以使用 FastAPI + WebSocket/SSE + ECharts/Plotly 实现独立可视化页面。

优先保证页面稳定、轻量、实时更新，且不影响训练性能。

页面至少包含以下内容。

10.1 训练概览

当前训练状态。

当前训练进度和进度条。

当前 Epoch / Step。

已运行时间。

预计剩余时间。

当前训练配置。

Adapter 类型和参数量。

当前最优验证接受长度。

当前 Checkpoint。

10.2 核心训练曲线

必须在首页显著位置绘制：

Training Average Accepted Length。

Validation Average Accepted Length。

Training Loss。

其中训练和验证平均接受长度支持在同一张图中对比，并显示未训练 Baseline。

接受长度曲线纵坐标范围为 0～15。

另外分别展示：

Teacher-Forced Acceptance Length。

KL Loss。

Top-1 Agreement。

各项子 Loss。

Learning Rate。

First Token Acceptance Rate。

Full Block Acceptance Rate。

10.3 接受长度分析

绘制：

长度 0～15 的接受长度直方图。

不同草稿位置的接受率曲线。

不同草稿位置的连续前缀接受概率曲线。

首次拒绝位置分布。

不同 Checkpoint 的验证结果对比。

10.4 硬件及训练效率

实时显示：

GPU/NPU 显存使用情况。

设备利用率。

训练吞吐量。

Step Time。

Target Forward Time。

Adapter Training Time。

10.5 日志与训练状态

实时显示最近训练日志。

实时显示验证状态。

显示训练异常及报错。

显示 Checkpoint 保存记录。

支持页面刷新后恢复历史曲线。

支持区分不同实验 Run。

Dashboard 应与训练进程解耦，通过 JSONL、TensorBoard Event File、SQLite 等方式读取训练数据。

监控页面只提供必要的只读监控能力，不允许未经授权执行服务器命令或访问任意文件。不要将数据集内容、模型权重或敏感环境变量暴露在页面中。

如果端口 8865 已被占用，先检查占用情况，不要直接杀死其他进程。

启动后检查本地端口是否可访问，并尽可能确认外部访问所需的网络配置。

十一、实验设计

至少完成以下实验。

Experiment 0：无 Adapter 基线

Qwen3-8B 前 15 层
    + 原始 Final Norm
    + 原始 LM Head

记录：

平均接受长度。

Top-1 一致率。

KL Loss。

首 Token 接受率。

Full Block Acceptance Rate。

Experiment 1：MLP Adapter

训练轻量级残差 MLP Adapter，使用 KD + CE Loss。

作为主要初始训练实验。

Experiment 2：位置加权训练

在 Experiment 1 基础上使用面向连续接受长度的位置加权 Loss。

对比真实平均接受长度是否提升。

Experiment 3：Acceptance-Oriented Training

尝试增加连续接受长度代理 Loss，必要时结合少量真实自回归草稿轨迹进行训练，缓解 teacher forcing 与实际推理之间的差异。

Experiment 4：更强的 Adapter

如果 MLP Adapter 表现不足，再尝试：

Attention Adapter。

1 层 Transformer Adapter。

2 层 Transformer Adapter。

对比不同结构的：

可训练参数量。

训练耗时。

平均接受长度。

草稿生成耗时。

实际投机解码吞吐量。

不要一开始同时开展大量完整训练实验。优先使用小规模数据及短时间训练筛选有效方案，再将计算资源集中到表现最好的配置上。

十二、训练配置及 Checkpoint

使用统一 YAML 配置文件，至少支持以下配置：

model:
  target_model_path: /data/share/Qwen3-8B
  exit_layer: 15
  freeze_target: true

adapter:
  type: mlp
  bottleneck_dim: 1024
  num_layers: 1
  residual: true

data:
  train_path: /data/share/train-00000-of-00001.parquet
  eval_dataset: gsm8k
  eval_split: test
  eval_samples: 100
  max_seq_length: 1024
  seed: 42

speculative:
  num_speculative_tokens: 15
  temperature: 0.0
  verification: strict

training:
  mode: auto
  dtype: bfloat16
  learning_rate: 0.0001
  epochs: 3
  batch_size: auto
  gradient_accumulation_steps: auto
  warmup_ratio: 0.03
  gradient_clip: 1.0
  logging_steps: 10
  train_rollout_eval_steps: 200
  quick_eval_steps: 200
  full_eval_steps: 1000
  save_steps: 500

loss:
  kd_weight: 1.0
  ce_weight: 1.0
  hidden_weight: 0.1
  acceptance_weight: 0.0
  temperature: 1.0
  position_weight_strategy: exponential
  position_decay_gamma: 5.0

dashboard:
  host: 0.0.0.0
  port: 8865

以上为初始建议配置，根据实际硬件、训练速度及显存占用自行调整。

Checkpoint 要求：

仅保存 Adapter 权重及必要训练状态，不重复保存完整 Qwen3-8B 权重。

支持 safetensors。

支持断点续训。

保存 Optimizer、Scheduler、随机数及 Global Step 状态。

支持自动保存最优 Checkpoint。

最优 Checkpoint 以完整 GSM8K 验证集上的真实平均接受长度为主要选择依据，而不是单纯依据训练 Loss。

保存训练配置和实验结果。

十三、工程目录结构

建议采用以下目录结构，可根据实际实现调整：

Qwen3-8B/
├── configs/
│   ├── adapter_mlp.yaml
│   ├── adapter_attention.yaml
│   └── adapter_transformer.yaml
├── adapters/
│   ├── mlp_adapter.py
│   ├── attention_adapter.py
│   └── transformer_adapter.py
├── models/
│   ├── target_model.py
│   └── draft_model.py
├── data/
│   ├── preprocess.py
│   ├── dataset.py
│   └── feature_cache.py
├── training/
│   ├── trainer.py
│   ├── losses.py
│   └── metrics.py
├── evaluation/
│   ├── speculative_decode.py
│   ├── evaluate_gsm8k.py
│   └── benchmark.py
├── dashboard/
├── scripts/
│   ├── prepare_data.sh
│   ├── train.sh
│   ├── evaluate.sh
│   ├── start_dashboard.sh
│   └── start_all.sh
├── tests/
├── checkpoints/
├── logs/
├── results/
├── train.py
├── requirements.txt
└── README.md

提供一键启动脚本：

bash scripts/start_all.sh

能够启动训练和 Dashboard，并将日志及进程信息保存到对应目录。

十四、正确性测试

正式训练前，必须完成以下测试。

完整 36 层实现与原始 Qwen3-8B 输出一致性测试。

第 15 层 Hidden States 提取正确性测试。

Adapter 输入、输出 Shape 测试。

Adapter 梯度及参数更新测试。

原始 Target 参数冻结测试。

Target 和 Draft Logits 位置对齐测试。

Online 与 Offline Training 数据一致性测试。

Loss Mask 正确性测试。

接受长度统计正确性测试。

KV Cache 提交与回退测试。

严格投机解码与 Target 原始贪心解码一致性测试。

Checkpoint 保存及恢复测试。

Dashboard 实时数据更新测试。

使用少量数据完成 Smoke Test，确保 Loss 正常、无 NaN、梯度正常、Adapter 参数确实更新后，再开始正式训练。

十五、实际执行要求

按照以下顺序开展任务：

检查服务器环境、硬件资源、模型文件及训练数据。

调研参考项目，确定最合适的训练框架。

实现减层模型及 Adapter。

实现真实投机解码和接受长度评估。

实现蒸馏 Loss 及位置加权训练。

实现实时训练监控 Dashboard。

完成正确性测试和小规模 Smoke Test。

获取未训练 Adapter 的基线接受长度。

根据硬件资源优化 Batch Size 和训练模式。

启动正式训练。

根据训练表现进行必要的参数调整。

保存训练日志、模型 Checkpoint 及验证结果。

请不要仅停留在代码编写阶段。代码完成后实际运行，解决遇到的依赖、显存、算子及数据格式问题。

优先完成一个正确、高效、能够真实提升平均接受长度的最小可用版本，再逐步增加复杂训练目标和 Adapter 架构。

不要为了追求更高的接受长度而修改 Target 模型、减少实际投机长度、放宽校验条件或改变接受长度统计口径。

最终提供：

完整可运行的训练代码。

实际采用的训练框架及优化方案。

训练启动命令。

验证启动命令。

Dashboard 访问地址。

Adapter 参数量。

基线接受长度。

训练及验证接受长度。

训练吞吐量和实际训练耗时。

当前训练状态。

最优 Adapter Checkpoint 路径。

完整 README。

对于尚未完成的实验和指标，应明确标记实际状态，不得编造实验结果。

任务优先级：真实平均接受长度提升 > 草稿模型推理效率 > 训练效率 > 工程复杂度控制。

## 补充要求：共享全量 KV Cache 和浅层计算复用

本方案不是构建一个独立的 15 层草稿模型，而是基于 Qwen3-8B 实现共享浅层计算的自投机解码。

具体要求：

1. Draft 与 Target 共享原始 Qwen3-8B 前 15 层 Transformer、Embedding 及对应的 KV Cache，不重复加载浅层模型权重。

2. 前 15 层使用全量历史 Token 的 KV Cache，不进行 KV Cache 压缩、上下文裁剪、滑动窗口或稀疏化处理。

3. Draft 自回归生成 15 个草稿 Token 时，保存每个已计算位置的第 15 层原始 Hidden States，并更新共享的浅层 KV Cache。

4. Target 校验阶段直接复用第 15 层 Hidden States，仅执行后 21 层 Transformer 以及原始 Final Norm 和 LM Head，避免重复执行前 15 层。

5. 注意 Adapter 输出不能作为 Target 后 21 层的输入，Target 必须使用未经 Adapter 修改的原始浅层 Hidden States。

6. 正确管理浅层和深层 KV Cache 的逻辑长度，允许草稿生成阶段浅层 KV Cache 暂时领先于深层 KV Cache。

7. Target 校验结束后，根据连续接受长度同步提交或回退浅层和深层 KV Cache，正确处理校正 Token、奖励 Token、EOS、最后一个草稿 Token 的 Hidden States 补算以及 Logits 位置对齐。

8. 如果 Adapter 包含 Attention，则单独维护其 KV Cache，并同步执行提交和回退；如果使用 MLP Adapter，则不需要额外 KV Cache。

9. 训练阶段继续采用单次完整 Target Forward 提取第 15 层及最终层 Hidden States 的方式，仅训练 Adapter，避免重复计算。

10. 必须验证共享浅层计算后的 Target Logits 与完整 36 层 Target Forward 的数值一致性，以及严格投机解码与原始 Target 贪心解码的生成一致性。

11. 分别测试独立减层模型校验和共享浅层模型校验的性能，记录平均接受长度、Draft 耗时、Target 校验耗时、KV Cache 占用、端到端吞吐量及加速比。

优先参考 Kangaroo、LayerSkip 等自投机解码方案中的浅层计算复用和 KV Cache 管理方式，将浅层共享作为本方案的核心架构，而不是后续可选优化。

## 实现与运行

### 当前训练

当前生产 Run 为 `transformer-qwen3-vllm-native-10ep`，使用 `configs/transformer_vllm_native.yaml`。两张 RTX 3090 以 DDP 运行在线蒸馏，每卡微批次 2，累积 4 次梯度，每次参数更新处理 16 条样本。冻结 Target 使用 FP16，Adapter 的矩阵计算使用 BF16，参数和优化器状态采用 FP32。每轮覆盖完整清洗后的 200,035 条样本，共 12,503 步。训练从头开始，计划 10 个 epoch，共 125,030 步。第 2 个 epoch 起按题目加回答的总长度分桶，减少 Padding。 [训练配置](configs/transformer_vllm_native.yaml)

训练回答由冻结的 Qwen3-8B 贪心生成，每卡最多 32 个并发请求并启用 CUDA Graph 和前缀缓存。回答最多 2,048 Token，题目与回答合计最多 4,096 Token。首轮交替生成与蒸馏，解码引擎在蒸馏期间把权重移至 CPU，下一段唤醒。生成 Token 存入 `data/generated-answers/transformer-qwen3-vllm-native-10ep.sqlite3`。第一段准备 64 条回答并训练 4 步，此后每段最多训练 256 步。最终一段生成后持续蒸馏。面板显示训练输入 Token/s、生成输出 Token/s 和引擎启动或唤醒用时。

项目使用 `vllm-src` 中固定在 commit `98dff2a81` 的 vLLM 0.29.0 源码和同版本 CUDA 12.9 预编译内核，安装在 `.vllm-env`。蒸馏通过 vLLM Qwen3 层和 FlashAttention 2 的变长批次，一次提取第 15 层与最后一层隐藏状态。KL、Top-1 交叉熵、隐藏状态对齐和接受长度代理的权重均为 1，Adapter 反向传播使用 PyTorch DDP。正式投机验证用 vLLM 的 CUDA Graph 与完整分页 KV，草稿运行前 15 层，Target 校验复用原始浅层隐藏状态并运行后 21 层。贪心基准由 vLLM 生成一次，快速验证、完整验证和各自的 Step 0 共用逐 Token 对照。

Adapter 使用两个带残差的轻量 Transformer Block，每块有因果 Attention 和 Bottleneck MLP。Bottleneck 维度为 2,048，Attention 有 8 个头。可训练参数为 100,679,680。配置会在启动时校验 101,000,000 的参数上限。按上下文 4,096 Token 估算，Adapter 每个解码 Token 的矩阵投影和 Attention 约需 268.4 MFLOPs。

### 启动、续训与验证

在项目根目录运行以下命令。

```bash
bash scripts/start_vllm.sh
CUDA_VISIBLE_DEVICES=0 .vllm-env/bin/python -m qwen_adapter.verify_vllm_native \
  --output results/vllm-native-bench/shared-8b.json
OMP_NUM_THREADS=2 .vllm-env/bin/python -m unittest discover -s tests -v
```

再次运行启动命令会从该 Run 最近的 Checkpoint 续训。后台日志为 `logs/transformer-qwen3-vllm-native-10ep.train.log`，结构化监控记录为 `logs/transformer-qwen3-vllm-native-10ep/events.jsonl`。Checkpoint 在生成阶段切换前以及每 250 步保存，包含 Adapter 参数、优化器、调度器和随机数状态。保留最新三个 Checkpoint 和完整 GSM8K 评估中效果最好的 Checkpoint。

### 数据与环境

- 原始权重加载自 `/data/share/Qwen3-8B`，模型为原始 36 层 Qwen3-8B。
- Orca Math 实际位于 `/data/share/orca-math-word-problems-200k/data/train-00000-of-00001.parquet`。该文件有 200,035 行和 `question`、`answer` 两列。回答字段提供推导和答案。
- Qwen3 Chat Template 和原始 Tokenizer 生成分词缓存。训练以 4,096 Token 为上限，本轮从源文件保留 200,035 条题目。原始分词长度中位数为 346，P95 为 673。训练集与固定抽取的验证问题做了 Unicode、标点和空白归一化后的精确重复检查，发现 0 条重合。
- 固定的 100 条 GSM8K test 问题保存于 `data/gsm8k-test-100-seed42.json`。正式投机验证和贪心一致性对照每题最多生成 128 个新 Token，使用温度 0 和严格 Top-1。面板分别显示 Draft 和完整 Target 单独贪心生成的答题准确率，每题最多生成 2,048 个新 Token。冻结 Target 的独立输出由 vLLM 缓存，供相同样本的后续评估复用。
- 本机环境为 Python 3.11.15、PyTorch 2.13.0+cu129、Transformers 5.19.0、PyArrow 26.0.1 和 safetensors 0.8.0。驱动版本 575.57.08。这里使用 PyTorch 的 CUDA 12.9 运行时和 SDPA。GPU 0、1 是两张 RTX 3090。可用 `CUDA_VISIBLE_DEVICES` 显式选择设备。
- 当前 `.venv` 指向本机已有的 Python 环境。新环境可以用 Python 3.11 创建虚拟环境，安装与驱动匹配的 CUDA 版 PyTorch，再安装 `requirements.txt`。

### 训练和共享解码

在线训练仅做一次冻结 Target Transformer 前向，提取第 15 层和第 36 层在 Final Norm 前的输出。Adapter 用采样窗口内的回答位置做全词表 FP32 KL 和 Target Top-1 CE，对窗口位置使用指数衰减权重。Response 掩码将最后一个提示位置的预测对齐到第一个回答 Token。隐藏状态损失和连续接受代理均可配置。连续接受代理使用对数概率累积，并以固定 15 槽位归一化。

默认解码将浅层和深层按原始层号维护在同一份完整 Target KV Cache。Draft 自回归时保存 Adapter 前的原始浅层状态，补算最后一个草稿 Token 后交给后 21 层一次校验。两段 Cache 按提交的连续前缀同步回退，已确认历史保留完整。Transformer Adapter 的 Attention 使用自己的 KV Cache，并同步执行提交和回退。用于测量对照的独立验证路径共享冻结权重，分别维护 Draft 和 Target 缓存。当前 FP16 下记录整序列贪心一致率，校验始终按严格 Top-1。可用 `--sharded` 分别把 FP32 浅层和深层放在两张卡上复核数值。 [Kangaroo](https://github.com/Equationliu/Kangaroo) · [LayerSkip](https://github.com/facebookresearch/LayerSkip)

离线缓存工具保留浅层和最终原始特征、Attention Mask、Loss Mask、位置及 Top-k 加尾部概率。离线 KL 比较这些概率桶，表示合并类别后的 KL。全量特征缓存预计需要约 1.23 TB，因此当前运行采用在线模式。设计参考 DeepSpec 和 Speculators 的教师监督与特征缓存，以及 DFlash 的 Anchor 和位置加权。 [DeepSpec](https://github.com/deepseek-ai/DeepSpec) · [Speculators](https://github.com/vllm-project/speculators) · [DFlash](https://github.com/z-lab/dflash)

### Dashboard

在 `http://127.0.0.1:8865` 查看。页面每 3 秒增量加载新训练和评估记录，默认跟随最新 Run。鼠标悬停在图表上会吸附到最近数据点，显示对应 Step 或草稿位置和各曲线的数值。接受长度和 Teacher-forced 曲线按数据显示范围自动缩放。恢复或刷新页面仍可读取完整历史。

| 指标 | 计算和更新 |
| --- | --- |
| 总 Loss、KD、CE、Hidden、Acceptance、Teacher-forced 接受长度 | 每 10 步汇总。Teacher-forced 指标按真实回答前缀处的 Top-1 比较，取首个不匹配前的连续匹配 |
| 真实训练接受长度 | 每 1,000 步对固定 12 个训练提示做真实自回归草稿生成和严格校验 |
| GSM8K 快速和完整接受长度 | 每 1,000 步快速验证固定 20 条，每 10,000 步完整验证固定 100 条，末步另做验证。训练集评估、快速验证和完整验证均补测初始 Adapter 的 Step 0 数据 |
| 接受长度与提交长度 | 分别统计每轮连续接受的草稿 Token、该轮总提交 Token。后者包括奖励和校正 |
| 首 Token 与整块接受率 | 首 Token 以轮数为分母。整块接受率以实际提议满 15 Token 的轮数为分母 |
| 吞吐、GPU 与耗时 | 非 Padding 输入 Token 的两卡合计吞吐。每 10 步更新 CUDA Event 计时及 nvidia-smi 样本 |
| 验证 KL、Top-1、准确率 | KL 限制在拥有相同前缀的比较位置。Top-1 比较对应草稿位置。准确率根据生成预算内提取的最终数字计算 |

### 推理吞吐对照

在一张空闲的 RTX 3090 上运行以下命令。默认以同样的 12 条 GSM8K 提示测 Qwen3-8B FP16 贪心生成，最多并发 8 条，每条最多生成 2,048 Token，计时排除加载和预热。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_HOME=/usr/local/cuda-12.9
export PATH="$CUDA_HOME/bin:$PATH"
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=2
for mode in hf vllm-eager vllm-graph; do
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python -m qwen_adapter.inference_bench \
    --mode "$mode" --attention-backend TRITON_ATTN --kv-cache-mib 3584 \
    --output "results/inference-8b/$mode.json"
done
```

同一张 RTX 3090、32 并发、64 道 GSM8K 题、每题最多 384 Token 的测试中，普通 vLLM + CUDA Graph 为 902.5 输出 Token/s，Qwen3-8B DFlash 每轮 7 个提案为 322.2 输出 Token/s。训练回答使用普通 vLLM + CUDA Graph。两组实测位于 `results/vllm-native-bench/`。 [vLLM CUDA Graph 文档](https://docs.vllm.ai/en/latest/design/cuda_graphs/) · [vLLM DFlash 文档](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash/)

