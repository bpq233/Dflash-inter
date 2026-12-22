# Dflash-inter

基于 Qwen3-8B 的浅层特征复用与多轮投机解码。项目包含 DFlash 草稿训练、两层 Adapter、分层校验、缓存回退、评测脚本和训练看板。

[技术报告](docs/technical-report.md) · [PDF](docs/technical-report.pdf) · [独立 HTML](docs/technical-report.html) · [工作交接](docs/handover.md) · [早期任务与实验说明](docs/original-project.md)

## 计算流程

1. Qwen3-8B 对提示执行一次完整前向，建立逐层 KV 缓存。DFlash 使用第 2、5、8、11、15 层的特征，配置文件的零基层号为 `[1, 4, 7, 10, 14]`。
2. 每组最多执行 N 个小轮。DFlash 以一个种子并行提出 15 个候选，Qwen3 前 15 层处理实际候选，Adapter 筛选连续前缀。下一轮据此更新浅层特征和种子。
3. 后 21 层一次性读取整组原始第 15 层状态，由目标模型确认连续前缀，同步提交或回退缓存。直接校验基线跳过 Adapter 筛选。

## 代码入口

| 用途 | 文件 |
|---|---|
| 训练配置与入口 | [dflash_front15_vllm.yaml](configs/dflash_front15_vllm.yaml)、[train_dflash.py](scripts/train_dflash.py) |
| 投机解码与评测 | [cascade.py](qwen_adapter/cascade.py)、[benchmark_cascade.py](scripts/benchmark_cascade.py) |
| Adapter 训练 | [train.py](train.py)、[model.py](qwen_adapter/model.py) |
| 监控与测试 | [dashboard](dashboard/)、[tests](tests/) |

## 还原 vLLM 源码

分层计算依赖本项目的 vLLM 修改。在仓库根目录执行以下命令，检出与本项目匹配的上游版本并应用补丁。

```bash
git clone https://github.com/vllm-project/vllm.git vllm-src
git -C vllm-src checkout --detach 98dff2a81d747d1dba01a47f939f48c3526d4206
git -C vllm-src apply --check ../patches/vllm-qwen3.patch
git -C vllm-src apply ../patches/vllm-qwen3.patch
```

[补丁](patches/vllm-qwen3.patch) 包含对 `qwen3.py` 的修改以及 `qwen3_split.py`、`qwen3_split_decode.py` 两个新增模块。上游许可见 [vLLM LICENSE](patches/vllm-LICENSE)。运行时应加载这份已修改的源码，具体依赖与环境见[工作交接文档](docs/handover.md)。`requirements.txt` 仅覆盖部分依赖。

## 模型与数据

仓库未附带权重、训练语料、回答缓存、运行日志和虚拟环境。请按实际存储位置配置 Qwen3-8B、DFlash、Adapter、训练与评测数据。训练入口还校验回答缓存与提示来源的一致性，并要求两张 RTX 3090。交接文档中的绝对路径为原环境布局示例。

[汇总数据](docs/evidence/)保留已有评测的统计量。Step 300,042 的 GSM8K 100 题长测采用单轮直接严格校验。两轮、三轮筛选对照来自 Step 76,400。两组数据对应不同权重。
