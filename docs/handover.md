# Qwen3-8B 投机解码项目工作交接

**工程交接　·　接手顺序、归档索引、运行与排障**<br>
示例目录 `/opt/Dflash-inter`　/　主任务 `dflash-front15-qwen3-vllm`

## 01　先确认接手的是哪个版本

**当前主任务已经完成 6 个 epoch，最终步为 300,042。** 接手只读查看不需要启动训练或验证。若要了解模型内部如何计算，先读同目录《技术报告》的第二章。本文件中的命令以项目根目录为起点，涉及推理和训练的命令仅供后续使用。

### 模型与断点

| 用途 | 本机目录或文件 | 选择依据 |
|---|---|---|
| 最终 8B 验证器 | `/data/share/Qwen3-8B` | 原始 Qwen3、词表、生成配置 |
| 交付 DFlash | `checkpoints/dflash-front15-qwen3-vllm/step-300042` | 有 100 题长测，平均接受 5.719 |
| 短测最佳 | 同一任务下 `step-250000` | 128 Token 验证平均接受 5.036 |
| 最近保留 | `step-300000` 与 `step-300042` | 每隔 1,000 步保存，结束再保存一次 |
| 初始状态 | `step-000000` | 已更换取层配置，不能代替默认版对照 |
| 默认 DFlash | `models/zlab_qwen3_8b_dflash_b16` | 与 `/data/share/zlab_qwen3_8b_dflash_b16` 的模型权重摘要相同 |
| 两层 Adapter | `checkpoints/transformer-2layer-100m-4loss-qwen3-vllm/step-250060` | 分组筛选使用，评测入口也会读取此目录 |

DFlash 断点根目录是指向 `/mnt/data_sda1/project/qwen3-8b/dflash-front15-qwen3-vllm` 的符号链接。迁移时需要复制实际目录。旧 Step 76,400 的分组结果还在，断点已清理。要核对历史数字可以直接读结果，无法仅凭保留权重原样重放该断点。

### 首次接手的只读检查

```bash
cd /opt/Dflash-inter
run=dflash-front15-qwen3-vllm
root="checkpoints/$run"
readlink -f "$root"
cat "$root/latest.json" "$root/best.json"
tail -n 2 "logs/$run/events.jsonl"
```

原训练环境中 `latest.json` 指向 300042，`best.json` 指向 250000，末尾状态为 `completed`。早期 Adapter 的要求及启动方式见 `docs/original-project.md`。仓库只提供汇总记录，以下断点和原始日志路径适用于已恢复训练数据的环境。

<!-- page -->

## 02　环境和代码入口

### 本机可用环境的组成

使用项目内 `.vllm-env/bin/python`。快照环境为 Ubuntu 20.04、Python 3.11.15、CUDA 12.9、驱动 575.57.08、PyTorch 2.13.0+cu129、Triton 3.7.1、Transformers 5.19、PyArrow 26 和 Safetensors 0.8。训练程序要求物理 GPU 0、1 都是 RTX 3090。评测通过独立进程按题分片，每进程只看到一张卡。

vLLM 是 `0.29.0+precompiled` 的本地可编辑安装，源码目录 `vllm-src` 对应提交 `98dff2a81d747d1dba01a47f939f48c3526d4206`。分层接口依赖本机额外改动。迁移时保留 `vllm-src/vllm/model_executor/models/` 下的三个文件。

| 文件 | 迁移要点 |
|---|---|
| `qwen3.py` | 已修改，包含 `project_qkv` 等本地接口。 |
| `qwen3_split.py` | 本地新增，提供 `Qwen3Split` 和分层、分页计算。 |
| `qwen3_split_decode.py` | 本地新增，保留配套的分层解码实现。 |

仓库内 `patches/vllm-qwen3.patch` 包含全部三处改动，按 README 中的步骤即可还原。原虚拟环境的 `shared-dependencies.pth` 还引用共享依赖和本机路径，`.venv` 有外部链接。迁机后需核对这些路径、预编译扩展与 CUDA 版本。项目的通用 requirements 文件不足以恢复全部本机改动。

### 从功能定位源文件

| 需要查什么 | 入口和调用关系 |
|---|---|
| 最终评测参数、分片和合并 | `scripts/benchmark_cascade.py` 的 `run`、`summarize`、`merge` |
| 读草稿权重和生成 | `qwen_adapter/cascade.py` 的 `DFlash.context`、`propose`、`generate` |
| 位置与回退 | 同文件的 `_shallow`、`_stage`、`_deep`、`decide`、`Decision.advance` |
| 轻量打分和临时改写 | 同文件的 `_screen`、`tentative_choices`、`screen_step`、`_preview` |
| 历史动态路由 | `qwen_adapter/via_sd.py`，与整组严格复核分开 |
| 数据读取、断点、定期验证 | `scripts/train_dflash.py` 与 `qwen_adapter/dflash_eval.py` |
| 锚点、流水线和算子选择 | `qwen_adapter/` 下 `dflash_training.py`、`dflash_pipeline.py`、`dflash_tuning.py` |
| 早期 Adapter | `qwen_adapter/model.py`、`loss.py`、`vllm_training.py` |

> **配置优先级**　先读 `configs/dflash_front15_vllm.yaml` 及其继承项，再看 `logs/dflash-front15-qwen3-vllm/config.json` 的展开值。最后检查具体断点的 `config.json` 中实际使用的 `dflash_config.target_layer_ids`。

<!-- page -->

## 03　从已有记录核对结论

### 不占用 GPU 的查阅顺序

```bash
cd /opt/Dflash-inter
run=dflash-front15-qwen3-vllm
res="results/$run"
long="$res/gsm8k100-step300042-strict-2048"
cat "$long/report.json"
head -n 4 "$long/questions.csv"
```

`report.json` 包含三个来源。`settings` 描述最新一次直接校验，`results` 下的 `step-076400`、`default`、`step-300042` 各自指向对应权重。`questions.csv` 每个来源 100 行。按 `model` 和 `index` 联合定位问题，比较 `answer`、`gold`、`eos` 和 `correct`。要找首个不同 Token，再打开对应的分片文件。

| 要找的证据 | 相对项目根目录的路径，变量沿用上方定义 |
|---|---|
| 最终长测逐题输出及轮次 | `$long/shard-0.json`、`$long/shard-1.json` 的 `rows[].runs.direct` |
| 数字答案解析和汇总规则 | `$long/report.py`、`scripts/summarize_grouped.py` 的 `final_number` |
| 最终训练集/快速/全量短测 | `$res/train-300042.json`、`quick-300042.json`、`val-300042.json` |
| 短测最佳成绩 | `$res/val-250000.json` 和对应 `best.json` |
| 旧断点分组比较 | `results/via-sd-076400-gsm8k100/` 下各组的 `comparison.json` |
| 默认版历史长测 | 同一历史目录下 `default/direct/` |
| 优化选择及训练对照 | `$res/tuning/kernels/` 下 `selection.json`、`comparison-005188.json`、`training.json` |
| 早期浅层复用数值比较 | `results/vllm-native-bench/shared-8b.json` |

### 三个常见误读

1. **长测与短测。** `val-300042.json` 是 128 Token 上限的固定 100 题。2,048 Token 长测看 `report.json`。两个文件期望读到的平均接受长度分别为 4.917 和 5.719。
2. **答案与整段输出。** 长测使用最终数字解析函数，还要求 EOS 结束。不同历史解析器可能选到末尾的其他数字。答对 96 题并不保证任意两种解码的 Token 完全相同。
3. **调用与轮次。** `rounds` 表示生成阶段的深层校验次数，不含预填充。`draft_rounds` 是实际执行的草稿小轮数，分组模式每个小轮都有一次轻量筛选。直接校验没有 Adapter 筛选调用。

`report.py` 固定了旧目录和断点，还会回写归档表格。新结果应使用独立输出目录，复用其统计逻辑前先更新路径、核对样本顺序和模型标识，保留原始报告。

<!-- page -->

## 04　后续复测操作单

以下是将来需要复测时的命令模板。本次文档整理未执行这些命令。基线为两张 3090 分题处理，单进程单卡。先确认两张卡可用，并使用 Bash 在同一会话设置路径。

```bash
cd /opt/Dflash-inter
py=.vllm-env/bin/python
run=dflash-front15-qwen3-vllm
draft="checkpoints/$run/step-300042"
adapter=checkpoints/transformer-2layer-100m-4loss-qwen3-vllm/step-250060
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_HOME=/usr/local/cuda-12.9
export VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
nvidia-smi -i 0,1
```

### 用新目录复现直接严格校验

```bash
(
  set -eu
  out=$(mktemp -d "results/$run/direct-300042-XXXXXXXX")
  printf 'Output %s\n' "$out"
  args=(--checkpoint "$adapter" --draft "$draft" --out "$out"
        --mode direct --group-rounds 1 --max-new-tokens 2048
        --samples 100 --shards 2)
  CUDA_VISIBLE_DEVICES=0 "$py" -m scripts.benchmark_cascade \
    "${args[@]}" --shard 0 >"$out/0.log" 2>&1 &
  pid0=$!
  CUDA_VISIBLE_DEVICES=1 "$py" -m scripts.benchmark_cascade \
    "${args[@]}" --shard 1 >"$out/1.log" 2>&1 &
  pid1=$!
  rc=0
  wait "$pid0" || rc=1
  wait "$pid1" || rc=1
  if [ "$rc" -eq 0 ]; then
    "$py" -m scripts.benchmark_cascade --out "$out" --shards 2 --merge
  else
    printf 'Check %s/0.log and 1.log\n' "$out" >&2
    exit 1
  fi
)
```

直接模式仍读取 Adapter 配置和权重，`--checkpoint` 指 Adapter，`--draft` 才指 DFlash。必须显式指定这两个参数以及 `--mode direct`。脚本默认用原版 DFlash、三轮分组、20 题和 128 Token。严格模式不传 `--target-threshold`。

合并后查看 `summary.json` 的 `overall.direct.mean_per_round.accepted`、`tokens_per_second`、`kv_bytes` 及 `stage_ms_per_round`。分片应覆盖 100 个唯一题目，配置相同。此文件汇总时延和轮次，答案准确率还需按第 3 节的数字规则统计。

<!-- page -->

## 05　切换路径与定位推理问题

### 在相同条件下改一个变量

保留第 4 节的样本、生成上限、批量与分片设置。每次创建新的输出目录，并在两张卡上使用相同参数。下表给出替换项。

| 目的 | 参数调整及注意事项 |
|---|---|
| 对照默认 DFlash | 替换 `--draft models/zlab_qwen3_8b_dflash_b16`，保持单轮直接模式。 |
| 三轮轻量筛选后严格校验 | 替换为 `--mode grouped --group-rounds 3 --screen-threshold 0.7`，省略最终阈值。 |
| 研究有损校验 | 在分组参数上加 `--target-threshold 0.1`。单独标注结果，保留逐题输出。 |
| 同题逐 Token 比较 | 用 `--mode all --group-rounds 3 --screen-threshold 0.7`，保持严格校验。`direct_vs_greedy` 等字段有首个分歧位置。 |
| 定位图捕获问题 | 加 `--eager` 关闭 CUDA Graph。`grouped` 或 `all` 的图模式还会用分片首题短序列做预检查。 |

原版 DFlash 的第 17、25、33 层特征在组内临时前缀上尚未产生。`_preview` 分别用原始浅层、Adapter、Adapter 状态暂代，深层校验后改写为真实特征。这里使用零基层号。项目版五处特征均在前 15 层，`provisional_taps` 应为空。两者做多轮对照时必须记录这个差别。

### 排查顺序

1. **先锁定输入。** 比较 `index`、实际输入 ID、聊天模板、思考开关、EOS 列表与生成预算。容量按最长提示加最大生成数再加 16 个工作位置计算。超出配置上限时，先查提示模板和参数。
2. **再锁定首个分歧。** 从分片的 `tokens` 找到两条路径的最长共同前缀。对照该轮种子、`proposed`、`passed`、`accepted`、`reason` 和 `deep`。只有同一前缀下的 logits 才可比。
3. **检查状态传递。** `_stage` 中必须保存原始 h₁₅，当前输入的输出预测下一位置。拒绝后只把旧种子和已接受前缀计入 KV。衔接 Token 要再次接受深层验证，不能直接输出。
4. **检查数值。** 先确认分页地址、位置编号、掩码和逻辑长度，再比较相同前缀下前两名 logits 间隔及图模式与普通执行的差异。不要未经核对就把分歧归于 FP16。
5. **检查性能。** 记录每组草稿调用、浅层耗时、Adapter 和同步、深层耗时、预填充时间及显存。`kv_bytes` 只反映当前实现统计的缓存，不能当作进程总显存。比较加速比时使用同批题目的纯贪心吞吐作为分母。

> 旧脚本 `scripts/run_grouped_dflash.sh` 固定引用已清理的 Step 76,400。要跑现有权重，从第 4 节的显式参数入口进入。

<!-- page -->

## 06　训练维护与交接清单

### 先核对数据和存储

`data/train-tokens-2ee10270296e.parquet` 存提示词，`data/generated-answers/transformer-qwen3-vllm-native-10ep.sqlite3` 存冻结的 8B 回答。旧任务名仍在文件路径中，这个数据库是当前 DFlash 的依赖。`corpus()` 只读打开它，并核对来源绝对路径、纳秒级修改时间、模型路径、样本数、温度、后端和种子。迁移时保留文件时间和目录映射，校验失败先核实来源。

```bash
cd /opt/Dflash-inter
df -h . /mnt/data_sda1
sha256sum -c docs/evidence/artifacts.sha256
```

摘要清单覆盖关键模型文件与数据缓存，不含全部 8B 分片和优化器状态。每个常规 DFlash 断点含约 2 GB 的 BF16 权重、配置，以及约 12 GB 的 `training.pt`。后者包含 FP32 模型与优化器、步数、历史最佳值和配置。保存先写临时目录再改名，随后更新指针并清理。要为下一份临时断点预留空间，保留初始、最近两份和最佳断点。

### 中断恢复和另开任务

- **已完成的主任务**　学习率已退火到接近零。`check_resume_config` 要求配置相同，仅兼容历史 512 改 64 锚点的特例。改变 epoch 数会触发配置不匹配。新阶段需要先定义权重初始化和学习率计划。
- **同配置意外中断**　仅在最新状态未完成、已核实没有训练进程、断点包含 `training.pt` 时，才对固定任务使用 `bash scripts/start_dflash.sh --resume checkpoints/任务名/step-实际步数`。脚本带文件锁、显卡占用检查和后台日志。固定任务名为 `dflash-front15-qwen3-vllm`。
- **从默认权重另起任务**　直接调用训练入口可指定新名称。先确认两张卡空闲。下例创建新的大盘目录并在前台运行，包含算子选择，直接以 64 锚点起步。它不会自动从 Step 300,042 读取权重。

```bash
(
  set -eu
  cd /opt/Dflash-inter
  new="dflash-front15-$(date +%Y%m%d-%H%M%S)"
  dest="/mnt/data_sda1/project/qwen3-8b/$new"
  mkdir "$dest" "logs/$new"
  ln -sT "$dest" "checkpoints/$new"
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1
  export CUDA_HOME=/usr/local/cuda-12.9 VLLM_NO_USAGE_STATS=1
  export OMP_NUM_THREADS=4 PYTORCH_ALLOC_CONF=expandable_segments:True
  .vllm-env/bin/python -u -m scripts.train_dflash --run "$new" \
    --config configs/dflash_front15_vllm.yaml --tune
)
```

<!-- page -->

## 07　运行监控与移交验收

### 看板和日志

本机看板示例地址为 `http://127.0.0.1:8865/?run=dflash-front15-qwen3-vllm`。若看板不可达，先检查服务和 `/api/runs`，再核对事件文件。确认服务未启动后可用 `bash scripts/start_dashboard.sh`。训练状态以进程、最新事件和已落盘断点共同判断。

| 症状 | 先看什么 | 处理方向 |
|---|---|---|
| 面板停在读取数据 | 接口响应、任务名、`logs/$run/events.jsonl` 尾部 | 区分浏览器、服务和训练三个环节。新任务核对实际 `--run`。 |
| 步数暂时不变 | `logs/$run.train.log`、最后事件、GPU 和磁盘写入 | 固定启动脚本写该日志。每千步短测，每万步全量短测，保存和验证都会占用时间。 |
| 恢复报配置不匹配 | 断点训练配置和继承后的配置 | 使用原配置恢复。变更训练计划另建任务，避免改写旧断点。 |
| 算子速度与以前不同 | `results/$run/tuning/kernels/selection.json` | 核对 FlexAttention、编译、交叉熵分块 960、预取 2。新任务目录不自动继承旧选择。 |
| 找不到分层模块 | 虚拟环境、源码加载位置、三个本地文件 | 核对本机可编辑安装和共享依赖，避免用通用安装覆盖。 |
| 磁盘告警 | `readlink -f`、`df -h`、`latest.json`、`best.json` | 先确认真实挂载点和保留策略，保护当前写入目录、回答缓存和筛选 Adapter。 |

### 如何正常暂停未完成的任务

固定启动脚本写入 `logs/$run.pid`。先核对该 PID 的命令行、任务名和对应显卡，防止 PID 被复用。确认后给训练主进程发送 SIGTERM，等待训练循环落盘并发出 `stopped`。确认 `latest.json` 指向完整断点后再交接。`scripts/queue_dflash.py` 用于等待固定任务的空闲资源，早期 `start_vllm.sh` 与 `watch_vllm.py` 管理 Adapter 任务。不要将它们作为当前 DFlash 的自动恢复入口。

### 接收人验收清单

- 能区分最终权重、128 Token 最佳权重和默认 DFlash，知道 Step 76,400 只剩历史结果。
- 能从 3,881 轮、22,195 个接受候选和 26,173 个输出复算 5.719 与 6.718，能在分片中定位每题的具体轮次。
- 迁机时已保留 Qwen3、DFlash、Adapter、配置、分层 vLLM 代码、数据缓存、断点、日志、结果和题目顺序。文档压缩包不含这些模型或数据。
- 已明确哪些问题尚未由记录回答。短测最佳断点与最终断点的长测对照、最终断点的同题贪心对照及多轮开销均待后续评估。
