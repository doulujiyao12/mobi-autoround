# AutoRound Visual Quantization Guide

[快速开始：跳转到推荐命令](#3-推荐命令)

本文档面向基于auto-round[https://github.com/intel/auto-round](https://github.com/intel/auto-round)进行二次开发，增加视觉模块量化相关的新功能、使用方式和当前限制。

当前适配模型：

1. Qwen3-VL / 类 Qwen3-VL 模型
   - 语言主干使用 `W4A16`
   - 视觉 ViT 使用单独的 `W8A8` 或 `W8A16`
2. Qwen3-VL 全模型 `W4A16`
3. 全模型 `W8A8`

如果你只关心如何直接跑命令，可以直接看“推荐命令”一节。

## 1. 本仓库修改了什么？

相对主线，本仓库围绕视觉模块量化新增了几项关键能力：

### 1.1 新增 `W8A8` 预置量化方案

现在可以直接使用：

```bash
--scheme W8A8
```

其含义是：

- 权重 `8bit`
- 激活 `8bit`
- 对称量化 `sym=True`
- 权重数据类型 `int`
- 激活数据类型 `int`
- 激活动态量化 `act_dynamic=True`

这使得“全模型 W8A8”以及“只给视觉层配置 W8A8”都可以直接表达。

### 1.2 新增 `--layer_config`，支持按层或按正则覆盖量化策略

现在 `--layer_config` 支持两种写法：

1. 传 JSON 文件路径
2. 直接传 JSON 字符串

配置的 key 会被当作正则，使用 `re.search` 去匹配完整层名。也就是说，你可以只覆盖视觉层，而主干仍然沿用全局 `--scheme`。

例如：

```json
{
  "model\\.visual\\.blocks\\..*": {
    "bits": 8,
    "group_size": 32,
    "sym": true,
    "data_type": "int",
    "act_bits": 16
  }
}
```

这表示：

- 默认方案仍由全局 `--scheme` 决定
- 但凡匹配 `model.visual.blocks.*` 的层，都改成单独配置

这正是“主干 W4A16，视觉 ViT 单独 W8A8 / W8A16”的核心能力。

### 1.3 `layer_config` 会自动触发视觉模块量化路径

在 MLLM/VLM 场景下，主线默认更多是“只量化文本模块”。

当前仓库，如果：

- 你传了 `--layer_config`
- 且其中有匹配视觉模块关键字的配置
- 且这些配置确实是要量化的配置（`bits <= 8` 或 `act_bits <= 8`）

那么内部会自动把模型当作“需要量化 non-text module”处理。

也就是说，下面两种方式都能进入视觉模块量化路径：

```bash
--quant_nontext_module
```

或者：

```bash
--layer_config ./visual_w8a16_groupsize32.json
```

推荐仍然显式保留 `--quant_nontext_module`，这样命令语义最清晰。

### 1.4 视觉 block 识别更鲁棒

对 VLM block 搜索逻辑做了调整：

- 默认会跳过 `merger`
- 跳过 `projector`
- 跳过 `connector`
- 跳过 `adapter`

这些模块里常见的是投影层、连接层、适配层，不一定适合按“标准 transformer block”方式整块量化。这样做的目的，是让视觉 block 识别更稳定，减少误把非标准模块加入 block 级量化流程的概率。

如果你后面明确想覆盖这些层，更推荐在 `layer_config` 里用正则单独指定。

### 1.5 Qwen3-VL 会自动限制 `batch_size=1`

把 `qwen3_vl` 加入了受限批大小列表。

原因是多模态输入在拼接时更容易出现 shape mismatch。实际行为是：

- 如果你给 Qwen3-VL 设了 `batch_size > 1`
- 内部会自动改成 `batch_size=1`
- 同时把原来的 batch 折算进 `gradient_accumulate_steps`

因此你当前命令中的：

```bash
--batch_size 1 --gradient_accumulate_steps 8
```

是合理且推荐的。

### 1.6 本地多模态校准集支持

去掉了本地绝对路径硬编码进数据集注册表的做法，改成：

- 只要 `--dataset` 是本地 JSON 文件
- 就按通用 `LlavaDataset` 路径去读

因此你现在像下面这样直接传本地校准集是成立的：

```bash
--dataset your/model/calibration.json
```

## 2. 参数说明

### 2.1 `--quant_nontext_module`

作用：

- 开启视觉模块、音频模块、视频模块等非文本模块量化

对 Qwen3-VL 场景来说，主要就是：

- 让 `model.visual.*` 这类模块参与量化

### 2.2 `--layer_config`

作用：

- 覆盖全局 `--scheme`
- 可以只改视觉层，不影响语言主干

支持的 value 有两类：

1. 预置方案名字，例如：

```json
{
  "model\\.visual\\.blocks\\..*": "W8A8"
}
```

2. 显式字典，例如：

```json
{
  "model\\.visual\\.blocks\\..*": {
    "bits": 8,
    "group_size": 32,
    "sym": true,
    "data_type": "int",
    "act_bits": 8,
    "act_sym": true,
    "act_dynamic": true,
    "act_data_type": "int"
  }
}
```

### 2.3 `--scheme`

全局默认量化方案。

当你同时传了：

- `--scheme W4A16`
- `--layer_config ./visual_w8a16_groupsize32.json`

则语义是：

- 默认所有层走 `W4A16`
- 被 `layer_config` 命中的层，按局部配置覆盖

### 2.4 `--dataset`

你的校准集是本地 JSON 文件时，直接传路径即可。

对于视觉模块量化，要注意：

- 数据里需要带图文样本
- 不能只给纯文本校准集

否则视觉分支得不到有效校准输入。


## 3. 推荐命令

### 3.0 第一步：安装 auto-round 库

在运行下面的命令之前，先在仓库根目录执行：

```bash
pip install -e .
```

### 3.1 推荐一：主干 W4A16，视觉块 W8A16

这是当前最稳妥、最适合导出 `auto_gptq` 的方案。

```bash
CUDA_VISIBLE_DEVICES=6 auto_round \
  --model your/model/path \
  --dataset your/model/calibration.json \
  --batch_size 1 \
  --gradient_accumulate_steps 8 \
  --iters 100 \
  --output_dir your/model/output/path \
  --format "auto_round:auto_gptq" \
  --nsamples 128 \
  --seqlen 1024 \
  --quant_nontext_module \
  --layer_config ./visual_w8a16_groupsize32.json
```



### 3.2 推荐二：主干 W4A16，视觉块真正 W8A8

先准备一个新的配置文件，例如 `visual_w8a8_true.json`：

```json
{
  "model\\.visual\\.blocks\\..*": {
    "bits": 8,
    "group_size": 32,
    "sym": true,
    "data_type": "int",
    "act_bits": 8,
    "act_sym": true,
    "act_dynamic": true,
    "act_data_type": "int"
  }
}
```

再执行：

```bash
CUDA_VISIBLE_DEVICES=6 auto_round \
  --model your/model/path \
  --dataset your/model/calibration.json \
  --batch_size 1 \
  --gradient_accumulate_steps 8 \
  --iters 100 \
  --output_dir your/model/output/path \
  --format "auto_round:auto_gptq" \
  --nsamples 128 \
  --seqlen 1024 \
  --quant_nontext_module \
  --layer_config ./visual_w8a16_groupsize32.json
```

注意：

- 这能让视觉层在校准阶段按 `W8A8` 配置处理
- 但 `auto_gptq` 导出仍不会把激活 8bit 完整保留下来

### 3.3 推荐三：全模型 W4A16

```bash
CUDA_VISIBLE_DEVICES=6 auto_round \
  --model your/model/path \
  --dataset your/model/calibration.json \
  --batch_size 1 \
  --gradient_accumulate_steps 8 \
  --iters 100 \
  --output_dir your/model/output/path \
  --format "auto_round:auto_gptq" \
  --nsamples 128 \
  --seqlen 1024 \
  --quant_nontext_module
```

### 3.4 推荐四：全模型 W8A8 实验

```bash
CUDA_VISIBLE_DEVICES=7 auto_round \
  --model your/model/path \
  --dataset your/model/calibration.json \
  --batch_size 1 \
  --gradient_accumulate_steps 8 \
  --iters 200 \
  --scheme W8A8 \
  --output_dir your/model/output/path \
  --format "auto_round:auto_gptq" \
  --nsamples 128 \
  --seqlen 1024 \
  --quant_nontext_module
```

适合做实验对比，不建议直接把导出结果表述成“推理端已经完全支持真实全模型 W8A8”。

## 4. `layer_config` 示例

### 4.1 视觉块 W8A16，group_size=32

文件：`visual_w8a16_groupsize32.json`

```json
{
  "model\\.visual\\.blocks\\..*": {
    "bits": 8,
    "group_size": 32,
    "sym": true,
    "data_type": "int",
    "act_bits": 16
  }
}
```

### 4.2 视觉块 W8A8，group_size=32

建议新建：

```json
{
  "model\\.visual\\.blocks\\..*": {
    "bits": 8,
    "group_size": 32,
    "sym": true,
    "data_type": "int",
    "act_bits": 8,
    "act_sym": true,
    "act_dynamic": true,
    "act_data_type": "int"
  }
}
```

### 4.3 如果想按更大范围匹配视觉模块

例如：

```json
{
  "model\\.visual\\..*": "W8A8"
}
```

这样会覆盖更多视觉子模块。但范围越大，越容易把一些非标准层一起带进去，因此更推荐优先从：

```json
"model\\.visual\\.blocks\\..*"
```

这类更保守的正则开始。

## 5. 常见问题

### 5.1 为什么视觉量化必须 `batch_size=1`

因为多模态样本中：

- 文本长度不同
- 图像 patch / feature 组织方式不同
- 某些模型 forward 的拼接逻辑对 batch 更敏感

所以更容易出现 concat mismatch。本仓库已经把 Qwen3-VL 加入自动限制逻辑，建议继续保持：

```bash
--batch_size 1 --gradient_accumulate_steps 8
```

### 5.2 为什么我设了 `W8A8`，最后导出看起来不像真 W8A8

因为你导出的是：

```bash
--format auto_round:auto_gptq
```

这个格式当前重点还是权重量化导出，不会完整保留激活量化推理信息。

## 6. 致谢

本仓库基于 [intel/auto-round](https://github.com/intel/auto-round) 进行二次开发，感谢上游项目提供的基础能力与持续支持。




