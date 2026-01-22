# MobiMind 模型量化与推理流程指南

本指南详细描述了如何使用 `auto-round` 对 MobiMind 模型进行量化，并通过 `vLLM` 进行推理的完整流程，包括数据预处理、注册自定义校准集、量化配置调整等关键步骤。

---

## 1. 数据预处理：批量替换图像路径为绝对路径

校准数据集中图像路径需为**绝对路径**，否则加载时会失败。

### 步骤：

1. 使用 `convert_sharegpt.py` 脚本处理原始数据：
   ```bash
   python convert_sharegpt.py \
       --input_dir /temp/zc/data/mobiagent-sft-0106/ \
       --output_dir /temp/data/mobimind-e2e-calibration-20k
   ```

2. 输出目录 `/temp/data/mobimind-e2e-calibration-20k/` 中应包含文件：
   ```
   mobimind_calibration_20k.json
   ```

3. **批量替换图像路径**  
   在 JSON 文件中，将所有 `"image": "相对路径"` 替换为 `"image": "/绝对路径/..."`。  
   可使用 VS Code 或其他编辑器的 **全局查找替换（Ctrl+F）** 功能：

   - 查找：`"image": "`
   - 替换为：`"image": "/temp/data/mobimind-e2e-calibration-20k/`


   ![路径替换示意图](./pic/image1.png)

---

## 2. 注册自定义校准数据集

在 `auto-round` 项目中注册你的校准集，以便在量化时调用。

### 修改文件：
```
/auto-round/auto_round/compressors/mllm/dataset.py
```

### 在 `@register_dataset` 装饰器中添加你的 JSON 路径：

```python
@register_dataset(
    "liuhaotian/llava,liuhaotian/llava_conv_58k,liuhaotian/llava_instruct_80k,liuhaotian/llava_instruct_150k,/home/ma-user/modelarts/user-job-dir/code2/data/mobiagent-sft-1126-sharegpt/mixed.json"
)
```

> ✅ 确保路径正确且文件可读。

---

## 3. 安装 auto-round

在项目根目录下执行：

```bash
pip install -e .
```

---

## 4. 执行量化

使用以下命令启动量化（以 AWQ 格式为例）：

```bash
CUDA_VISIBLE_DEVICES=1 auto_round \
    --model /data/fengdahu/model/mobi1207 \
    --dataset /data/fengdahu/tmp/dataset_calib1208/mobimind_calibration_20k.json \
    --batch_size 1 \
    --gradient_accumulate_steps 8 \
    --iters 100 \
    --output_dir /data/fengdahu/model/mobi1207-quant-2-gptq \
    --format "auto_AWQ"
```

> ⚠️ 注意：`--dataset` 必须指向**已修正为绝对路径**的 JSON 文件。

---

## 5. 修复 vLLM 兼容性问题

量化完成后，`config.json` 和 `quantization_config.json` 中的 `modules_to_not_convert` 字段需**手动覆盖**，否则 `vLLM` 推理会报错。

### 替换为以下内容：

```json
"modules_to_not_convert": [
  "blocks.0.attn.qkv",
  "blocks.0.attn.proj",
  "blocks.0.mlp.linear_fc1",
  "blocks.0.mlp.linear_fc2",
  "blocks.1.attn.qkv",
  "blocks.1.attn.proj",
  "blocks.1.mlp.linear_fc1",
  "blocks.1.mlp.linear_fc2",
  "blocks.2.attn.qkv",
  "blocks.2.attn.proj",
  "blocks.2.mlp.linear_fc1",
  "blocks.2.mlp.linear_fc2",
  "blocks.3.attn.qkv",
  "blocks.3.attn.proj",
  "blocks.3.mlp.linear_fc1",
  "blocks.3.mlp.linear_fc2",
  "blocks.4.attn.qkv",
  "blocks.4.attn.proj",
  "blocks.4.mlp.linear_fc1",
  "blocks.4.mlp.linear_fc2",
  "blocks.5.attn.qkv",
  "blocks.5.attn.proj",
  "blocks.5.mlp.linear_fc1",
  "blocks.5.mlp.linear_fc2",
  "blocks.6.attn.qkv",
  "blocks.6.attn.proj",
  "blocks.6.mlp.linear_fc1",
  "blocks.6.mlp.linear_fc2",
  "blocks.7.attn.qkv",
  "blocks.7.attn.proj",
  "blocks.7.mlp.linear_fc1",
  "blocks.7.mlp.linear_fc2",
  "blocks.8.attn.qkv",
  "blocks.8.attn.proj",
  "blocks.8.mlp.linear_fc1",
  "blocks.8.mlp.linear_fc2",
  "blocks.9.attn.qkv",
  "blocks.9.attn.proj",
  "blocks.9.mlp.linear_fc1",
  "blocks.9.mlp.linear_fc2",
  "blocks.10.attn.qkv",
  "blocks.10.attn.proj",
  "blocks.10.mlp.linear_fc1",
  "blocks.10.mlp.linear_fc2",
  "blocks.11.attn.qkv",
  "blocks.11.attn.proj",
  "blocks.11.mlp.linear_fc1",
  "blocks.11.mlp.linear_fc2",
  "blocks.12.attn.qkv",
  "blocks.12.attn.proj",
  "blocks.12.mlp.linear_fc1",
  "blocks.12.mlp.linear_fc2",
  "blocks.13.attn.qkv",
  "blocks.13.attn.proj",
  "blocks.13.mlp.linear_fc1",
  "blocks.13.mlp.linear_fc2",
  "blocks.14.attn.qkv",
  "blocks.14.attn.proj",
  "blocks.14.mlp.linear_fc1",
  "blocks.14.mlp.linear_fc2",
  "blocks.15.attn.qkv",
  "blocks.15.attn.proj",
  "blocks.15.mlp.linear_fc1",
  "blocks.15.mlp.linear_fc2",
  "blocks.16.attn.qkv",
  "blocks.16.attn.proj",
  "blocks.16.mlp.linear_fc1",
  "blocks.16.mlp.linear_fc2",
  "blocks.17.attn.qkv",
  "blocks.17.attn.proj",
  "blocks.17.mlp.linear_fc1",
  "blocks.17.mlp.linear_fc2",
  "blocks.18.attn.qkv",
  "blocks.18.attn.proj",
  "blocks.18.mlp.linear_fc1",
  "blocks.18.mlp.linear_fc2",
  "blocks.19.attn.qkv",
  "blocks.19.attn.proj",
  "blocks.19.mlp.linear_fc1",
  "blocks.19.mlp.linear_fc2",
  "blocks.20.attn.qkv",
  "blocks.20.attn.proj",
  "blocks.20.mlp.linear_fc1",
  "blocks.20.mlp.linear_fc2",
  "blocks.21.attn.qkv",
  "blocks.21.attn.proj",
  "blocks.21.mlp.linear_fc1",
  "blocks.21.mlp.linear_fc2",
  "blocks.22.attn.qkv",
  "blocks.22.attn.proj",
  "blocks.22.mlp.linear_fc1",
  "blocks.22.mlp.linear_fc2",
  "blocks.23.attn.qkv",
  "blocks.23.attn.proj",
  "blocks.23.mlp.linear_fc1",
  "blocks.23.mlp.linear_fc2",
  "merger.linear_fc1",
  "merger.linear_fc2",
  "deepstack_merger_list.0.linear_fc1",
  "deepstack_merger_list.0.linear_fc2",
  "deepstack_merger_list.1.linear_fc1",
  "deepstack_merger_list.1.linear_fc2",
  "deepstack_merger_list.2.linear_fc1",
  "deepstack_merger_list.2.linear_fc2",
  "lm_head",
  "model.visual.deepstack_merger_list",
  "model.visual.blocks"
]
```

---

## 6. 使用 vLLM 启动推理服务

量化模型路径示例：`/data/fengdahu/model/mobi1207-quant-2/mobi1207-w4g128`

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve \
    /data/fengdahu/model/mobi1207-quant-2/mobi1207-w4g128 \
    --port 7013 \
    --dtype float16 \
    --max_model_len 16384
```
必须添加--dtype float16 awq 内核不支持bf16


服务启动后，可通过 HTTP 请求进行推理（参考 vLLM OpenAI 兼容 API）。

---