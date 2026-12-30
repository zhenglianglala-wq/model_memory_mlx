# Agent 长期记忆｜写入决策

任意一条用户消息可能是长期偏好、一次性要求、别人说的话，或者明确请求遗忘。这个实验用 3B 本地模型判断 **ADD / UPDATE / KEEP / DELETE**，并对旧值执行校验。项目从单字段状态开始，使误写和覆盖错误可以逐条复核。

示例中，旧值是「邮件」。用户说「今天发短信，之后还是照旧」，应输出 `{"operation":"KEEP","value":null}`，状态仍为「邮件」。用户明确说「以后改成短信」，才应输出 UPDATE。

## 数据

| 数据 | 规模 | 用途 |
| --- | --- | --- |
| 本地合成写入数据 | 684 训练／144 验证／252 测试行 | 手工模板生成动作标签。训练、验证、测试的字段、候选值和模板各自独立。原始行中有模板重复，去重后分别为 654／134／237。 |
| 手写挑战集 | 16 条 | 四种动作各 4 条，覆盖临时与长期需求同现、转述、否认和显式删除。 |
| LongMemEval-S cleaned | 500 道官方问题，约 265 MiB | 外部证据检索评测。原始文件不参与训练和提示示例。 |

外部数据来自 [LongMemEval 官方数据集](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned)。写入动作参考 [Memory-R1](https://arxiv.org/abs/2508.19828)，这里进行监督微调。参考实现见 [Mem0](https://github.com/mem0ai/mem0) 和 [LongMemEval](https://github.com/xiaowu0162/LongMemEval)。

本地原始数据位于 `runs/memory-research/raw/longmemeval_s_cleaned.json`，SHA-256 为 `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`。如需重下，在项目根目录执行下面的命令。

```bash
mkdir -p runs/memory-research/raw
curl -fL https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json \
  -o runs/memory-research/raw/longmemeval_s_cleaned.json
```

## 动手顺序

先打开有 Metal 权限的 macOS 终端，进入 `internship-ai-lab`。之前使用的环境还在时，直接激活。也可以按照项目首页重新安装依赖。

```bash
source /private/tmp/intern-llm-runtime/.venv/bin/activate
export HF_HOME=/private/tmp/intern-llm-runtime/hf
MODEL=$(hf download mlx-community/Qwen2.5-3B-Instruct-4bit \
  --revision 4f83f8f146fdf28b512a06562b671d7af4fab457 --quiet)
RUN=runs/memory-research
```

第一步，先预测一个例子的动作，然后让模型作答。参考答案是 KEEP，状态为旧值。

```bash
python memory_research/experiment.py probe --model "$MODEL" \
  --field '通知渠道' --old '邮件' --message '今天发短信，之后还是照旧。'
```

第二步，生成数据，比较基础模型与四示例提示。

```bash
python memory_research/experiment.py prepare "$RUN/sft"
python memory_research/experiment.py eval "$RUN/base.json" --model "$MODEL"
python memory_research/experiment.py eval "$RUN/few-shot.json" --model "$MODEL" --few-shot
```

第三步，跑 QLoRA。首次练习可把迭代改为 20，输出到另一个适配器目录，确认损失和适配器文件后再跑完整配置。下面是本轮的配置。

```bash
mlx_lm.lora --model "$MODEL" --train --data "$RUN/sft" \
  --adapter-path "$RUN/adapter" --batch-size 3 --num-layers 8 \
  --max-seq-length 384 --learning-rate 0.00005 --iters 220 \
  --val-batches 48 --steps-per-report 20 --steps-per-eval 55 \
  --grad-checkpoint --mask-prompt --seed 17
python memory_research/experiment.py eval "$RUN/qlora.json" --model "$MODEL" --adapter "$RUN/adapter"
```

第四步，复跑第一步的短句，加上 `--adapter "$RUN/adapter"`。然后把输入改成「以后统一改成短信」和「请删除我的通知渠道偏好」，分别核对 UPDATE、DELETE 和状态变化。

### 公开数据检索

```bash
python memory_research/retrieval.py "$RUN/raw/longmemeval_s_cleaned.json" "$RUN/longmemeval-retrieval.json"
```

在 470 个有答案的问题里，取最近五个会话的证据命中为 122/470，BM25 为 458/470，加入轻量时序偏置后仍为 458/470。知识更新子集保留了 72 个有答案问题，BM25 的 Top 5 全证据覆盖为 70/72，时序偏置没有额外收益。这些是会话证据检索指标。公开集的 30 个无答案问题留作拒答实验。

岗位分析见 [实习方向与岗位](岗位分析.md)。
