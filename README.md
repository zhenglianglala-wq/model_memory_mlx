# AI 实习作品｜交付助手、QLoRA 与世界模型

用虚构客户验证本地模型推理、跨会话记忆和工单分类。另用一个轻量物理环境验证动作条件预测和滚动规划。硬件为 Apple M5 MacBook Air、16 GB 统一内存、8 核 GPU。岗位与投递入口见 [岗位清单](岗位.md)。

Memory 专项见 [长期记忆写入决策](memory_research/README.md) 和 [Memory 岗位分析](memory_research/岗位分析.md)。专项包含公开数据检索、中文记忆写入 SFT 和三组本机对照。

## 先看这些 GitHub 项目

| 顺序 | 项目 | 借鉴点 |
| --- | --- | --- |
| 1 | [Coze Studio](https://github.com/coze-dev/coze-studio) · [Coze Loop](https://github.com/coze-dev/coze-loop) | 看可视化工作流和 HTTP 节点，再用评测和链路追踪检查交付效果。 |
| 2 | [LangGraph](https://github.com/langchain-ai/langgraph) | 看线程状态和持久化存储如何协作，适合把交付流程扩展为有人工审核的工作流。 |
| 3 | [Mem0](https://github.com/mem0ai/mem0) · [LongMemEval](https://github.com/xiaowu0162/LongMemEval) | 看记忆提取、检索、覆盖机制，以及跨会话、事实更新、时间和拒答评测。 |
| 4 | [MLX LM LoRA](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/LORA.md) | 跑本机 Apple Silicon 的量化基座、SFT、适配器加载和评测。 |
| 5 | [DINO-WM](https://github.com/gaoyuezhou/dino_wm) · [V-JEPA 2](https://github.com/facebookresearch/vjepa2) | 先看动作条件预测怎样服务规划，再看视频表征和具身模型。 |
| 6 | [DreamerV3](https://github.com/danijar/dreamerv3) | 了解如何在学习到的动态模型上做想象 rollout 和策略学习。 |

## 本机模型选择

| 用途 | 建议 | 资源与配置 |
| --- | --- | --- |
| Ollama 日常对话、工作流 | Qwen3.5 4B | 本机下载约 4.0 GB，4K 上下文时 `ollama ps` 显示 4.7 GB、100% GPU。 |
| 比较小模型质量和延迟 | Qwen3.5 2B / 9B | 官方 2B 标签约 2.7–3.1 GB，9B 约 6.6–7.6 GB。9B 从 4K 上下文试起，观察活动监视器内存压力和交换。 |
| 本地微调 | Qwen2.5 3B Instruct 4-bit | 使用 MLX 权重与 MLX LM。较小的输入长度和批大小适合 16 GB 机器。 |
| 大型视频世界模型 | 公共小样例、远端 GPU 训练 | 本机先验证数据、预测误差和规划代码。视频模型再做冻结编码器和小预测头，具体依项目算力要求。 |

标签大小是下载大小。运行时还会占用 KV cache 和工作内存。见 [Ollama Qwen3.5 标签](https://ollama.com/library/qwen3.5) · [Mac 安装](https://docs.ollama.com/macos) · [MLX 量化权重](https://huggingface.co/mlx-community/Qwen2.5-3B-Instruct-4bit)。

## 复现本机完整流程

在有 Metal 权限的 macOS 终端运行。项目使用 Python 3.11。当前实测缓存和环境放在 `/private/tmp/intern-llm-runtime`。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p runs

MODEL=$(hf download mlx-community/Qwen2.5-3B-Instruct-4bit \
  --revision 4f83f8f146fdf28b512a06562b671d7af4fab457 --quiet)

python lab.py prepare runs/data
python lab.py --model "$MODEL" memory-eval runs/memory.json
python lab.py --model "$MODEL" route-eval runs/holdout-base.json
python lab.py --model "$MODEL" route-eval runs/holdout-prompt.json --include-mapping

mlx_lm.lora --model "$MODEL" --train --data runs/data \
  --adapter-path runs/adapter-v2 --batch-size 3 --num-layers 8 \
  --max-seq-length 256 --learning-rate 0.00005 --iters 200 \
  --val-batches 4 --steps-per-report 10 --steps-per-eval 25 --save-every 25 \
  --grad-checkpoint --mask-prompt --seed 17

python lab.py --model "$MODEL" --adapter runs/adapter-v2 route-eval runs/holdout-adapter.json
python world_model.py runs/world-model.json
```

已装好 Ollama 时，可替换推理后端。若用 CLI 安装，先在另一终端运行 `ollama serve`。

```bash
ollama pull qwen3.5:4b
ollama ps
python lab.py --backend ollama memory-eval runs/ollama-memory.json
```

本机实测使用的 Ollama 0.40.26 临时 CLI 位于 `/private/tmp/intern-llm-runtime/ollama/ollama`。若该临时目录仍在，可用 `OLLAMA_MODELS=/private/tmp/intern-llm-runtime/ollama-models /private/tmp/intern-llm-runtime/ollama/ollama serve` 复用已下载权重。

### 跑交付助手并接工作流

```bash
python serve.py --model "$MODEL" --db runs/demo.sqlite
# 第二个终端
curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/remember -H 'Content-Type: application/json' \
  -d '{"customer":"demo-a","field":"联系人","value":"方以禾"}'
curl -s http://127.0.0.1:8765/ask -H 'Content-Type: application/json' \
  -d '{"customer":"demo-a","question":"交付联系人是谁？"}'
curl -s http://127.0.0.1:8765/route -H 'Content-Type: application/json' \
  -d '{"ticket":"登录后没有权限查看项目"}'
curl -s http://127.0.0.1:8765/forget -H 'Content-Type: application/json' \
  -d '{"customer":"demo-a","field":"联系人"}'
```

问答会按客户和字段检索 SQLite。写入、修改或删除通过显式操作触发。每次查询只需要提供当前问题；老师或面试官可用两个客户 ID 分别写入同名字段，再删掉其中一条，演示数据隔离和拒答。接口仅绑定本地回环，适合使用虚构数据演示。

Coze Studio 按 [官方 Quickstart](https://github.com/coze-dev/coze-studio/wiki/2.-Quickstart) 启动后，在工作流配置「开始节点（customer、question） → HTTP POST（/ask） → 解析 JSON → 结束节点（answer）」。分诊工作流改用 `/route`，读取 `queue` 和 `priority`。本地 Docker 容器可先验证从容器到 `http://host.docker.internal:8765/health` 的连通性，再使用同样的请求体配置 HTTP 节点。当前已验收本机 HTTP，Docker daemon 未运行，扣子画布尚未联调。见 [Docker Desktop 网络说明](https://docs.docker.com/desktop/features/networking/)。

## 本机实测

| 实验 | 结果 |
| --- | --- |
| Qwen2.5 3B Memory | 关闭记忆 3/6，启用 SQLite 6/6。用例含客户隔离、跨会话、更新、删除与缺失时拒答。 |
| Ollama Qwen3.5 4B Memory | 同一组用例关闭记忆 3/6，启用 SQLite 6/6，记录在 `runs/ollama-memory.json`。 |
| 工单分诊 | 独立测试 12 条。基础模型 0/12，提示词提供队列映射 11/12，QLoRA 12/12。第一轮高学习率冒烟样例 0/12。 |
| HTTP | 写入、读取、跨客户、删除及示例工单分诊通过，记录在 `runs/api.json`。 |
| 轻量世界模型 | 40 条独立测试轨迹。带动作模型 1/5/10 步状态 RMSE 为 0.007/0.066/1.037。规划成功率 34/40，忽略动作基线 0/40。 |

分诊训练、验证按原始工单语义拆分，训练 108 条、验证 12 条，含同义前缀。最后的独立测试用 12 条额外手写案例。QLoRA 在同一量化底座上学习合成队列码与优先级，作答时关闭采样。初版模型的分类方向大多合理，但无法猜到内部编码，因而加入直接提供映射的业务基线。提示词基线把一条角色权限问题误判为账单。样本量限制了结论。

世界模型从 96 条模拟轨迹拟合下一时刻的二维状态。在每个决策点，用预测器比较未来 5 步的候选动作序列，再在真实模拟器执行首个动作。目标附近位置误差和速度绝对值均低于 0.15 算成功。长时预测误差上升，下一轮可用小 MLP、多步损失和更广的训练轨迹做对照。再向 DINO-WM 迁移时，用图像编码替换二维状态，保留动作消融、rollout 和规划成功率。

Memory 的下一轮可比较「无记忆」「最近 N 轮」「按字段读写」「语义检索」四组。用客户集合隔离训练和测试，增加异名提问、更正旧事实、删除后拒答。记录检索命中率、答案准确率、错误召回率、输入 token 和端到端延迟。模型微调适合学习路由、结构化输出和工作流决策。会跨会话更新的客户资料保存在可检索的数据层。

代码入口为 [lab.py](lab.py)、[serve.py](serve.py) 和 [world_model.py](world_model.py)。实测记录在本地 `runs/`，适配器及模型缓存可按上面的命令重新生成。
