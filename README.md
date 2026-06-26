# Mini LoRA Esports Report

一个面向简历和面试展示的小型大模型精调项目。

项目目标是使用 `LoRA` 微调开源大模型，让模型能够把结构化比赛信息改写成更自然、更像电竞内容号风格的中文短战报。

## 项目亮点

- 任务直观：输入是比赛信息，输出是电竞战报，微调前后差异容易理解。
- 技术贴岗：覆盖 `开源模型`、`SFT`、`LoRA`、`数据构造`、`推理生成`，和 AI 应用开发实习岗位高度相关。
- 成本可控：使用参数高效微调，只训练少量参数，适合个人电脑入门。
- 易于扩展：后续可以继续扩展成多风格生成、评测脚本或 Web Demo。

## 适合写进简历的一句话

基于开源大模型与 LoRA 搭建电竞战报生成项目，完成数据构造、监督式微调与推理流程，实现结构化赛事信息到电竞风格文本的生成。

## 仓库结构

```text
mini_lora_esports_report/
├─ data/
│  ├─ train.jsonl
│  └─ eval.jsonl
├─ infer.py
├─ train_lora.py
├─ requirements.txt
├─ .gitignore
├─ README.md
└─ RESUME_BULLETS.md
```

## 项目思路

### 1. 任务定义

把这类输入：

```text
赛事：英雄联盟高校赛；对阵：蓝队 vs 红队；比分：2比1；关键亮点：第三局25分钟远古龙团战，蓝队ADC拿下三杀后直接推进结束比赛。
```

生成成这类输出：

```text
蓝队与红队的这场高校赛打满三局，比赛悬念一直保持到最后。决胜局25分钟的远古龙团战成为转折点，蓝队ADC打出三杀后带队一波推进，最终帮助队伍以2比1锁定系列赛胜利。
```

### 2. 为什么选择 LoRA

- 不需要全量重训大模型
- 训练参数量小，显存压力更低
- 更适合做快速验证型项目
- 面试里也更容易讲清楚“为什么这样选”

### 3. 模型主要学什么

- 学会把结构化比赛事实改写成自然中文
- 学会更像电竞内容号的表达方式
- 学会抓住比赛亮点，而不是只做流水账复述

## 数据说明

数据保存在 `data/train.jsonl` 和 `data/eval.jsonl` 中，格式为一行一个 JSON：

```json
{
  "instruction": "请根据比赛信息生成一段电竞战报。",
  "input": "赛事：...；比分：...；关键亮点：...",
  "output": "模型需要学习生成的目标文本"
}
```

当前版本使用的是小规模教学型数据集，重点是帮助理解精调流程。  
如果要继续升级成更强的作品集项目，建议把样本扩展到 200 至 1000 条，并加入更多风格和错误案例分析。

## 环境安装

```powershell
cd C:\Users\佳加\Desktop\AI0\mini_lora_esports_report
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## 如何运行

### 方案 A：先验证流程

先用小模型跑通训练逻辑：

```powershell
python train_lora.py --model_name_or_path sshleifer/tiny-gpt2
```

这个方案更适合先检查代码、环境和训练流程。

### 方案 B：更适合简历展示

如果电脑配置允许，建议使用更像真实项目的开源指令模型：

```powershell
python train_lora.py --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct
```

## 训练命令示例

```powershell
python train_lora.py ^
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct ^
  --output_dir .\outputs\esports_lora ^
  --num_train_epochs 6 ^
  --per_device_train_batch_size 2 ^
  --learning_rate 2e-4
```

训练完成后，保存的是 `LoRA adapter`，而不是完整重训模型。

## 推理命令示例

```powershell
python infer.py ^
  --model_name_or_path Qwen/Qwen2.5-0.5B-Instruct ^
  --adapter_path .\outputs\esports_lora ^
  --match_info "赛事：英雄联盟高校赛；对阵：蓝队 vs 红队；比分：2比1；关键亮点：第三局25分钟远古龙团战，蓝队ADC拿下三杀后直接推进结束比赛。"
```

## 项目文件说明

### `train_lora.py`

- 读取训练集和验证集
- 拼接指令式 prompt
- 加载底模和 tokenizer
- 注入 LoRA 配置
- 使用 Hugging Face `Trainer` 完成训练

### `infer.py`

- 加载基础模型
- 挂载 LoRA adapter
- 输入一段比赛信息
- 输出一段电竞风格战报

## 后续可扩展方向

- 增加“解说风格”“新闻快讯风格”“短视频标题风格”
- 增加微调前后对比脚本
- 增加自动评测，比如关键词覆盖率和亮点召回率
- 做一个简单 Web Demo 展示输入输出
- 增加真实公开赛事数据并做清洗说明

## 面试时怎么讲

建议按这条线讲：

1. 我选择了一个贴近电竞内容生产的生成任务。
2. 我自己构造了监督微调数据，让模型学习比赛事实到战报表达的映射。
3. 我使用 LoRA 而不是全量微调，原因是训练成本更低，也更适合快速验证。
4. 我重点关注输出是否更自然、是否能抓住关键亮点、是否更符合电竞内容风格。
5. 如果继续优化，我会优先从数据规模、风格多样性和评测方式继续完善。

## 当前状态说明

- 已完成：项目结构、数据样例、训练脚本、推理脚本、README 包装
- 未完成：真实训练结果截图、微调前后对比样例、在线 Demo、公开仓库链接

如果你准备把它发到 GitHub，建议下一步补这 3 个东西：

1. 一张训练日志截图
2. 一组微调前后对比样例
3. 一段 2 到 3 句的项目总结，直接写进简历
