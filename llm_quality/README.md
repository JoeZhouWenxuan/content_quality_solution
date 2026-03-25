# LLM Quality Evaluator

## 1. 方案定位

该方案用于冷启动阶段或高价值样本的精细质量评估。通过 OpenAI 兼容接口调用大模型，完成：

- 结构化理解
- 信息来源类型识别
- 信息密度评估
- 各维度质量评分
- 风险标签识别
- 规则融合后处理

## 2. 输入格式

输入为 JSONL，每行一条 doc：

```json
{
  "doc_id": "demo_1",
  "title": "Manchester City beat Manchester United 3-1 to enter the final",
  "ocr": "3-1 FINAL CITY WIN",
  "asr": "Manchester City defeated Manchester United and advanced to the final.",
  "description": "match highlights and final score recap",
  "hashtags": ["#football", "#highlights"],
  "language": "en",
  "source": "tiktok"
}
```

## 3. 输出格式

输出为 JSONL，每行一条评估结果，包含：

- source_type
- text_evidence_insufficient
- 各维度 score/level/reason/evidence
- final_score / final_level
- rules_summary

## 4. 配置方式

通过环境变量配置接口：

```bash
export OPENAI_BASE_URL="https://your-endpoint/v1"
export OPENAI_API_KEY="your_api_key"
export OPENAI_MODEL="gpt-4o-mini"
```

## 5. 执行命令

```bash
python run_quality_eval.py --input sample_input.jsonl --output output.jsonl
```

## 6. 工程说明

### 6.1 `prompts.py`
定义系统提示词与用户提示词模板。

### 6.2 `schemas.py`
定义期望输出 JSON Schema 与结果修复逻辑。

### 6.3 `rule_features.py`
实现轻量规则特征：

- 文本长度
- OCR/ASR 空缺
- hashtag 密度
- 重复率
- 乱码率

### 6.4 `score_fusion.py`
对 LLM 输出和规则结果进行融合，得到 final score。

### 6.5 `run_quality_eval.py`
整体入口脚本。

## 7. 推荐使用方式

线上推荐采用两阶段：

1. 小模型或规则先做 `text_evidence_insufficient` / `suspect_visual_dominant` 候选识别。
2. 再对候选或高价值样本调用本方案进行精判。
