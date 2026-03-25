# Content Quality Solution

该工程包含两类可执行方案：

1. `llm_quality/`：基于大模型接口的结构化内容质量评估方案。
2. `ml_source_classifier/`：自研小模型方案，用于做 `text_evidence_insufficient`、`source_type` 等候选识别与预筛。
3. `docs/方案说明.md`：正式、结构化的总体方案表述。
4. `data_examples/`：样例输入与训练样例。

## 目录结构

```text
content_quality_solution/
├── README.md
├── docs/
│   └── 方案说明.md
├── llm_quality/
│   ├── README.md
│   ├── config.py
│   ├── llm_client.py
│   ├── prompts.py
│   ├── schemas.py
│   ├── rule_features.py
│   ├── score_fusion.py
│   ├── run_quality_eval.py
│   └── sample_input.jsonl
├── ml_source_classifier/
│   ├── README.md
│   ├── feature_builder.py
│   ├── train_text_evidence_classifier.py
│   ├── predict_text_evidence_classifier.py
│   ├── train_source_type_classifier.py
│   └── predict_source_type_classifier.py
└── data_examples/
    ├── train_text_evidence.csv
    └── train_source_type.csv
```

## 快速开始

### 一、大模型方案

```bash
cd llm_quality
python run_quality_eval.py \
  --input sample_input.jsonl \
  --output output.jsonl
```

需要配置环境变量：

```bash
export OPENAI_BASE_URL="https://your-openai-compatible-endpoint/v1"
export OPENAI_API_KEY="your_api_key"
export OPENAI_MODEL="gpt-4o-mini"
```

### 二、自研小模型方案

```bash
cd ml_source_classifier
python train_text_evidence_classifier.py \
  --train_csv ../data_examples/train_text_evidence.csv \
  --model_out artifacts/text_evidence_model.joblib

python predict_text_evidence_classifier.py \
  --model_path artifacts/text_evidence_model.joblib \
  --input_json ../llm_quality/sample_input.jsonl
```

```bash
python train_source_type_classifier.py \
  --train_csv ../data_examples/train_source_type.csv \
  --model_out artifacts/source_type_model.joblib

python predict_source_type_classifier.py \
  --model_path artifacts/source_type_model.joblib \
  --input_json ../llm_quality/sample_input.jsonl
```

## 依赖

建议 Python 3.10+，需要：

- requests
- pandas
- scikit-learn
- joblib

安装方式：

```bash
pip install requests pandas scikit-learn joblib
```
