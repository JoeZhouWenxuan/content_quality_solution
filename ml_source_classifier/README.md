# ML Source Classifier

## 1. 方案定位

该目录提供两个自研小模型示例：

1. `text_evidence_insufficient` 二分类模型
2. `source_type` 三分类模型（text_dominant / visual_dominant / hybrid）

推荐用途：

- 作为大模型前置候选召回器
- 进行低成本在线预筛
- 对明显样本先做快速处理

## 2. 输入数据要求

### 2.1 text evidence 训练集
CSV 需要包含字段：

- title
- ocr
- asr
- description
- hashtags
- label

其中 `label` 为 0/1。

### 2.2 source type 训练集
CSV 需要包含字段：

- title
- ocr
- asr
- description
- hashtags
- label

其中 `label` 为：

- `text_dominant`
- `visual_dominant`
- `hybrid`

## 3. 特征设计

使用两类特征：

1. 显式规则特征
   - 标题长度
   - OCR/ASR 是否为空
   - 文本总长度
   - hashtag 数量
   - 重复率
   - 乱码率

2. 文本向量特征
   - `TfidfVectorizer` 对 title / ocr / asr / description / hashtags 拼接后的文本编码

## 4. 训练命令

### 4.1 text evidence 二分类

```bash
python train_text_evidence_classifier.py \
  --train_csv ../data_examples/train_text_evidence.csv \
  --model_out artifacts/text_evidence_model.joblib
```

### 4.2 source type 三分类

```bash
python train_source_type_classifier.py \
  --train_csv ../data_examples/train_source_type.csv \
  --model_out artifacts/source_type_model.joblib
```

## 5. 预测命令

```bash
python predict_text_evidence_classifier.py \
  --model_path artifacts/text_evidence_model.joblib \
  --input_json ../llm_quality/sample_input.jsonl
```

```bash
python predict_source_type_classifier.py \
  --model_path artifacts/source_type_model.joblib \
  --input_json ../llm_quality/sample_input.jsonl
```

## 6. 工程说明

### 6.1 为什么自研模型只做预筛

对于 `visual_dominant` 的准确判定，本质上依赖高层语义理解与信息缺失条件下的边界判断。仅依赖文本侧特征的小模型容易把“文本少”误学成“内容弱”。因此推荐将该模型用于：

- 候选召回
- 低成本初筛
- 提示是否需要送大模型精判

而不建议其单独承担最终质量裁决。
