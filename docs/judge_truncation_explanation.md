# Judge评估中的截断说明

## 1. Context构建时的截断 (Line 129)
```python
context_messages.append(f"{msg['role'].capitalize()}: {msg['content'][:500]}")
```
- **作用**: 构建对话历史context时，每条消息限制500字符
- **原因**: 防止context过长，避免超过judge模型的context限制
- **影响**: Judge看到的是历史对话的摘要版本

## 2. Judge解释的截断 (Lines 189, 220-221)
```python
"explanation": judge_output[:500]  # Pairwise比较的解释
"weak_explanation": weak_output[:300]  # Score模式的解释
"strong_explanation": strong_output[:300]
```
- **作用**: 保存judge输出时截断解释部分
- **原因**: 仅用于日志记录，实际verdict/scores已经提取
- **影响**: 不影响判断结果，只影响保存的解释文本长度

## 3. 用户Query的截断 (Line 311)
```python
"user_query": task["user_query"][:200]
```
- **作用**: 在结果文件中保存用户query的前200字符
- **原因**: 便于查看，完整query已在原始数据中
- **影响**: 仅影响输出文件的可读性，不影响judge判断

## 重要说明

### ❌ 不会截断的部分：
1. **Weak/Strong模型的响应**: Judge看到的是完整的响应（最多2048 tokens）
2. **当前用户问题**: Judge看到完整的当前问题
3. **Judge的判断过程**: Judge可以输出完整的分析（max_tokens=1024）

### ✅ 会截断的部分：
1. **历史对话context**: 每条历史消息限制500字符
2. **保存的解释文本**: 仅用于记录，不影响判断

## 潜在问题与解决方案

### 问题1: Context截断可能丢失重要信息
**现状**:
- 每条历史消息只保留500字符
- 如果历史回答很长，可能丢失后半部分

**解决方案选项**:
1. 增加截断长度（如1000字符）
2. 使用智能摘要而非简单截断
3. 根据总context长度动态调整

### 问题2: Judge prompt总长度限制
**现状**:
- Context + Question + 2个Responses + Prompt模板
- 可能接近80B模型的context限制

**解决方案**:
1. 监控总token数，动态调整context长度
2. 使用sliding window（只包含最近N轮）
3. 对特别长的响应进行摘要

## 建议配置

```python
# 推荐的截断设置
TRUNCATION_CONFIG = {
    "context_per_message": 1000,    # 历史消息截断长度
    "max_context_turns": 5,         # 最多包含几轮历史
    "response_truncate": None,       # 不截断要评估的响应
    "judge_max_tokens": 1024,        # Judge输出长度
    "save_explanation": 500          # 保存的解释长度
}
```

## 实际影响评估

对于当前数据：
- 平均响应长度: Weak 311 tokens, Strong 600-700 tokens
- 大部分对话 < 10轮
- Context截断影响约20-30%的历史消息

建议：保持现有设置，但可以考虑将context截断从500增加到1000字符。