# 测试与评估说明

## 默认回归测试

```bash
py -3.10 -m pytest tests\test_offline_quality.py -q
```

该测试集不依赖完整外部评估流程，覆盖配置校验、API 参数转发、Prompt 加载、来源过滤、Top-K 缓存、流式事件顺序和关键检索管道逻辑。

## 手工检索评估

```bash
py -3.10 tests\integration_retrieval_eval.py
```

输出 Vector / Hybrid 的 Top-1、Top-3、MRR、NDCG。用于比较检索策略调参前后的效果。

## 手工生成评估

```bash
py -3.10 tests\integration_generation_eval.py
```

会调用真实 LLM，评估事实问答、来源命中和边界拒答。运行时间和费用取决于当前模型配置。

## 旧脚本说明

`tests/test_generation.py`、`tests/test_rag.py`、`tests/test_rag_full.py`、`tests/test_rag_llm.py`、`tests/test_retrieval_only.py`、`tests/test_retrieval_v2.py` 是早期脚本式测试，不适合作为默认 pytest 用例直接收集。部分脚本会在导入阶段调用模型或操作 `chroma_test`，Windows 下可能触发 Chroma 文件锁。
