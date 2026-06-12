# RAG 系统测试体系

本文档定义本项目的验收测试分层、运行命令和当前适用标准。当前项目是个人本地 FastAPI RAG，测试目标优先保证：文档可入库、检索稳定、生成基于上下文、域外问题拒答、前端不易崩溃。

## 1. 测试分层

```text
数据层测试 -> 检索层测试 -> 生成层测试 -> 端到端验收 -> 非功能测试
```

## 2. 当前项目测试入口

快速验收：

```powershell
python run_acceptance.py
```

完整验收：

```powershell
python run_acceptance.py --full
```

不调用 LLM/API 的本地验收：

```powershell
python run_acceptance.py --skip-llm
```

## 3. 数据层测试

默认离线测试：

```powershell
python -m pytest
```

覆盖内容：

- 知识库元数据完整性
- 文档 source/type 是否缺失
- 重复块比例
- 知识库统计与 SQLite 元数据一致性
- 上传临时文件路径唯一和安全
- 对话来源序列化安全

验收标准：

- 默认测试全部通过
- 知识库非空
- source/type 不缺失
- 短块比例低于 2%
- 无重复前缀块

## 4. 检索层测试

运行：

```powershell
python tests\integration_retrieval_eval.py
```

当前指标：

- Vector Top-1
- Vector Top-3 query hit
- Vector expected-source recall
- Hybrid Top-1
- Hybrid Top-3 query hit
- Hybrid expected-source recall

当前优秀标准：

- Hybrid Top-1 >= 90%
- Hybrid Top-3 query hit >= 95%
- Hybrid expected-source recall >= 85%

## 5. 生成层测试

运行：

```powershell
python tests\integration_generation_eval.py
```

覆盖内容：

- 事实问答
- 来源命中
- 域外拒答
- 平均延迟

当前优秀标准：

- Fact answer pass >= 90%
- Fact source pass >= 90%
- Boundary refusal >= 95%
- 本地个人版平均延迟建议 <= 5s

## 6. OFD/RAG 专项验收

抽样运行：

```powershell
python tests\integration_ofd_rag_acceptance.py --limit 6
```

完整运行：

```powershell
python tests\integration_ofd_rag_acceptance.py --all
```

覆盖内容：

- RAG 全称、核心作用
- 通用大模型企业落地痛点
- RAG 四大环节
- OFD/PDF/Word 数据预处理
- 文档解析异常
- 向量嵌入作用
- OFD 应用行业和场景
- OFD 解析核心标准
- 域外问题拒答

注意：如果要做严格的政企 OFD 项目验收，应限定搜索来源或单独建立 OFD/RAG 专项知识库，避免其他知识库文档交叉污染来源。

## 7. 端到端测试

人工验收建议：

- 启动服务：`python start.py`
- 打开：`http://127.0.0.1:8000`
- 上传 TXT/PDF/DOCX/XLSX/PPTX/OFD
- 提问基础事实问题
- 提问跨段落总结问题
- 提问知识库没有的问题
- 新建/切换/删除对话
- 长问题输入后检查页面是否撑开
- 回答期间切换页面，确认回答不中断

## 8. 非功能测试

当前个人本地版重点：

- 前端 HTTP 探活返回 200
- 回答时页面不崩溃
- 长消息自动折叠
- 历史对话可持久化
- 导入任务后台执行
- 切换页面不终止回答

生产版目标：

- 并发用户测试
- 72 小时稳定性测试
- 权限管理
- 敏感信息脱敏
- Prompt 注入防护
- 向量库备份和恢复
- 运行状态监控和错误告警

## 9. 典型失败定位

| 现象 | 常见原因 | 优化方向 |
| --- | --- | --- |
| 回答幻觉 | 检索结果不相关或上下文不足 | 提高检索精确率、收紧提示词、加强拒答 |
| 答非所问 | 分块差、检索错、重排序错 | 优化分块、调 Top-K、调整 rerank |
| 回答不完整 | 关键片段未召回 | 增大候选数、使用 hybrid、优化 chunk |
| 来源污染 | 多主题文档混入上下文 | 限定搜索来源、来源感知裁剪 |
| 页面闪烁 | 前端轮询或流式渲染过频 | 增大轮询间隔、减少重复渲染、限制局部更新范围 |
| 切换残影 | 历史消息或局部状态未及时清理 | 统一页面状态更新入口、切换视图时重置临时渲染状态 |
