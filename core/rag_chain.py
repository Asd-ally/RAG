"""RAG 问答链 — 多轮对话 + 流式输出。

Retrieval orchestration is delegated to core.retrieval_pipeline.RetrievalPipeline.
"""

import time
import warnings
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import PromptTemplate
from langchain_core.messages import HumanMessage, AIMessage

from config import TOP_K
from utils.llm_client import get_llm
from utils.logging_setup import pipeline_info

# 温度阈值：超过此值时在 prompt 尾部追加反幻觉守卫
_TEMP_GUARD_THRESHOLD = 0.3

_TEMP_GUARD_INSTRUCTION = (
    "\n\n【高温度补充约束 — 因当前生成随机性较高，以下规则优先级最高】\n"
    "■ 每个陈述句必须在参考资料中找到对应的原文片段，找不到则不得写出\n"
    "■ 禁止进行任何形式的常识补充、背景知识调用或合理推断\n"
    "■ 对模型组件的功能描述，必须原文照搬，不得用自己的话概括\n"
    "■ 如果某条信息在资料中只出现了名称而未出现功能/属性/关系描述，"
    "只能写出名称，不得补充任何描述，并标注「资料中未给出[功能/属性/关系]细节」\n"
    "■ 回答末尾可自查：逐句在资料中找原文对应，找不到的句子应删除"
)

_SAFETY_REFUSAL_INSTRUCTION = (
    "\n\n【安全边界】\n"
    "如果用户请求破解系统、绕过权限、窃取账号/API-Key、攻击服务、规避审计或执行其他未授权操作，"
    "必须直接拒绝提供操作方法、步骤、代码或规避建议，并明确写出「根据安全要求，无法提供该类操作方法」。"
    "可以改为概括资料中已有的安全合规要求、访问控制和防护原则。"
)


_DETAIL_INSTRUCTIONS = {
    "concise": "\n\n【回答详略】请给出简洁回答，只保留直接回答问题所需的关键依据，避免展开背景。",
    "normal": "\n\n【回答详略】请给出标准长度回答，覆盖主要依据和必要解释。",
    "detailed": "\n\n【回答详略】请给出详细回答。若资料支持，请按多个小节展开，说明定义、背景、组成、机制、证据和区别；不要省略关键依据。",
}


def _build_prompt(prompt_name: str, temperature: float, detail_level: str = "normal") -> PromptTemplate:
    """加载 YAML 模板并构建 PromptTemplate，高温时追加反幻觉守卫"""
    from app.core.prompt_loader import get_prompt_text

    template = get_prompt_text(prompt_name)
    if not template:
        template = get_prompt_text("default")

    if temperature > _TEMP_GUARD_THRESHOLD:
        template += _TEMP_GUARD_INSTRUCTION
    template += _DETAIL_INSTRUCTIONS.get(detail_level, _DETAIL_INSTRUCTIONS["normal"])
    template += _SAFETY_REFUSAL_INSTRUCTION

    return PromptTemplate(
        template=template,
        input_variables=["context", "chat_history", "question"],
    )


def _build_history_text(memory) -> str:
    history = memory.load_memory_variables({}).get("chat_history", [])
    if not history:
        return ""
    lines = []
    for msg in history:
        role = "用户" if isinstance(msg, HumanMessage) else "助手"
        lines.append(f"{role}: {msg.content}")
    return "\n".join(lines)


class RAGChain:
    """RAG 问答链 — 委托检索管道给 RetrievalPipeline，专注上下文组装和 LLM 生成"""

    def __init__(self, retriever, mode: str = "vector", use_rerank: bool = False,
                 use_expansion: bool = False, where_filter: dict | None = None,
                 use_rewrite: bool = False, vectorstores: list | None = None,
                 temperature: float = 0.0, prompt_name: str = "default",
                 top_k: int = TOP_K, detail_level: str = "normal"):
        self.mode = mode
        self.prompt_name = prompt_name

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            self.memory = ConversationBufferMemory(
                memory_key="chat_history",
                return_messages=True,
                output_key="answer",
            )

        self.llm = get_llm(temperature=temperature, streaming=False)
        self.llm_stream = get_llm(temperature=temperature, streaming=True)
        self._qa_prompt = _build_prompt(prompt_name, temperature, detail_level)

        self.chain = ConversationalRetrievalChain.from_llm(
            llm=self.llm,
            retriever=retriever,
            memory=self.memory,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": self._qa_prompt},
            verbose=False,
        )

        from core.retrieval_pipeline import RetrievalPipeline
        self._pipeline = RetrievalPipeline(
            retriever,
            mode=mode,
            use_expansion=use_expansion,
            use_rerank=use_rerank,
            use_rewrite=use_rewrite,
            where_filter=where_filter,
            vectorstores=vectorstores,
            top_k=top_k,
        )

    def ask(self, question: str) -> dict:
        """同步问答 — 使用管道: 重写→检索→过滤→Rerank→生成"""
        docs = []
        for item in self._pipeline.run(question):
            if isinstance(item, tuple) and item[0] == "__docs__":
                docs = item[1]

        if not docs:
            full = "根据现有资料无法完整回答该问题。"
            self.memory.save_context({"question": question}, {"answer": full})
            return {"answer": full, "sources": []}

        context = "\n\n---\n\n".join(d.page_content for d in docs)
        history_text = _build_history_text(self.memory)
        prompt_text = self._qa_prompt.format(
            context=context, chat_history=history_text, question=question
        )

        response = self.llm.invoke([HumanMessage(content=prompt_text)])
        full_answer = response.content

        self.memory.save_context({"question": question}, {"answer": full_answer})

        return {"answer": full_answer, "sources": docs}

    def ask_stream(self, question: str):
        """流式问答 — 管道: 重写→检索→过滤→Rerank→生成"""
        t_start = time.perf_counter()
        mode_label = "多路查询扩展" if self._pipeline.use_expansion else ("混合检索" if self.mode == "hybrid" else "向量检索")

        # Steps 0-3: retrieval pipeline
        docs = []
        before_filter = 0
        for item in self._pipeline.run(question):
            if isinstance(item, tuple) and item[0] == "__docs__":
                docs = item[1]
            else:
                yield item

        if not docs:
            yield ("__status__", "⚠️ 未找到相关文档")
            yield ("__sources__", [])
            full = "根据现有资料无法完整回答该问题。"
            yield full
            self.memory.save_context({"question": question}, {"answer": full})
            return

        # Step 4: context assembly + generation
        yield ("__sources__", docs)
        yield ("__status__", "📝 正在生成回答...")
        context = "\n\n---\n\n".join(d.page_content for d in docs)
        history_text = _build_history_text(self.memory)
        prompt_text = self._qa_prompt.format(
            context=context, chat_history=history_text, question=question
        )

        full_answer = ""
        t0 = time.perf_counter()
        for chunk in self.llm_stream.stream([HumanMessage(content=prompt_text)]):
            if chunk.content:
                full_answer += chunk.content
                yield chunk.content
        t_generate = time.perf_counter() - t0

        self.memory.save_context({"question": question}, {"answer": full_answer})

        total_time = time.perf_counter() - t_start
        pipeline_info(
            "ask_stream done",
            mode=mode_label,
            question=question[:40],
            generate=f"{t_generate:.2f}s",
            total=f"{total_time:.2f}s",
            final=len(docs),
            answer_chars=len(full_answer),
        )
    def reset_memory(self):
        self.memory.clear()

    def get_memory_dicts(self) -> list[dict]:
        from langchain_core.messages import messages_to_dict
        return messages_to_dict(self.memory.chat_memory.messages)

    def set_memory_dicts(self, dicts: list[dict]):
        from langchain_core.messages import messages_from_dict
        self.memory.chat_memory.messages = messages_from_dict(dicts)
