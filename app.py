import csv
import io
import json
import os
import pickle
import re
import time
import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

warnings.filterwarnings("ignore", category=DeprecationWarning)

# ============================================================
# 1. CONFIGURATION
# ============================================================

VECTOR_DIR = "./vector_store"
CHUNKS_PATH = "./saved_data/chunks.pkl"
BENCHMARK_PATH = Path("./benchmark/qa.json")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "qwen2.5:7b"

TOP_K = 5
FAISS_WEIGHT = 0.5
BM25_WEIGHT = 0.5
MAX_CONTEXT_CHUNKS = 8
MAX_HISTORY_TURNS = 4

# ============================================================
# 2. CACHED RESOURCE LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading embedding model & vector store...")
def load_resources():
    if not os.path.exists(CHUNKS_PATH):
        raise FileNotFoundError(f"Chunks file not found: {CHUNKS_PATH}")

    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    if not os.path.exists(VECTOR_DIR):
        raise FileNotFoundError(f"FAISS index not found: {VECTOR_DIR}")

    vector_store = FAISS.load_local(
        VECTOR_DIR,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    faiss_retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": TOP_K},
    )

    bm25_retriever = BM25Retriever.from_documents(chunks)
    bm25_retriever.k = TOP_K

    ensemble_retriever = EnsembleRetriever(
        retrievers=[faiss_retriever, bm25_retriever],
        weights=[FAISS_WEIGHT, BM25_WEIGHT],
    )

    llm = ChatOllama(model=LLM_MODEL, temperature=0.1)
    judge = ChatOllama(model=LLM_MODEL, temperature=0.0)

    return chunks, ensemble_retriever, llm, judge


# ============================================================
# 3. PROMPT TEMPLATES
# ============================================================

PROMPT_TEMPLATE = """
You are an analytical assistant answering questions about
Government of India CPGRAMS Monthly Reports.

Answer the user's question using ONLY the information provided
in the retrieved context.

STRICT INSTRUCTIONS:

1. Use only facts explicitly available in the context.
2. Do not invent numbers, dates, state names, rankings, or explanations.
3. Preserve the exact reporting period mentioned in the context.
4. Pay attention to the annexure and subsection headings.
5. Do not mix data from different months, years, or reporting periods.
6. If multiple tables contain similar figures, identify which table
   answers the question.
7. Preserve numerical values exactly as provided.
8. For questions asking for a list or comparison, present the
   information in a structured table where possible.
9. If the context does not contain sufficient information, clearly
   state that the information could not be found in the retrieved
   context. Do not substitute data from another period.
10. Mention the source PDF filename and annexure/section wherever
    available.
11. Do not interpret missing or malformed table columns by guessing.

RETRIEVED CONTEXT:

{context}

USER QUESTION:

{question}

ANSWER:
"""

prompt = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"],
)

GT_PROMPT = PromptTemplate(
    input_variables=["context", "question", "expected_answer"],
    template="""You validate benchmark ground truth against source report excerpts.

Source context:
{context}

Benchmark question:
{question}

Expected (gold) answer:
{expected_answer}

Is the expected answer correct and supported by the sources?
- valid: clearly supported
- invalid: contradicted or unsupported
- needs_review: partial / ambiguous

Return ONLY JSON:
{{"status":"valid"|"invalid"|"needs_review","support_score":0-10,"issues":"<short>","evidence_span":"<short quote or n/a>"}}
""",
)

RAG_GEN_PROMPT = PromptTemplate(
    input_variables=["question", "expected_answer", "generated_answer", "retrieved_context"],
    template="""Score RAG output against validated ground truth and retrieved evidence.

Question: {question}
Validated expected answer: {expected_answer}
Generated answer: {generated_answer}
Retrieved evidence:
{retrieved_context}

Return ONLY JSON:
{{"answer_correctness":0-10,"faithfulness_to_retrieval":0-10,"notes":"<short>"}}
""",
)


# ============================================================
# 4. HELPERS (chat + retrieval + eval)
# ============================================================

def parse_json(raw: str) -> dict | None:
    raw = (raw or "").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


def dataframe_to_benchmark(df: pd.DataFrame) -> list[dict]:
    cols = {c.lower().strip(): c for c in df.columns}
    id_col = cols.get("question_id") or cols.get("id")
    q_col = cols.get("question")
    a_col = cols.get("expected_answer") or cols.get("answer")
    if not q_col or not a_col:
        raise ValueError("Need columns: question, expected_answer (optional: question_id)")

    rows = []
    for i, row in df.iterrows():
        qid = str(row[id_col]).strip() if id_col is not None else str(i + 1)
        rows.append(
            {
                "id": qid,
                "question": str(row[q_col]).strip(),
                "expected_answer": str(row[a_col]).strip(),
            }
        )
    return rows


def load_benchmark() -> list[dict]:
    if not BENCHMARK_PATH.exists():
        return []
    return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))


def save_benchmark(rows: list[dict]):
    BENCHMARK_PATH.parent.mkdir(parents=True, exist_ok=True)
    BENCHMARK_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


def load_uploaded_benchmark(uploaded) -> list[dict]:
    name = uploaded.name.lower()
    if name.endswith(".json"):
        data = json.loads(uploaded.read().decode("utf-8"))
        return dataframe_to_benchmark(pd.DataFrame(data))
    if name.endswith(".csv"):
        return dataframe_to_benchmark(pd.read_csv(uploaded))
    if name.endswith((".xlsx", ".xls")):
        return dataframe_to_benchmark(pd.read_excel(uploaded))
    raise ValueError("Unsupported file type")


def rewrite_question(question: str, chat_history: list, llm) -> str:
    if not chat_history:
        return question

    recent_history = chat_history[-MAX_HISTORY_TURNS:]
    history_text = ""
    for i, turn in enumerate(recent_history, start=1):
        history_text += f"""
Turn {i}:
User: {turn['question']}
Assistant: {turn['answer']}
"""

    rewrite_prompt = f"""
You are a question-rewriting assistant for a CPGRAMS
Government Reports RAG chatbot.

Your task is to convert the latest user question into a
standalone question using the conversation history.

CONVERSATION HISTORY:
{history_text}

LATEST USER QUESTION:
{question}

INSTRUCTIONS:
1. Resolve references such as "it", "they", "that state",
   "what about pending", and similar follow-ups.
2. Preserve the reporting period, State/UT, and metric
   when they are clearly established by the conversation.
3. If the latest question introduces a new State/UT,
   reporting period, or topic, respect the new information.
4. Do not answer the question.
5. Do not introduce facts that are not in the conversation.
6. If the question is already standalone, retain its meaning.
7. Return only the rewritten question.

STANDALONE QUESTION:
"""

    response = llm.invoke(rewrite_prompt)
    rewritten = str(response.content).strip()
    return rewritten if rewritten else question


def format_context(docs) -> str:
    parts = []
    for i, doc in enumerate(docs, start=1):
        metadata = doc.metadata
        source = os.path.basename(str(metadata.get("source", "Unknown source")))
        chunk_id = metadata.get("chunk_id", "Unknown")
        content_type = metadata.get("content_type", "text")
        section = metadata.get("section", "Unknown section")
        content = doc.page_content

        parts.append(f"""
[Source {i}]

Report: {source}

Chunk ID: {chunk_id}

Content Type: {content_type}

Section: {section}

Content:
{content}
""")
    return "\n\n".join(parts)


def retrieve_metadata_tables(question: str, chunks, max_results: int = 6):
    query = question.lower()

    months = [
        "january", "february", "march", "april",
        "may", "june", "july", "august",
        "september", "october", "november", "december",
    ]

    month = next((m for m in months if re.search(rf"\b{m}\b", query)), None)
    year_match = re.search(r"\b20\d{2}\b", query)
    year = year_match.group(0) if year_match else None

    if not month or not year:
        return []

    requested_topics = []
    if any(w in query for w in ["receipt", "receipts", "received", "registered"]):
        requested_topics.append("receipts")
    if any(w in query for w in ["pending", "pendency", "backlog"]):
        requested_topics.append("pending")
    if any(w in query for w in ["disposal", "disposals", "disposed", "redressed"]):
        requested_topics.append("disposals")

    requested_state = None
    for state in ["maharashtra", "bihar", "uttar pradesh", "west bengal"]:
        if state in query:
            requested_state = state
            break

    candidates = []
    for doc in chunks:
        if doc.metadata.get("content_type") != "table":
            continue

        section = str(doc.metadata.get("section", "")).lower()
        if month not in section or year not in section:
            continue

        score = 0
        if not requested_topics:
            score += 1

        for topic in requested_topics:
            if topic == "receipts" and "receipt" in section:
                score += 10
            elif topic == "pending" and ("pending" in section or "pendency" in section):
                score += 10
            elif topic == "disposals" and ("disposal" in section or "redress" in section):
                score += 10

        if score == 0:
            continue

        content = doc.page_content.lower()
        if requested_state and requested_state in content:
            score += 3

        candidates.append((score, doc))

    candidates.sort(key=lambda x: x[0], reverse=True)

    results = []
    seen = set()
    for score, doc in candidates:
        key = (
            str(doc.metadata.get("source", "")),
            str(doc.metadata.get("chunk_id", "")),
        )
        if key not in seen:
            seen.add(key)
            results.append(doc)
        if len(results) >= max_results:
            break

    return results


def retrieve_docs(question: str, chunks, ensemble_retriever, chat_history: list, llm):
    """Shared retrieval used by chat and RAG eval."""
    rewritten_question = rewrite_question(question, chat_history, llm)
    hybrid_docs = ensemble_retriever.invoke(rewritten_question)
    table_docs = retrieve_metadata_tables(rewritten_question, chunks, max_results=6)

    combined = table_docs + hybrid_docs
    unique_docs = []
    seen = set()
    for doc in combined:
        key = (
            str(doc.metadata.get("source", "")),
            str(doc.metadata.get("chunk_id", "")),
        )
        if key not in seen:
            seen.add(key)
            unique_docs.append(doc)

    return unique_docs[:MAX_CONTEXT_CHUNKS], rewritten_question


def keyword_hit(expected: str, docs) -> bool:
    gold = re.sub(r"\s+", " ", (expected or "").lower()).strip()
    if not gold:
        return False
    # Prefer distinctive number/name fragments from the gold answer
    tokens = re.findall(r"[a-z]+|\d[\d,]*", gold)
    needles = [t for t in tokens if len(t) >= 3][:6]
    if not needles:
        needles = [gold[:80]]
    blob = "\n".join(d.page_content.lower() for d in docs)
    return all(n in blob for n in needles[:3]) if len(needles) >= 3 else any(n in blob for n in needles)


def generate_answer(question: str, chunks, ensemble_retriever, llm, chat_history: list):
    retrieved_docs, rewritten_question = retrieve_docs(
        question, chunks, ensemble_retriever, chat_history, llm
    )

    if not retrieved_docs:
        return "No relevant information was retrieved.", [], rewritten_question, []

    context = format_context(retrieved_docs)
    final_prompt = prompt.format(context=context, question=question)

    response = llm.invoke(final_prompt)
    answer = response.content

    if not answer or not str(answer).strip():
        answer = (
            "The LLM returned an empty response. "
            "Please check the Ollama model and try again."
        )

    sources = sorted({
        os.path.basename(str(doc.metadata.get("source", "Unknown")))
        for doc in retrieved_docs
    })

    return answer, sources, rewritten_question, retrieved_docs


# ============================================================
# 5. STREAMLIT APP
# ============================================================

def main():
    st.set_page_config(
        page_title="CPGRAMS Hybrid RAG Chatbot",
        page_icon="📜",
        layout="wide",
    )

    st.title("📜 CPGRAMS Hybrid RAG Chatbot")
    st.caption(
        "Government of India CPGRAMS Monthly Reports • FAISS + BM25 Hybrid Retrieval • Qwen 2.5"
    )

    with st.sidebar:
        st.header("Settings & Info")
        st.markdown(f"""
        **Embedding model:** `{EMBEDDING_MODEL}`  
        **LLM:** `{LLM_MODEL}`  
        **Retrieval:** FAISS ({FAISS_WEIGHT}) + BM25 ({BM25_WEIGHT})  
        **Top-K:** {TOP_K}  
        **Max context chunks:** {MAX_CONTEXT_CHUNKS}
        """)
        st.divider()
        show_debug = st.checkbox("Show retrieval debug info", value=False)
        clear_btn = st.button("Clear conversation", type="secondary", width='content')
        clear_eval = st.button("Clear eval results", width='content')
        st.divider()
        st.markdown(
            "Ask questions about receipts, disposals, pendency, "
            "State/UT rankings, and monthly trends from the indexed CPGRAMS reports."
        )

    try:
        chunks, ensemble_retriever, llm, judge = load_resources()
    except Exception as e:
        st.error(f"Failed to load resources: {e}")
        st.stop()

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "gt_results" not in st.session_state:
        st.session_state.gt_results = {}
    if "rag_results" not in st.session_state:
        st.session_state.rag_results = []

    if clear_btn:
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.rerun()
    if clear_eval:
        st.session_state.gt_results = {}
        st.session_state.rag_results = []
        st.rerun()

    benchmark = load_benchmark()
    tab_chat, tab_gt, tab_rag = st.tabs(
        ["Chat", "1 · Ground-truth validation", "2 · RAG performance"]
    )

    # ---------- CHAT (history only) ----------
    with tab_chat:
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander("Sources"):
                        for src in msg["sources"]:
                            st.write(f"- {src}")
                if msg["role"] == "assistant" and show_debug and msg.get("rewritten"):
                    with st.expander("Debug – rewritten question"):
                        st.code(msg["rewritten"])

    # ---------- GROUND TRUTH ----------
    with tab_gt:
        st.markdown(
            """
**Ground-truth validation** checks whether sample Q&A pairs are correct
*according to the original reports*. Bad gold answers are flagged here and
**must not** be used to score RAG.
"""
        )

        uploaded = st.file_uploader(
            "Upload benchmark (CSV, Excel, or JSON)",
            type=["csv", "xlsx", "xls", "json"],
            key="benchmark_upload",
        )
        if uploaded:
            try:
                benchmark = load_uploaded_benchmark(uploaded)
                save_benchmark(benchmark)
                st.session_state.gt_results = {}
                st.session_state.rag_results = []
                st.success(f"Loaded {len(benchmark)} pairs → `{BENCHMARK_PATH}`")
            except Exception as e:
                st.error(f"Could not parse file: {e}")

        if benchmark:
            st.dataframe(pd.DataFrame(benchmark), width='content')
        else:
            st.info("Upload your sample Q&A file to begin.")

        if benchmark and st.button("Validate all ground-truth pairs", type="primary"):
            progress = st.progress(0.0)
            for i, item in enumerate(benchmark):
                qid = str(item.get("id") or i + 1)
                docs_q, _ = retrieve_docs(item["question"], chunks, ensemble_retriever, [], llm)
                docs_a, _ = retrieve_docs(item["expected_answer"], chunks, ensemble_retriever, [], llm)
                merged = {id(d): d for d in docs_q + docs_a}
                ctx = format_context(list(merged.values()))
                raw = judge.invoke(
                    GT_PROMPT.format(
                        context=ctx,
                        question=item["question"],
                        expected_answer=item["expected_answer"],
                    )
                )
                data = parse_json(raw.content) or {
                    "status": "needs_review",
                    "support_score": None,
                    "issues": "Judge returned invalid JSON",
                    "evidence_span": "",
                }
                data.update({
                    "id": qid,
                    "question": item["question"],
                    "expected_answer": item["expected_answer"],
                })
                st.session_state.gt_results[qid] = data
                progress.progress((i + 1) / len(benchmark))
            st.success("Ground-truth validation finished.")

        if benchmark:
            rows = []
            for i, item in enumerate(benchmark):
                qid = str(item.get("id") or i + 1)
                r = st.session_state.gt_results.get(qid, {})
                rows.append({
                    "id": qid,
                    "status": r.get("status", "not_run"),
                    "support_score": r.get("support_score"),
                    "issues": r.get("issues", ""),
                    "question": item["question"][:100],
                })
            st.dataframe(pd.DataFrame(rows), width='content')

            ids = [str(item.get("id") or i + 1) for i, item in enumerate(benchmark)]
            pick = st.selectbox("Override item", ids)
            override = st.selectbox("Mark as", ["valid", "invalid", "needs_review"])
            if st.button("Apply override"):
                item = next(
                    (b for i, b in enumerate(benchmark) if str(b.get("id") or i + 1) == pick),
                    {},
                )
                base = st.session_state.gt_results.get(pick, {"id": pick})
                note = (base.get("issues") or "").strip()
                if "[human override]" not in note:
                    note = (note + " [human override]").strip()
                base.update({
                    "status": override,
                    "issues": note,
                    "question": item.get("question"),
                    "expected_answer": item.get("expected_answer"),
                })
                st.session_state.gt_results[pick] = base
                st.rerun()

            valid_n = sum(1 for r in st.session_state.gt_results.values() if r.get("status") == "valid")
            invalid_n = sum(1 for r in st.session_state.gt_results.values() if r.get("status") == "invalid")
            review_n = sum(1 for r in st.session_state.gt_results.values() if r.get("status") == "needs_review")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Valid gold", valid_n)
            c2.metric("Invalid gold", invalid_n)
            c3.metric("Needs review", review_n)
            c4.metric("Not run", max(0, len(benchmark) - len(st.session_state.gt_results)))

            buf = io.StringIO()
            fields = ["id", "status", "support_score", "issues", "evidence_span", "question", "expected_answer"]
            w = csv.DictWriter(buf, fieldnames=fields)
            w.writeheader()
            for r in st.session_state.gt_results.values():
                w.writerow({k: r.get(k, "") for k in fields})
            st.download_button(
                "Download ground-truth CSV",
                buf.getvalue(),
                file_name="ground_truth_validation.csv",
                mime="text/csv",
                disabled=not st.session_state.gt_results,
            )

    # ---------- RAG PERFORMANCE ----------
    with tab_rag:
        st.markdown(
            """
**RAG performance** scores your hybrid system only on pairs marked **valid**.

- Retrieval hit: distinctive gold tokens appear in retrieved chunks
- Generation: correctness vs gold + faithfulness to retrieved context
- Latency: retrieve + generate time

Invalid / unvalidated gold is excluded so bad benchmarks cannot tank scores.
"""
        )

        valid_items, excluded = [], []
        for i, item in enumerate(benchmark):
            qid = str(item.get("id") or i + 1)
            status = st.session_state.gt_results.get(qid, {}).get("status")
            if status == "valid":
                valid_items.append({**item, "id": qid})
            else:
                excluded.append({"id": qid, "gt_status": status or "not_validated"})

        st.write(f"Eligible: **{len(valid_items)}** · Excluded: **{len(excluded)}**")
        if excluded:
            with st.expander("Excluded from RAG scoring"):
                st.dataframe(pd.DataFrame(excluded), width='content')

        if not valid_items:
            st.warning("Mark at least one pair as **valid** in tab 1 first.")
        elif st.button("Run RAG evaluation on valid pairs only", type="primary"):
            st.session_state.rag_results = []
            progress = st.progress(0.0)
            for i, item in enumerate(valid_items):
                t0 = time.perf_counter()
                answer, sources, rewritten, docs = generate_answer(
                    item["question"], chunks, ensemble_retriever, llm, []
                )
                latency_ms = (time.perf_counter() - t0) * 1000
                hit = keyword_hit(item["expected_answer"], docs)
                ctx = format_context(docs) if docs else ""

                scores = parse_json(
                    judge.invoke(
                        RAG_GEN_PROMPT.format(
                            question=item["question"],
                            expected_answer=item["expected_answer"],
                            generated_answer=answer,
                            retrieved_context=ctx,
                        )
                    ).content
                ) or {
                    "answer_correctness": None,
                    "faithfulness_to_retrieval": None,
                    "notes": "Judge returned invalid JSON",
                }

                st.session_state.rag_results.append({
                    "id": item["id"],
                    "question": item["question"],
                    "rewritten": rewritten,
                    "retrieval_hit": hit,
                    "answer_correctness": scores.get("answer_correctness"),
                    "faithfulness_to_retrieval": scores.get("faithfulness_to_retrieval"),
                    "latency_ms": round(latency_ms, 1),
                    "notes": scores.get("notes", ""),
                    "generated_answer": answer,
                    "sources": ", ".join(sources),
                })
                progress.progress((i + 1) / len(valid_items))

        results = st.session_state.rag_results
        if results:
            hits = [1 if r["retrieval_hit"] else 0 for r in results]
            corr = [r["answer_correctness"] for r in results if r["answer_correctness"] is not None]
            faith = [r["faithfulness_to_retrieval"] for r in results if r["faithfulness_to_retrieval"] is not None]
            lats = [r["latency_ms"] for r in results]

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Retrieval hit rate", f"{sum(hits)/len(hits)*100:.0f}%")
            m2.metric("Avg correctness", f"{sum(corr)/len(corr):.1f}/10" if corr else "—")
            m3.metric("Avg faithfulness", f"{sum(faith)/len(faith):.1f}/10" if faith else "—")
            m4.metric("Avg latency", f"{sum(lats)/len(lats):.0f} ms")

            st.dataframe(pd.DataFrame([{
                "id": r["id"],
                "retrieval_hit": r["retrieval_hit"],
                "answer_correctness": r["answer_correctness"],
                "faithfulness": r["faithfulness_to_retrieval"],
                "latency_ms": r["latency_ms"],
                "notes": r["notes"],
            } for r in results]), width='content')

            if show_debug:
                with st.expander("Per-question generated answers"):
                    for r in results:
                        st.markdown(f"**{r['id']}** — rewritten: `{r['rewritten']}`")
                        st.write(r["generated_answer"])
                        st.caption(f"Sources: {r['sources']}")
                        st.divider()

            out = io.StringIO()
            fields = [
                "id", "question", "rewritten", "retrieval_hit",
                "answer_correctness", "faithfulness_to_retrieval",
                "latency_ms", "notes", "generated_answer", "sources",
            ]
            w = csv.DictWriter(out, fieldnames=fields)
            w.writeheader()
            for r in results:
                w.writerow({k: r.get(k, "") for k in fields})
            st.download_button(
                "Download RAG performance CSV",
                out.getvalue(),
                file_name=f"rag_performance_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
            )

    # ---------- Chat input LAST (bottom of page) ----------
    question = st.chat_input("Ask a question about CPGRAMS reports...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        try:
            answer, sources, rewritten, _docs = generate_answer(
                question,
                chunks,
                ensemble_retriever,
                llm,
                st.session_state.chat_history,
            )
        except Exception as e:
            answer = f"Error: {str(e)}"
            sources = []
            rewritten = question

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "rewritten": rewritten,
        })
        st.session_state.chat_history.append({
            "question": question,
            "answer": answer,
        })
        if len(st.session_state.chat_history) > MAX_HISTORY_TURNS:
            st.session_state.chat_history = st.session_state.chat_history[-MAX_HISTORY_TURNS:]
        st.rerun()

if __name__ == "__main__":
    main()