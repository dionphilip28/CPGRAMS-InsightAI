**CPGRAMS InsightAI – AI-Powered Government Report Intelligence & RAG Platform**

Developed an AI-powered Retrieval-Augmented Generation (RAG) platform to extract, search, and analyze information from 50 CPGRAMS State/UT monthly performance reports. The system converts PDF reports into searchable Markdown documents, processes textual and tabular information, and uses a hybrid retrieval architecture combining FAISS vector search and BM25 keyword search to retrieve relevant context.

Integrated a locally hosted LLM using Ollama for context-aware question answering, conversational follow-ups, and source-grounded responses. Built a Streamlit interface with interactive question answering, ground-truth validation, and RAG performance evaluation.


Key capabilities:
- PDF-to-Markdown document extraction and preprocessing.
- Hybrid retrieval using FAISS and BM25.
- Metadata-aware retrieval for report periods, sections, and tables.
- Context-aware question answering using a locally hosted LLM.
- Conversational memory and follow-up question handling.
- Ground-truth-based answer validation.
- RAG evaluation covering retrieval hit rate, answer correctness, faithfulness, and response latency.
- Performance monitoring and evaluation result exports.


**Suggested technology stack**

Python | Streamlit | LangChain | FAISS | BM25 | Ollama | Qwen 2.5 7B | Sentence Transformers | NLP | RAG | PyMuPDF / Docling
