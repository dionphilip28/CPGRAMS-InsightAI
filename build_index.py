from langchain_core.documents import Document
import os
import re
import glob
import pickle
import json
from datetime import datetime
import re
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# =====================================================
# 1. CONFIGURATION
# =====================================================

INPUT_DIR = "./Extracted Reports"
VECTOR_DIR = "./vector_store"
DATA_DIR = "./saved_data"
CHUNKS_PATH = os.path.join(DATA_DIR, "chunks.pkl")

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

os.makedirs(VECTOR_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


# =====================================================
# 2. LOAD MARKDOWN DOCUMENTS
# =====================================================

def load_markdown_documents(input_dir):

    markdown_files = sorted(
        glob.glob(os.path.join(input_dir, "*.md"))
    )

    if not markdown_files:
        raise FileNotFoundError(
            f"No Markdown files found in {input_dir}"
        )

    documents = []

    print(f"Markdown files found: {len(markdown_files)}")

    for file_path in markdown_files:

        filename = os.path.basename(file_path)

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        if not content.strip():
            print(f"Skipping empty file: {filename}")
            continue

        metadata = {
            "source": filename,
            "source_pdf": os.path.splitext(filename)[0] + ".pdf",
            "file_path": file_path
        }

        documents.append(
            Document(
                page_content=content,
                metadata=metadata
            )
        )

        print(
            f"Loaded: {filename} | "
            f"Characters: {len(content):,}"
        )

    return documents


# =====================================================
# 3. PREPROCESSING
# =====================================================

def preprocess_documents(documents):

    processed_documents = []

    for doc in documents:

        text = doc.page_content

        # Normalize line endings
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Remove trailing spaces from each line
        text = "\n".join(
            line.strip() for line in text.split("\n")
        )

        # Collapse excessive blank lines
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Preserve headings, table rows and numerical values
        text = text.strip()

        if text:
            processed_documents.append(
                Document(
                    page_content=text,
                    metadata=doc.metadata.copy()
                )
            )

    print(
        f"\nDocuments after preprocessing: "
        f"{len(processed_documents)}"
    )

    return processed_documents


# =====================================================
# 4. CHUNKING
# =====================================================

def create_chunks(documents):
    print("Applying table-aware chunking...")

    chunks = table_aware_chunking(
        documents,
        chunk_size=1000,
        chunk_overlap=200
    )

    print("Total chunks created:", len(chunks))

    table_chunks = [chunk for chunk in chunks if chunk.metadata.get("content_type") == "table"]

    text_chunks = [chunk for chunk in chunks if chunk.metadata.get("content_type") == "text"]

    print("Table chunks:", len(table_chunks))
    print(f"\nTotal chunks created: {len(chunks)}")

    return chunks


# =====================================================
# 5. GENERATE EMBEDDINGS AND BUILD FAISS
# =====================================================

def build_faiss_index(chunks, embeddings):

    print("\nAdding section metadata to searchable chunk content...")
    searchable_chunks = []

    for doc in chunks:
        metadata = doc.metadata
        source = os.path.basename(
            str(metadata.get("source", "Unknown"))
        )
        section = metadata.get("section", "Unknown section")
        content_type = metadata.get("content_type", "text")

        searchable_content = f"""
Report: {source}

Section: {section}

Content Type: {content_type}

Document Content:
{doc.page_content}
"""

        enriched_doc = Document(
            page_content=searchable_content,
            metadata=metadata.copy()
        )

        searchable_chunks.append(enriched_doc)

    print("Searchable chunks created:", len(searchable_chunks))

    print("\nGenerating embeddings and building FAISS index...")

    vector_store = FAISS.from_documents(
        searchable_chunks,
        embeddings
    )

    vector_store.save_local(VECTOR_DIR)

    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(searchable_chunks, f)

    print("FAISS index saved to:", VECTOR_DIR)
    print("Enriched chunks saved to:", CHUNKS_PATH)

# =====================================================
# 6. SAVE CHUNKS AND CONFIGURATION
# =====================================================

def save_chunks(chunks):

    chunks_path = os.path.join(DATA_DIR, "chunks.pkl")

    with open(chunks_path, "wb") as f:
        pickle.dump(chunks, f)

    print(f"Chunks saved to: {chunks_path}")

def save_config():

    config = {
        "embedding_model": EMBEDDING_MODEL,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "total_pdfs": len(
            glob.glob(os.path.join(INPUT_DIR, "*.md"))
        ),
        "created_at": datetime.now().isoformat(),
        "vector_store": VECTOR_DIR
    }

    config_path = os.path.join(
        DATA_DIR, "index_config.json"
    )

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print(f"Configuration saved to: {config_path}")


def is_markdown_table_separator(line):
    """Identify Markdown table separator rows."""
    return bool(
        re.match(
            r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$",
            line
        )
    )

def table_aware_chunking(documents, chunk_size=1000, chunk_overlap=200):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n# ", "\n\n", "\n", ". ", " ", ""],
        add_start_index=True
    )

    final_chunks = []

    for document in documents:

        lines = document.page_content.splitlines()

        # Always store headings as (level, heading_text)
        current_headings = []
        normal_text = []
        i = 0

        def get_section():
            return " > ".join(
                heading_text for _, heading_text in current_headings
            )

        def flush_normal_text():

            if not normal_text:
                return

            text = "\n".join(normal_text).strip()

            if text:
                temp_doc = Document(
                    page_content=text,
                    metadata=document.metadata.copy()
                )

                split_docs = text_splitter.split_documents([temp_doc])

                for split_doc in split_docs:
                    split_doc.metadata["content_type"] = "text"
                    split_doc.metadata["section"] = get_section()
                    final_chunks.append(split_doc)

            normal_text.clear()

        while i < len(lines):

            line = lines[i].strip()

            # Detect Markdown headings
            if line.startswith("#"):

                flush_normal_text()

                level = len(line) - len(line.lstrip("#"))
                heading = line.lstrip("#").strip()

                while current_headings and current_headings[-1][0] >= level:
                    current_headings.pop()

                current_headings.append((level, heading))

                normal_text.append(lines[i])
                i += 1
                continue

            # Detect Annexure headings without Markdown #
            annexure_matches = re.findall(
                r"Annexure\s+\d+(?:\.\d+)?\s*:[^|]+?(?=Annexure\s+\d+(?:\.\d+)?\s*:|$)",
                line,
                flags=re.IGNORECASE
            )

            if annexure_matches:

                flush_normal_text()
                current_headings.clear()

                for heading in annexure_matches:
                    current_headings.append((2, heading.strip()))

                normal_text.append(lines[i])
                i += 1
                continue

            # Detect Markdown tables
            is_table = (
                "|" in line
                and i + 1 < len(lines)
                and is_markdown_table_separator(lines[i + 1])
            )

            if not is_table:
                normal_text.append(lines[i])
                i += 1
                continue

            # Process table
            flush_normal_text()

            table_header = [lines[i], lines[i + 1]]
            i += 2

            table_rows = []

            while i < len(lines) and "|" in lines[i]:
                if lines[i].strip():
                    table_rows.append(lines[i])
                i += 1

            section_context = get_section()

            table_context = (
                f"Document: {document.metadata.get('source_pdf', '')}\n"
                f"Section: {section_context}\n"
                f"Table column headers:\n"
                + "\n".join(table_header)
            )

            current_rows = []

            for row in table_rows:

                candidate_rows = current_rows + [row]

                candidate_text = (
                    table_context + "\n" + "\n".join(candidate_rows)
                )

                if current_rows and len(candidate_text) > chunk_size:

                    table_text = (
                        table_context + "\n" + "\n".join(current_rows)
                    )

                    metadata = document.metadata.copy()
                    metadata["content_type"] = "table"
                    metadata["section"] = section_context

                    final_chunks.append(
                        Document(
                            page_content=table_text,
                            metadata=metadata
                        )
                    )

                    current_rows = [row]

                else:
                    current_rows.append(row)

            if current_rows:

                table_text = (
                    table_context + "\n" + "\n".join(current_rows)
                )

                metadata = document.metadata.copy()
                metadata["content_type"] = "table"
                metadata["section"] = section_context

                final_chunks.append(
                    Document(
                        page_content=table_text,
                        metadata=metadata
                    )
                )

        flush_normal_text()

    # Assign unique chunk IDs
    for chunk_id, chunk in enumerate(final_chunks):
        chunk.metadata["chunk_id"] = chunk_id

    return final_chunks

# =====================================================
# 7. MAIN EXECUTION
# =====================================================

def main():

    print("=" * 60)
    print("STATE REPORT HYBRID RAG - INDEX BUILDING")
    print("=" * 60)

    # Load documents
    documents = load_markdown_documents(INPUT_DIR)

    # Preprocess
    processed_documents = preprocess_documents(documents)

    # Chunk
    chunks = create_chunks(processed_documents)

    if not chunks:
        raise ValueError("No chunks were generated.")

    # Load embedding model
    print("\nLoading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # Build enriched FAISS index and save searchable chunks
    build_faiss_index(chunks, embeddings)

    # Save configuration
    save_config()

    print("\n" + "=" * 60)
    print("INDEX BUILDING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Documents processed: {len(processed_documents)}")
    print(f"Total chunks: {len(chunks)}")


if __name__ == "__main__":
    main()