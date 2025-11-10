import os
import re

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_anthropic import ChatAnthropic
from langchain.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain

DATA_DIR = "data"
DB_DIR = "vectordb"
COLLECTION_NAME = "layerzero_docs"

_vectordb = None
_rag_chain = None


def load_and_chunk_docs():
    """Load all docs from /data and split into chunks."""
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"[DEBUG] Missing data directory at {DATA_DIR}")

    docs = []

    # Load PDFs
    for filename in os.listdir(DATA_DIR):
        path = os.path.join(DATA_DIR, filename)
        if filename.lower().endswith(".pdf"):
            loader = PyPDFLoader(path)
            docs.extend(loader.load())

    # Load markdown / text
    for filename in os.listdir(DATA_DIR):
        path = os.path.join(DATA_DIR, filename)
        if filename.lower().endswith(".md") or filename.lower().endswith(".txt"):
            loader = TextLoader(path, encoding="utf-8")
            docs.extend(loader.load())

    print(f"[DEBUG] Loaded {len(docs)} raw documents from {DATA_DIR}")
    if not docs:
        raise RuntimeError("[DEBUG] No documents loaded. Put LayerZero docs in 'data/'.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
    )
    chunks = splitter.split_documents(docs)
    print(f"[DEBUG] Split into {len(chunks)} chunks")

    if not chunks:
        raise RuntimeError("[DEBUG] No chunks produced from documents.")

    return chunks

def strip_markdown(text: str) -> str:
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)   # bold
    text = re.sub(r'__([^_]+)__', r'\1', text)     # underline
    text = re.sub(r'[*_#>`~]', '', text)           # other markdown marks
    text = re.sub(r'\n{2,}', '\n', text)           # collapse blank lines
    return text.strip()

def build_vectorstore():
    """Create Chroma collection and add documents in safe batches."""
    global _vectordb

    chunks = load_and_chunk_docs()

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectordb = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=DB_DIR,
    )

    batch_size = 100
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        vectordb.add_documents(batch)

    vectordb.persist()
    print("[DEBUG] Vectorstore built and persisted.")

    _vectordb = vectordb
    return vectordb


def get_vectorstore():
    """Load existing Chroma or build a new one."""
    global _vectordb

    if _vectordb is not None:
        return _vectordb

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    if os.path.exists(DB_DIR):
        print("[DEBUG] Loading existing vectorstore from disk.")
        _vectordb = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=DB_DIR,
        )
        return _vectordb

    print("[DEBUG] No existing vectorstore. Building new one...")
    return build_vectorstore()


def build_rag_chain():
    """Create a retrieval-augmented generation chain with correct keys."""
    global _rag_chain

    vectordb = get_vectorstore()
    retriever = vectordb.as_retriever(search_kwargs={"k": 6})

    llm = ChatAnthropic(
        model="claude-sonnet-4-5",
        temperature=0.1,
        max_tokens=600,
    )

    # IMPORTANT:
    # create_stuff_documents_chain expects {context, input}
    # create_retrieval_chain will:
    #  - take {"input": "..."}
    #  - fetch docs via retriever
    #  - pass them as {context} into this prompt
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                "You are an expert and seasoned LayerZero assistant.\n"
                "Answer like a calm, confident LayerZero builder explaining to a smart friend.\n"
                "Answer using ONLY the provided context from official LayerZero materials.\n"
                "Style rules:\n"
                "- Start with one clear sentence that directly answers the question.\n"
                "- Simple sentences.\n"
                "- No markdown formatting, no headings, no asterisks.\n"
                "- Max 5 short bullet points or short paragraphs.\n"
                "- Start with a one-sentence answer, then a few clear points.\n"
                "If the context does not clearly answer, say exactly:\n"
                "\"I am not sure based on the official docs I have.\"\n"
                "Do NOT invent contracts, configs, addresses, chain IDs, or timelines.\n"
                "Defend LayerZero with facts and logic only. No hype.\n"
                ),
            ),
            (
                "human",
                (
                    "Context:\n{context}\n\n"
                    "Question: {input}\n\n"
                    "Answer plainly:"
                ),
            ),
        ]
    )

    stuff_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, stuff_chain)

    _rag_chain = rag_chain
    return rag_chain


def get_rag_chain():
    global _rag_chain
    if _rag_chain is not None:
        return _rag_chain
    return build_rag_chain()


def ask_lz(query: str, history=None) -> str:
    """Entry used by Telegram bot. Supports light conversational context."""
    from traceback import print_exc

    try:
        chain = get_rag_chain()

        # Build a short conversation prefix from recent turns
        history_text = ""
        if history:
            # use last 6 messages (3 Q&A pairs max)
            recent = history[-6:]
            lines = []
            for msg in recent:
                role = "User" if msg["role"] == "user" else "Assistant"
                lines.append(f"{role}: {msg['content']}")
            history_text = "\n".join(lines)

        if history_text:
            full_input = f"{history_text}\n\nCurrent question: {query}"
        else:
            full_input = query

        result = chain.invoke({"input": full_input})

        answer = (result.get("answer") or "").strip()
        if not answer:
            return "I am not sure based on the official docs I have."

        return answer
    except Exception:
        print("[ERROR] Exception in ask_lz:")
        print_exc()
        return "Something broke on my side. Check logs."
