import re
from pathlib import Path

from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.tools import tool
from langchain_text_splitters import RecursiveCharacterTextSplitter

DOCUMENTS = Path(__file__).parent / "documents"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 4
MAX_DISTANCE = 1.5


class LocalEmbeddings(Embeddings):
    def __init__(self):
        self.model = DefaultEmbeddingFunction()

    def embed_documents(self, texts):
        return [vector.tolist() for vector in self.model(texts)]

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def load_documents():
    documents = []
    for file in sorted(DOCUMENTS.glob("*.md")):
        text = file.read_text(encoding="utf-8")
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        documents.append(Document(page_content=text, metadata={"source": file.name}))
    return documents


def build_store(chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    chunks = splitter.split_documents(load_documents())

    counter = {}
    for chunk in chunks:
        name = chunk.metadata["source"]
        counter[name] = counter.get(name, 0) + 1
        chunk.metadata["part"] = counter[name]

    store = Chroma(collection_name="kitchen_documents", embedding_function=LocalEmbeddings())
    store.reset_collection()
    store.add_documents(chunks)
    return store


def make_search_tool(store):
    @tool
    def search_documents(question: str) -> str:
        """Search the recipes and the restaurant rules (substitutions, allergies, order
        priority, waiting time, approval, equipment). Returns text with its source."""
        results = store.similarity_search_with_score(question, k=TOP_K)
        parts = [f"[{doc.metadata['source']}, part {doc.metadata['part']}]\n{doc.page_content}"
                 for doc, distance in results if distance <= MAX_DISTANCE]
        return "\n\n".join(parts) if parts else "No document about this was found."

    return search_documents
