import os
import re
import glob

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = "Data"
DB_DIR = "qdrant_db"
COLLECTION_NAME = "rag_eval"


def data_load_transcript():
    docs = []
    for path in glob.glob(f"{DATA_DIR}/*.vtt"):
        lines = []
        for line in open(path):
            line = line.strip()
            if not line or line == "WEBVTT" or "-->" in line:
                continue
            lines.append(line)
        text = " ".join(lines)

        match = re.search(r"Session[ _]*(\d+)", path)
        session = match.group(1)if match else "unknown"

        docs.append(Document(page_content = text, metadata={"session" : session}))
    return docs


def load_data():

    embeddings = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs = {"device" : "cpu"},
        encode_kwargs = {"normalize_embeddings" : True}
        )
    
    clinet = QdrantClient(path = DB_DIR)

    if clinet.collection_exists(COLLECTION_NAME):
        return QdrantVectorStore(
            client=clinet,
            collection_name=COLLECTION_NAME,
            embedding=embeddings
        )
    clinet.close()

    docs = data_load_transcript()

    chunk = RecursiveCharacterTextSplitter(
        chunk_overlap=100,
        chunk_size=500
    ).split_documents(docs)

    return QdrantVectorStore.from_documents(
        documents = chunk,
        embedding= embeddings,
        path = DB_DIR,
        collection_name = COLLECTION_NAME
    )

def retriever_helper():
    return load_data().as_retriever(search_kwargs={"k" : 5})


if __name__ == "__main__":
    retriever = retriever_helper()
    result = retriever.invoke("what is regression testing")
    for r in result:
        print(f"[session{r.metadata['session']}] {r.page_content[:150]}...\n")

