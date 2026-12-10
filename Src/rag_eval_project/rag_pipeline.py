from Src.rag_eval_project.retriever import retriever_helper
from Src.rag_eval_project.generator import generator
from sentence_transformers import CrossEncoder
from langsmith import traceable


reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L2-v2",
    device="cpu"
    )

retriever = retriever_helper()

@traceable(run_type="chain", name="rag_pipeline")
def rag_pipeline(query:str) -> dict:
    "generator the context for the query from context"
    documents_retrieved = retriever.invoke(query)
    documents = [doc.page_content for doc in documents_retrieved]
    rerank_docs = reranker.rank(query, documents, top_k=3, return_documents=True)
    response = [ doc["text"] for doc in rerank_docs]
    context_answer = generator(query, response)
    return {
        "query" : query,
        "output" : context_answer,
        "documents"  : documents,
        "rerank_docs" : response
    }


if __name__ == "__main__":
    query = "what are llm leader?"
    result = rag_pipeline(query)
    print(query)
    print(result["output"][:300])