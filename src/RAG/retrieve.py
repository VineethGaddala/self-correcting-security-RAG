import os
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder

try:
    from RAG.vectorstore import ChromaVectorStore
except:
    from vectorstore import ChromaVectorStore



load_dotenv()

class RAGSearch:

    def __init__( self, persist_dir: str = "../../chroma_store", collection_name: str = "CVE_fix_pairs", embedding_model: str = "all-MiniLM-L6-v2", reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2" ):

        self.vectorstore = ChromaVectorStore( persist_dir=persist_dir, collection_name=collection_name, embedding_model=embedding_model)
        collection_count = self.vectorstore.get_collection_count()
            # print(collection_count)

        if collection_count == 0:
            print("[INFO] Empty ChromaDB collection found. ")
        else:
            print(f"[INFO] Loaded existing ChromaDB collection with {collection_count} chunks")

        self.reranker = CrossEncoder(reranker_model)
        print(f"[INFO] Reranker initialized: {reranker_model}")



    def retrieve_docs(self, query: str, top_k: int = 5, max_distance: float = 1.0 ) -> str:

        # Fetch more candidates initially to improve re-ranking quality
        initial_top_k = top_k * 3
        results = self.vectorstore.query(query_text=query, top_k=initial_top_k, max_distance=max_distance)
        texts = []
        for result in results:
            if result.get("document"):
                texts.append(result["document"])

        if not texts:
            return ("No sufficiently relevant documents found.")

        # Calculate similarity scores using CrossEncoder
        cross_inp = [[query, text] for text in texts]
        scores = self.reranker.predict(cross_inp)

        # Combine texts with their new re-ranked scores
        text_score_pairs = list(zip(texts, scores))
        # Sort by score in descending order
        text_score_pairs.sort(key=lambda x: x[1], reverse=True)

        print("[DEBUG] Re-ranked results:")
        ranked_texts = []
        for text, score in text_score_pairs[:top_k]:
            ranked_texts.append(text)
            # Print truncated text for debugging
            print(f"  Score: {score:.4f} | Text: {text[:50]}...")

        retrieved_docs = "\n\n".join(ranked_texts)

        print(retrieved_docs)

        return retrieved_docs 

