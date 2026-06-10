import os
import hashlib
from typing import List, Any

import chromadb
from sentence_transformers import SentenceTransformer

try:
    from embeddings import EmbeddingPipeline
    from document_loader import load_all_documents
except:
    from RAG.embeddings import EmbeddingPipeline
    from RAG.document_loader import load_all_documents



class ChromaVectorStore:

    def __init__(
        self,
        persist_dir: str = "../../chroma_store",
        collection_name: str = "my_documents",
        embedding_model: str = "all-MiniLM-L6-v2",
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):

        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Load embedding model
        self.model = SentenceTransformer(embedding_model)

        os.makedirs(self.persist_dir, exist_ok=True)

        # Initialize persistent ChromaDB client max_distance
        self.client = chromadb.PersistentClient(
            path=self.persist_dir
        )
        
        # Create / Load collection
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name
        )
        

        print(f"[INFO] Loaded embedding model: {embedding_model}")

    # ---------------------------------------------------------
    # HASHING
    # ---------------------------------------------------------

    @staticmethod
    def generate_hash(text: str) -> str:
        """Generate stable SHA256 hash for text."""

        normalized_text = " ".join(text.strip().split())

        return hashlib.sha256(
            normalized_text.encode("utf-8")
        ).hexdigest()
    
    # ---------------------------------------------------------
    # DUPLICATE CHECK
    # ---------------------------------------------------------

    def chunk_exists(self, chunk_hash: str) -> bool:
        """
        Check whether chunk already exists in collection.
        """

        existing = self.get_collection_count()

        return existing > 0
    
    ## get collection count
    def get_collection_count(self) -> int:
        """Get total number of chunks in collection."""
        existing_ids=set(self.collection.get()["ids"])
        return len(existing_ids)



    # ---------------------------------------------------------
    # BUILD VECTOR STORE 
    # ---------------------------------------------------------

    def build_from_documents(self, documents: List[Any]):

        print(f"[INFO] ChromaDB collection ready: {self.collection_name}")

        print(
            f"[INFO] Building vector store from "
            f"{len(documents)} documents..."
        )

        emb_pipe = EmbeddingPipeline(
            model_name=self.embedding_model,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        # Step 1 — Chunk documents - extract page
        chunks = emb_pipe.chunk_documents(documents)

        if not chunks:
            print("[WARNING] No chunks generated")
            return

        # Step 2 — Generate embeddings
        embeddings = emb_pipe.get_embeddings(chunks)

        unique_ids = []
        unique_documents = []
        unique_embeddings = []
        unique_metadatas = []

        duplicate_count = 0

        # Step 3 — Process chunks 
        for i, chunk in enumerate(chunks):
            # Skip empty chunks
            if not chunk:
                continue

            chunk_text = chunk.page_content #type:ignore


            # Generate unique content hash
            chunk_hash = self.generate_hash(chunk_text)

            # Check duplicates (both in collection AND in current batch)
            if self.chunk_exists(chunk_hash) or chunk_hash in unique_ids:
                duplicate_count += 1
                print(f"[INFO] Duplicate skipped: {chunk_hash[:12]}...")
                continue

            # Store unique chunk
            unique_ids.append(chunk_hash)

            unique_documents.append(chunk_text)

            unique_embeddings.append(
                embeddings[i]
            )

            # Prepare metadata
            metadata = dict(chunk.metadata) # type: ignore
            metadata['doc_index'] = i
            metadata['content_length'] = len(chunk_text) # type: ignore
            unique_metadatas.append(metadata)
            

        # Step 4 — Add unique chunks
        if unique_documents:

            self.collection.add(
                ids=unique_ids,
                embeddings=unique_embeddings,
                documents=unique_documents,
                metadatas=unique_metadatas,
            )

            print(
                f"[INFO] Added "
                f"{len(unique_documents)} "
                f"unique chunks"
            )

        else:
            print("[INFO] No new unique chunks found")

        print(
            f"[INFO] Duplicate chunks skipped: "
            f"{duplicate_count}"
        )

    # ---------------------------------------------------------
    # QUERY
    # ---------------------------------------------------------

    def query(
        self,
        query_text: str,
        top_k: int = 5,
        max_distance: float = 0.7,
    ):

        print(
            f"[INFO] Querying vector store for: "
            f"'{query_text}'"
        )

        # query_embedding = self.model.encode(
        #     [query_text]
        # ).tolist()

        results = self.collection.query(
            query_texts=query_text,
            n_results=top_k,
            include = ["metadatas", "documents", "distances"]
        )

        formatted_results = []

        for i in range(len(results["ids"][0])):

            distance = results["distances"][0][i]   # type: ignore
            # Skip weak matches 
            if distance > max_distance: continue

            formatted_results.append({
                "id": results["ids"][0][i],
                "document": results["documents"][0][i], # type: ignore
                "metadata": results["metadatas"][0][i], # type: ignore
                "distance": results["distances"][0][i], # type: ignore
            })

        return formatted_results

    # ---------------------------------------------------------
    # COLLECTION MANAGEMENT
    # ---------------------------------------------------------

    def delete_collection(self):

        self.client.delete_collection(
            self.collection_name
        )

        print(
            f"[INFO] Deleted collection: "
            f"{self.collection_name}"
        )

    def reset_collection(self):

        self.delete_collection()

        self.collection = (
            self.client.get_or_create_collection(
                name=self.collection_name
            )
        )

        print(
            f"[INFO] Reset collection: "
            f"{self.collection_name}"
        )


# ---------------------------------------------------------
# EXAMPLE USAGE
# ---------------------------------------------------------

if __name__ == "__main__":

    docs = load_all_documents("../../data")

    store = ChromaVectorStore(
        persist_dir="chroma_db",
        collection_name="my_documents",
    )

    store.build_from_documents(docs)

    results = store.query(
        "What are the latest CVEs in the security field?",
        top_k=3
    )

    for result in results:
        print(result)
