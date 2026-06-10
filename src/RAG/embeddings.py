from typing import List, Dict, Any

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import SentenceTransformer


class EmbeddingPipeline:
    """
    A class to process documents by chunking them and generating embeddings for the chunks.
    It uses LangChain's text splitting and HuggingFace embeddings capabilities.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        """
        Initializes the EmbeddingPipeline with a text splitter and an embedding model.

        Args:
            chunk_size: The maximum size of each text chunk.
            chunk_overlap: The number of characters to overlap between consecutive chunks.
            model_name: The name of the Hugging Face model to use for embeddings.
                        Defaults to "sentence-transformers/all-MiniLM-L6-v2".
        """
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            # Common separators for robust splitting
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        self.embeddings_model = HuggingFaceEmbeddings( model_name=model_name )
 
    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        """
        Chunks a list of documents into smaller, overlapping text chunks.

        Args:
            documents: A list of strings, where each string represents a full document.

        Returns:
            A list of strings, where each string is a processed text chunk.
        """
        if not documents:
            return []

        all_chunks = self.splitter.split_documents(documents) #type:ignore
        
        return all_chunks

    def get_embeddings(self, chunks: List[str]) -> List[List[float]]:
        """
        Generates embeddings for a list of text chunks using the specified Hugging Face model.

        Args:
            chunks: A list of strings, where each string is a text chunk.

        Returns:
            A list of lists of floats, where each inner list is the embedding vector
            for the corresponding text chunk. Returns an empty list if no chunks are provided.
        """
        if not chunks:
            return []
        
        texts = [chunk.page_content for chunk in chunks] #type:ignore

        # The embed_documents method directly accepts a list of strings
        embeddings = self.embeddings_model.embed_documents(texts)
        return embeddings

# # Example Usage:
# if __name__ == "__main__":
#     # Sample documents
#     sample_documents = [
#         "LangChain is a framework designed to simplify the creation of applications built upon large language models (LLMs). As an LLM orchestration framework, LangChain helps developers build applications that can: connect LLMs to external data sources, allow LLMs to interact with their environment, and streamline the development and deployment of LLM applications.",
#         "The all-MiniLM-L6-v2 model is a popular choice for sentence embeddings due to its balance of performance and efficiency. It can be used for various tasks like semantic search, clustering, and recommendation systems. It's part of the Sentence-Transformers family.",
#         "Python is a high-level, interpreted, general-purpose programming language. Its design philosophy emphasizes code readability with the use of significant indentation. Python is dynamically-typed and garbage-collected. It supports multiple programming paradigms, including structured (particularly procedural), object-oriented, and functional programming. It is often described as a 'batteries included' language due to its comprehensive standard library.",
#     ]

#     # Initialize the EmbeddingPipeline
#     processor = EmbeddingPipeline(chunk_size=200, chunk_overlap=50)

#     print("--- Chunking Documents ---")
#     document_chunks = processor.chunk_documents(sample_documents)
#     for i, chunk in enumerate(document_chunks):
#         print(f"Chunk {i+1} (length {len(chunk)}): {chunk[:100]}...") # Print first 100 chars
#     print(f"\nTotal chunks generated: {len(document_chunks)}")

#     print("\n--- Generating Embeddings ---")
#     chunk_embeddings = processor.get_embeddings(document_chunks)

#     if chunk_embeddings:
#         print(f"Generated {len(chunk_embeddings)} embeddings.")
#         print(f"Dimension of each embedding: {len(chunk_embeddings[0])}")
#         print("\nFirst 5 values of the first embedding:")
#         print(chunk_embeddings[0][:5])
#     else:
#         print("No embeddings generated.")
