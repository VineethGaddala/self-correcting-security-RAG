from document_loader import load_all_documents
from vectorstore import ChromaVectorStore


documents = load_all_documents("../../data")
vector_store = ChromaVectorStore(collection_name="CVE_fix_pairs")
if vector_store.collection.count() == 0:
    vector_store.build_from_documents(documents)
else:
    print("loaded all the docs to vector database(Chromadb)")
