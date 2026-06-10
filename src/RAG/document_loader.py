from pathlib import Path
from typing import List, Any
from langchain_community.document_loaders import PyPDFLoader, TextLoader, CSVLoader, JSONLoader
from langchain_community.document_loaders import UnstructuredMarkdownLoader, UnstructuredWordDocumentLoader
from langchain_community.document_loaders import Docx2txtLoader
import pandas as pd

from dotenv import load_dotenv

def load_all_documents(data_dir: str)->List[Any]:
    """
    Loads all the files from the data directory and returns a list of Langchain Document objects.
    Supported: Text, Word, PDF, Excel, CSV, JSON
    """
    data_path=Path(data_dir)
    print(f"[Debug] Data path: {data_path}")

    documents=[]

    #PDF files
    pdf_files=data_path.glob("**/*.pdf")
    try: 
        for pdf_file in pdf_files:
            loader = PyPDFLoader(file_path=str(pdf_file))
            loaded = loader.load()
            documents.extend(loaded)
    except Exception as e:
        print(f"Error Loading pdf files: {e}")

    #Text files
    text_files=data_path.glob("**/*.txt")
    try:
        for text_file in text_files:
            loader = TextLoader(file_path=str(text_file))
            loaded = loader.load()
            documents.extend(loaded)
    except Exception as e:
        print(f"Error Loading text files: {e}")

    #CSV files
    csv_files=data_path.glob("**/*.csv")
    try:
        for csv_file in csv_files:
            loader = CSVLoader(file_path=str(csv_file), encoding="utf-8")
            loaded = loader.load()
            documents.extend(loaded)
    except Exception as e:
        print(f"Error Loading csv files: {e}")

    # Md files
    md_files=data_path.glob("**/*.md")
    try:
        for md_file in md_files:
            loader = UnstructuredMarkdownLoader(file_path=str(md_file), encoding="utf-8")
            loaded = loader.load()
            documents.extend(loaded)
    except Exception as e:
        print(f"Error Loading md files: {e}")

    #Word files
    word_files=data_path.glob("**/*.word")
    try:
        for word_file in word_files:
            loader = UnstructuredWordDocumentLoader(word_file)
            loaded = loader.load()
            documents.extend(loaded)
    except Exception as e:
        print(f"Error Loading word files: {e}")

    #JSON files
    json_files=data_path.glob("**/*.json")
    try:
        for json_file in json_files:
            loader = JSONLoader(json_file, jq_schema=".", text_content=False)
            loaded = loader.load()
            documents.extend(loaded)
    except Exception as e:
        print(f"Error Loading json files: {e}")

    return documents



    
