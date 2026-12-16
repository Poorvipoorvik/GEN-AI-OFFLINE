from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS

# setp 1 : load example file store into documents
loader = PyPDFLoader(r"C:\Users\p3055\OneDrive\Desktop\GenAI\chatbotproject\documents\example (1).pdf")

documents = loader.load()

print(len(documents))

#step2 : convert document to chunks

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=500
)

# let us load chunks

mychunks = text_splitter.split_documents(documents)

# to check chunks

print("Total chunks:", len(mychunks))

print("First chunk:")
print(mychunks[0].page_content)

print("First chunk metadata:")
print(mychunks[0].metadata)

#step 3 : create embedding model 

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2") 


# to check embedding model 

print(embeddings)

# Step 4: Create FAISS database


# Create FAISS index
index = faiss.IndexFlatL2(
    len(embeddings.embed_query("hello world"))
)

# Create vector store
vector_store = FAISS(
    embedding_function=embeddings,
    index=index,
    docstore=InMemoryDocstore(),
    index_to_docstore_id={}
)


# setp 5 : store our chunks into vector database

vector_store.add_documents(mychunks)
print("sucessfully created vector database")

# step 6 : store vector store [db] parmanently

vector_store.save_local("sample_doc _index")
print("sucessfully stored vector database locally")

# Save FAISS database

import os

folder_path = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "sample_doc_index"
)

vector_store.save_local(folder_path)

print("Database saved successfully!")
print("Saved location:", folder_path)