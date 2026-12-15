from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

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

model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2") 

# Create embedding
embedding = model.embed_query("What is Generative AI?")



# to check embedding model 

print(len(embedding))
