
from flask import Flask
from flask import request
from flask import jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
import os
from google import genai


app = Flask(__name__)

# Load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

# Load FAISS database
new_vector_store = FAISS.load_local(
    r"C:\Users\p3055\OneDrive\Desktop\GenAI\chatbotproject\sample_doc_index",
    embeddings,
    allow_dangerous_deserialization=True
)

@app.route("/sample", methods=['POST'])
def chatbot_api():

    # Step 1: Read question from Postman
    data = request.get_json(silent=True) or {}
    question = data.get("sample_question")

    if not question:
        return jsonify({"error": "Please provide sample_question"}), 400

    # Step 2: Convert question into vector
    question_vector = embeddings.embed_query(question)

    # Step 3: Search relevant chunk in FAISS
    context = new_vector_store.similarity_search_by_vector(
        question_vector,
        k=1
    )

    # Step 4: Prepare context
    context = "\n".join([doc.page_content for doc in context])

    # Step 5: Create prompt
    prompt = f"""
    You are a helpful PDF assistant.

    Answer the question using only the given context.
    If the answer is not available in the context,
    say "I could not find the answer in the provided PDF."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """
    # Step 6: Connect Gemini and pass prompt

    client = genai.Client(
        api_key="your_actual_api_key"
    )

    response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
    )

    answer = response.text

    # Step 7: Return generated answer
    return jsonify({"response": answer})


if __name__ == "__main__":
    print("Starting Flask application...")
    app.run(debug=True)
