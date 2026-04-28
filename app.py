from flask import Flask, request, jsonify
from flask_cors import CORS
import re
import os
import time

from youtube_transcript_api import YouTubeTranscriptApi
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

app = Flask(__name__)
CORS(app)

import os
api_key = os.getenv("GROQ_API_KEY")

# --- Globals ---
chain = None
vector_store = None
current_video_id = None
transcript_text = ""
chunk_count = 0
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

def extract_video_id(url):
    pattern = r'(?:v=|\/)([0-9A-Za-z_-]{11}).*'
    match = re.search(pattern, url)
    return match.group(1) if match else None

def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


@app.route("/load", methods=["POST"])
def load_video():
    global chain, vector_store, current_video_id, transcript_text, chunk_count

    data = request.json
    youtube_url = data.get("url", "")

    if not youtube_url:
        return jsonify({"error": "No URL provided"}), 400

    vid = extract_video_id(youtube_url)
    if not vid:
        return jsonify({"error": "Invalid YouTube URL"}), 400

    try:
        # Step 1: Fetch transcript
        start_time = time.time()
        api = YouTubeTranscriptApi()
        transcript_list = api.list(vid)
        transcript_obj = transcript_list.find_transcript(['en'])
        raw_data = transcript_obj.fetch()

        transcript_parts = []
        for chunk in raw_data:
            if isinstance(chunk, dict):
                transcript_parts.append(chunk.get('text', ''))
            else:
                transcript_parts.append(getattr(chunk, 'text', ''))
        transcript_text = " ".join(transcript_parts)
        transcript_time = time.time() - start_time

        if not transcript_text.strip():
            return jsonify({"error": "Transcript is empty or unavailable"}), 400

        # Step 2: Chunk and embed
        start_time = time.time()
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = splitter.create_documents([transcript_text])
        chunk_count = len(chunks)
        
        vector_store = FAISS.from_documents(chunks, embeddings)
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})
        embedding_time = time.time() - start_time

        # Step 3: Build chain
        start_time = time.time()
        llm = ChatGroq(temperature=0.2, model_name="llama-3.3-70b-versatile")
        prompt = PromptTemplate(
            template="""Answer the question based only on the context provided. Be concise and specific.

Context: {context}

Question: {question}

Answer:""",
            input_variables=['context', 'question']
        )

        chain = (
            RunnableParallel({
                "context": retriever | RunnableLambda(format_docs),
                "question": RunnablePassthrough()
            })
            | prompt
            | llm
            | StrOutputParser()
        )

        # Generate summary
        summary = chain.invoke("Provide a concise summary highlighting the main points and key takeaways from this video.")
        chain_time = time.time() - start_time

        current_video_id = vid

        return jsonify({
            "summary": summary,
            "video_id": vid,
            "stats": {
                "transcript_length": len(transcript_text),
                "chunk_count": chunk_count,
                "transcript_time": round(transcript_time, 2),
                "embedding_time": round(embedding_time, 2),
                "summary_time": round(chain_time, 2)
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/ask", methods=["POST"])
def ask():
    global chain
    if chain is None:
        return jsonify({"error": "No video loaded. Load a video first."}), 400

    data = request.json
    question = data.get("question", "").strip()
    if not question:
        return jsonify({"error": "No question provided"}), 400

    try:
        start_time = time.time()
        
        # Get relevant context chunks
        retriever = vector_store.as_retriever(search_kwargs={"k": 5})
        relevant_docs = retriever.invoke(question)
        
        # Generate answer
        answer = chain.invoke(question)
        response_time = time.time() - start_time
        
        return jsonify({
            "answer": answer,
            "response_time": round(response_time, 2),
            "chunks_used": len(relevant_docs)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/stats", methods=["GET"])
def get_stats():
    if current_video_id is None:
        return jsonify({"error": "No video loaded"}), 400
    
    return jsonify({
        "video_id": current_video_id,
        "transcript_length": len(transcript_text),
        "chunk_count": chunk_count,
        "model": "llama-3.3-70b-versatile",
        "embedding_model": "all-MiniLM-L6-v2"
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)