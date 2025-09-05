import os
from flask import Flask, request, render_template, redirect, url_for, session
from werkzeug.utils import secure_filename
from models import db, Chunk
from PyPDF2 import PdfReader
import google.generativeai as genai
from sentence_transformers import SentenceTransformer, util

# --------------------
# Flask Config
# --------------------
app = Flask(__name__)
app.secret_key = "supersecretkey"
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///pdf_chunks.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

# Initialize DB
db.init_app(app)
with app.app_context():
    db.create_all()

# Load embeddings model once
embed_model = SentenceTransformer('all-MiniLM-L6-v2')

# Configure Gemini API key
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# --------------------
# PDF Processing
# --------------------
def extract_chunks(filepath, chunk_size=500):
    """Reads a PDF and splits text into chunks"""
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""

    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i+chunk_size])

    return chunks

# --------------------
# RAG: Get top chunks using embeddings
# --------------------
def get_top_chunks(query, filename, top_k=3):
    all_chunks = Chunk.query.filter_by(filename=filename).all()
    if not all_chunks:
        return []

    chunk_texts = [c.content for c in all_chunks]
    query_emb = embed_model.encode(query, convert_to_tensor=True)
    chunks_emb = embed_model.encode(chunk_texts, convert_to_tensor=True)

    cos_scores = util.cos_sim(query_emb, chunks_emb)[0]
    top_results = cos_scores.topk(top_k)

    top_chunks = [all_chunks[idx] for idx in top_results.indices.cpu().numpy()]
    return top_chunks

# --------------------
# Routes
# --------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if "pdf_file" not in request.files:
        return "❌ No file part in request!"

    file = request.files["pdf_file"]
    if file.filename == "":
        return "❌ No file selected!"

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Extract and save chunks into DB
    chunks = extract_chunks(filepath)
    for c in chunks:
        db.session.add(Chunk(filename=filename, content=c))
    db.session.commit()

    # Keep only filename + chat history in session
    session["filename"] = filename
    session["messages"] = []

    return redirect(url_for("chat"))

@app.route("/chat", methods=["GET", "POST"])
def chat():
    if "filename" not in session:
        return redirect(url_for("index"))

    if request.method == "POST":
        user_input = request.form["message"]
        session["messages"].append({"role": "user", "content": user_input})

        # Get top chunks from DB using RAG
        top_chunks = get_top_chunks(user_input, session["filename"])
        context = "\n".join([c.content for c in top_chunks])

        # Call Gemini API
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(
            f"Answer the user question based ONLY on the context below.\n\nContext:\n{context}\n\nUser Question: {user_input}"
        )

        bot_reply = response.text if response else "⚠️ No response."
        session["messages"].append({"role": "bot", "content": bot_reply})

    return render_template("chat.html", messages=session["messages"])

# --------------------
# Run
# --------------------
if __name__ == "__main__":
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
    app.run(debug=True)
