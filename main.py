import os
import requests
import pandas as pd
from io import StringIO, BytesIO
from fastapi import FastAPI, HTTPException

from PyPDF2 import PdfReader
import chromadb
import vertexai
from vertexai.language_models import TextEmbeddingModel

from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.orm import sessionmaker, declarative_base

app = FastAPI()

# -----------------------------
# Database setup
# -----------------------------
DB_URL = os.getenv("DB_URL")
if not DB_URL:
    raise RuntimeError("DB_URL environment variable is required")

DB_TABLE_NAME = os.getenv("DB_TABLE_NAME", "patients") # default fallback

engine = create_engine(DB_URL)
SessionLocal = sessionmaker(bind=engine)
Base = declarative_base()

# Example ORM model
class Patient(Base):
    __tablename__ = DB_TABLE_NAME

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String)
    age = Column(Integer)
    diagnosis = Column(String)

# -----------------------------
# Other environment variables
# -----------------------------
REMOTE_FILE_URL = os.getenv("REMOTE_FILE_URL")
PDF_URL = os.getenv("PDF_URL")
VERTEX_PROJECT_ID = os.getenv("VERTEX_PROJECT_ID")
VERTEX_LOCATION = os.getenv("VERTEX_LOCATION", "us-central1")

# Vertex AI init
if VERTEX_PROJECT_ID:
    vertexai.init(project=VERTEX_PROJECT_ID, location=VERTEX_LOCATION)
    embedding_model = TextEmbeddingModel.from_pretrained("text-embedding-004")
else:
    embedding_model = None

# ChromaDB init
chroma_client = chromadb.Client()
pdf_collection = chroma_client.get_or_create_collection(name="pdf_embeddings")

# -----------------------------
# Existing patient CSV router
# -----------------------------
@app.get("/patient/{patient_id}")
def get_patient(patient_id: int):
    if not REMOTE_FILE_URL:
        raise HTTPException(status_code=500, detail="REMOTE_FILE_URL not set")

    response = requests.get(REMOTE_FILE_URL)
    if response.status_code != 200:
        raise HTTPException(status_code=500, detail="Failed to fetch remote file")

    df = pd.read_csv(StringIO(response.text))

    if "patient_id" not in df.columns:
        raise HTTPException(status_code=500, detail="patient_id column missing")

    patient_df = df[df["patient_id"] == patient_id]

    return {
        "patient_id": patient_id,
        "records": patient_df.to_dict(orient="records")
    }

# -----------------------------
# NEW: Patient data from database
# -----------------------------
@app.get("/db-patient/{patient_id}")
def get_patient_from_db(patient_id: int):
    session = SessionLocal()
    try:
        patient = session.query(Patient).filter(Patient.id == patient_id).first()
        if not patient:
            raise HTTPException(status_code=404, detail="Patient not found")

    return {
        "patient_id": patient_id,
        "records": patient.to_dict(orient="records")
    }

        return {
            "patient_id": patient_id,
            "records": patient_df.to_dict(orient="records")
        }
    finally:
        session.close()

# -----------------------------
# Existing PDF → Embeddings router
# -----------------------------
@app.post("/index-pdf")
def index_pdf():
    if not PDF_URL:
        raise HTTPException(status_code=500, detail="PDF_URL not set")
    if embedding_model is None:
        raise HTTPException(status_code=500, detail="Vertex AI not initialized")

    response = requests.get(PDF_URL)
    if response.status_code != 200:
        raise HTTPException(status_code=500, detail="Failed to download PDF")

    reader = PdfReader(BytesIO(response.content))
    full_text = "\n".join(page.extract_text() or "" for page in reader.pages)

    if not full_text.strip():
        raise HTTPException(status_code=500, detail="No text extracted from PDF")

    chunk_size = 500
    chunks = [
        full_text[i:i + chunk_size]
        for i in range(0, len(full_text), chunk_size)
        if full_text[i:i + chunk_size].strip()
    ]

    embeddings = []
    for chunk in chunks:
        emb = embedding_model.get_embeddings([chunk])[0].values
        embeddings.append(emb)

    ids = [f"pdf_chunk_{i}" for i in range(len(chunks))]
    metadatas = [{"source": "PDF_URL", "index": i} for i in range(len(chunks))]

    pdf_collection.upsert(
        ids=ids,
        documents=chunks,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    return {
        "pdf_url": PDF_URL,
        "chunks_indexed": len(chunks),
        "collection_name": pdf_collection.name,
    }
