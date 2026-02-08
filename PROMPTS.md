📄 RAG Prompt Strategy (Gemini 1.5 + ChromaDB)

This document explains how the RAG prompt is constructed and how the system uses Gemini 1.5 together with ChromaDB to answer user questions grounded in PDF content.





🎯 Goal of the Prompt Strategy



Context is retrieved from ChromaDB



Avoids hallucination by staying within outline of the provided text



Produces clear, concise, and helpful answers



Responds consistently across different types of questions



The prompt is designed to be deterministic, and easy to extend.



🧠 RAG Pipeline Overview



User asks a question



The question is embedded using Vertex AI’s embedding model



ChromaDB performs a vector similarity search



Top‑k chunks of text are returned



These chunks are inserted into a structured prompt



Gemini 1.5 generates an answer using only the retrieved context



This ensures the model is not “free‑floating” over frequent but misleading internet posts.



🧩 Prompt Structure

The system uses a three‑part prompt:

* General behavior rules for Gemini
* Matching chunks are inserted based on similarity ranking
* Modification and summarization are applied after insertion
* User question stays with prompt
* Gemini is instructed to stick to found context



