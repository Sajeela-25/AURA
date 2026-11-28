
from uuid import uuid4

from app.rag.pdf_loader import load_pdf
from app.rag.cleaner import clean_documents
from app.rag.chunker import chunk_documents

from app.rag.embeddings import (
    generate_embeddings,
    generate_query_embedding
)

from app.rag.vector_store import (
    store_chunks,
    search_chunks,
    delete_document
)

from app.services.llm_service import classify_document


def ingest_pdf(
    pdf_path,
    company_id,
    document_id=None,
    file_hash=None,
    original_filename=None
):
    if not company_id or not company_id.strip():
        raise ValueError("company_id is required.")

    company_id = company_id.strip()
    document_id = document_id or uuid4().hex

    documents = load_pdf(pdf_path)

    if not documents:
        raise ValueError(
            "No pages could be extracted from the PDF."
        )

    cleaned_documents = clean_documents(documents)

    # Prepare a limited text sample for classification.
    classification_parts = []

    for page in cleaned_documents:
        page_text = page.get("text", "")
        page_tables = page.get("tables", [])

        classification_parts.append(
            f"{page_text}\n{page_tables}"
        )

    classification_text = "\n\n".join(
        classification_parts
    )[:12000]

    # Classification is optional.
    # A classification failure must not stop ingestion.
    try:
        detected_category = classify_document(
            classification_text
        )

        print(
            f"[CLASSIFICATION] {pdf_path}: "
            f"{detected_category}",
            flush=True
        )

    except Exception as exc:
        detected_category = None

        print(
            f"[CLASSIFICATION] Failed for {pdf_path}: "
            f"{exc}. Continuing ingestion without a category.",
            flush=True
        )

    chunks = chunk_documents(
        cleaned_documents,
        chunk_size=1200,
        overlap=150
    )

    if not chunks:
        raise ValueError("No chunks were created.")

    texts = [
        chunk.get("embedding_text", chunk["text"])
        for chunk in chunks
    ]

    embeddings = generate_embeddings(texts)

    if not embeddings:
        raise ValueError("No embeddings were generated.")

    delete_document(company_id, document_id)

    store_chunks(
        chunks=chunks,
        embeddings=embeddings,
        company_id=company_id,
        document_id=document_id,
        source=documents[0]["source"],
        detected_category=detected_category,
        file_hash=file_hash,
        original_filename=original_filename
    )

    return {
        "company_id": company_id,
        "document_id": document_id,
        "pages_extracted": len(documents),
        "chunks_created": len(chunks),
        "embedding_dimensions": len(embeddings[0]),
        "detected_category": detected_category
    }


def retrieve_context(
    question,
    company_id,
    top_k=5
):
    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")

    if not company_id or not company_id.strip():
        raise ValueError("company_id is required.")

    query_embedding = generate_query_embedding(question)

    return search_chunks(
        query_embedding=query_embedding,
        company_id=company_id.strip(),
        top_k=top_k
    )
