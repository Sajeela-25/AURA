
import chromadb

from app.core.config import (
    CHROMA_DIR,
    CHROMA_COLLECTION
)


client = chromadb.PersistentClient(
    path=str(CHROMA_DIR)
)

# One shared collection for all company documents.
collection = client.get_or_create_collection(
    name=CHROMA_COLLECTION,
    metadata={"hnsw:space": "cosine"}
)


def store_chunks(
    chunks,
    embeddings,
    company_id,
    document_id,
    source,
    doc_type=None,
    detected_category=None,
    file_hash=None,
    original_filename=None
):
    """
    Store document chunks in the shared company knowledge base.

    Documents from different companies share one collection
    but remain isolated through company_id filtering.

    File hashes are stored to support company-specific
    duplicate detection.
    """

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    if not chunks:
        return

    ids = []
    documents = []
    metadatas = []

    for chunk, embedding in zip(chunks, embeddings):

        chunk_id = (
            f"{company_id}_{document_id}_"
            f"{chunk['chunk_index']}"
        )

        ids.append(chunk_id)
        documents.append(chunk["text"])

        metadata = {
            "company_id": company_id,
            "document_id": document_id,
            "source": source,
            "section": chunk.get("section", "General"),
            "page_start": chunk["page_start"],
            "page_end": chunk["page_end"],
            "chunk_index": chunk["chunk_index"]
        }

        if doc_type:
            metadata["doc_type"] = doc_type

        if detected_category:
            metadata["detected_category"] = detected_category

        if file_hash:
            metadata["file_hash"] = file_hash

        if original_filename:
            metadata["original_filename"] = original_filename

        metadatas.append(metadata)

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )


def search_chunks(
    query_embedding,
    company_id,
    top_k=5,
    doc_type=None
):
    """
    Search all documents belonging to one company.

    By default, no document category restriction is applied.
    """

    filters = [
        {"company_id": company_id}
    ]

    # Optional legacy filter.
    if doc_type:
        filters.append(
            {"doc_type": doc_type}
        )

    where = (
        filters[0]
        if len(filters) == 1
        else {"$and": filters}
    )

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where,
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    matches = []

    if not results["ids"] or not results["ids"][0]:
        return matches

    for index, chunk_id in enumerate(results["ids"][0]):

        matches.append({
            "id": chunk_id,
            "text": results["documents"][0][index],
            "metadata": results["metadatas"][0][index],
            "distance": results["distances"][0][index]
        })

    return matches


def delete_document(company_id, document_id):
    """
    Delete one document without affecting other documents
    or companies.
    """

    collection.delete(
        where={
            "$and": [
                {"company_id": company_id},
                {"document_id": document_id}
            ]
        }
    )


def find_document_by_hash(company_id, file_hash):
    """
    Find documents with the same file hash
    belonging to the specified company.

    Returns unique document IDs.
    """

    results = collection.get(
        where={
            "$and": [
                {"company_id": company_id},
                {"file_hash": file_hash}
            ]
        },
        include=["metadatas"]
    )

    document_ids = set()

    for metadata in results["metadatas"]:
        document_id = metadata.get("document_id")

        if document_id:
            document_ids.add(document_id)

    return sorted(document_ids)


def update_document_file_hash(
    company_id,
    document_id,
    file_hash,
    original_filename=None
):
    """
    Add a file hash to an already-indexed document.

    Useful for migrating older documents that were
    indexed before hash-based duplicate detection.
    """

    results = collection.get(
        where={
            "$and": [
                {"company_id": company_id},
                {"document_id": document_id}
            ]
        },
        include=["metadatas"]
    )

    if not results["ids"]:
        return 0

    updated_metadatas = []

    for metadata in results["metadatas"]:
        updated_metadata = dict(metadata)
        updated_metadata["file_hash"] = file_hash

        if original_filename:
            updated_metadata["original_filename"] = original_filename

        updated_metadatas.append(updated_metadata)

    collection.update(
        ids=results["ids"],
        metadatas=updated_metadatas
    )

    return len(results["ids"])


def delete_duplicate_documents(
    company_id,
    file_hash,
    keep_document_id
):
    """
    Delete other indexed documents with the same hash
    for one company, retaining the selected document.

    Does not affect other companies.
    """

    document_ids = find_document_by_hash(
        company_id,
        file_hash
    )

    deleted_document_ids = []

    for document_id in document_ids:

        if document_id == keep_document_id:
            continue

        delete_document(
            company_id,
            document_id
        )

        deleted_document_ids.append(document_id)

    return deleted_document_ids
