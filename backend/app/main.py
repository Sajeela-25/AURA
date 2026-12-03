
import httpx
from fastapi import Response
import hashlib
import re
import time
from pathlib import Path
from typing import Annotated
from uuid import uuid4


from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel, Field

from app.rag.rag_service import ingest_pdf

from app.rag.answer_service import answer_question

from app.rag.vector_store import (
    find_document_by_hash
)

from app.core.config import UPLOAD_DIR


app = FastAPI(title="AURA API")


class AskRequest(BaseModel):
    question: str = Field(
        min_length=1,
        max_length=4000
    )

    top_k: int = Field(
        default=20,
        ge=1,
        le=20
    )

class SpeakRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=3000
    )

def calculate_file_hash(file_path):
    """
    Calculate SHA256 hash of a file.
    Reads the file in small blocks to avoid
    loading the entire PDF into memory.
    """

    sha256 = hashlib.sha256()

    with Path(file_path).open("rb") as file:
        while content := file.read(1024 * 1024):
            sha256.update(content)

    return sha256.hexdigest()


@app.get("/")
def home():
    return {"message": "AURA API is running"}


@app.post("/companies/{company_id}/documents")
async def upload_documents(
    company_id: str,
    files: Annotated[list[UploadFile], File()]
):
    company_id = company_id.strip()

    if not company_id:
        raise HTTPException(
            status_code=400,
            detail="company_id is required"
        )

    if not files:
        raise HTTPException(
            status_code=400,
            detail="Select at least one PDF"
        )

    safe_company_id = re.sub(
        r"[^a-zA-Z0-9_-]",
        "_",
        company_id
    )

    company_dir = Path(UPLOAD_DIR) / safe_company_id
    company_dir.mkdir(parents=True, exist_ok=True)

    results = []

    for uploaded_file in files:
        original_filename = uploaded_file.filename or "upload.pdf"

        if Path(original_filename).suffix.lower() != ".pdf":
            results.append({
                "filename": original_filename,
                "status": "failed",
                "error": "Only PDF files are supported"
            })

            await uploaded_file.close()
            continue

        document_id = uuid4().hex
        saved_path = company_dir / f"{document_id}.pdf"
        started = time.perf_counter()

        print(
            f"[UPLOAD] {original_filename}: processing started",
            flush=True
        )

        try:
            with saved_path.open("wb") as destination:
                while content := await uploaded_file.read(1024 * 1024):
                    destination.write(content)

            if saved_path.stat().st_size == 0:
                raise ValueError("Uploaded PDF is empty")

            # Calculate SHA256 before ingestion.
            file_hash = calculate_file_hash(saved_path)

            # Check duplicates only within this company.
            existing_documents = find_document_by_hash(
                company_id=company_id,
                file_hash=file_hash
            )

            if existing_documents:
                saved_path.unlink(missing_ok=True)

                elapsed = time.perf_counter() - started

                print(
                    f"[UPLOAD] {original_filename}: duplicate skipped",
                    flush=True
                )

                results.append({
                    "filename": original_filename,
                    "status": "duplicate_skipped",
                    "message": (
                        "This document has already been uploaded "
                        "for this company."
                    ),
                    "existing_document_id": existing_documents[0],
                    "processing_time_seconds": round(elapsed, 2)
                })

                continue

            # New document: process normally.
            ingest_result = ingest_pdf(
                pdf_path=saved_path,
                company_id=company_id,
                document_id=document_id,
                file_hash=file_hash,
                original_filename=original_filename
            )

            elapsed = time.perf_counter() - started

            print(
                f"[UPLOAD] {original_filename}: complete in {elapsed:.1f}s",
                flush=True
            )

            results.append({
                **ingest_result,
                "filename": original_filename,
                "status": "ready",
                "file_hash": file_hash,
                "processing_\time_seconds": round(elapsed, 2)
            })

        except Exception as exc:
            elapsed = time.perf_counter() - started

            # Remove partially uploaded files on failure.
            if saved_path.exists():
                saved_path.unlink()

            print(
                f"[UPLOAD] {original_filename}: failed after "
                f"{elapsed:.1f}s: {exc}",
                flush=True
            )

            results.append({
                "document_id": document_id,
                "filename": original_filename,
                "detected_category": None,
                "status": "failed",
                "error": str(exc)
            })

        finally:
            await uploaded_file.close()

    return {
        "company_id": company_id,
        "documents": results
    }


@app.post("/companies/{company_id}/ask")
def ask_company(
    company_id: str,
    request: AskRequest
):
    company_id = company_id.strip()

    if not company_id:
        raise HTTPException(
            status_code=400,
            detail="company_id is required"
        )

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        result = answer_question(
            question=question,
            company_id=company_id,
            top_k=request.top_k
        )

        sources = []
        seen_sources = set()

        for source in result.get("sources", []):

            source_key = (
                source.get("document_id"),
                source.get("page_start"),
                source.get("page_end")
            )

            if source_key in seen_sources:
                continue

            seen_sources.add(source_key)

            sources.append({
                "document_id": source.get("document_id"),
                "filename": source.get("filename"),
                "detected_category": source.get("detected_category"),
                "page_start": source.get("page_start"),
                "page_end": source.get("page_end")
            })

        return {
            "company_id": company_id,
            "question": question,
            "answer": result["answer"],
            "sources": sources,
            "chunks_retrieved": len(result.get("sources", []))
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc)
        )

    except Exception as exc:
        print(
            f"[ASK ERROR] Company {company_id}: {exc}",
            flush=True
        )

        raise HTTPException(
            status_code=500,
            detail="An error occurred while processing the question."
        )
@app.post(
    "/companies/{company_id}/speak",
    responses={
        200: {
            "content": {
                "audio/wav": {
                    "schema": {
                        "type": "string",
                        "format": "binary"
                    }
                }
            }
        }
    }
)
async def speak_company(company_id: str, request: SpeakRequest):
    company_id = company_id.strip()
    text = request.text.strip()

    if not company_id:
        raise HTTPException(
            status_code=400,
            detail="company_id is required"
        )

    if not text:
        raise HTTPException(
            status_code=400,
            detail="Text cannot be empty"
        )

    try:
        async with httpx.AsyncClient(timeout=600.0) as client:
            voice_response = await client.post(
                "http://127.0.0.1:8001/synthesize",
                json={
                    "company_id": company_id,
                    "text": text
                }
            )
    except httpx.RequestError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Could not connect to the OpenVoice service: {exc}"
        )

    if voice_response.status_code != 200:
        raise HTTPException(
            status_code=voice_response.status_code,
            detail=voice_response.text
        )

    return Response(
        content=voice_response.content,
        media_type="audio/wav",
        headers={
            "Content-Disposition": 'inline; filename="aura_answer.wav"'
        }
    )

def custom_openapi():
    if app.openapi_schema:
        return app.openapi_schema

    schema = get_openapi(
        title=app.title,
        version="1.0.0",
        routes=app.routes,
        openapi_version="3.0.3"
    )

    operation = schema["paths"][
        "/companies/{company_id}/documents"
    ]["post"]

    request_schema = operation["requestBody"]["content"][
        "multipart/form-data"
    ]["schema"]

    schema_name = request_schema["$ref"].split("/")[-1]
    body_schema = schema["components"]["schemas"][schema_name]

    body_schema["properties"]["files"] = {
        "type": "array",
        "items": {
            "type": "string",
            "format": "binary"
        }
    }

    app.openapi_schema = schema
    return app.openapi_schema


app.openapi = custom_openapi
