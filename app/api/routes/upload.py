from fastapi import APIRouter, UploadFile, File, HTTPException, Query
from typing import Optional
from app.services.data_loader import data_loader_service

router = APIRouter()

@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    try:
        content = await file.read()
        dataset_id, session = data_loader_service.load_file(content, file.filename)
        # Generate initial preview
        preview_data = data_loader_service.get_preview(dataset_id, page=1, page_size=50)
        return {
            "status": "success",
            "dataset_id": dataset_id,
            "name": session.name,
            "filename": session.original_filename,
            "file_type": session.file_type,
            "file_size": preview_data["summary"]["file_size"],
            "preview": preview_data
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
