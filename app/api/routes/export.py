from fastapi import APIRouter, HTTPException, Body
from fastapi.responses import FileResponse
from typing import Dict, Any
from pathlib import Path
from app.services.report_service import report_service
from app.config import settings

router = APIRouter()

@router.post("/reports/{dataset_id}/generate")
async def generate_report(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        return report_service.generate_report(dataset_id, payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/reports/{dataset_id}/download/{filename}")
async def download_report_file(dataset_id: str, filename: str):
    file_path = settings.REPORTS_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Requested report file not found.")
    
    media_types = {
        ".pdf": "application/pdf",
        ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        ".csv": "text/csv",
        ".json": "application/json"
    }
    ext = file_path.suffix.lower()
    media_type = media_types.get(ext, "application/octet-stream")

    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=filename
    )
