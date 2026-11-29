from fastapi import APIRouter, HTTPException, Body
from typing import Dict, Any
from app.services.preprocessing import preprocessing_service

router = APIRouter()

@router.post("/preprocessing/{dataset_id}/configure")
async def configure_preprocessing(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        return preprocessing_service.configure_preprocessing(dataset_id, payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
