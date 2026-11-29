from fastapi import APIRouter, HTTPException, Body
from typing import Dict, Any
from app.services.data_cleaning import data_cleaning_service

router = APIRouter()

@router.post("/cleaning/{dataset_id}/preview")
async def preview_cleaning_operation(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        action = payload.get("action")
        params = payload.get("params", {})
        return data_cleaning_service.preview_cleaning(dataset_id, action, params)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/cleaning/{dataset_id}/apply")
async def apply_cleaning_operation(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        action = payload.get("action")
        params = payload.get("params", {})
        return data_cleaning_service.apply_cleaning(dataset_id, action, params)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/cleaning/{dataset_id}/undo")
async def undo_last_cleaning(dataset_id: str):
    try:
        return data_cleaning_service.undo_cleaning(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/cleaning/{dataset_id}/reset")
async def reset_cleaning_to_original(dataset_id: str):
    try:
        return data_cleaning_service.reset_cleaning(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/cleaning/{dataset_id}/history")
async def get_cleaning_history(dataset_id: str):
    try:
        return {"history": data_cleaning_service.get_history(dataset_id)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
