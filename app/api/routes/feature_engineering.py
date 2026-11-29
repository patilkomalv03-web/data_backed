from fastapi import APIRouter, HTTPException, Body
from typing import Dict, Any
from app.services.feature_engineering import feature_engineering_service

router = APIRouter()

@router.post("/features/{dataset_id}/preview")
async def preview_feature_engineering(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        op_type = payload.get("operation")
        params = payload.get("params", {})
        return feature_engineering_service.preview_feature(dataset_id, op_type, params)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/features/{dataset_id}/create")
async def create_feature_engineering(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        op_type = payload.get("operation")
        params = payload.get("params", {})
        return feature_engineering_service.apply_feature(dataset_id, op_type, params)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
