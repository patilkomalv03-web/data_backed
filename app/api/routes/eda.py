from fastapi import APIRouter, HTTPException, Query, Body
from typing import Optional, Dict, Any
from app.services.eda_service import eda_service
from app.services.data_understanding import data_understanding_service

router = APIRouter()

# Data Understanding
@router.get("/data-understanding/{dataset_id}")
async def get_data_understanding(dataset_id: str):
    try:
        return data_understanding_service.analyze_structure(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/data-understanding/{dataset_id}/override-type")
async def override_column_type(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        col = payload.get("column_name")
        new_type = payload.get("new_type")
        return data_understanding_service.override_column_type(dataset_id, col, new_type)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# EDA Endpoints
@router.get("/eda/{dataset_id}/overview")
async def get_eda_overview(dataset_id: str):
    try:
        return eda_service.get_overview(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/eda/{dataset_id}/statistics")
async def get_eda_statistics(dataset_id: str):
    try:
        return eda_service.get_statistics(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/eda/{dataset_id}/correlation")
async def get_eda_correlation(dataset_id: str, method: str = Query("pearson", pattern="^(pearson|spearman|kendall)$")):
    try:
        return eda_service.get_correlation(dataset_id, method=method)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/eda/{dataset_id}/missing-values")
async def get_eda_missing_values(dataset_id: str):
    try:
        return eda_service.get_missing_values(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/eda/{dataset_id}/outliers")
async def get_eda_outliers(dataset_id: str):
    try:
        return eda_service.get_outliers(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/eda/{dataset_id}/distribution")
async def get_eda_distribution(dataset_id: str, column: str = Query(...), bins: int = Query(20, ge=5, le=100)):
    try:
        return eda_service.get_distribution(dataset_id, column, bins_count=bins)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/eda/{dataset_id}/relationship")
async def get_eda_relationship(dataset_id: str, x: str = Query(...), y: str = Query(...), group: Optional[str] = None):
    try:
        return eda_service.get_relationship(dataset_id, x, y, group)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/eda/{dataset_id}/datetime")
async def get_eda_datetime(dataset_id: str, dt_col: str = Query(...), num_col: Optional[str] = None):
    try:
        return eda_service.get_datetime_analysis(dataset_id, dt_col, num_col)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
