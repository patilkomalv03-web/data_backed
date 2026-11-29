from fastapi import APIRouter, HTTPException, Body, Query
from typing import Dict, Any, Optional
from app.services.model_recommendation import model_recommendation_service
from app.services.model_training import model_training_service
from app.services.model_evaluation import model_evaluation_service

router = APIRouter()

@router.post("/ml/{dataset_id}/identify-problem")
async def identify_ml_problem(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        target = payload.get("target_variable")
        return model_recommendation_service.identify_problem(dataset_id, target)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/ml/{dataset_id}/catalog")
async def get_model_catalog(dataset_id: str, problem_type: str = Query("Regression")):
    try:
        return {"catalog": model_recommendation_service.get_model_catalog(problem_type)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/ml/{dataset_id}/train")
async def train_models(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        return model_training_service.train_models(dataset_id, payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/ml/{dataset_id}/models")
async def get_trained_models(dataset_id: str):
    try:
        return {"models": model_evaluation_service.get_models(dataset_id)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/ml/{dataset_id}/evaluation/{model_id}")
async def get_single_model_evaluation(dataset_id: str, model_id: str):
    try:
        return model_evaluation_service.get_model_evaluation(dataset_id, model_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.get("/ml/{dataset_id}/compare")
async def compare_all_models(dataset_id: str):
    try:
        return model_evaluation_service.compare_models(dataset_id)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
