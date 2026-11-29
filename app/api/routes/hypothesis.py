from fastapi import APIRouter, HTTPException, Body
from typing import Dict, Any, List
from app.services.hypothesis_generation import hypothesis_generation_service
from app.services.hypothesis_testing import hypothesis_testing_service

router = APIRouter()

@router.post("/hypothesis/{dataset_id}/generate")
async def generate_hypotheses(dataset_id: str):
    try:
        candidates = hypothesis_generation_service.generate_candidate_hypotheses(dataset_id)
        return {"hypotheses": candidates}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/hypothesis/{dataset_id}/create-custom")
async def create_custom_hypothesis(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        return hypothesis_generation_service.create_custom_hypothesis(dataset_id, payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/hypothesis/{dataset_id}/recommend-test")
async def recommend_statistical_test(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        indep = payload.get("independent_variable")
        dep = payload.get("dependent_variable")
        return hypothesis_testing_service.recommend_test(dataset_id, indep, dep)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/hypothesis/{dataset_id}/run")
async def run_hypothesis_test(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        return hypothesis_testing_service.run_test(dataset_id, payload)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/hypothesis/{dataset_id}/correct-pvalues")
async def correct_multiple_testing(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        results = payload.get("results", [])
        method = payload.get("method", "benjamini_hochberg")
        return {"adjusted_results": hypothesis_testing_service.apply_multiple_testing_correction(results, method)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
