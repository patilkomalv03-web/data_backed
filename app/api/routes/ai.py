from fastapi import APIRouter, HTTPException, Body
from typing import Dict, Any, List
from app.services.gemini_service import gemini_service
from app.services.data_loader import data_loader_service
from app.services.data_understanding import data_understanding_service

router = APIRouter()

@router.post("/ai/{dataset_id}/insights")
async def get_dataset_ai_insights(dataset_id: str):
    try:
        preview = data_loader_service.get_preview(dataset_id, page=1, page_size=20)
        understanding = data_understanding_service.analyze_structure(dataset_id)
        insights = gemini_service.interpret_dataset(preview["summary"], understanding["columns"])
        return {"insights": insights}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/ai/{dataset_id}/interpret-hypothesis")
async def interpret_hypothesis_result(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        test_result = payload.get("test_result", {})
        return {"interpretation": gemini_service.interpret_hypothesis_result(test_result)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/ai/{dataset_id}/interpret-model")
async def interpret_model_performance(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        model_record = payload.get("model_record", {})
        return {"interpretation": gemini_service.interpret_model_performance(model_record)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/ai/{dataset_id}/chat")
async def ai_chat_assistant(dataset_id: str, payload: Dict[str, Any] = Body(...)):
    try:
        message = payload.get("message", "")
        context = payload.get("context", {})
        history = payload.get("history", [])
        
        # Enrich context with dataset name and summary if available
        try:
            sess = data_loader_service.get_dataset(dataset_id)
            context["dataset_name"] = sess.name
            context["current_version"] = sess.current_version_id
            context["rows"] = len(sess.current_df)
            context["columns"] = sess.current_df.shape[1]
        except Exception:
            pass

        reply = gemini_service.chat_assistant(message, context, history)
        return {"reply": reply}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
