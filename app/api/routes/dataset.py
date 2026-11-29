from fastapi import APIRouter, HTTPException, Query
from typing import Optional
from app.services.data_loader import data_loader_service

router = APIRouter()

@router.get("/datasets")
async def list_all_datasets():
    return {"datasets": data_loader_service.list_datasets()}

@router.get("/dataset/{dataset_id}")
async def get_dataset_metadata(dataset_id: str):
    try:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        return {
            "dataset_id": dataset_id,
            "name": session.name,
            "filename": session.original_filename,
            "file_type": session.file_type,
            "current_version": session.current_version_id,
            "versions": [v.to_dict() for v in session.versions.values()],
            "dimensions": {"rows": len(df), "columns": df.shape[1]}
        }
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))

@router.get("/dataset/{dataset_id}/preview")
async def get_dataset_preview(
    dataset_id: str,
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=500),
    sort_by: Optional[str] = None,
    sort_dir: str = Query("asc", pattern="^(asc|desc)$"),
    search: Optional[str] = None,
    filter_col: Optional[str] = None,
    filter_val: Optional[str] = None
):
    try:
        return data_loader_service.get_preview(
            dataset_id,
            page=page,
            page_size=page_size,
            sort_by=sort_by,
            sort_dir=sort_dir,
            search=search,
            filter_col=filter_col,
            filter_val=filter_val
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.delete("/dataset/{dataset_id}")
async def delete_dataset(dataset_id: str):
    success = data_loader_service.delete_dataset(dataset_id)
    if not success:
        raise HTTPException(status_code=404, detail="Dataset not found.")
    return {"status": "success", "message": f"Dataset '{dataset_id}' deleted."}
