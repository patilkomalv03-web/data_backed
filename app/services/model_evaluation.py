from typing import Dict, Any, List, Optional
from app.services.data_loader import data_loader_service
from app.utils.helpers import sanitize_for_json

class ModelEvaluationService:
    def get_models(self, dataset_id: str) -> List[Dict[str, Any]]:
        session = data_loader_service.get_dataset(dataset_id)
        return sanitize_for_json([m["record"] for m in session.trained_models.values()])

    def get_model_evaluation(self, dataset_id: str, model_id: str) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        if model_id not in session.trained_models:
            raise ValueError(f"Model '{model_id}' not found in trained models.")
        return sanitize_for_json(session.trained_models[model_id]["record"])

    def compare_models(self, dataset_id: str) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        models = [m["record"] for m in session.trained_models.values()]

        if not models:
            return {"comparison_table": [], "best_model": None}

        first_task = models[0].get("task_type", "Regression")
        comparison = []

        for m in models:
            metrics = m.get("metrics", {})
            entry = {
                "model_id": m.get("model_id"),
                "model_name": m.get("model_name"),
                "task_type": m.get("task_type"),
                "validation_score": m.get("validation_score"),
                "training_time": m.get("training_time_seconds"),
                "best_params": m.get("best_params")
            }
            if "Classification" in first_task:
                entry.update({
                    "primary_metric": "Accuracy",
                    "primary_score": metrics.get("accuracy"),
                    "f1_score": metrics.get("f1_score"),
                    "roc_auc": metrics.get("roc_auc"),
                    "precision": metrics.get("precision"),
                    "recall": metrics.get("recall")
                })
            elif "Regression" in first_task:
                entry.update({
                    "primary_metric": "R² Score",
                    "primary_score": metrics.get("r2_score"),
                    "rmse": metrics.get("rmse"),
                    "mae": metrics.get("mae"),
                    "mape": metrics.get("mape"),
                    "adjusted_r2": metrics.get("adjusted_r2")
                })
            else:
                entry.update({
                    "primary_metric": "Silhouette Score",
                    "primary_score": metrics.get("silhouette_score"),
                    "davies_bouldin": metrics.get("davies_bouldin_index")
                })
            comparison.append(entry)

        # Sort by primary score descending (or RMSE ascending for regression if needed)
        comparison.sort(key=lambda x: x.get("primary_score") or -999, reverse=True)
        best_model = comparison[0] if comparison else None

        return sanitize_for_json({
            "task_type": first_task,
            "comparison_table": comparison,
            "best_model": best_model
        })

model_evaluation_service = ModelEvaluationService()
