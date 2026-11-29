import time
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso, LogisticRegression
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB
from sklearn.cluster import KMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.decomposition import PCA

from app.services.data_loader import data_loader_service
from app.services.preprocessing import preprocessing_service
from app.utils.helpers import generate_id, sanitize_for_json

class ModelTrainingService:
    def train_models(self, dataset_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Train one or more ML models on the dataset's preprocessed split.
        Supports Cross-Validation and Hyperparameter Tuning.
        """
        session = data_loader_service.get_dataset(dataset_id)
        
        # Ensure split data exists; if not, configure automatically
        if session.split_data is None:
            target_col = payload.get("target_variable")
            preprocessing_service.configure_preprocessing(dataset_id, {
                "target_variable": target_col,
                "split": {"test_size": 0.2, "random_state": 42}
            })

        split = session.split_data
        X_train = split["X_train"]
        X_test = split["X_test"]
        y_train = split["y_train"]
        y_test = split["y_test"]
        feature_names = split["feature_names"]

        model_ids = payload.get("models", ["random_forest_classifier" if y_train is not None and len(np.unique(y_train)) < 20 else "random_forest_regressor"])
        cv_folds = int(payload.get("cv_folds", 5))
        tune_hyperparams = bool(payload.get("tune_hyperparams", False))

        is_supervised = (y_train is not None)
        is_classification = False
        if is_supervised:
            is_classification = (not pd.api.types.is_numeric_dtype(y_train)) or (len(np.unique(y_train)) <= 20)
            if is_classification:
                # Ensure labels are clean
                y_train_arr = np.array(y_train)
                y_test_arr = np.array(y_test)
            else:
                y_train_arr = np.array(y_train, dtype=float)
                y_test_arr = np.array(y_test, dtype=float)
        else:
            y_train_arr, y_test_arr = None, None

        results = []

        for m_id in model_ids:
            start_time = time.time()
            model, param_grid = self._instantiate_model(m_id, is_classification)
            
            best_params = {}
            cv_scores = []

            if is_supervised:
                cv_strategy = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42) if is_classification else KFold(n_splits=cv_folds, shuffle=True, random_state=42)
                scoring = "accuracy" if is_classification else "r2"

                if tune_hyperparams and param_grid:
                    grid = GridSearchCV(model, param_grid, cv=cv_strategy, scoring=scoring, n_jobs=1)
                    grid.fit(X_train, y_train_arr)
                    model = grid.best_estimator_
                    best_params = grid.best_params_
                    val_score = float(grid.best_score_)
                else:
                    try:
                        scores = cross_val_score(model, X_train, y_train_arr, cv=cv_strategy, scoring=scoring)
                        cv_scores = [round(float(s), 4) for s in scores]
                        val_score = float(np.mean(scores))
                    except Exception:
                        val_score = 0.0
                    model.fit(X_train, y_train_arr)

                # Predictions
                y_train_pred = model.predict(X_train)
                y_test_pred = model.predict(X_test)
                y_test_prob = None
                if is_classification and hasattr(model, "predict_proba"):
                    try:
                        y_test_prob = model.predict_proba(X_test)
                    except Exception:
                        pass

                training_time = round(time.time() - start_time, 3)

                # Calculate evaluation metrics
                eval_metrics, viz_data = self._evaluate_supervised(
                    model, is_classification, X_train, y_train_arr, y_train_pred,
                    X_test, y_test_arr, y_test_pred, y_test_prob, feature_names
                )

                model_record = {
                    "model_id": m_id,
                    "model_name": model.__class__.__name__,
                    "task_type": "Classification" if is_classification else "Regression",
                    "validation_score": round(val_score, 4),
                    "cv_scores": cv_scores,
                    "training_time_seconds": training_time,
                    "best_params": best_params,
                    "metrics": eval_metrics,
                    "visualizations": viz_data
                }

            else:
                # Unsupervised Clustering
                model.fit(X_train)
                labels = model.labels_ if hasattr(model, "labels_") else model.predict(X_train)
                training_time = round(time.time() - start_time, 3)
                
                eval_metrics, viz_data = self._evaluate_clustering(model, X_train, labels, feature_names)

                model_record = {
                    "model_id": m_id,
                    "model_name": model.__class__.__name__,
                    "task_type": "Clustering",
                    "validation_score": eval_metrics.get("silhouette_score", 0.0),
                    "training_time_seconds": training_time,
                    "best_params": best_params,
                    "metrics": eval_metrics,
                    "visualizations": viz_data
                }

            # Save in session
            session.trained_models[m_id] = {
                "record": model_record,
                "model_obj": model
            }
            results.append(model_record)

        return sanitize_for_json({
            "status": "success",
            "dataset_id": dataset_id,
            "trained_models": results
        })

    def _instantiate_model(self, model_id: str, is_classification: bool):
        param_grid = {}
        m = model_id.lower()

        if is_classification:
            if "logistic" in m:
                model = LogisticRegression(max_iter=500, random_state=42)
                param_grid = {"C": [0.1, 1.0, 10.0]}
            elif "random_forest" in m:
                model = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
                param_grid = {"n_estimators": [50, 100], "max_depth": [5, 10, None]}
            elif "hist_gradient" in m:
                model = HistGradientBoostingClassifier(random_state=42)
                param_grid = {"learning_rate": [0.05, 0.1], "max_iter": [50, 100]}
            elif "gradient" in m:
                model = GradientBoostingClassifier(n_estimators=100, random_state=42)
                param_grid = {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1]}
            elif "knn" in m:
                model = KNeighborsClassifier(n_neighbors=5)
                param_grid = {"n_neighbors": [3, 5, 7]}
            elif "svc" in m:
                model = SVC(probability=True, random_state=42)
                param_grid = {"C": [0.5, 1.0], "kernel": ["rbf", "linear"]}
            else:
                model = RandomForestClassifier(n_estimators=50, random_state=42)
        else:
            # Regression or Clustering
            if "linear" in m:
                model = LinearRegression()
            elif "ridge" in m:
                model = Ridge(alpha=1.0)
                param_grid = {"alpha": [0.1, 1.0, 10.0]}
            elif "lasso" in m:
                model = Lasso(alpha=0.1)
                param_grid = {"alpha": [0.01, 0.1, 1.0]}
            elif "random_forest" in m:
                model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
                param_grid = {"n_estimators": [50, 100], "max_depth": [5, 10, None]}
            elif "hist_gradient" in m:
                model = HistGradientBoostingRegressor(random_state=42)
                param_grid = {"learning_rate": [0.05, 0.1], "max_iter": [50, 100]}
            elif "gradient" in m:
                model = GradientBoostingRegressor(n_estimators=100, random_state=42)
                param_grid = {"n_estimators": [50, 100], "learning_rate": [0.05, 0.1]}
            elif "kmeans" in m:
                model = KMeans(n_clusters=3, random_state=42, n_init=10)
            elif "dbscan" in m:
                model = DBSCAN(eps=0.5, min_samples=5)
            elif "gmm" in m:
                model = GaussianMixture(n_components=3, random_state=42)
            else:
                model = RandomForestRegressor(n_estimators=50, random_state=42)

        return model, param_grid

    def _evaluate_supervised(self, model, is_classification, X_train, y_train, y_train_pred, X_test, y_test, y_test_pred, y_test_prob, feature_names):
        metrics = {}
        viz = {}

        if is_classification:
            acc = float(accuracy_score(y_test, y_test_pred))
            prec = float(precision_score(y_test, y_test_pred, average="weighted", zero_division=0))
            rec = float(recall_score(y_test, y_test_pred, average="weighted", zero_division=0))
            f1 = float(f1_score(y_test, y_test_pred, average="weighted", zero_division=0))
            
            roc_auc = None
            roc_points = []
            if y_test_prob is not None:
                try:
                    classes = np.unique(y_test)
                    if len(classes) == 2:
                        roc_auc = float(roc_auc_score(y_test, y_test_prob[:, 1]))
                        fpr, tpr, _ = roc_curve(y_test, y_test_prob[:, 1], pos_label=classes[1])
                        # Sample up to 50 points
                        step = max(1, len(fpr) // 50)
                        roc_points = [{"fpr": round(float(fpr[i]), 3), "tpr": round(float(tpr[i]), 3)} for i in range(0, len(fpr), step)]
                    else:
                        roc_auc = float(roc_auc_score(y_test, y_test_prob, multi_class="ovr", average="weighted"))
                except Exception:
                    pass

            cm = confusion_matrix(y_test, y_test_pred)
            labels = [str(c) for c in np.unique(y_test)]

            metrics = {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
                "train_accuracy": round(float(accuracy_score(y_train, y_train_pred)), 4)
            }

            viz["confusion_matrix"] = {
                "labels": labels,
                "matrix": cm.tolist()
            }
            if roc_points:
                viz["roc_curve"] = roc_points

        else:
            # Regression
            mae = float(mean_absolute_error(y_test, y_test_pred))
            mse = float(mean_squared_error(y_test, y_test_pred))
            rmse = float(np.sqrt(mse))
            r2 = float(r2_score(y_test, y_test_pred))
            
            # Adjusted R2 = 1 - (1 - R2) * (n - 1) / (n - p - 1)
            n, p = len(y_test), X_test.shape[1]
            adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1) if (n - p - 1) > 0 else r2

            # Safe MAPE (handle zeros)
            non_zero_mask = (y_test != 0)
            if non_zero_mask.sum() > 0:
                mape = float(np.mean(np.abs((y_test[non_zero_mask] - y_test_pred[non_zero_mask]) / y_test[non_zero_mask])) * 100)
            else:
                mape = 0.0

            residuals = y_test - y_test_pred
            train_r2 = float(r2_score(y_train, y_train_pred))

            metrics = {
                "r2_score": round(r2, 4),
                "adjusted_r2": round(adj_r2, 4),
                "rmse": round(rmse, 4),
                "mae": round(mae, 4),
                "mse": round(mse, 4),
                "mape": round(mape, 2),
                "train_r2": round(train_r2, 4)
            }

            # Sample scatter of actual vs predicted
            sample_n = min(150, len(y_test))
            viz["actual_vs_predicted"] = [
                {"actual": round(float(y_test[i]), 3), "predicted": round(float(y_test_pred[i]), 3)}
                for i in range(sample_n)
            ]
            viz["residual_plot"] = [
                {"predicted": round(float(y_test_pred[i]), 3), "residual": round(float(residuals[i]), 3)}
                for i in range(sample_n)
            ]

        # Feature importances if available
        importances = []
        if hasattr(model, "feature_importances_"):
            raw_imp = model.feature_importances_
            for feat, val in zip(feature_names, raw_imp):
                importances.append({"feature": feat, "importance": round(float(val), 4)})
        elif hasattr(model, "coef_"):
            coef = model.coef_
            if coef.ndim > 1:
                coef = np.mean(np.abs(coef), axis=0)
            else:
                coef = np.abs(coef)
            for feat, val in zip(feature_names, coef):
                importances.append({"feature": feat, "importance": round(float(val), 4)})

        if importances:
            importances.sort(key=lambda x: x["importance"], reverse=True)
            viz["feature_importances"] = importances[:15]

        return metrics, viz

    def _evaluate_clustering(self, model, X_train, labels, feature_names):
        unique_labels = set(labels) - {-1}
        metrics = {}
        viz = {}

        if len(unique_labels) >= 2:
            try:
                sil = float(silhouette_score(X_train, labels))
                db = float(davies_bouldin_score(X_train, labels))
                ch = float(calinski_harabasz_score(X_train, labels))
                metrics = {
                    "silhouette_score": round(sil, 4),
                    "davies_bouldin_index": round(db, 4),
                    "calinski_harabasz_index": round(ch, 2),
                    "cluster_count": len(unique_labels)
                }
            except Exception:
                metrics = {"cluster_count": len(unique_labels)}
        else:
            metrics = {"cluster_count": len(unique_labels)}

        # Cluster size distribution
        counts = pd.Series(labels).value_counts().to_dict()
        viz["cluster_distribution"] = [{"cluster": f"Cluster {k}", "count": int(v)} for k, v in counts.items()]

        # 2D PCA for visual projection
        try:
            pca = PCA(n_components=2)
            coords = pca.fit_transform(X_train)
            sample_n = min(200, len(coords))
            viz["pca_projection"] = [
                {"pca1": round(float(coords[i, 0]), 3), "pca2": round(float(coords[i, 1]), 3), "cluster": int(labels[i])}
                for i in range(sample_n)
            ]
        except Exception:
            pass

        return metrics, viz

model_training_service = ModelTrainingService()
