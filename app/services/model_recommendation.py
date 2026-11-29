from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from app.services.data_loader import data_loader_service
from app.utils.helpers import sanitize_for_json

class ModelRecommendationService:
    def identify_problem(self, dataset_id: str, target_col: Optional[str] = None) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df

        if not target_col:
            return sanitize_for_json({
                "problem_type": "Clustering (Unsupervised)",
                "target_variable": None,
                "reason": "No target variable selected. Unsupervised clustering will identify natural customer or data segments.",
                "candidate_models": ["K-Means", "DBSCAN", "Agglomerative Clustering", "Gaussian Mixture Models"],
                "recommended_metrics": ["Silhouette Score", "Davies-Bouldin Index", "Calinski-Harabasz Index"]
            })

        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found.")

        target_series = df[target_col].dropna()
        n_unique = target_series.nunique()
        is_num = pd.api.types.is_numeric_dtype(target_series)

        if n_unique == 2:
            prob_type = "Binary Classification"
            reason = f"Target variable '{target_col}' has exactly 2 unique categories ({list(target_series.unique()[:2])})."
            models = ["Logistic Regression", "Random Forest Classifier", "Gradient Boosting Classifier", "HistGradientBoosting Classifier", "Support Vector Classifier", "K-Nearest Neighbors"]
            metrics = ["Accuracy", "F1-Score", "ROC-AUC", "Precision", "Recall", "Confusion Matrix"]
        elif not is_num or (is_num and n_unique <= 15):
            prob_type = "Multiclass Classification"
            reason = f"Target variable '{target_col}' has {n_unique} distinct discrete classes."
            models = ["Random Forest Classifier", "Gradient Boosting Classifier", "Logistic Regression (Multinomial)", "HistGradientBoosting Classifier", "K-Nearest Neighbors", "Naive Bayes"]
            metrics = ["Accuracy", "Macro F1-Score", "Weighted F1-Score", "Confusion Matrix"]
        else:
            prob_type = "Regression"
            reason = f"Target variable '{target_col}' is continuous numerical with {n_unique} distinct values (mean={round(float(target_series.mean()), 2)}, std={round(float(target_series.std()), 2)})."
            models = ["Random Forest Regressor", "Gradient Boosting Regressor", "HistGradientBoosting Regressor", "Ridge Regression", "Lasso Regression", "Linear Regression"]
            metrics = ["R² Score", "RMSE", "MAE", "MAPE"]

        return sanitize_for_json({
            "problem_type": prob_type,
            "target_variable": target_col,
            "target_unique_values": n_unique,
            "reason": reason,
            "candidate_models": models,
            "recommended_metrics": metrics
        })

    def get_model_catalog(self, problem_type: str) -> List[Dict[str, Any]]:
        prob = problem_type.lower()
        catalog = []

        if "regression" in prob:
            catalog = [
                {
                    "name": "Linear Regression",
                    "id": "linear_regression",
                    "type": "Linear Model",
                    "description": "Ordinary Least Squares linear regression fitting a linear hyperplane.",
                    "advantages": ["Highly interpretable coefficients", "Very fast training", "No hyperparameter tuning needed"],
                    "limitations": ["Assumes strict linear relationship", "Vulnerable to multicollinearity and outliers"],
                    "complexity": "O(N * P)",
                    "suitable_for": "Baseline model, linear relationships"
                },
                {
                    "name": "Ridge Regression (L2)",
                    "id": "ridge",
                    "type": "Regularized Linear",
                    "description": "Linear least squares with L2 Tikhonov regularization penalty.",
                    "advantages": ["Prevents overfitting", "Stable with collinear features", "Well-conditioned"],
                    "limitations": ["Does not perform feature selection (coefficients shrink but never hit 0)"],
                    "complexity": "O(N * P)",
                    "suitable_for": "Datasets with many correlated features"
                },
                {
                    "name": "Lasso Regression (L1)",
                    "id": "lasso",
                    "type": "Regularized Linear",
                    "description": "Linear regression with L1 penalty driving redundant coefficients to zero.",
                    "advantages": ["Built-in sparse feature selection", "Interpretable sparse models"],
                    "limitations": ["Arbitrarily selects one feature from a group of highly correlated ones"],
                    "complexity": "O(N * P)",
                    "suitable_for": "Sparse datasets, automatic feature pruning"
                },
                {
                    "name": "Random Forest Regressor",
                    "id": "random_forest_regressor",
                    "type": "Ensemble (Bagging)",
                    "description": "Ensemble of decorrelated decision trees using bootstrap aggregating.",
                    "advantages": ["Captures complex non-linear interactions", "Robust to outliers and scaling", "Provides feature importances"],
                    "limitations": ["Cannot extrapolate beyond training domain", "Larger memory footprint"],
                    "complexity": "O(M * N * log(N) * P)",
                    "suitable_for": "Tabular data with non-linear patterns (Recommended)"
                },
                {
                    "name": "Gradient Boosting Regressor",
                    "id": "gradient_boosting_regressor",
                    "type": "Ensemble (Boosting)",
                    "description": "Sequential additive model optimizing residual pseudo-errors via gradient descent.",
                    "advantages": ["Often achieves top predictive accuracy", "Flexible loss functions"],
                    "limitations": ["Slower sequential training", "Sensitive to noisy targets and outliers"],
                    "complexity": "O(M * N * P)",
                    "suitable_for": "High-accuracy tabular benchmarking"
                },
                {
                    "name": "HistGradientBoosting Regressor",
                    "id": "hist_gradient_boosting_regressor",
                    "type": "Ensemble (Histogram-based)",
                    "description": "LightGBM-inspired histogram gradient boosting natively handling large datasets.",
                    "advantages": ["Extremely fast", "Low memory usage", "Native handling of missing values"],
                    "limitations": ["Less interpretable than linear models"],
                    "complexity": "O(M * N)",
                    "suitable_for": "Larger datasets (>10,000 rows)"
                }
            ]

        elif "classification" in prob:
            catalog = [
                {
                    "name": "Logistic Regression",
                    "id": "logistic_regression",
                    "type": "Linear Classifier",
                    "description": "Sigmoidal probability estimator with cross-entropy loss and regularization.",
                    "advantages": ["Calibrated class probabilities", "Fast training", "Odds ratio interpretability"],
                    "limitations": ["Assumes linear decision boundary in log-odds space"],
                    "complexity": "O(N * P)",
                    "suitable_for": "Baseline classification, explainable models"
                },
                {
                    "name": "Random Forest Classifier",
                    "id": "random_forest_classifier",
                    "type": "Ensemble (Bagging)",
                    "description": "Ensemble of random decision trees with majority voting.",
                    "advantages": ["Top tier accuracy on tabular data", "Resistant to overfitting", "Non-linear decision surfaces"],
                    "limitations": ["Can be slow to predict with hundreds of deep trees"],
                    "complexity": "O(M * N * log(N) * P)",
                    "suitable_for": "General purpose classification (Recommended)"
                },
                {
                    "name": "Gradient Boosting Classifier",
                    "id": "gradient_boosting_classifier",
                    "type": "Ensemble (Boosting)",
                    "description": "Sequential boosting model focusing tree splits on hard-to-classify samples.",
                    "advantages": ["Very high predictive power", "Fine-tuned decision boundaries"],
                    "limitations": ["Needs careful tuning of learning rate and tree depth to avoid overfitting"],
                    "complexity": "O(M * N * P)",
                    "suitable_for": "Competitive predictive modeling"
                },
                {
                    "name": "HistGradientBoosting Classifier",
                    "id": "hist_gradient_boosting_classifier",
                    "type": "Ensemble (Histogram-based)",
                    "description": "Fast histogram-binned gradient boosting for classification.",
                    "advantages": ["Ultra fast on medium-to-large data", "Excellent baseline"],
                    "limitations": ["Black box model"],
                    "complexity": "O(M * N)",
                    "suitable_for": "Fast experimentation and scalable classification"
                },
                {
                    "name": "K-Nearest Neighbors",
                    "id": "knn_classifier",
                    "type": "Instance-based",
                    "description": "Non-parametric classifier assigning majority class among K nearest samples in metric space.",
                    "advantages": ["Intuitive", "No training phase"],
                    "limitations": ["Slow inference on large datasets", "Requires normalized features"],
                    "complexity": "O(N * P) per prediction",
                    "suitable_for": "Small datasets with distinct geometric clusters"
                },
                {
                    "name": "Support Vector Classifier",
                    "id": "svc",
                    "type": "Kernel Machine",
                    "description": "Maximal margin hyperplane classifier with RBF kernel for non-linear separation.",
                    "advantages": ["Effective in high-dimensional spaces", "Margin maximization prevents overfitting"],
                    "limitations": ["Quadratic training complexity O(N²)", "Requires scaled data"],
                    "complexity": "O(N² * P)",
                    "suitable_for": "High-dimensional data, small to medium sample sizes"
                }
            ]

        elif "clustering" in prob:
            catalog = [
                {
                    "name": "K-Means",
                    "id": "kmeans",
                    "type": "Centroid-based",
                    "description": "Partitions data into K spherical Voronoi cells by minimizing within-cluster inertia.",
                    "advantages": ["Fast and scalable", "Easy to understand"],
                    "limitations": ["Requires specifying K in advance", "Assumes isotropic spherical clusters"],
                    "complexity": "O(K * N * P * iterations)",
                    "suitable_for": "Customer segmentation, compact clusters (Recommended)"
                },
                {
                    "name": "DBSCAN",
                    "id": "dbscan",
                    "type": "Density-based",
                    "description": "Finds core samples in high density areas and expands clusters, isolating noise.",
                    "advantages": ["Does not require specifying cluster count", "Finds arbitrary shapes", "Identifies outliers"],
                    "limitations": ["Sensitive to eps parameter", "Struggles with varying densities"],
                    "complexity": "O(N * log(N))",
                    "suitable_for": "Spatial clustering, anomaly detection"
                },
                {
                    "name": "Gaussian Mixture Models",
                    "id": "gmm",
                    "type": "Probabilistic",
                    "description": "Probabilistic model assuming data generated from a mixture of K Gaussian distributions.",
                    "advantages": ["Soft probabilistic cluster assignments", "Supports ellipsoidal clusters with varying covariance"],
                    "limitations": ["Can converge to local optima (EM algorithm)"],
                    "complexity": "O(K * N * P²)",
                    "suitable_for": "Overlapping clusters, probabilistic membership"
                }
            ]

        return sanitize_for_json(catalog)

model_recommendation_service = ModelRecommendationService()
