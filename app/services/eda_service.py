import math
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from scipy import stats

from app.services.data_loader import data_loader_service
from app.utils.helpers import sanitize_for_json

class EDAService:
    def get_overview(self, dataset_id: str) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        total_rows, total_cols = df.shape
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        cat_cols = list(df.select_dtypes(include=["object", "category", "string"]).columns)
        dt_cols = list(df.select_dtypes(include=["datetime", "datetimetz"]).columns)
        total_missing = int(df.isna().sum().sum())
        missing_cells_pct = round((total_missing / max(1, total_rows * total_cols)) * 100, 2)
        duplicates_count = int(df.duplicated().sum())
        duplicates_pct = round((duplicates_count / max(1, total_rows)) * 100, 2)

        return sanitize_for_json({
            "dataset_id": dataset_id,
            "name": session.name,
            "dimensions": {"rows": total_rows, "columns": total_cols},
            "features": {
                "numerical": len(num_cols),
                "categorical": len(cat_cols),
                "datetime": len(dt_cols)
            },
            "data_quality": {
                "total_missing_values": total_missing,
                "missing_cells_percentage": missing_cells_pct,
                "duplicate_rows": duplicates_count,
                "duplicate_percentage": duplicates_pct
            }
        })

    def get_statistics(self, dataset_id: str) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        
        # 1. Numerical columns statistics
        numerical_stats = {}
        for col in df.select_dtypes(include=[np.number]).columns:
            s = df[col].dropna()
            if len(s) == 0:
                continue
            q1 = float(s.quantile(0.25))
            q2 = float(s.median())
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            mode_val = None
            try:
                mode_series = s.mode()
                if not mode_series.empty:
                    mode_val = float(mode_series.iloc[0])
            except Exception:
                pass

            std_val = float(s.std(ddof=1)) if len(s) > 1 else 0.0
            var_val = float(s.var(ddof=1)) if len(s) > 1 else 0.0
            skew_val = float(s.skew()) if len(s) > 2 else 0.0
            kurt_val = float(s.kurt()) if len(s) > 3 else 0.0

            numerical_stats[col] = {
                "count": int(len(s)),
                "mean": round(float(s.mean()), 4),
                "median": round(q2, 4),
                "mode": round(mode_val, 4) if mode_val is not None else None,
                "std": round(std_val, 4),
                "variance": round(var_val, 4),
                "min": round(float(s.min()), 4),
                "max": round(float(s.max()), 4),
                "range": round(float(s.max() - s.min()), 4),
                "q1": round(q1, 4),
                "q2": round(q2, 4),
                "q3": round(q3, 4),
                "iqr": round(iqr, 4),
                "skewness": round(skew_val, 4),
                "kurtosis": round(kurt_val, 4)
            }

        # 2. Categorical columns statistics
        categorical_stats = {}
        for col in df.select_dtypes(include=["object", "category", "string", "bool"]).columns:
            s = df[col].dropna()
            total_cnt = len(s)
            if total_cnt == 0:
                continue
            unique_cnt = int(s.nunique())
            val_counts = s.value_counts()
            top_mode = str(val_counts.index[0]) if len(val_counts) > 0 else None
            top_freq = int(val_counts.iloc[0]) if len(val_counts) > 0 else 0
            
            # Top 10 categories distribution
            distribution = []
            for cat, count in val_counts.head(10).items():
                distribution.append({
                    "category": str(cat),
                    "count": int(count),
                    "percentage": round((count / total_cnt) * 100, 2)
                })

            categorical_stats[col] = {
                "count": total_cnt,
                "unique_values": unique_cnt,
                "mode": top_mode,
                "mode_frequency": top_freq,
                "mode_percentage": round((top_freq / max(1, total_cnt)) * 100, 2),
                "distribution": distribution
            }

        return sanitize_for_json({
            "numerical": numerical_stats,
            "categorical": categorical_stats
        })

    def get_missing_values(self, dataset_id: str) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        total_rows = len(df)
        
        column_missing = []
        for col in df.columns:
            cnt = int(df[col].isna().sum())
            column_missing.append({
                "column": col,
                "missing_count": cnt,
                "missing_percentage": round((cnt / max(1, total_rows)) * 100, 2),
                "complete_count": total_rows - cnt,
                "dtype": str(df[col].dtype)
            })

        # Sort descending by missing count
        column_missing.sort(key=lambda x: x["missing_count"], reverse=True)

        return sanitize_for_json({
            "total_rows": total_rows,
            "total_missing_cells": int(df.isna().sum().sum()),
            "columns": column_missing
        })

    def get_duplicates(self, dataset_id: str) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        total_rows = len(df)
        
        dup_mask = df.duplicated(keep=False)
        dup_count = int(df.duplicated().sum())
        
        # Sample of duplicate records
        dup_sample = df[dup_mask].head(20).replace({np.nan: None}).to_dict(orient="records")

        return sanitize_for_json({
            "total_rows": total_rows,
            "duplicate_count": dup_count,
            "duplicate_percentage": round((dup_count / max(1, total_rows)) * 100, 2),
            "sample_duplicates": dup_sample
        })

    def get_correlation(self, dataset_id: str, method: str = "pearson") -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        num_df = df.select_dtypes(include=[np.number])

        if num_df.shape[1] < 2:
            return {"columns": [], "matrix": [], "pairs": [], "method": method}

        valid_methods = ["pearson", "spearman", "kendall"]
        if method not in valid_methods:
            method = "pearson"

        corr_matrix = num_df.corr(method=method)
        cols = list(corr_matrix.columns)
        
        # Format matrix for heatmap
        matrix_data = []
        pairs = []
        for i, row_col in enumerate(cols):
            row_vals = []
            for j, col_col in enumerate(cols):
                val = corr_matrix.iloc[i, j]
                val_clean = round(float(val), 4) if not np.isnan(val) else 0.0
                row_vals.append(val_clean)
                if i < j:
                    pairs.append({
                        "feature1": row_col,
                        "feature2": col_col,
                        "correlation": val_clean,
                        "abs_correlation": abs(val_clean)
                    })
            matrix_data.append({"feature": row_col, "values": row_vals})

        # Sort pairs by absolute correlation strength
        pairs.sort(key=lambda x: x["abs_correlation"], reverse=True)

        return sanitize_for_json({
            "method": method,
            "columns": cols,
            "matrix": matrix_data,
            "top_correlated_pairs": pairs[:20]
        })

    def get_outliers(self, dataset_id: str) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        num_cols = df.select_dtypes(include=[np.number]).columns
        
        results = {}
        for col in num_cols:
            s = df[col].dropna()
            if len(s) < 4:
                continue

            # IQR method
            q1 = float(s.quantile(0.25))
            q3 = float(s.quantile(0.75))
            iqr = q3 - q1
            lower_bound_iqr = q1 - 1.5 * iqr
            upper_bound_iqr = q3 + 1.5 * iqr
            outliers_iqr = s[(s < lower_bound_iqr) | (s > upper_bound_iqr)]
            
            # Z-score method
            mean_val = s.mean()
            std_val = s.std(ddof=0)
            if std_val > 0:
                z_scores = (s - mean_val) / std_val
                outliers_z = s[np.abs(z_scores) > 3.0]
            else:
                outliers_z = pd.Series([], dtype=float)

            results[col] = {
                "total_valid_rows": len(s),
                "iqr_method": {
                    "lower_bound": round(lower_bound_iqr, 4),
                    "upper_bound": round(upper_bound_iqr, 4),
                    "outlier_count": int(len(outliers_iqr)),
                    "outlier_percentage": round((len(outliers_iqr) / len(s)) * 100, 2),
                    "sample_outliers": [round(float(x), 4) for x in outliers_iqr.head(10).tolist()]
                },
                "zscore_method": {
                    "threshold": 3.0,
                    "outlier_count": int(len(outliers_z)),
                    "outlier_percentage": round((len(outliers_z) / len(s)) * 100, 2),
                    "sample_outliers": [round(float(x), 4) for x in outliers_z.head(10).tolist()]
                }
            }

        return sanitize_for_json(results)

    def get_distribution(self, dataset_id: str, column_name: str, bins_count: int = 20) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        if column_name not in df.columns:
            raise ValueError(f"Column '{column_name}' not found.")
            
        s = df[column_name].dropna()
        if not pd.api.types.is_numeric_dtype(s):
            raise ValueError(f"Column '{column_name}' is not numeric.")
            
        if len(s) == 0:
            return {"histogram": [], "boxplot": {}, "column": column_name}

        counts, bin_edges = np.histogram(s, bins=bins_count)
        hist_data = []
        for i in range(len(counts)):
            hist_data.append({
                "bin_start": round(float(bin_edges[i]), 3),
                "bin_end": round(float(bin_edges[i+1]), 3),
                "label": f"{round(float(bin_edges[i]), 2)} - {round(float(bin_edges[i+1]), 2)}",
                "count": int(counts[i])
            })

        q1 = float(s.quantile(0.25))
        median = float(s.median())
        q3 = float(s.quantile(0.75))
        iqr = q3 - q1
        lower_whisker = float(max(s.min(), q1 - 1.5 * iqr))
        upper_whisker = float(min(s.max(), q3 + 1.5 * iqr))
        outliers = s[(s < lower_whisker) | (s > upper_whisker)].tolist()

        boxplot_data = {
            "min": round(float(s.min()), 3),
            "lower_whisker": round(lower_whisker, 3),
            "q1": round(q1, 3),
            "median": round(median, 3),
            "q3": round(q3, 3),
            "upper_whisker": round(upper_whisker, 3),
            "max": round(float(s.max()), 3),
            "outliers_count": len(outliers),
            "outliers_sample": [round(float(x), 3) for x in outliers[:20]]
        }

        return sanitize_for_json({
            "column": column_name,
            "histogram": hist_data,
            "boxplot": boxplot_data,
            "mean": round(float(s.mean()), 3),
            "std": round(float(s.std()), 3),
            "skewness": round(float(s.skew()), 3) if len(s) > 2 else 0.0
        })

    def get_relationship(self, dataset_id: str, x_col: str, y_col: str, group_col: Optional[str] = None) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df

        if x_col not in df.columns or y_col not in df.columns:
            raise ValueError("Selected columns do not exist in dataset.")

        subset = df[[x_col, y_col] + ([group_col] if group_col and group_col in df.columns else [])].dropna()
        
        # Sample points to max 500 for fast frontend rendering
        if len(subset) > 500:
            sample_df = subset.sample(n=500, random_state=42)
        else:
            sample_df = subset

        scatter_points = []
        for _, row in sample_df.iterrows():
            pt = {"x": row[x_col], "y": row[y_col]}
            if group_col and group_col in df.columns:
                pt["group"] = str(row[group_col])
            scatter_points.append(pt)

        trend_line = None
        if pd.api.types.is_numeric_dtype(subset[x_col]) and pd.api.types.is_numeric_dtype(subset[y_col]) and len(subset) > 2:
            try:
                slope, intercept, r_value, p_value, _ = stats.linregress(subset[x_col], subset[y_col])
                trend_line = {
                    "slope": round(float(slope), 4),
                    "intercept": round(float(intercept), 4),
                    "r_squared": round(float(r_value**2), 4),
                    "p_value": round(float(p_value), 6)
                }
            except Exception:
                pass

        return sanitize_for_json({
            "x_column": x_col,
            "y_column": y_col,
            "points_count": len(scatter_points),
            "total_points": len(subset),
            "points": scatter_points,
            "trend_line": trend_line
        })

    def get_datetime_analysis(self, dataset_id: str, dt_col: str, num_col: Optional[str] = None) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        if dt_col not in df.columns:
            raise ValueError(f"Column '{dt_col}' not found.")

        try:
            dates = pd.to_datetime(df[dt_col], errors="coerce").dropna()
        except Exception as e:
            raise ValueError(f"Could not parse '{dt_col}' as datetime: {str(e)}")

        temp_df = pd.DataFrame({"date": dates})
        if num_col and num_col in df.columns and pd.api.types.is_numeric_dtype(df[num_col]):
            temp_df["val"] = df.loc[dates.index, num_col]
        else:
            temp_df["val"] = 1

        # Monthly aggregation
        temp_df["year_month"] = temp_df["date"].dt.to_period("M").astype(str)
        monthly = temp_df.groupby("year_month")["val"].agg(["count", "mean" if num_col else "sum"]).reset_index()
        monthly.columns = ["period", "count", "metric_value"]

        # Day of week
        temp_df["day_name"] = temp_df["date"].dt.day_name()
        day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        dow = temp_df.groupby("day_name")["val"].agg(["count", "mean" if num_col else "sum"]).reindex(day_order).fillna(0).reset_index()
        dow.columns = ["day", "count", "metric_value"]

        return sanitize_for_json({
            "datetime_column": dt_col,
            "metric_column": num_col,
            "monthly_trends": monthly.to_dict(orient="records"),
            "day_of_week_trends": dow.to_dict(orient="records"),
            "date_range": {
                "start": str(dates.min()),
                "end": str(dates.max())
            }
        })

eda_service = EDAService()
