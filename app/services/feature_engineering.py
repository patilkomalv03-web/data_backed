from typing import Dict, Any, List, Optional
from datetime import datetime
import numpy as np
import pandas as pd

from app.services.data_loader import data_loader_service
from app.utils.helpers import sanitize_for_json

class FeatureEngineeringService:
    def preview_feature(self, dataset_id: str, op_type: str, params: Dict[str, Any]) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df_orig = session.current_df.copy()
        
        df_new, new_col_name, desc = self._compute_feature(df_orig.copy(), op_type, params)
        
        # Sample preview of the new column alongside existing columns
        sample_size = min(10, len(df_new))
        cols_to_show = [new_col_name]
        for ref_col in [params.get("column"), params.get("col1"), params.get("col2")]:
            if ref_col and ref_col in df_new.columns and ref_col not in cols_to_show:
                cols_to_show.insert(0, ref_col)

        sample = df_new[cols_to_show].head(sample_size).replace({np.nan: None}).to_dict(orient="records")

        return sanitize_for_json({
            "operation": op_type,
            "params": params,
            "new_column": new_col_name,
            "description": desc,
            "sample_preview": sample,
            "null_count": int(df_new[new_col_name].isna().sum()) if new_col_name in df_new.columns else 0
        })

    def apply_feature(self, dataset_id: str, op_type: str, params: Dict[str, Any]) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df_curr = session.current_df.copy()
        
        df_new, new_col_name, desc = self._compute_feature(df_curr, op_type, params)
        new_version_id = session.add_version(df_new, f"Feature Engineering: {desc}")

        return sanitize_for_json({
            "status": "success",
            "dataset_id": dataset_id,
            "new_version": new_version_id,
            "new_column": new_col_name,
            "description": desc,
            "new_shape": [int(df_new.shape[0]), int(df_new.shape[1])]
        })

    def _compute_feature(self, df: pd.DataFrame, op_type: str, params: Dict[str, Any]):
        new_name = params.get("new_column_name")

        if op_type == "math_transform":
            col = params.get("column")
            func = params.get("function") # log, log1p, sqrt, abs, square, reciprocal
            if not col or col not in df.columns:
                raise ValueError("Valid 'column' required.")
            if not pd.api.types.is_numeric_dtype(df[col]):
                raise ValueError(f"Column '{col}' must be numeric.")

            target_name = new_name or f"{col}_{func}"
            s = df[col].astype(float)
            
            if func == "log":
                # handle non-positive values safely with NaN
                df[target_name] = np.where(s > 0, np.log(s), np.nan)
            elif func == "log1p":
                df[target_name] = np.where(s >= 0, np.log1p(s), np.nan)
            elif func == "sqrt":
                df[target_name] = np.where(s >= 0, np.sqrt(s), np.nan)
            elif func == "abs":
                df[target_name] = np.abs(s)
            elif func == "square":
                df[target_name] = np.square(s)
            elif func == "reciprocal":
                df[target_name] = np.where(s != 0, 1.0 / s, np.nan)
            else:
                raise ValueError(f"Unsupported math function: {func}")
            return df, target_name, f"Applied {func} to '{col}'"

        elif op_type == "interaction":
            c1 = params.get("col1")
            c2 = params.get("col2")
            op = params.get("operator") # multiply, divide, add, subtract
            if not c1 or not c2 or c1 not in df.columns or c2 not in df.columns:
                raise ValueError("Both 'col1' and 'col2' must exist.")
            
            s1 = pd.to_numeric(df[c1], errors="coerce")
            s2 = pd.to_numeric(df[c2], errors="coerce")
            target_name = new_name or f"{c1}_{op}_{c2}"

            if op == "multiply":
                df[target_name] = s1 * s2
            elif op == "divide":
                df[target_name] = np.where(s2 != 0, s1 / s2, np.nan)
            elif op == "add":
                df[target_name] = s1 + s2
            elif op == "subtract":
                df[target_name] = s1 - s2
            else:
                raise ValueError(f"Unsupported interaction operator: {op}")
            return df, target_name, f"Computed '{c1}' {op} '{c2}'"

        elif op_type == "datetime_extract":
            col = params.get("column")
            if not col or col not in df.columns:
                raise ValueError("Valid 'column' required.")
            
            dt_s = pd.to_datetime(df[col], errors="coerce")
            parts = params.get("parts", ["year", "month", "day", "dayofweek"])
            
            created = []
            for part in parts:
                p_name = f"{col}_{part}"
                if part == "year":
                    df[p_name] = dt_s.dt.year
                elif part == "month":
                    df[p_name] = dt_s.dt.month
                elif part == "day":
                    df[p_name] = dt_s.dt.day
                elif part == "dayofweek":
                    df[p_name] = dt_s.dt.dayofweek
                elif part == "quarter":
                    df[p_name] = dt_s.dt.quarter
                elif part == "is_weekend":
                    df[p_name] = dt_s.dt.dayofweek.isin([5, 6]).astype(int)
                created.append(p_name)
            return df, ", ".join(created), f"Extracted datetime parts from '{col}'"

        elif op_type == "binning":
            col = params.get("column")
            num_bins = int(params.get("bins", 4))
            strategy = params.get("strategy", "quantile") # quantile, uniform
            if not col or col not in df.columns:
                raise ValueError("Valid 'column' required.")
            
            target_name = new_name or f"{col}_binned"
            s = pd.to_numeric(df[col], errors="coerce")
            if strategy == "quantile":
                df[target_name] = pd.qcut(s, q=num_bins, duplicates="drop").astype(str)
            else:
                df[target_name] = pd.cut(s, bins=num_bins).astype(str)
            return df, target_name, f"Binned '{col}' into {num_bins} categories ({strategy})"

        elif op_type == "group_aggregate":
            group_col = params.get("group_by")
            agg_col = params.get("agg_column")
            stat = params.get("stat", "mean") # mean, sum, std, count
            if not group_col or not agg_col:
                raise ValueError("Both 'group_by' and 'agg_column' required.")
            
            target_name = new_name or f"{agg_col}_{stat}_by_{group_col}"
            grouped = df.groupby(group_col)[agg_col].transform(stat)
            df[target_name] = grouped
            return df, target_name, f"Computed {stat} of '{agg_col}' grouped by '{group_col}'"

        elif op_type == "drop_columns":
            cols_to_drop = params.get("columns", [])
            valid_drops = [c for c in cols_to_drop if c in df.columns]
            df = df.drop(columns=valid_drops)
            return df, "", f"Dropped columns: {', '.join(valid_drops)}"

        elif op_type == "rename_column":
            old_name = params.get("old_name")
            new_col = params.get("new_name")
            if old_name in df.columns and new_col:
                df = df.rename(columns={old_name: new_col})
                return df, new_col, f"Renamed '{old_name}' to '{new_col}'"
            raise ValueError("Invalid rename parameters.")

        else:
            raise ValueError(f"Unknown feature engineering operation: {op_type}")

feature_engineering_service = FeatureEngineeringService()
