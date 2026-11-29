from typing import Dict, Any, List, Optional
from datetime import datetime
import numpy as np
import pandas as pd

from app.services.data_loader import data_loader_service
from app.utils.helpers import sanitize_for_json

class DataCleaningService:
    def preview_cleaning(self, dataset_id: str, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Simulate a cleaning action without mutating the dataset.
        Returns before/after samples, affected row/column counts, and summary.
        """
        session = data_loader_service.get_dataset(dataset_id)
        df_orig = session.current_df.copy()
        
        df_transformed, affected_rows, affected_cols, description = self._apply_action(df_orig.copy(), action, params)
        
        # Calculate diff preview on first affected rows
        sample_size = min(10, len(df_orig))
        target_col = params.get("column")
        
        if target_col and target_col in df_orig.columns:
            diff_mask = (df_orig[target_col].astype(str) != df_transformed[target_col].astype(str)) | (df_orig[target_col].isna() != df_transformed[target_col].isna())
            diff_indices = df_orig[diff_mask].index[:10]
            before_vals = df_orig.loc[diff_indices, [target_col]].replace({np.nan: None}).to_dict(orient="records") if len(diff_indices) > 0 else []
            after_vals = df_transformed.loc[diff_indices, [target_col]].replace({np.nan: None}).to_dict(orient="records") if len(diff_indices) > 0 else []
        else:
            before_vals = df_orig.head(sample_size).replace({np.nan: None}).to_dict(orient="records")
            after_vals = df_transformed.head(sample_size).replace({np.nan: None}).to_dict(orient="records")

        return sanitize_for_json({
            "action": action,
            "params": params,
            "description": description,
            "affected_rows": affected_rows,
            "affected_columns": affected_cols,
            "original_shape": [int(df_orig.shape[0]), int(df_orig.shape[1])],
            "transformed_shape": [int(df_transformed.shape[0]), int(df_transformed.shape[1])],
            "before_sample": before_vals,
            "after_sample": after_vals
        })

    def apply_cleaning(self, dataset_id: str, action: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Apply cleaning operation and record in dataset version lineage.
        """
        session = data_loader_service.get_dataset(dataset_id)
        df_curr = session.current_df.copy()
        
        df_transformed, affected_rows, affected_cols, description = self._apply_action(df_curr, action, params)
        
        new_version_id = session.add_version(df_transformed, description)
        
        # Record in cleaning history
        history_item = {
            "version_id": new_version_id,
            "action": action,
            "params": params,
            "description": description,
            "affected_rows": affected_rows,
            "affected_columns": affected_cols,
            "timestamp": datetime.utcnow().isoformat()
        }
        session.cleaning_history.append(history_item)

        return sanitize_for_json({
            "status": "success",
            "dataset_id": dataset_id,
            "new_version": new_version_id,
            "history_item": history_item,
            "new_shape": [int(df_transformed.shape[0]), int(df_transformed.shape[1])]
        })

    def undo_cleaning(self, dataset_id: str) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        reverted_version = session.undo()
        if reverted_version is None:
            return {"status": "error", "message": "Already at initial upload version (v0). Cannot undo further."}
        
        if session.cleaning_history:
            session.cleaning_history.pop()

        return {
            "status": "success",
            "current_version": reverted_version,
            "shape": [int(session.current_df.shape[0]), int(session.current_df.shape[1])]
        }

    def reset_cleaning(self, dataset_id: str) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        v0 = session.reset_to_original()
        session.cleaning_history = []
        return {
            "status": "success",
            "current_version": v0,
            "shape": [int(session.current_df.shape[0]), int(session.current_df.shape[1])]
        }

    def get_history(self, dataset_id: str) -> List[Dict[str, Any]]:
        session = data_loader_service.get_dataset(dataset_id)
        return sanitize_for_json(session.cleaning_history)

    def _apply_action(self, df: pd.DataFrame, action: str, params: Dict[str, Any]):
        column = params.get("column")
        method = params.get("method")
        value = params.get("value")
        affected_rows = 0
        affected_cols = 1 if column else 0
        description = f"Cleaning: {action}"

        if action == "handle_missing":
            if not column or column not in df.columns:
                raise ValueError("Valid 'column' must be specified.")
            
            missing_mask = df[column].isna()
            affected_rows = int(missing_mask.sum())
            
            if method == "mean":
                if not pd.api.types.is_numeric_dtype(df[column]):
                    raise ValueError(f"Cannot calculate mean on non-numeric column '{column}'.")
                fill_val = float(df[column].mean())
                df[column] = df[column].fillna(fill_val)
                description = f"Imputed missing in '{column}' with mean ({round(fill_val, 3)})"
            elif method == "median":
                if not pd.api.types.is_numeric_dtype(df[column]):
                    raise ValueError(f"Cannot calculate median on non-numeric column '{column}'.")
                fill_val = float(df[column].median())
                df[column] = df[column].fillna(fill_val)
                description = f"Imputed missing in '{column}' with median ({round(fill_val, 3)})"
            elif method == "mode":
                mode_series = df[column].mode()
                fill_val = mode_series.iloc[0] if not mode_series.empty else "Unknown"
                df[column] = df[column].fillna(fill_val)
                description = f"Imputed missing in '{column}' with mode ('{fill_val}')"
            elif method == "constant":
                df[column] = df[column].fillna(value)
                description = f"Imputed missing in '{column}' with constant ('{value}')"
            elif method == "ffill":
                df[column] = df[column].ffill()
                description = f"Forward-filled missing in '{column}'"
            elif method == "bfill":
                df[column] = df[column].bfill()
                description = f"Backward-filled missing in '{column}'"
            elif method == "drop_rows":
                rows_before = len(df)
                df = df.dropna(subset=[column])
                affected_rows = rows_before - len(df)
                description = f"Dropped {affected_rows} rows with missing '{column}'"
            elif method == "drop_column":
                df = df.drop(columns=[column])
                affected_cols = 1
                description = f"Dropped column '{column}'"
            else:
                raise ValueError(f"Unknown missing value method: {method}")

        elif action == "handle_duplicates":
            keep = params.get("keep", "first") # "first", "last", False
            subset = params.get("columns", None) # list or None
            rows_before = len(df)
            df = df.drop_duplicates(subset=subset, keep=keep)
            affected_rows = rows_before - len(df)
            description = f"Removed {affected_rows} duplicate rows (keep='{keep}')"

        elif action == "handle_outliers":
            if not column or column not in df.columns:
                raise ValueError("Valid numeric 'column' must be specified.")
            
            s = df[column].dropna()
            detection = params.get("detection", "iqr") # iqr, zscore, manual
            strategy = params.get("strategy", "cap") # cap, drop
            
            if detection == "iqr":
                q1 = float(s.quantile(0.25))
                q3 = float(s.quantile(0.75))
                iqr = q3 - q1
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
            elif detection == "zscore":
                threshold = float(params.get("threshold", 3.0))
                mean_val = float(s.mean())
                std_val = float(s.std())
                lower = mean_val - threshold * std_val
                upper = mean_val + threshold * std_val
            elif detection == "manual":
                lower = float(params.get("lower_bound", s.min()))
                upper = float(params.get("upper_bound", s.max()))
            else:
                raise ValueError(f"Unknown outlier detection method: {detection}")

            outlier_mask = (df[column] < lower) | (df[column] > upper)
            affected_rows = int(outlier_mask.sum())

            if strategy == "cap":
                df[column] = df[column].clip(lower=lower, upper=upper)
                description = f"Capped {affected_rows} outliers in '{column}' to [{round(lower, 2)}, {round(upper, 2)}]"
            elif strategy == "drop":
                df = df[~outlier_mask]
                description = f"Removed {affected_rows} outlier rows from '{column}' outside [{round(lower, 2)}, {round(upper, 2)}]"

        elif action == "convert_type":
            if not column or column not in df.columns:
                raise ValueError("Valid 'column' must be specified.")
            target_type = params.get("target_type")
            
            if target_type == "numeric":
                df[column] = pd.to_numeric(df[column], errors="coerce")
                description = f"Converted '{column}' to numeric (coerced invalid entries)"
            elif target_type == "categorical":
                df[column] = df[column].astype(str).astype("category")
                description = f"Converted '{column}' to categorical"
            elif target_type == "datetime":
                df[column] = pd.to_datetime(df[column], errors="coerce")
                description = f"Converted '{column}' to datetime"
            elif target_type == "boolean":
                bool_map = {'true': True, '1': True, 'yes': True, 't': True, 'false': False, '0': False, 'no': False, 'f': False}
                df[column] = df[column].astype(str).str.lower().map(bool_map)
                description = f"Converted '{column}' to boolean"
            else:
                raise ValueError(f"Unsupported target type: {target_type}")

        elif action == "clean_text":
            if not column or column not in df.columns:
                raise ValueError("Valid 'column' must be specified.")
            sub_op = params.get("operation")
            
            if sub_op == "strip":
                df[column] = df[column].astype(str).str.strip()
                description = f"Stripped leading/trailing whitespace in '{column}'"
            elif sub_op == "lowercase":
                df[column] = df[column].astype(str).str.lower()
                description = f"Lowercased text in '{column}'"
            elif sub_op == "uppercase":
                df[column] = df[column].astype(str).str.upper()
                description = f"Uppercased text in '{column}'"
            elif sub_op == "remove_duplicate_spaces":
                df[column] = df[column].astype(str).str.replace(r'\s+', ' ', regex=True).str.strip()
                description = f"Removed duplicate spaces in '{column}'"
            elif sub_op == "normalize_null_strings":
                null_words = ["nan", "null", "none", "na", "n/a", "-", "nil", "missing", "?"]
                df[column] = df[column].apply(lambda x: np.nan if str(x).strip().lower() in null_words else x)
                description = f"Normalized null-like strings in '{column}' to NaN"
            affected_rows = len(df)

        return df, affected_rows, affected_cols, description

data_cleaning_service = DataCleaningService()
