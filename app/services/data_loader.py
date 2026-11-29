import os
import json
import csv
import io
import math
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import pandas as pd
import numpy as np

from app.config import settings
from app.utils.helpers import generate_id, sanitize_for_json, format_file_size

class DatasetVersion:
    def __init__(self, version_id: str, df: pd.DataFrame, description: str, parent_id: Optional[str] = None):
        self.version_id = version_id
        self.df = df.copy()
        self.description = description
        self.parent_id = parent_id
        self.created_at = datetime.utcnow().isoformat()
        self.row_count = int(df.shape[0])
        self.col_count = int(df.shape[1])
        
    def to_dict(self) -> Dict[str, Any]:
        return {
            "version_id": self.version_id,
            "description": self.description,
            "parent_id": self.parent_id,
            "created_at": self.created_at,
            "row_count": self.row_count,
            "col_count": self.col_count,
        }

class DatasetSession:
    def __init__(self, dataset_id: str, name: str, original_filename: str, file_type: str, file_size: int, df: pd.DataFrame):
        self.dataset_id = dataset_id
        self.name = name
        self.original_filename = original_filename
        self.file_type = file_type
        self.file_size = file_size
        self.created_at = datetime.utcnow().isoformat()
        
        # Version lineage
        self.versions: Dict[str, DatasetVersion] = {}
        self.version_history: List[str] = []
        
        # Add initial version v0
        v0 = DatasetVersion("v0", df, "Original Upload", None)
        self.versions["v0"] = v0
        self.version_history.append("v0")
        self.current_version_id = "v0"
        
        # Custom column type overrides
        self.column_type_overrides: Dict[str, str] = {}
        
        # Preprocessing & ML state cache
        self.split_data: Optional[Dict[str, Any]] = None
        self.trained_models: Dict[str, Any] = {}
        self.hypotheses: List[Dict[str, Any]] = []
        self.hypothesis_results: List[Dict[str, Any]] = []
        self.cleaning_history: List[Dict[str, Any]] = []

    @property
    def current_df(self) -> pd.DataFrame:
        return self.versions[self.current_version_id].df

    def add_version(self, df: pd.DataFrame, description: str) -> str:
        version_num = len(self.versions)
        version_id = f"v{version_num}"
        version = DatasetVersion(version_id, df, description, self.current_version_id)
        self.versions[version_id] = version
        self.version_history.append(version_id)
        self.current_version_id = version_id
        return version_id

    def undo(self) -> Optional[str]:
        if len(self.version_history) > 1:
            self.version_history.pop()
            self.current_version_id = self.version_history[-1]
            return self.current_version_id
        return None

    def reset_to_original(self) -> str:
        self.current_version_id = "v0"
        self.version_history = ["v0"]
        return "v0"

class DataLoaderService:
    def __init__(self):
        # In-memory session store: dataset_id -> DatasetSession
        self.datasets: Dict[str, DatasetSession] = {}

    def get_dataset(self, dataset_id: str) -> DatasetSession:
        if dataset_id not in self.datasets:
            raise ValueError(f"Dataset '{dataset_id}' not found.")
        return self.datasets[dataset_id]

    def load_file(self, file_content: bytes, filename: str) -> Tuple[str, DatasetSession]:
        dataset_id = generate_id("ds")
        name = Path(filename).stem
        ext = Path(filename).suffix.lower()
        file_size = len(file_content)

        if file_size > settings.MAX_UPLOAD_SIZE_BYTES:
            raise ValueError(f"File size exceeds maximum allowed size of {settings.MAX_UPLOAD_SIZE_MB}MB.")

        df = self._parse_file(file_content, filename, ext)
        
        # Clean column names (strip leading/trailing whitespace, keep string)
        df.columns = [str(c).strip() for c in df.columns]

        session = DatasetSession(
            dataset_id=dataset_id,
            name=name,
            original_filename=filename,
            file_type=ext.replace(".", "").upper(),
            file_size=file_size,
            df=df
        )

        self.datasets[dataset_id] = session
        return dataset_id, session

    def _parse_file(self, content: bytes, filename: str, ext: str) -> pd.DataFrame:
        try:
            if ext == ".csv":
                # Sniff delimiter
                sample = content[:4096].decode("utf-8", errors="ignore")
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=[",", ";", "\t", "|"])
                    sep = dialect.delimiter
                except Exception:
                    sep = ","
                return pd.read_csv(io.BytesIO(content), sep=sep, encoding="utf-8", encoding_errors="replace")
                
            elif ext in [".xlsx", ".xls"]:
                return pd.read_excel(io.BytesIO(content))
                
            elif ext == ".json":
                # Try records, then try split/index/columns
                try:
                    return pd.read_json(io.BytesIO(content), orient="records")
                except Exception:
                    return pd.read_json(io.BytesIO(content))
                    
            elif ext == ".jsonl":
                return pd.read_json(io.BytesIO(content), lines=True)
                
            elif ext == ".parquet":
                return pd.read_parquet(io.BytesIO(content))
                
            elif ext == ".txt":
                # Detect delimiter for delimited text
                sample = content[:4096].decode("utf-8", errors="ignore")
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=["\t", ",", ";", "|", " "])
                    sep = dialect.delimiter
                except Exception:
                    sep = "\t"
                return pd.read_csv(io.BytesIO(content), sep=sep, encoding="utf-8", encoding_errors="replace")
                
            else:
                # Attempt CSV fallback
                return pd.read_csv(io.BytesIO(content), encoding="utf-8", encoding_errors="replace")
        except Exception as e:
            raise ValueError(f"Failed to parse file '{filename}': {str(e)}")

    def get_preview(
        self,
        dataset_id: str,
        page: int = 1,
        page_size: int = 50,
        sort_by: Optional[str] = None,
        sort_dir: str = "asc",
        search: Optional[str] = None,
        filter_col: Optional[str] = None,
        filter_val: Optional[str] = None,
    ) -> Dict[str, Any]:
        session = self.get_dataset(dataset_id)
        df = session.current_df.copy()

        # Search across all columns
        if search:
            search_str = str(search).lower()
            mask = df.astype(str).apply(lambda row: row.str.lower().str.contains(search_str, regex=False).any(), axis=1)
            df = df[mask]

        # Filter by specific column
        if filter_col and filter_val and filter_col in df.columns:
            f_val = str(filter_val).lower()
            mask = df[filter_col].astype(str).str.lower().str.contains(f_val, regex=False)
            df = df[mask]

        # Sorting
        if sort_by and sort_by in df.columns:
            ascending = (sort_dir.lower() == "asc")
            df = df.sort_values(by=sort_by, ascending=ascending)

        total_filtered_rows = len(df)
        total_pages = max(1, math.ceil(total_filtered_rows / page_size))
        page = max(1, min(page, total_pages))
        
        start_idx = (page - 1) * page_size
        end_idx = start_idx + page_size
        page_df = df.iloc[start_idx:end_idx]

        # Dataset Summary Cards (calculated on full current dataframe)
        full_df = session.current_df
        total_rows = int(full_df.shape[0])
        total_cols = int(full_df.shape[1])
        num_cols = list(full_df.select_dtypes(include=[np.number]).columns)
        cat_cols = list(full_df.select_dtypes(include=["object", "category", "string"]).columns)
        dt_cols = list(full_df.select_dtypes(include=["datetime", "datetimetz"]).columns)
        total_missing = int(full_df.isna().sum().sum())
        total_duplicates = int(full_df.duplicated().sum())
        memory_usage_bytes = int(full_df.memory_usage(deep=True).sum())

        columns_meta = []
        for col in full_df.columns:
            series = full_df[col]
            missing_cnt = int(series.isna().sum())
            unique_cnt = int(series.nunique())
            columns_meta.append({
                "name": col,
                "dtype": str(series.dtype),
                "null_count": missing_cnt,
                "null_percentage": round(missing_cnt / max(1, total_rows) * 100, 2),
                "unique_count": unique_cnt,
                "is_numeric": bool(pd.api.types.is_numeric_dtype(series)),
                "is_datetime": bool(pd.api.types.is_datetime64_any_dtype(series))
            })

        # Convert page data to records
        # Replace NaN with None for JSON safety
        records = page_df.replace({np.nan: None}).to_dict(orient="records")

        return sanitize_for_json({
            "dataset_id": dataset_id,
            "name": session.name,
            "current_version": session.current_version_id,
            "versions": [v.to_dict() for v in session.versions.values()],
            "summary": {
                "total_rows": total_rows,
                "total_columns": total_cols,
                "numerical_features": len(num_cols),
                "categorical_features": len(cat_cols),
                "datetime_features": len(dt_cols),
                "missing_values": total_missing,
                "duplicate_records": total_duplicates,
                "memory_usage": format_file_size(memory_usage_bytes),
                "memory_bytes": memory_usage_bytes,
                "file_size": format_file_size(session.file_size),
                "file_type": session.file_type
            },
            "pagination": {
                "page": page,
                "page_size": page_size,
                "total_pages": total_pages,
                "total_rows": total_filtered_rows
            },
            "columns": columns_meta,
            "data": records
        })

    def list_datasets(self) -> List[Dict[str, Any]]:
        result = []
        for d_id, sess in self.datasets.items():
            curr = sess.current_df
            result.append({
                "dataset_id": d_id,
                "name": sess.name,
                "filename": sess.original_filename,
                "file_type": sess.file_type,
                "file_size": format_file_size(sess.file_size),
                "created_at": sess.created_at,
                "current_version": sess.current_version_id,
                "versions_count": len(sess.versions),
                "rows": int(curr.shape[0]),
                "columns": int(curr.shape[1])
            })
        return result

    def delete_dataset(self, dataset_id: str) -> bool:
        if dataset_id in self.datasets:
            del self.datasets[dataset_id]
            return True
        return False

# Global singleton
data_loader_service = DataLoaderService()
