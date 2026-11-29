import math
import numpy as np
import pandas as pd
from typing import Any
import uuid
from datetime import datetime

def generate_id(prefix: str = "ds") -> str:
    """Generate a unique ID with an optional prefix."""
    return f"{prefix}_{uuid.uuid4().hex[:10]}"

def sanitize_for_json(obj: Any) -> Any:
    """
    Recursively sanitize objects (dict, list, primitive) to ensure valid JSON serialization.
    Converts NaN, Infinity, -Infinity to None, numpy types to python native types,
    and timestamps to ISO format strings.
    """
    if obj is None:
        return None
    if isinstance(obj, (float, np.floating)):
        if math.isnan(obj) or np.isnan(obj):
            return None
        if math.isinf(obj) or np.isinf(obj):
            return None
        return float(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, np.ndarray):
        return [sanitize_for_json(x) for x in obj.tolist()]
    if isinstance(obj, pd.Series):
        return [sanitize_for_json(x) for x in obj.tolist()]
    if isinstance(obj, pd.DataFrame):
        return sanitize_for_json(obj.to_dict(orient="records"))
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [sanitize_for_json(x) for x in obj]
    return obj

def format_file_size(size_bytes: int) -> str:
    """Format bytes to human readable format."""
    if size_bytes == 0:
        return "0 B"
    size_name = ("B", "KB", "MB", "GB", "TB")
    i = int(math.floor(math.log(size_bytes, 1024)))
    p = math.pow(1024, i)
    s = round(size_bytes / p, 2)
    return f"{s} {size_name[i]}"
