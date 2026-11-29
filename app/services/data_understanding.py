import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional

from app.services.data_loader import data_loader_service
from app.utils.helpers import sanitize_for_json

class DataUnderstandingService:
    def analyze_structure(self, dataset_id: str) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        total_rows = len(df)
        
        columns_analysis = []
        
        num_cols_count = 0
        cat_cols_count = 0
        bool_cols_count = 0
        dt_cols_count = 0
        id_cols_count = 0
        const_cols_count = 0
        high_card_cols_count = 0

        for col in df.columns:
            series = df[col]
            missing_count = int(series.isna().sum())
            missing_pct = round((missing_count / max(1, total_rows)) * 100, 2)
            non_null = series.dropna()
            unique_count = int(non_null.nunique())
            
            # Determine classified type (or use user override if present)
            user_override = session.column_type_overrides.get(col)
            
            raw_dtype = str(series.dtype)
            is_constant = (unique_count <= 1)
            is_identifier = False
            is_high_cardinality = False
            
            # Classification logic
            if pd.api.types.is_bool_dtype(series) or (unique_count == 2 and set(non_null.unique()).issubset({0, 1, '0', '1', True, False, 'True', 'False', 'true', 'false'})):
                detected_type = "boolean"
                bool_cols_count += 1
            elif pd.api.types.is_datetime64_any_dtype(series):
                detected_type = "datetime"
                dt_cols_count += 1
            elif pd.api.types.is_numeric_dtype(series):
                # Check if it could be an identifier column (e.g. sequence 1..N or col name contains id/key)
                col_lower = str(col).lower()
                if (unique_count == total_rows and total_rows > 10) or any(k in col_lower for k in ["id", "key", "index", "code", "uuid"]):
                    if unique_count == total_rows:
                        is_identifier = True
                        id_cols_count += 1
                detected_type = "numerical"
                num_cols_count += 1
            else:
                # String / Object
                col_lower = str(col).lower()
                # Check if it might be a date string
                is_date_candidate = False
                if any(k in col_lower for k in ["date", "time", "timestamp", "year", "month"]):
                    try:
                        pd.to_datetime(non_null.head(20), errors="raise")
                        is_date_candidate = True
                    except Exception:
                        pass
                
                if is_date_candidate:
                    detected_type = "datetime"
                    dt_cols_count += 1
                else:
                    detected_type = "categorical"
                    cat_cols_count += 1
                    if unique_count == total_rows and total_rows > 10:
                        is_identifier = True
                        id_cols_count += 1
                    elif unique_count > 50 and (unique_count / max(1, total_rows)) > 0.3:
                        is_high_cardinality = True
                        high_card_cols_count += 1

            if is_constant:
                const_cols_count += 1

            # Final type considering override
            effective_type = user_override if user_override else detected_type

            # Suggested Role
            if is_identifier:
                suggested_role = "Identifier"
            elif is_constant:
                suggested_role = "Irrelevant / Drop"
            elif missing_pct > 70:
                suggested_role = "High Missingness / Drop"
            else:
                # Feature or Target Candidate
                suggested_role = "Feature"

            # Potential Issues detection
            issues = []
            if missing_pct > 50:
                issues.append(f"High missingness ({missing_pct}%)")
            elif missing_pct > 0:
                issues.append(f"Contains {missing_count} missing values ({missing_pct}%)")
                
            if is_constant:
                issues.append("Constant column (zero variance, provides no predictive information)")
            if is_identifier:
                issues.append("Potential primary key or identifier column")
            if is_high_cardinality:
                issues.append(f"High cardinality ({unique_count} distinct categories)")
                
            if detected_type == "numerical" and len(non_null) > 10:
                skew = series.skew()
                if abs(skew) > 2.0:
                    issues.append(f"High skewness ({round(skew, 2)})")

            # Sample values (up to 5 unique non-null samples)
            sample_values = [str(x) for x in non_null.unique()[:5]]

            columns_analysis.append({
                "column_name": col,
                "raw_dtype": raw_dtype,
                "detected_type": detected_type,
                "effective_type": effective_type,
                "user_override": user_override,
                "unique_count": unique_count,
                "missing_count": missing_count,
                "missing_percentage": missing_pct,
                "sample_values": sample_values,
                "suggested_role": suggested_role,
                "is_constant": is_constant,
                "is_identifier": is_identifier,
                "is_high_cardinality": is_high_cardinality,
                "potential_issues": issues
            })

        overall_quality_score = max(0, 100 - int((session.current_df.isna().sum().sum() / max(1, total_rows * max(1, len(df.columns)))) * 100) - (const_cols_count * 5))

        return sanitize_for_json({
            "dataset_id": dataset_id,
            "dataset_name": session.name,
            "total_rows": total_rows,
            "total_columns": len(df.columns),
            "quality_score": overall_quality_score,
            "type_counts": {
                "numerical": num_cols_count,
                "categorical": cat_cols_count,
                "boolean": bool_cols_count,
                "datetime": dt_cols_count,
                "identifiers": id_cols_count,
                "constants": const_cols_count,
                "high_cardinality": high_card_cols_count
            },
            "columns": columns_analysis
        })

    def override_column_type(self, dataset_id: str, column_name: str, new_type: str) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        if column_name not in session.current_df.columns:
            raise ValueError(f"Column '{column_name}' not found.")
        
        valid_types = ["numerical", "categorical", "boolean", "datetime", "text"]
        if new_type not in valid_types:
            raise ValueError(f"Invalid column type '{new_type}'. Must be one of {valid_types}")
            
        session.column_type_overrides[column_name] = new_type
        return {"status": "success", "column": column_name, "new_type": new_type}

data_understanding_service = DataUnderstandingService()
