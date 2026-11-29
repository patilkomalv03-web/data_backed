from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    LabelEncoder
)
from sklearn.feature_selection import (
    VarianceThreshold,
    SelectKBest,
    f_classif,
    f_regression,
    mutual_info_classif,
    mutual_info_regression
)

from app.services.data_loader import data_loader_service
from app.utils.helpers import sanitize_for_json

class PreprocessingService:
    def configure_preprocessing(self, dataset_id: str, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Configure preprocessing pipeline:
        - target_variable: str or None
        - feature_variables: List[str]
        - scaling: { method: 'standard' | 'minmax' | 'robust' | 'none', columns: List[str] }
        - encoding: { method: 'onehot' | 'ordinal' | 'frequency', columns: List[str] }
        - feature_selection: { method: 'variance' | 'kbest' | 'none', k: int, threshold: float }
        - split: { test_size: float, random_state: int, shuffle: bool, stratify: bool, time_series: bool, time_column: Optional[str] }
        """
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df.copy()

        target_col = config.get("target_variable")
        features_list = config.get("feature_variables", [c for c in df.columns if c != target_col])
        split_cfg = config.get("split", {})
        test_size = float(split_cfg.get("test_size", 0.2))
        random_state = int(split_cfg.get("random_state", 42))
        shuffle = bool(split_cfg.get("shuffle", True))
        stratify = bool(split_cfg.get("stratify", False))
        is_time_series = bool(split_cfg.get("time_series", False))
        time_column = split_cfg.get("time_column")

        # Validate columns
        for f in features_list:
            if f not in df.columns:
                raise ValueError(f"Feature '{f}' not in dataset.")
        if target_col and target_col not in df.columns:
            raise ValueError(f"Target '{target_col}' not in dataset.")

        # Drop rows where target is missing if supervised
        if target_col:
            df = df.dropna(subset=[target_col])

        X = df[features_list].copy()
        y = df[target_col].copy() if target_col else None

        # 1. TRAIN-TEST SPLIT (Leakage protection: split FIRST before fitting transformers)
        if y is not None:
            stratify_target = None
            if stratify and not is_time_series:
                # Only stratify if classification with at least 2 instances per class
                vc = y.value_counts()
                if (vc >= 2).all() and len(vc) < 50:
                    stratify_target = y

            if is_time_series and time_column and time_column in df.columns:
                # Chronological split
                sorted_idx = df[time_column].sort_values().index
                split_point = int(len(df) * (1 - test_size))
                train_idx = sorted_idx[:split_point]
                test_idx = sorted_idx[split_point:]
                X_train, X_test = X.loc[train_idx], X.loc[test_idx]
                y_train, y_test = y.loc[train_idx], y.loc[test_idx]
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size, random_state=random_state, shuffle=shuffle, stratify=stratify_target
                )
        else:
            # Unsupervised (Clustering)
            X_train, X_test = train_test_split(X, test_size=test_size, random_state=random_state, shuffle=shuffle)
            y_train, y_test = None, None

        # 2. ENCODING
        encoding_cfg = config.get("encoding", {})
        enc_method = encoding_cfg.get("method", "onehot")
        enc_cols = encoding_cfg.get("columns", list(X_train.select_dtypes(include=["object", "category"]).columns))
        enc_cols = [c for c in enc_cols if c in X_train.columns]

        if enc_cols:
            if enc_method == "onehot":
                ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
                ohe.fit(X_train[enc_cols].astype(str))
                encoded_cols = list(ohe.get_feature_names_out(enc_cols))
                
                train_encoded = pd.DataFrame(ohe.transform(X_train[enc_cols].astype(str)), columns=encoded_cols, index=X_train.index)
                test_encoded = pd.DataFrame(ohe.transform(X_test[enc_cols].astype(str)), columns=encoded_cols, index=X_test.index)
                
                X_train = X_train.drop(columns=enc_cols).join(train_encoded)
                X_test = X_test.drop(columns=enc_cols).join(test_encoded)
                
            elif enc_method == "ordinal":
                oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
                oe.fit(X_train[enc_cols].astype(str))
                X_train[enc_cols] = oe.transform(X_train[enc_cols].astype(str))
                X_test[enc_cols] = oe.transform(X_test[enc_cols].astype(str))
                
            elif enc_method == "frequency":
                for col in enc_cols:
                    freq = X_train[col].value_counts(normalize=True).to_dict()
                    X_train[col] = X_train[col].map(freq).fillna(0)
                    X_test[col] = X_test[col].map(freq).fillna(0)

        # Impute any remaining numeric NaNs with median from train
        num_cols_train = X_train.select_dtypes(include=[np.number]).columns
        medians = X_train[num_cols_train].median()
        X_train[num_cols_train] = X_train[num_cols_train].fillna(medians)
        X_test[num_cols_train] = X_test[num_cols_train].fillna(medians)

        # 3. SCALING
        scaling_cfg = config.get("scaling", {})
        scale_method = scaling_cfg.get("method", "standard")
        scale_cols = scaling_cfg.get("columns", list(X_train.select_dtypes(include=[np.number]).columns))
        scale_cols = [c for c in scale_cols if c in X_train.columns]

        if scale_cols and scale_method != "none":
            if scale_method == "standard":
                scaler = StandardScaler()
            elif scale_method == "minmax":
                scaler = MinMaxScaler()
            elif scale_method == "robust":
                scaler = RobustScaler()
            elif scale_method == "normalizer":
                scaler = Normalizer()
            else:
                scaler = StandardScaler()

            scaler.fit(X_train[scale_cols])
            X_train[scale_cols] = scaler.transform(X_train[scale_cols])
            X_test[scale_cols] = scaler.transform(X_test[scale_cols])

        # 4. FEATURE SELECTION (Optional)
        fs_cfg = config.get("feature_selection", {})
        fs_method = fs_cfg.get("method", "none")
        selected_features = list(X_train.columns)

        if fs_method == "variance":
            threshold = float(fs_cfg.get("threshold", 0.01))
            vt = VarianceThreshold(threshold=threshold)
            vt.fit(X_train)
            selected_features = list(X_train.columns[vt.get_support()])
            X_train = X_train[selected_features]
            X_test = X_test[selected_features]
        elif fs_method == "kbest" and y_train is not None:
            k = min(int(fs_cfg.get("k", 10)), X_train.shape[1])
            is_classification = not pd.api.types.is_numeric_dtype(y_train) or y_train.nunique() < 10
            score_func = f_classif if is_classification else f_regression
            kb = SelectKBest(score_func=score_func, k=k)
            kb.fit(X_train, y_train)
            selected_features = list(X_train.columns[kb.get_support()])
            X_train = X_train[selected_features]
            X_test = X_test[selected_features]

        # Cache split and prepared matrices in session for model training
        session.split_data = {
            "target_variable": target_col,
            "feature_names": selected_features,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
            "config": config
        }

        return sanitize_for_json({
            "status": "success",
            "dataset_id": dataset_id,
            "target_variable": target_col,
            "train_shape": [int(X_train.shape[0]), int(X_train.shape[1])],
            "test_shape": [int(X_test.shape[0]), int(X_test.shape[1])],
            "selected_features": selected_features,
            "train_sample": X_train.head(5).to_dict(orient="records"),
            "leakage_protection": "Enabled - Preprocessors fitted strictly on training folds"
        })

preprocessing_service = PreprocessingService()
