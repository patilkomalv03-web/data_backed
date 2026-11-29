import io
import pandas as pd
import numpy as np
from app.services.data_loader import data_loader_service
from app.services.data_understanding import data_understanding_service
from app.services.eda_service import eda_service
from app.services.data_cleaning import data_cleaning_service
from app.services.preprocessing import preprocessing_service
from app.services.feature_engineering import feature_engineering_service
from app.services.hypothesis_generation import hypothesis_generation_service
from app.services.hypothesis_testing import hypothesis_testing_service
from app.services.model_recommendation import model_recommendation_service
from app.services.model_training import model_training_service
from app.services.model_evaluation import model_evaluation_service
from app.services.report_service import report_service

def sample_dataset():
    # Create synthetic dataset with known properties
    np.random.seed(42)
    n = 120
    group = np.array(["GroupA"] * 60 + ["GroupB"] * 60)
    # GroupA mean=50, GroupB mean=65 (known significant difference)
    metric_x = np.concatenate([np.random.normal(50, 3, 60), np.random.normal(65, 3, 60)])
    # metric_y is strongly correlated with metric_x (known high correlation)
    metric_y = metric_x * 1.5 + np.random.normal(0, 1.5, n)
    category_c = np.random.choice(["Cat1", "Cat2", "Cat3"], size=n)
    
    # Introduce some missing values and an outlier in a specific feature
    df = pd.DataFrame({
        "id": range(1, n + 1),
        "group": group,
        "metric_x": metric_x,
        "metric_y": metric_y,
        "category_c": category_c
    })
    df.loc[0, "metric_x"] = np.nan
    df.loc[1, "category_c"] = np.nan

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    dataset_id, session = data_loader_service.load_file(csv_bytes, "test_experiment.csv")
    return dataset_id

def test_data_loader_and_preview(sample_dataset_id):
    preview = data_loader_service.get_preview(sample_dataset_id, page=1, page_size=20)
    assert preview["summary"]["total_rows"] == 120
    assert preview["summary"]["total_columns"] == 5
    assert len(preview["data"]) == 20
    assert preview["summary"]["missing_values"] == 2

def test_data_understanding(sample_dataset_id):
    res = data_understanding_service.analyze_structure(sample_dataset_id)
    assert res["total_rows"] == 120
    cols = {c["column_name"]: c for c in res["columns"]}
    assert cols["id"]["is_identifier"] is True
    assert cols["metric_x"]["effective_type"] == "numerical"
    assert cols["group"]["effective_type"] == "categorical"

def test_eda_statistics_and_correlation(sample_dataset_id):
    stats_res = eda_service.get_statistics(sample_dataset_id)
    assert "metric_x" in stats_res["numerical"]
    assert "group" in stats_res["categorical"]
    
    corr_res = eda_service.get_correlation(sample_dataset_id, method="pearson")
    assert len(corr_res["top_correlated_pairs"]) > 0
    # metric_x and metric_y should be strongly correlated
    pair = next(p for p in corr_res["top_correlated_pairs"] if "metric_x" in (p["feature1"], p["feature2"]) and "metric_y" in (p["feature1"], p["feature2"]))
    assert pair["abs_correlation"] > 0.8

def test_data_cleaning_workflow(sample_dataset_id):
    # 1. Preview missing value median imputation
    prev = data_cleaning_service.preview_cleaning(sample_dataset_id, "handle_missing", {"column": "metric_x", "method": "median"})
    assert prev["affected_rows"] == 1

    # 2. Apply cleaning
    res = data_cleaning_service.apply_cleaning(sample_dataset_id, "handle_missing", {"column": "metric_x", "method": "median"})
    assert res["status"] == "success"
    assert res["new_version"] == "v1"

    # 3. Test Undo
    undo_res = data_cleaning_service.undo_cleaning(sample_dataset_id)
    assert undo_res["current_version"] == "v0"

    # 4. Re-apply cleaning so dataset is clean
    data_cleaning_service.apply_cleaning(sample_dataset_id, "handle_missing", {"column": "metric_x", "method": "median"})

def test_hypothesis_generation_and_welch_ttest(sample_dataset_id):
    # Candidate generation
    candidates = hypothesis_generation_service.generate_candidate_hypotheses(sample_dataset_id)
    assert len(candidates) > 0

    # Execute Welch's t-test comparing GroupA vs GroupB on metric_x
    test_cfg = {
        "test_name": "Welch's t-test",
        "independent_variable": "group",
        "dependent_variable": "metric_x",
        "alpha": 0.05
    }
    result = hypothesis_testing_service.run_test(sample_dataset_id, test_cfg)
    assert result["test_name"] == "Welch's t-test"
    assert result["p_value"] < 0.001
    assert result["decision"] == "Reject Null Hypothesis (H0)"
    assert result["effect_size"]["metric"] == "Cohen's d / Hedges' g"
    assert abs(result["effect_size"]["cohens_d"]) > 1.0 # large effect

def test_multiple_testing_correction():
    raw_results = [
        {"test_id": "1", "p_value": 0.005, "alpha": 0.05},
        {"test_id": "2", "p_value": 0.03, "alpha": 0.05},
        {"test_id": "3", "p_value": 0.08, "alpha": 0.05}
    ]
    adj_bh = hypothesis_testing_service.apply_multiple_testing_correction(raw_results, "benjamini_hochberg")
    assert len(adj_bh) == 3
    assert adj_bh[0]["adjusted_p_value"] <= 0.05
    assert adj_bh[0]["is_significant_after_correction"] is True

def test_machine_learning_pipeline(sample_dataset_id):
    # 1. Clean missing values first so modeling has clean data
    data_cleaning_service.apply_cleaning(sample_dataset_id, "handle_missing", {"column": "metric_x", "method": "median"})
    data_cleaning_service.apply_cleaning(sample_dataset_id, "handle_missing", {"column": "category_c", "method": "mode"})

    # 2. Problem identification
    prob = model_recommendation_service.identify_problem(sample_dataset_id, "group")
    assert prob["problem_type"] == "Binary Classification"

    # 3. Train models
    train_payload = {
        "target_variable": "group",
        "models": ["random_forest_classifier", "logistic_regression"],
        "cv_folds": 3
    }
    train_res = model_training_service.train_models(sample_dataset_id, train_payload)
    assert len(train_res["trained_models"]) == 2
    
    # 4. Model comparison
    comp = model_evaluation_service.compare_models(sample_dataset_id)
    assert len(comp["comparison_table"]) == 2
    assert comp["best_model"] is not None

def test_reports_generation(sample_dataset_id):
    # PDF report
    pdf_res = report_service.generate_report(sample_dataset_id, {"format": "pdf", "sections": ["overview", "eda"]})
    assert pdf_res["format"] == "pdf"
    assert pdf_res["file_size"] > 0

    # Excel report
    excel_res = report_service.generate_report(sample_dataset_id, {"format": "xlsx", "sections": ["overview", "eda"]})
    assert excel_res["format"] == "xlsx"
    assert excel_res["file_size"] > 0
