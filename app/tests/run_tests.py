import os
import sys
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(backend_dir))

import test_core

def run_all_tests():
    print("=" * 60)
    print("INSIGHTLAB AI BACKEND VERIFICATION TEST SUITE")
    print("=" * 60)
    
    # Setup fixture
    print("\n[1/7] Initializing Synthetic Experiment Dataset...")
    ds_id = test_core.sample_dataset()
    print(f"  --> Dataset created successfully: ID = {ds_id}")

    tests = [
        ("Data Loader & Interactive Preview", test_core.test_data_loader_and_preview),
        ("Data Understanding Structure Analysis", test_core.test_data_understanding),
        ("EDA Descriptive Stats & Correlation", test_core.test_eda_statistics_and_correlation),
        ("Data Cleaning Workflow (Impute, Cap, Undo, Reset)", test_core.test_data_cleaning_workflow),
        ("Hypothesis Generation & Welch's t-test", test_core.test_hypothesis_generation_and_welch_ttest),
        ("Multiple Testing Correction (Benjamini-Hochberg)", test_core.test_multiple_testing_correction),
        ("ML Pipeline (Identification, Multi-Model Training, Comparison)", test_core.test_machine_learning_pipeline),
        ("Reports Generation (PDF & Excel Exports)", test_core.test_reports_generation)
    ]

    passed = 0
    failed = 0

    for name, func in tests:
        try:
            print(f"\nRunning: {name}...")
            if func.__code__.co_argcount == 1:
                func(ds_id)
            else:
                func()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception as e:
            print(f"  [FAIL] {name}: {str(e)}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 60)
    print(f"TEST RESULTS: {passed} PASSED, {failed} FAILED")
    print("=" * 60)
    
    if failed > 0:
        sys.exit(1)

if __name__ == "__main__":
    run_all_tests()
