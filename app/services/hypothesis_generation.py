from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd

from app.services.data_loader import data_loader_service
from app.utils.helpers import generate_id, sanitize_for_json

class HypothesisGenerationService:
    def generate_candidate_hypotheses(self, dataset_id: str) -> List[Dict[str, Any]]:
        """
        Synthesize statistically viable hypotheses from the dataset's features,
        data types, group counts, and distributions.
        """
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        
        num_cols = list(df.select_dtypes(include=[np.number]).columns)
        cat_cols = list(df.select_dtypes(include=["object", "category", "string", "bool"]).columns)
        
        hypotheses = []

        # 1. Two-group numerical comparisons (e.g., gender vs income, churn vs usage)
        for cat in cat_cols:
            non_null = df[cat].dropna()
            unique_vals = non_null.unique()
            if len(unique_vals) == 2:
                g1, g2 = str(unique_vals[0]), str(unique_vals[1])
                for num in num_cols[:3]: # top numericals
                    h_id = generate_id("hyp")
                    hypotheses.append({
                        "id": h_id,
                        "title": f"Mean difference in {num} by {cat}",
                        "research_question": f"Is there a statistically significant difference in mean {num} between {cat}='{g1}' and '{g2}'?",
                        "null_hypothesis": f"There is no difference in the population mean of {num} between {cat}='{g1}' and '{g2}' (μ1 = μ2).",
                        "alternative_hypothesis": f"There is a significant difference in the population mean of {num} between {cat}='{g1}' and '{g2}' (μ1 ≠ μ2).",
                        "independent_variable": cat,
                        "dependent_variable": num,
                        "comparison_type": "two_groups",
                        "suggested_test": "Welch's t-test",
                        "alternative_test": "Mann-Whitney U test",
                        "reason": f"{cat} has exactly two independent groups ('{g1}' vs '{g2}') and {num} is continuous.",
                        "required_assumptions": ["Independence of observations", "Normality within groups", "Homogeneity of variance (or use Welch)"],
                        "importance": "High - compares outcome distribution between core segments.",
                        "alpha": 0.05,
                        "status": "candidate"
                    })
            elif 3 <= len(unique_vals) <= 6:
                # Multi-group comparison (ANOVA / Kruskal-Wallis)
                for num in num_cols[:2]:
                    h_id = generate_id("hyp")
                    hypotheses.append({
                        "id": h_id,
                        "title": f"Comparison of {num} across {cat} categories",
                        "research_question": f"Does the average {num} vary significantly across different {cat} groups?",
                        "null_hypothesis": f"The population means of {num} are equal across all categories of {cat} (μ1 = μ2 = ... = μk).",
                        "alternative_hypothesis": f"At least one category of {cat} has a different population mean of {num}.",
                        "independent_variable": cat,
                        "dependent_variable": num,
                        "comparison_type": "multiple_groups",
                        "suggested_test": "One-way ANOVA",
                        "alternative_test": "Kruskal-Wallis test",
                        "reason": f"{cat} contains {len(unique_vals)} distinct groups and {num} is numerical.",
                        "required_assumptions": ["Normal distribution within each group", "Homoscedasticity (equal variances across groups)", "Independence"],
                        "importance": "Medium - identifies segment-level variations.",
                        "alpha": 0.05,
                        "status": "candidate"
                    })

        # 2. Correlation between numerical variables
        if len(num_cols) >= 2:
            corr_mat = df[num_cols].corr().abs()
            # find most correlated pair and moderate pair
            pairs = []
            for i in range(len(num_cols)):
                for j in range(i + 1, len(num_cols)):
                    val = corr_mat.iloc[i, j]
                    if not np.isnan(val):
                        pairs.append((num_cols[i], num_cols[j], val))
            pairs.sort(key=lambda x: x[2], reverse=True)

            for col1, col2, val in pairs[:3]:
                h_id = generate_id("hyp")
                hypotheses.append({
                    "id": h_id,
                    "title": f"Linear association between {col1} and {col2}",
                    "research_question": f"Is there a statistically significant linear correlation between {col1} and {col2}?",
                    "null_hypothesis": f"There is no correlation between {col1} and {col2} in the population (ρ = 0).",
                    "alternative_hypothesis": f"There is a non-zero correlation between {col1} and {col2} (ρ ≠ 0).",
                    "independent_variable": col1,
                    "dependent_variable": col2,
                    "comparison_type": "correlation",
                    "suggested_test": "Pearson correlation test",
                    "alternative_test": "Spearman rank correlation",
                    "reason": f"Both variables are continuous numerical features (observed sample r = {round(val, 2)}).",
                    "required_assumptions": ["Bivariate normality", "Linear relationship", "Absence of extreme outliers"],
                    "importance": "High - establishes strength and direction of association.",
                    "alpha": 0.05,
                    "status": "candidate"
                })

        # 3. Categorical Association (Chi-square test of independence)
        if len(cat_cols) >= 2:
            c1, c2 = cat_cols[0], cat_cols[1]
            if df[c1].nunique() <= 10 and df[c2].nunique() <= 10:
                h_id = generate_id("hyp")
                hypotheses.append({
                    "id": h_id,
                    "title": f"Association between {c1} and {c2}",
                    "research_question": f"Is there a statistically significant dependency between {c1} and {c2}?",
                    "null_hypothesis": f"{c1} and {c2} are independent categorical variables.",
                    "alternative_hypothesis": f"{c1} and {c2} are dependent (associated).",
                    "independent_variable": c1,
                    "dependent_variable": c2,
                    "comparison_type": "categorical_association",
                    "suggested_test": "Chi-square test of independence",
                    "alternative_test": "Fisher's exact test",
                    "reason": f"Both features are categorical with discrete categories.",
                    "required_assumptions": ["Expected cell frequency ≥ 5 in at least 80% of cells", "Independent observations"],
                    "importance": "Medium - assesses categorical dependency.",
                    "alpha": 0.05,
                    "status": "candidate"
                })

        # Save candidates in session
        session.hypotheses = hypotheses
        return sanitize_for_json(hypotheses)

    def create_custom_hypothesis(self, dataset_id: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        session = data_loader_service.get_dataset(dataset_id)
        indep = payload.get("independent_variable")
        dep = payload.get("dependent_variable")
        test_type = payload.get("test_type", "Independent t-test")
        alpha = float(payload.get("alpha", 0.05))
        tail = payload.get("tail", "two-tailed")

        h_id = generate_id("hyp")
        
        # Auto-formulate H0 and H1
        null_h = payload.get("null_hypothesis")
        alt_h = payload.get("alternative_hypothesis")
        
        if not null_h:
            null_h = f"There is no significant difference or effect of {indep} on {dep}."
        if not alt_h:
            alt_h = f"There is a statistically significant effect or relationship between {indep} and {dep}."

        custom_hyp = {
            "id": h_id,
            "title": payload.get("title", f"Hypothesis: {indep} vs {dep}"),
            "research_question": payload.get("research_question", f"Does {indep} significantly relate to {dep}?"),
            "null_hypothesis": null_h,
            "alternative_hypothesis": alt_h,
            "independent_variable": indep,
            "dependent_variable": dep,
            "suggested_test": test_type,
            "alpha": alpha,
            "tail": tail,
            "status": "custom"
        }
        
        session.hypotheses.append(custom_hyp)
        return sanitize_for_json(custom_hyp)

hypothesis_generation_service = HypothesisGenerationService()
