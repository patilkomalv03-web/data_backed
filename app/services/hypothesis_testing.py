import math
from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from app.services.data_loader import data_loader_service
from app.utils.helpers import generate_id, sanitize_for_json

class HypothesisTestingService:
    def recommend_test(self, dataset_id: str, indep_col: str, dep_col: str) -> Dict[str, Any]:
        """
        Assess variable types, sample sizes, distribution normality, and variance equality
        to recommend the mathematically appropriate statistical test.
        """
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df

        if indep_col not in df.columns or dep_col not in df.columns:
            raise ValueError("Columns not found in dataset.")

        s_indep = df[indep_col].dropna()
        s_dep = df[dep_col].dropna()

        is_indep_num = pd.api.types.is_numeric_dtype(s_indep)
        is_dep_num = pd.api.types.is_numeric_dtype(s_dep)

        recommendation = {}

        if is_indep_num and is_dep_num:
            # Both continuous -> Correlation or Regression
            # Check normality of both
            n_sub = min(500, len(s_indep))
            shapiro_x = stats.shapiro(s_indep.iloc[:n_sub]).pvalue if n_sub >= 3 else 1.0
            shapiro_y = stats.shapiro(s_dep.iloc[:n_sub]).pvalue if n_sub >= 3 else 1.0
            is_normal = (shapiro_x > 0.05 and shapiro_y > 0.05)

            if is_normal:
                rec_test = "Pearson correlation test"
                reason = "Both variables are continuous and satisfy normality assumptions (p > 0.05)."
                alt_test = "Spearman correlation test"
            else:
                rec_test = "Spearman correlation test"
                reason = "Variables are continuous but at least one deviates from a normal distribution (non-parametric rank correlation is robust)."
                alt_test = "Kendall correlation test"

            recommendation = {
                "recommended_test": rec_test,
                "alternative_test": alt_test,
                "reason": reason,
                "assumption_checks": {
                    "normality_x_pvalue": round(float(shapiro_x), 4),
                    "normality_y_pvalue": round(float(shapiro_y), 4),
                    "normality_satisfied": is_normal
                }
            }

        elif not is_indep_num and is_dep_num:
            # Categorical independent, Numerical dependent -> Two-sample t-test / ANOVA
            groups = df.groupby(indep_col)[dep_col].apply(lambda x: x.dropna().tolist()).to_dict()
            valid_groups = {k: v for k, v in groups.items() if len(v) >= 3}
            k_groups = len(valid_groups)

            if k_groups == 2:
                g_keys = list(valid_groups.keys())
                g1_vals = valid_groups[g_keys[0]]
                g2_vals = valid_groups[g_keys[1]]
                
                # Levene variance equality test
                levene_p = float(stats.levene(g1_vals, g2_vals).pvalue) if len(g1_vals) >= 2 and len(g2_vals) >= 2 else 0.0
                equal_var = (levene_p > 0.05)

                # Normality checks
                sh1 = float(stats.shapiro(g1_vals[:500]).pvalue) if len(g1_vals) >= 3 else 1.0
                sh2 = float(stats.shapiro(g2_vals[:500]).pvalue) if len(g2_vals) >= 3 else 1.0
                normal = (sh1 > 0.05 and sh2 > 0.05)

                if normal and equal_var:
                    rec_test = "Independent two-sample t-test"
                    reason = "Two groups, continuous outcome, normal distribution, and equal variances verified."
                    alt_test = "Welch's t-test"
                elif normal and not equal_var:
                    rec_test = "Welch's t-test"
                    reason = "Two groups with continuous outcome and normal distribution, but unequal variances (Levene p <= 0.05)."
                    alt_test = "Mann-Whitney U test"
                else:
                    rec_test = "Mann-Whitney U test"
                    reason = "Non-normal distributions in groups; non-parametric rank-sum test recommended."
                    alt_test = "Welch's t-test"

                recommendation = {
                    "recommended_test": rec_test,
                    "alternative_test": alt_test,
                    "reason": reason,
                    "assumption_checks": {
                        "equal_variance_pvalue": round(levene_p, 4),
                        "equal_variance_satisfied": equal_var,
                        "group1_normality_pvalue": round(sh1, 4),
                        "group2_normality_pvalue": round(sh2, 4),
                        "normality_satisfied": normal
                    }
                }

            elif k_groups > 2:
                # ANOVA or Kruskal-Wallis
                group_lists = list(valid_groups.values())
                levene_p = float(stats.levene(*group_lists).pvalue) if len(group_lists) >= 2 else 0.0
                all_normal = all(stats.shapiro(g[:500]).pvalue > 0.05 for g in group_lists if len(g) >= 3)

                if all_normal and levene_p > 0.05:
                    rec_test = "One-way ANOVA"
                    reason = f"{k_groups} independent groups with continuous outcome, meeting normality and variance equality."
                    alt_test = "Kruskal-Wallis test"
                else:
                    rec_test = "Kruskal-Wallis test"
                    reason = f"{k_groups} groups with violated ANOVA assumptions (non-normal or heteroscedastic); non-parametric test recommended."
                    alt_test = "One-way ANOVA"

                recommendation = {
                    "recommended_test": rec_test,
                    "alternative_test": alt_test,
                    "reason": reason,
                    "assumption_checks": {
                        "equal_variance_pvalue": round(levene_p, 4),
                        "equal_variance_satisfied": (levene_p > 0.05),
                        "normality_satisfied": all_normal
                    }
                }
        else:
            # Both categorical -> Chi-square
            rec_test = "Chi-square test of independence"
            reason = "Both features are categorical; contingency table independence test is suitable."
            alt_test = "Fisher's exact test"
            recommendation = {
                "recommended_test": rec_test,
                "alternative_test": alt_test,
                "reason": reason,
                "assumption_checks": {
                    "expected_cell_frequencies": "Calculated during contingency table computation"
                }
            }

        return sanitize_for_json(recommendation)

    def run_test(self, dataset_id: str, test_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        Execute real statistical test with calculation of:
        - Test statistic, p-value, alpha, degrees of freedom, sample size
        - Effect size (Cohen's d, Hedges' g, Eta squared, Cramér's V, r)
        - Confidence intervals (95%)
        - Assumption verification (Shapiro-Wilk, Levene)
        - Statistical decision statement
        - Visual chart support payload
        """
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df

        test_name = test_config.get("test_name", "Welch's t-test")
        indep_col = test_config.get("independent_variable")
        dep_col = test_config.get("dependent_variable")
        alpha = float(test_config.get("alpha", 0.05))
        tail = test_config.get("tail", "two-tailed")

        sub_df = df[[indep_col, dep_col]].dropna() if indep_col and dep_col else df.dropna()

        result = {
            "test_id": generate_id("test"),
            "test_name": test_name,
            "independent_variable": indep_col,
            "dependent_variable": dep_col,
            "alpha": alpha,
            "tail": tail,
            "sample_size": len(sub_df)
        }

        # 1. TWO-SAMPLE T-TEST / WELCH'S T-TEST
        if test_name in ["Independent two-sample t-test", "Welch's t-test"]:
            groups = sub_df.groupby(indep_col)[dep_col].apply(list).to_dict()
            keys = list(groups.keys())
            if len(keys) < 2:
                raise ValueError(f"Independent variable '{indep_col}' must have at least 2 distinct groups.")
            
            g1 = np.array(groups[keys[0]], dtype=float)
            g2 = np.array(groups[keys[1]], dtype=float)
            equal_var = (test_name == "Independent two-sample t-test")

            t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=equal_var)
            
            # Assumptions
            lev_stat, lev_p = stats.levene(g1, g2) if len(g1) > 1 and len(g2) > 1 else (0, 1)
            sh1_stat, sh1_p = stats.shapiro(g1[:500]) if len(g1) >= 3 else (1, 1)
            sh2_stat, sh2_p = stats.shapiro(g2[:500]) if len(g2) >= 3 else (1, 1)

            # Effect size: Cohen's d and Hedges' g
            n1, n2 = len(g1), len(g2)
            s1, s2 = np.std(g1, ddof=1), np.std(g2, ddof=1)
            s_pooled = np.sqrt(((n1 - 1) * s1**2 + (n2 - 1) * s2**2) / (n1 + n2 - 2)) if (n1 + n2) > 2 else 1.0
            mean_diff = float(np.mean(g1) - np.mean(g2))
            cohens_d = mean_diff / s_pooled if s_pooled > 0 else 0.0
            hedges_g = cohens_d * (1 - (3 / (4 * (n1 + n2) - 9))) if (n1 + n2) > 2 else cohens_d

            # 95% Confidence Interval for mean difference
            se_diff = np.sqrt(s1**2 / n1 + s2**2 / n2)
            df_welch = ((s1**2/n1 + s2**2/n2)**2) / ((s1**2/n1)**2/(n1-1) + (s2**2/n2)**2/(n2-1)) if not equal_var and (n1>1 and n2>1) else (n1 + n2 - 2)
            crit_t = stats.t.ppf(1 - alpha/2, df=max(1, df_welch))
            ci_lower = mean_diff - crit_t * se_diff
            ci_upper = mean_diff + crit_t * se_diff

            result.update({
                "test_statistic": round(float(t_stat), 4),
                "p_value": float(p_val),
                "degrees_of_freedom": round(float(df_welch), 2),
                "mean_difference": round(mean_diff, 4),
                "confidence_interval_95": [round(float(ci_lower), 4), round(float(ci_upper), 4)],
                "effect_size": {
                    "metric": "Cohen's d / Hedges' g",
                    "cohens_d": round(float(cohens_d), 4),
                    "hedges_g": round(float(hedges_g), 4),
                    "interpretation": self._interpret_cohens_d(cohens_d)
                },
                "assumption_checks": {
                    "levene_test": {"statistic": round(float(lev_stat), 4), "p_value": round(float(lev_p), 4), "equal_variance": lev_p > 0.05},
                    "shapiro_normality_g1": {"statistic": round(float(sh1_stat), 4), "p_value": round(float(sh1_p), 4), "is_normal": sh1_p > 0.05},
                    "shapiro_normality_g2": {"statistic": round(float(sh2_stat), 4), "p_value": round(float(sh2_p), 4), "is_normal": sh2_p > 0.05}
                },
                "groups_summary": [
                    {"group": str(keys[0]), "n": n1, "mean": round(float(np.mean(g1)), 4), "std": round(float(s1), 4), "median": round(float(np.median(g1)), 4)},
                    {"group": str(keys[1]), "n": n2, "mean": round(float(np.mean(g2)), 4), "std": round(float(s2), 4), "median": round(float(np.median(g2)), 4)}
                ],
                "visualization": {
                    "type": "group_comparison",
                    "data": [
                        {"group": str(keys[0]), "values": [round(float(x), 3) for x in g1[:100]]},
                        {"group": str(keys[1]), "values": [round(float(x), 3) for x in g2[:100]]}
                    ]
                }
            })

        # 2. MANN-WHITNEY U TEST
        elif test_name == "Mann-Whitney U test":
            groups = sub_df.groupby(indep_col)[dep_col].apply(list).to_dict()
            keys = list(groups.keys())
            g1 = np.array(groups[keys[0]], dtype=float)
            g2 = np.array(groups[keys[1]], dtype=float)
            u_stat, p_val = stats.mannwhitneyu(g1, g2, alternative="two-sided")
            
            # Rank biserial correlation as effect size: r = 1 - (2U)/(n1*n2)
            n1, n2 = len(g1), len(g2)
            r_biserial = 1.0 - (2.0 * u_stat) / (n1 * n2) if (n1 * n2) > 0 else 0.0

            result.update({
                "test_statistic": round(float(u_stat), 4),
                "p_value": float(p_val),
                "effect_size": {
                    "metric": "Rank-Biserial Correlation",
                    "value": round(float(r_biserial), 4)
                },
                "groups_summary": [
                    {"group": str(keys[0]), "n": n1, "median": round(float(np.median(g1)), 4)},
                    {"group": str(keys[1]), "n": n2, "median": round(float(np.median(g2)), 4)}
                ],
                "visualization": {
                    "type": "group_comparison",
                    "data": [
                        {"group": str(keys[0]), "values": [round(float(x), 3) for x in g1[:100]]},
                        {"group": str(keys[1]), "values": [round(float(x), 3) for x in g2[:100]]}
                    ]
                }
            })

        # 3. ONE-WAY ANOVA
        elif test_name == "One-way ANOVA":
            groups = sub_df.groupby(indep_col)[dep_col].apply(list).to_dict()
            group_lists = [np.array(v, dtype=float) for v in groups.values() if len(v) >= 2]
            f_stat, p_val = stats.f_oneway(*group_lists)
            
            # Effect size: Eta squared = SS_between / SS_total
            all_vals = np.concatenate(group_lists)
            grand_mean = np.mean(all_vals)
            ss_total = np.sum((all_vals - grand_mean)**2)
            ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in group_lists)
            eta_squared = ss_between / ss_total if ss_total > 0 else 0.0

            lev_stat, lev_p = stats.levene(*group_lists)

            result.update({
                "test_statistic": round(float(f_stat), 4),
                "p_value": float(p_val),
                "degrees_of_freedom": [len(group_lists) - 1, len(all_vals) - len(group_lists)],
                "effect_size": {
                    "metric": "Eta squared (η²)",
                    "value": round(float(eta_squared), 4),
                    "interpretation": "Small" if eta_squared < 0.06 else ("Medium" if eta_squared < 0.14 else "Large")
                },
                "assumption_checks": {
                    "levene_test": {"statistic": round(float(lev_stat), 4), "p_value": round(float(lev_p), 4), "equal_variance": lev_p > 0.05}
                },
                "groups_summary": [
                    {"group": str(k), "n": len(v), "mean": round(float(np.mean(v)), 4), "std": round(float(np.std(v, ddof=1)), 4)}
                    for k, v in groups.items() if len(v) >= 2
                ],
                "visualization": {
                    "type": "multi_group_bars",
                    "data": [
                        {"group": str(k), "mean": round(float(np.mean(v)), 3), "n": len(v)}
                        for k, v in groups.items() if len(v) >= 2
                    ]
                }
            })

        # 4. KRUSKAL-WALLIS TEST
        elif test_name == "Kruskal-Wallis test":
            groups = sub_df.groupby(indep_col)[dep_col].apply(list).to_dict()
            group_lists = [np.array(v, dtype=float) for v in groups.values() if len(v) >= 2]
            h_stat, p_val = stats.kruskal(*group_lists)
            
            # Epsilon squared: ε² = H / ((N^2 - 1)/(N + 1)) = H / (N - 1)
            total_n = sum(len(g) for g in group_lists)
            epsilon_sq = h_stat / (total_n - 1) if total_n > 1 else 0.0

            result.update({
                "test_statistic": round(float(h_stat), 4),
                "p_value": float(p_val),
                "degrees_of_freedom": len(group_lists) - 1,
                "effect_size": {
                    "metric": "Epsilon squared (ε²)",
                    "value": round(float(epsilon_sq), 4)
                },
                "groups_summary": [
                    {"group": str(k), "n": len(v), "median": round(float(np.median(v)), 4)}
                    for k, v in groups.items() if len(v) >= 2
                ]
            })

        # 5. CHI-SQUARE TEST OF INDEPENDENCE
        elif test_name == "Chi-square test of independence":
            contingency = pd.crosstab(sub_df[indep_col], sub_df[dep_col])
            chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
            
            # Cramér's V = sqrt(chi2 / (n * min(r-1, c-1)))
            n = contingency.values.sum()
            min_dim = min(contingency.shape[0] - 1, contingency.shape[1] - 1)
            cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 and n > 0 else 0.0

            result.update({
                "test_statistic": round(float(chi2), 4),
                "p_value": float(p_val),
                "degrees_of_freedom": int(dof),
                "effect_size": {
                    "metric": "Cramér's V",
                    "value": round(float(cramers_v), 4),
                    "interpretation": "Weak" if cramers_v < 0.2 else ("Moderate" if cramers_v < 0.6 else "Strong")
                },
                "contingency_table": contingency.to_dict(),
                "visualization": {
                    "type": "contingency_matrix",
                    "rows": list(contingency.index.astype(str)),
                    "columns": list(contingency.columns.astype(str)),
                    "values": contingency.values.tolist()
                }
            })

        # 6. CORRELATION TESTS (PEARSON, SPEARMAN, KENDALL)
        elif "correlation" in test_name.lower():
            x = pd.to_numeric(sub_df[indep_col], errors="coerce").dropna()
            y = pd.to_numeric(sub_df[dep_col], errors="coerce").dropna()
            common_idx = x.index.intersection(y.index)
            x, y = x.loc[common_idx], y.loc[common_idx]

            if "pearson" in test_name.lower():
                r_val, p_val = stats.pearsonr(x, y)
                # 95% CI using Fisher z-transform
                z = np.arctanh(r_val)
                se_z = 1.0 / np.sqrt(len(x) - 3) if len(x) > 3 else 0.0
                crit = stats.norm.ppf(1 - alpha / 2)
                ci_low = np.tanh(z - crit * se_z)
                ci_high = np.tanh(z + crit * se_z)
                ci = [round(float(ci_low), 4), round(float(ci_high), 4)]
            elif "spearman" in test_name.lower():
                r_val, p_val = stats.spearmanr(x, y)
                ci = None
            else:
                r_val, p_val = stats.kendalltau(x, y)
                ci = None

            result.update({
                "test_statistic": round(float(r_val), 4),
                "p_value": float(p_val),
                "confidence_interval_95": ci,
                "effect_size": {
                    "metric": "Correlation Coefficient (r)",
                    "value": round(float(r_val), 4),
                    "r_squared": round(float(r_val**2), 4),
                    "interpretation": "Negligible" if abs(r_val) < 0.1 else ("Weak" if abs(r_val) < 0.3 else ("Moderate" if abs(r_val) < 0.7 else "Strong"))
                },
                "visualization": {
                    "type": "scatter",
                    "points": [{"x": float(vx), "y": float(vy)} for vx, vy in zip(x.iloc[:200], y.iloc[:200])]
                }
            })

        # 7. OLS LINEAR REGRESSION
        elif test_name == "OLS regression":
            X = pd.to_numeric(sub_df[indep_col], errors="coerce").dropna()
            y = pd.to_numeric(sub_df[dep_col], errors="coerce").dropna()
            common_idx = X.index.intersection(y.index)
            X, y = X.loc[common_idx], y.loc[common_idx]
            
            X_const = sm.add_constant(X)
            model = sm.OLS(y, X_const).fit()

            result.update({
                "test_statistic": round(float(model.fvalue), 4),
                "p_value": float(model.f_pvalue),
                "r_squared": round(float(model.rsquared), 4),
                "adj_r_squared": round(float(model.rsquared_adj), 4),
                "coefficients": {
                    "const": {"coef": round(float(model.params['const']), 4), "p_value": float(model.pvalues['const'])},
                    indep_col: {"coef": round(float(model.params[indep_col]), 4), "p_value": float(model.pvalues[indep_col])}
                }
            })

        else:
            # Fallback
            result.update({
                "test_statistic": 0.0,
                "p_value": 1.0,
                "message": f"Test '{test_name}' is not recognized or requires additional parameters."
            })

        # DECISION LOGIC (Strict statistical rule: never declare H0 proven true!)
        p_val = result.get("p_value", 1.0)
        if p_val < alpha:
            decision = "Reject Null Hypothesis (H0)"
            decision_text = (
                f"Reject the null hypothesis. The observed evidence is statistically significant at alpha = {alpha} "
                f"(p = {float(p_val):.4e} < {alpha}). There is strong evidence of a significant difference or association."
            )
            is_significant = True
        else:
            decision = "Fail to Reject Null Hypothesis (H0)"
            decision_text = (
                f"Fail to reject the null hypothesis. There is insufficient evidence at alpha = {alpha} "
                f"(p = {float(p_val):.4f} >= {alpha}) to establish a statistically significant difference or relationship."
            )
            is_significant = False

        result["decision"] = decision
        result["decision_text"] = decision_text
        result["is_significant"] = is_significant

        # Save result to session
        session.hypothesis_results.append(result)

        return sanitize_for_json(result)

    def apply_multiple_testing_correction(self, results: List[Dict[str, Any]], method: str = "benjamini_hochberg") -> List[Dict[str, Any]]:
        """
        Multiple hypothesis testing adjustment:
        - bonferroni: p * m
        - holm: step-down
        - benjamini_hochberg: FDR control
        """
        if not results:
            return []

        p_vals = [float(r.get("p_value", 1.0)) for r in results]
        m = len(p_vals)
        adjusted = []

        if method == "bonferroni":
            for p in p_vals:
                adjusted.append(min(1.0, p * m))
        elif method == "holm":
            sorted_indices = np.argsort(p_vals)
            adj = [0.0] * m
            running_max = 0.0
            for rank, idx in enumerate(sorted_indices):
                curr = min(1.0, p_vals[idx] * (m - rank))
                running_max = max(running_max, curr)
                adj[idx] = min(1.0, running_max)
            adjusted = adj
        elif method == "benjamini_hochberg":
            sorted_indices = np.argsort(p_vals)
            adj = [0.0] * m
            for rank, idx in enumerate(sorted_indices):
                # q = p * m / (rank + 1)
                q = (p_vals[idx] * m) / (rank + 1)
                adj[idx] = min(1.0, q)
            # Ensure monotonicity backwards
            for i in range(m - 2, -1, -1):
                idx = sorted_indices[i]
                next_idx = sorted_indices[i + 1]
                adj[idx] = min(adj[idx], adj[next_idx])
            adjusted = adj
        else:
            adjusted = p_vals

        out = []
        for i, res in enumerate(results):
            r_copy = dict(res)
            r_copy["adjusted_p_value"] = round(float(adjusted[i]), 6)
            r_copy["correction_method"] = method
            r_copy["is_significant_after_correction"] = (adjusted[i] < r_copy.get("alpha", 0.05))
            out.append(r_copy)

        return sanitize_for_json(out)

    def _interpret_cohens_d(self, d: float) -> str:
        d_abs = abs(d)
        if d_abs < 0.2:
            return "Negligible effect (|d| < 0.2)"
        elif d_abs < 0.5:
            return "Small effect (0.2 <= |d| < 0.5)"
        elif d_abs < 0.8:
            return "Medium effect (0.5 <= |d| < 0.8)"
        else:
            return "Large effect (|d| >= 0.8)"

hypothesis_testing_service = HypothesisTestingService()
