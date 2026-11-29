import json
from typing import Dict, Any, List, Optional
from app.config import settings

# Attempt to import official google-genai SDK
try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

class GeminiService:
    def __init__(self):
        self.api_key = settings.GEMINI_API_KEY
        self.model_name = settings.GEMINI_MODEL
        self.client = None
        if GENAI_AVAILABLE and self.api_key and self.api_key != "your_actual_api_key_here":
            try:
                self.client = genai.Client(api_key=self.api_key)
            except Exception:
                self.client = None

    def _call_gemini(self, prompt: str, system_instruction: Optional[str] = None) -> Optional[str]:
        # Refresh client if API key was updated in environment
        if not self.client and GENAI_AVAILABLE and settings.GEMINI_API_KEY and settings.GEMINI_API_KEY != "your_actual_api_key_here":
            try:
                self.client = genai.Client(api_key=settings.GEMINI_API_KEY)
            except Exception:
                self.client = None

        if not self.client:
            return None

        try:
            config = types.GenerateContentConfig(
                temperature=0.2,
                system_instruction=system_instruction
            ) if system_instruction else types.GenerateContentConfig(temperature=0.2)
            
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config
            )
            return response.text
        except Exception as e:
            print("Gemini API call failed:", e)
            return None

    def interpret_dataset(self, summary_data: Dict[str, Any], columns_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        AI-powered dataset overview explaining what the dataset represents,
        key patterns, and data quality highlights based on Python-computed metadata.
        """
        prompt = f"""
You are an expert Data Scientist. Interpret this dataset metadata computed by our Python engine:
Dataset Summary:
- Rows: {summary_data.get('total_rows')}
- Columns: {summary_data.get('total_columns')}
- Missing values: {summary_data.get('missing_values')}
- Duplicates: {summary_data.get('duplicate_records')}

Columns summary (names, types, sample values, null counts):
{json.dumps([{ 'col': c.get('column_name') or c.get('name'), 'type': c.get('effective_type') or c.get('dtype'), 'nulls': c.get('missing_count') or c.get('null_count'), 'samples': c.get('sample_values') } for c in columns_data[:20]], indent=2)}

Provide a concise, professional analysis in JSON format with keys:
"dataset_domain": brief domain estimation (e.g. E-commerce transactions, Healthcare clinical trials, Financial records)
"dataset_overview": 2-3 sentence overview of what the data likely represents
"key_observations": list of 3-4 bullet points regarding structure, scale, and feature types
"quality_warnings": list of potential data hygiene issues (missing values, potential IDs, high skew)
"recommended_first_steps": list of 2-3 immediate data cleaning or feature actions
"""
        raw = self._call_gemini(prompt, system_instruction="You are InsightLab AI, a data science assistant. Return valid JSON only.")
        if raw:
            try:
                clean_json = raw.strip().replace("```json", "").replace("```", "").strip()
                return json.loads(clean_json)
            except Exception:
                pass

        # Robust analytical fallback
        row_cnt = summary_data.get('total_rows', 0)
        col_cnt = summary_data.get('total_columns', 0)
        null_cnt = summary_data.get('missing_values', 0)
        
        return {
            "dataset_domain": "Tabular Data Analytics",
            "dataset_overview": f"This dataset consists of {row_cnt:,} records across {col_cnt} distinct attributes, suitable for statistical inference and predictive modeling.",
            "key_observations": [
                f"Dataset comprises {summary_data.get('numerical_features', 0)} numerical and {summary_data.get('categorical_features', 0)} categorical features.",
                f"Contains {null_cnt:,} missing data points requiring imputation or deletion.",
                f"Found {summary_data.get('duplicate_records', 0)} duplicate records."
            ],
            "quality_warnings": [
                "Verify columns with high missingness before model building.",
                "Inspect potential ID columns to avoid target leakage."
            ],
            "recommended_first_steps": [
                "Execute missing value imputation in the Data Cleaning module.",
                "Review distribution skewness in Exploratory Data Analysis."
            ]
        }

    def interpret_hypothesis_result(self, test_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        AI explanation of statistical test results using strictly computed values.
        Never fabricates numbers; interprets significance, effect size, and practical implications.
        """
        prompt = f"""
You are an expert Statistician. Interpret these strictly computed statistical test results:
Test: {test_result.get('test_name')}
Independent Variable: {test_result.get('independent_variable')}
Dependent Variable: {test_result.get('dependent_variable')}
Test Statistic: {test_result.get('test_statistic')}
P-Value: {test_result.get('p_value')}
Alpha Level: {test_result.get('alpha')}
Degrees of Freedom: {test_result.get('degrees_of_freedom')}
Confidence Interval (95%): {test_result.get('confidence_interval_95')}
Effect Size: {json.dumps(test_result.get('effect_size', {}))}
Sample Size: {test_result.get('sample_size')}
Assumptions: {json.dumps(test_result.get('assumption_checks', {}))}

Strict rules:
1. Do not invent any numbers.
2. If p < alpha, reject H0; if p >= alpha, fail to reject H0. Never state that H0 is proven true.
3. Distinguish statistical significance from practical significance.
4. Do not claim causality from observational correlation or group differences.

Provide a JSON response with keys:
"executive_summary": concise 2-sentence summary
"statistical_significance": interpretation of p-value relative to alpha
"practical_significance": interpretation of effect size and confidence intervals
"assumptions_impact": commentary on whether assumption violations might compromise validity
"actionable_takeaway": business or scientific implication
"""
        raw = self._call_gemini(prompt, system_instruction="You are InsightLab AI statistician. Return strictly valid JSON.")
        if raw:
            try:
                clean_json = raw.strip().replace("```json", "").replace("```", "").strip()
                return json.loads(clean_json)
            except Exception:
                pass

        # Robust analytical fallback
        p_val = float(test_result.get("p_value", 1.0))
        alpha = float(test_result.get("alpha", 0.05))
        is_sig = p_val < alpha
        eff = test_result.get("effect_size", {})
        eff_val = eff.get("cohens_d") or eff.get("value") or eff.get("correlation") or "calculated"

        if is_sig:
            summary = f"The test yielded a statistically significant result (p = {p_val:.4e} < {alpha}). We reject the null hypothesis in favor of the alternative."
            pract = f"The effect size ({eff_val}) demonstrates a meaningful observed difference in the sample. 95% CI is {test_result.get('confidence_interval_95')}."
        else:
            summary = f"The test did not attain statistical significance at alpha = {alpha} (p = {p_val:.4f}). There is insufficient evidence to reject the null hypothesis."
            pract = "The observed relationship or difference cannot be reliably distinguished from random variation."

        return {
            "executive_summary": summary,
            "statistical_significance": f"P-value of {p_val:.4e} compared against threshold alpha = {alpha}.",
            "practical_significance": pract,
            "assumptions_impact": "Verify distribution normality and homoscedasticity prior to making irreversible policy or business decisions.",
            "actionable_takeaway": "Incorporate these findings alongside domain expertise without inferring causal mechanisms without controlled experimentation."
        }

    def interpret_model_performance(self, model_record: Dict[str, Any]) -> Dict[str, Any]:
        """
        AI interpretation of machine learning model performance, feature importance,
        and potential overfitting/underfitting.
        """
        prompt = f"""
You are an expert Machine Learning Engineer. Interpret this trained model's performance:
Model: {model_record.get('model_name')} ({model_record.get('task_type')})
Validation Score: {model_record.get('validation_score')}
Training Time: {model_record.get('training_time_seconds')} seconds
Best Parameters: {json.dumps(model_record.get('best_params', {}))}
Metrics: {json.dumps(model_record.get('metrics', {}))}
Feature Importances: {json.dumps(model_record.get('visualizations', {}).get('feature_importances', [])[:8])}

Provide a JSON response with keys:
"performance_overview": concise summary of model quality
"overfitting_risk": evaluation of train score vs test score gap
"key_drivers": interpretation of the top predictive features
"limitations": constraints and potential vulnerability
"recommendations": 2-3 concrete steps to improve predictive power
"""
        raw = self._call_gemini(prompt, system_instruction="You are InsightLab AI ML Engineer. Return valid JSON only.")
        if raw:
            try:
                clean_json = raw.strip().replace("```json", "").replace("```", "").strip()
                return json.loads(clean_json)
            except Exception:
                pass

        # Robust analytical fallback
        metrics = model_record.get("metrics", {})
        task = model_record.get("task_type", "Model")
        val_score = model_record.get("validation_score", 0.0)
        
        train_sc = metrics.get("train_accuracy") or metrics.get("train_r2")
        test_sc = metrics.get("accuracy") or metrics.get("r2_score")
        
        overfitting = "Low"
        if train_sc is not None and test_sc is not None:
            gap = train_sc - test_sc
            if gap > 0.15:
                overfitting = f"Elevated - Training score ({train_sc}) exceeds test score ({test_sc}) by {round(gap*100, 1)}%."
            else:
                overfitting = f"Well regularized - Minor generalization gap of {round(gap*100, 1)}% between train and test."

        return {
            "performance_overview": f"{model_record.get('model_name')} achieved a validation score of {val_score} on the held-out split.",
            "overfitting_risk": overfitting,
            "key_drivers": "Top features identified in the importance ranking provide primary predictive signal for the decision surface.",
            "limitations": "Tree-based models may struggle to extrapolate beyond known numeric ranges; evaluate residual distributions.",
            "recommendations": [
                "Perform feature engineering on interaction terms between top features.",
                "Experiment with hyperparameter tuning on regularization parameters.",
                "Benchmark against ensemble methods in the Model Comparison dashboard."
            ]
        }

    def chat_assistant(self, message: str, context: Dict[str, Any], history: List[Dict[str, str]]) -> str:
        """
        Persistent context-aware chat assistant ("Ask InsightLab AI").
        """
        context_str = json.dumps(context, indent=2)
        system_inst = f"""
You are 'Ask InsightLab AI', an elite data science, statistics, and machine learning conversational partner.
You assist users throughout their data workflow.
Current workspace context:
{context_str}

Guidelines:
1. Provide mathematically and statistically accurate explanations.
2. Ground all answers in the current dataset and calculated results provided in the context.
3. Be professional, clear, and encouraging. Use markdown formatting with bullet points and bold highlights.
4. Distinguish statistical facts from suggestions.
"""
        # Format chat history for prompt
        full_prompt = ""
        for h in history[-6:]: # Last 6 turns for context
            full_prompt += f"{h.get('role', 'user').capitalize()}: {h.get('content')}\n"
        full_prompt += f"User: {message}\nAssistant:"

        response = self._call_gemini(full_prompt, system_instruction=system_inst)
        if response:
            return response.strip()

        # Fallback intelligent response when API key is pending
        msg_lower = message.lower()
        if "missing" in msg_lower:
            return "Based on your current dataset, missing values can be addressed in the **Data Cleaning** module. Numerical columns can be imputed with median (for skewed distributions) or mean (for normal distributions), while categorical columns can be imputed with the mode or a dedicated 'Missing' category."
        elif "hypothesis" in msg_lower or "t-test" in msg_lower or "anova" in msg_lower:
            return "InsightLab AI automatically validates statistical assumptions. For two independent groups with normal distributions and equal variances, use the **Independent two-sample t-test**. If variances are unequal, select **Welch's t-test**. For skewed or non-parametric data, **Mann-Whitney U** is recommended."
        elif "model" in msg_lower or "overfit" in msg_lower:
            return "To evaluate overfitting, compare training performance against validation and cross-validation scores in the **Model Evaluation** module. If training score is significantly higher than test score, consider adding regularization (e.g. Ridge/Lasso, lower max_depth) or pruning redundant features."
        else:
            return f"InsightLab AI is tracking your workflow. You are currently analyzing dataset `{context.get('dataset_name', 'Active Dataset')}` at stage `{context.get('current_stage', 'Exploration')}`. How can I assist you with data cleaning, hypothesis testing, or machine learning configuration?"

gemini_service = GeminiService()
