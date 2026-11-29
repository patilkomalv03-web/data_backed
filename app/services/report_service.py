import os
import io
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np

from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfgen import canvas
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side

from app.config import settings
from app.services.data_loader import data_loader_service
from app.services.eda_service import eda_service
from app.services.data_understanding import data_understanding_service
from app.utils.helpers import generate_id, sanitize_for_json

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(num_pages)
            super().showPage()
        super().save()

    def draw_page_number(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 9)
        self.setFillColor(colors.HexColor("#64748B"))
        # Footer
        footer_text = f"InsightLab AI  |  Page {self._pageNumber} of {page_count}"
        self.drawRightString(letter[0] - 54, 36, footer_text)
        self.drawString(54, 36, "Confidential Data Science Report")
        self.setStrokeColor(colors.HexColor("#CBD5E1"))
        self.setLineWidth(0.5)
        self.line(54, 50, letter[0] - 54, 50)
        self.restoreState()

class ReportService:
    def generate_report(self, dataset_id: str, options: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate comprehensive data science report in PDF, Excel, CSV, or JSON format.
        """
        session = data_loader_service.get_dataset(dataset_id)
        df = session.current_df
        report_format = options.get("format", "pdf").lower()
        sections = options.get("sections", ["overview", "eda", "cleaning", "hypotheses", "models"])
        
        report_id = generate_id("rep")
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        filename = f"InsightLab_{session.name}_{timestamp}.{report_format}"
        file_path = settings.REPORTS_DIR / filename

        if report_format == "pdf":
            self._generate_pdf(session, file_path, sections)
        elif report_format in ["xlsx", "excel"]:
            self._generate_excel(session, file_path, sections)
        elif report_format == "csv":
            df.to_csv(file_path, index=False)
        elif report_format == "json":
            self._generate_json(session, file_path, sections)
        else:
            raise ValueError(f"Unsupported report format: {report_format}")

        return sanitize_for_json({
            "report_id": report_id,
            "filename": filename,
            "format": report_format,
            "file_size": os.path.getsize(file_path),
            "created_at": datetime.utcnow().isoformat(),
            "download_url": f"/api/reports/{dataset_id}/download/{filename}"
        })

    def _generate_pdf(self, session, file_path: Path, sections: List[str]):
        doc = SimpleDocTemplate(
            str(file_path),
            pagesize=letter,
            leftMargin=54,
            rightMargin=54,
            topMargin=54,
            bottomMargin=64
        )
        
        styles = getSampleStyleSheet()
        title_style = ParagraphStyle(
            "DocTitle",
            parent=styles["Heading1"],
            fontSize=26,
            leading=32,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=8
        )
        subtitle_style = ParagraphStyle(
            "DocSubtitle",
            parent=styles["Normal"],
            fontSize=12,
            leading=16,
            textColor=colors.HexColor("#475569"),
            spaceAfter=24
        )
        h1_style = ParagraphStyle(
            "Heading1_Custom",
            parent=styles["Heading2"],
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#0F172A"),
            spaceBefore=16,
            spaceAfter=10
        )
        body_style = ParagraphStyle(
            "Body_Custom",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#334155"),
            spaceAfter=8
        )

        elements = []

        # 1. Cover / Title Section
        elements.append(Paragraph("InsightLab AI", title_style))
        elements.append(Paragraph(f"Comprehensive Data Science Report: <b>{session.name}</b>", subtitle_style))
        elements.append(Paragraph(f"<b>Generated:</b> {datetime.utcnow().strftime('%B %d, %Y - %H:%M UTC')} | <b>Dataset ID:</b> {session.dataset_id} | <b>Active Version:</b> {session.current_version_id}", body_style))
        elements.append(Spacer(1, 15))

        df = session.current_df

        # 2. Executive Summary Table
        summary_data = [
            ["Metric", "Value", "Metric", "Value"],
            ["Total Rows", f"{len(df):,}", "Total Features", f"{df.shape[1]}"],
            ["Numerical Features", str(len(df.select_dtypes(include=[np.number]).columns)), "Categorical Features", str(len(df.select_dtypes(include=['object', 'category']).columns))],
            ["Total Missing Cells", f"{df.isna().sum().sum():,}", "Duplicate Records", f"{df.duplicated().sum():,}"],
            ["Cleaned Versions", str(len(session.versions)), "Original File", session.original_filename]
        ]
        t_summary = Table(summary_data, colWidths=[120, 130, 120, 130])
        t_summary.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#F1F5F9")),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 9),
            ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ('PADDING', (0, 0), (-1, -1), 6),
        ]))
        elements.append(t_summary)
        elements.append(Spacer(1, 20))

        # 3. Exploratory Data Analysis Section
        if "eda" in sections:
            elements.append(Paragraph("1. Exploratory Data Analysis Summary", h1_style))
            num_cols = df.select_dtypes(include=[np.number]).columns[:6]
            if len(num_cols) > 0:
                eda_headers = ["Feature", "Mean", "Std", "Min", "Median", "Max", "Skew"]
                eda_rows = [eda_headers]
                for col in num_cols:
                    s = df[col].dropna()
                    eda_rows.append([
                        str(col)[:18],
                        f"{s.mean():.2f}",
                        f"{s.std():.2f}",
                        f"{s.min():.2f}",
                        f"{s.median():.2f}",
                        f"{s.max():.2f}",
                        f"{s.skew():.2f}"
                    ])
                t_eda = Table(eda_rows, colWidths=[110, 65, 65, 65, 65, 65, 65])
                t_eda.setStyle(TableStyle([
                    ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#2563EB")),
                    ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                    ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                    ('FONTSIZE', (0, 0), (-1, -1), 8),
                    ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ('PADDING', (0, 0), (-1, -1), 5),
                ]))
                elements.append(t_eda)
                elements.append(Spacer(1, 15))

        # 4. Data Cleaning Audit Trail
        if "cleaning" in sections and session.cleaning_history:
            elements.append(Paragraph("2. Data Cleaning & Version Lineage", h1_style))
            clean_headers = ["Version", "Operation", "Affected Columns", "Affected Rows", "Timestamp"]
            clean_rows = [clean_headers]
            for h in session.cleaning_history:
                clean_rows.append([
                    h.get("version_id", ""),
                    str(h.get("action", ""))[:20],
                    str(h.get("params", {}).get("column") or "Multiple")[:18],
                    str(h.get("affected_rows", 0)),
                    str(h.get("timestamp", ""))[:19]
                ])
            t_clean = Table(clean_rows, colWidths=[60, 130, 120, 80, 110])
            t_clean.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0284C7")),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ('PADDING', (0, 0), (-1, -1), 5),
            ]))
            elements.append(t_clean)
            elements.append(Spacer(1, 15))

        # 5. Statistical Hypothesis Testing
        if "hypotheses" in sections and session.hypothesis_results:
            elements.append(Paragraph("3. Statistical Hypothesis Testing Results", h1_style))
            hyp_headers = ["Test", "Independent", "Dependent", "Statistic", "P-Value", "Decision"]
            hyp_rows = [hyp_headers]
            for r in session.hypothesis_results[:8]:
                hyp_rows.append([
                    str(r.get("test_name", ""))[:18],
                    str(r.get("independent_variable", ""))[:15],
                    str(r.get("dependent_variable", ""))[:15],
                    str(r.get("test_statistic", "")),
                    f"{float(r.get('p_value', 1)):.4e}",
                    "Reject H0" if r.get("is_significant") else "Fail to Reject"
                ])
            t_hyp = Table(hyp_rows, colWidths=[100, 85, 85, 65, 75, 90])
            t_hyp.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#7C3AED")),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ('PADDING', (0, 0), (-1, -1), 5),
            ]))
            elements.append(t_hyp)
            elements.append(Spacer(1, 15))

        # 6. Machine Learning Model Evaluation
        if "models" in sections and session.trained_models:
            elements.append(Paragraph("4. Machine Learning Model Benchmark", h1_style))
            ml_headers = ["Model", "Task", "Validation Score", "Primary Test Metric", "Train Time (s)"]
            ml_rows = [ml_headers]
            for m in session.trained_models.values():
                rec = m["record"]
                met = rec.get("metrics", {})
                pri_score = met.get("accuracy") or met.get("r2_score") or met.get("silhouette_score") or 0.0
                ml_rows.append([
                    rec.get("model_name", ""),
                    rec.get("task_type", ""),
                    f"{rec.get('validation_score', 0):.4f}",
                    f"{pri_score:.4f}",
                    f"{rec.get('training_time_seconds', 0):.2f}"
                ])
            t_ml = Table(ml_rows, colWidths=[130, 95, 95, 100, 80])
            t_ml.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor("#0D9488")),
                ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 8),
                ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ('PADDING', (0, 0), (-1, -1), 5),
            ]))
            elements.append(t_ml)

        # Build document with custom canvas for page numbers
        doc.build(elements, canvasmaker=NumberedCanvas)

    def _generate_excel(self, session, file_path: Path, sections: List[str]):
        wb = openpyxl.Workbook()
        
        # Sheet 1: Data Preview
        ws_data = wb.active
        ws_data.title = "Dataset Sample"
        df = session.current_df.head(500)
        
        # Headers
        header_fill = PatternFill(start_color="1E293B", end_color="1E293B", fill_type="solid")
        header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        
        for col_idx, col_name in enumerate(df.columns, 1):
            cell = ws_data.cell(row=1, column=col_idx, value=str(col_name))
            cell.fill = header_fill
            cell.font = header_font
            
        for row_idx, row in enumerate(df.itertuples(index=False), 2):
            for col_idx, val in enumerate(row, 1):
                ws_data.cell(row=row_idx, column=col_idx, value=str(val) if val is not None else "")

        # Sheet 2: Summary & Metadata
        ws_summary = wb.create_sheet(title="Summary")
        ws_summary.append(["Dataset Name", session.name])
        ws_summary.append(["Original Filename", session.original_filename])
        ws_summary.append(["Total Rows", len(session.current_df)])
        ws_summary.append(["Total Columns", session.current_df.shape[1]])
        ws_summary.append(["Total Missing Values", int(session.current_df.isna().sum().sum())])
        ws_summary.append(["Duplicate Rows", int(session.current_df.duplicated().sum())])

        # Sheet 3: Cleaning Lineage
        if session.cleaning_history:
            ws_clean = wb.create_sheet(title="Cleaning Audit")
            ws_clean.append(["Version", "Action", "Description", "Affected Rows", "Timestamp"])
            for h in session.cleaning_history:
                ws_clean.append([
                    h.get("version_id"),
                    h.get("action"),
                    h.get("description"),
                    h.get("affected_rows"),
                    h.get("timestamp")
                ])

        # Sheet 4: Hypotheses Results
        if session.hypothesis_results:
            ws_hyp = wb.create_sheet(title="Hypotheses")
            ws_hyp.append(["Test", "Independent", "Dependent", "Statistic", "P-Value", "Decision", "Effect Size"])
            for r in session.hypothesis_results:
                ws_hyp.append([
                    r.get("test_name"),
                    r.get("independent_variable"),
                    r.get("dependent_variable"),
                    r.get("test_statistic"),
                    r.get("p_value"),
                    r.get("decision"),
                    str(r.get("effect_size", {}))
                ])

        wb.save(str(file_path))

    def _generate_json(self, session, file_path: Path, sections: List[str]):
        export_payload = {
            "dataset_id": session.dataset_id,
            "name": session.name,
            "created_at": session.created_at,
            "current_version": session.current_version_id,
            "dimensions": {"rows": len(session.current_df), "columns": session.current_df.shape[1]},
            "versions": [v.to_dict() for v in session.versions.values()],
            "cleaning_history": session.cleaning_history,
            "hypotheses": session.hypotheses,
            "hypothesis_results": session.hypothesis_results,
            "trained_models": [m["record"] for m in session.trained_models.values()]
        }
        with open(file_path, "w", encoding="utf-8") as f:
            json.dump(sanitize_for_json(export_payload), f, indent=2)

report_service = ReportService()
