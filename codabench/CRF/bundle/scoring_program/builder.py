import io
from collections import Counter
import base64

import matplotlib.pyplot as plt
import numpy as np


class HTMLBuilder:
    """Helper class to build HTML content easily"""

    @staticmethod
    def get_css():
        """Return comprehensive CSS styling"""
        return """
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }

            body {
                font-family: 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
                line-height: 1.6;
                color: #333;
                background: linear-gradient(135deg, #6a9699 0%, #526ea8 100%);
                padding: 20px;
            }

            .container {
                max-width: 1400px;
                margin: 0 auto;
                background: white;
                border-radius: 15px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                overflow: hidden;
            }

            .header {
                background: linear-gradient(135deg, #6a9699 0%, #526ea8 100%);
                color: white;
                padding: 40px;
                text-align: center;
            }

            .header h1 {
                font-size: 2.5em;
                margin-bottom: 10px;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
            }

            .header p {
                font-size: 1.2em;
                opacity: 0.9;
            }

            .content {
                padding: 40px;
            }

            .section {
                margin-bottom: 50px;
                animation: fadeIn 0.5s ease-in;
            }

            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }

            .section-title {
                font-size: 1.8em;
                color: #6a9699;
                margin-bottom: 20px;
                padding-bottom: 10px;
                border-bottom: 3px solid #6a9699;
                display: flex;
                align-items: center;
            }

            .section-title::before {
                content: "";
                margin-right: 10px;
                font-size: 1.2em;
            }

            .metrics-grid {
                display: grid;
                grid-template-columns: repeat(5, 1fr);
                gap: 20px;
                margin-bottom: 30px;
            }

            .metric-card {
                background: linear-gradient(135deg, #6a9699 0%, #526ea8 100%);
                color: white;
                padding: 25px;
                border-radius: 10px;
                text-align: center;
                box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
                transition: transform 0.3s ease, box-shadow 0.3s ease;
            }

            .metric-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
            }

            .metric-card-runtime {
                background: linear-gradient(135deg, #64748b 0%, #334155 100%);
                box-shadow: 0 4px 15px rgba(51, 65, 85, 0.4);
            }

            .metric-card-runtime:hover {
                box-shadow: 0 6px 20px rgba(51, 65, 85, 0.6);
            }

            .metric-label {
                font-size: 0.9em;
                text-transform: uppercase;
                letter-spacing: 1px;
                opacity: 0.9;
                margin-bottom: 10px;
            }

            .metric-value {
                font-size: 2.5em;
                font-weight: bold;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
            }

            .chart-container {
                background: #f8f9fa;
                padding: 20px;
                border-radius: 10px;
                margin-bottom: 30px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }

            .chart-container img {
                width: 100%;
                height: auto;
                display: block;
                border-radius: 5px;
            }

            .table-responsive {
                width: 100%;
                overflow-x: auto;
                margin-top: 20px;
                border-radius: 10px;
                box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            }

            table {
                width: 100%;
                border-collapse: collapse;
                background: white;
            }

            thead {
                background: linear-gradient(135deg, #6a9699 0%, #526ea8 100%);
                color: white;
            }

            th {
                padding: 15px;
                text-align: left;
                font-weight: 600;
                text-transform: uppercase;
                font-size: 0.85em;
                letter-spacing: 1px;
            }

            td {
                padding: 12px 15px;
                border-bottom: 1px solid #e0e0e0;
                white-space: nowrap;
            }

            tbody tr:hover {
                background: #f5f5f5;
                transition: background 0.2s ease;
            }

            tbody tr:last-child td {
                border-bottom: none;
            }

            .aggregate-row {
                background: #f0f0f0;
                border-top: 2px solid #999;
            }

            .aggregate-row + .aggregate-row {
                border-top: none;
            }

            .group-start td {
                border-top: 2px solid #b0b0b0;
            }

            .group-cell {
                vertical-align: middle;
                background: #fafafa;
                border-right: 1px solid #e0e0e0;
                font-weight: 600;
            }

            .rank-badge {
                display: inline-block;
                width: 30px;
                height: 30px;
                line-height: 30px;
                text-align: center;
                border-radius: 50%;
                font-weight: bold;
                color: white;
                margin-right: 10px;
            }

            .rank-1 { background: linear-gradient(135deg, #FFD700, #FFA500); }
            .rank-2 { background: linear-gradient(135deg, #C0C0C0, #808080); }
            .rank-3 { background: linear-gradient(135deg, #CD7F32, #8B4513); }
            .rank-other { background: linear-gradient(135deg, #6a9699, #526ea8); }

            .performance-indicator {
                display: inline-block;
                padding: 3px 10px;
                border-radius: 12px;
                font-size: 0.85em;
                font-weight: 600;
            }

            .performance-excellent { background: #d4edda; color: #155724; }
            .performance-good { background: #d1ecf1; color: #0c5460; }
            .performance-average { background: #fff3cd; color: #856404; }
            .performance-poor { background: #f8d7da; color: #721c24; }

            .info-box {
                background: #e7f3ff;
                border-left: 4px solid #2196F3;
                padding: 15px;
                margin: 20px 0;
                border-radius: 5px;
            }

            .info-box ul {
                list-style: none;
                padding: 0;
                margin: 0;
            }

            .info-box ul li {
                margin-bottom: 8px;
                padding-left: 20px;
                position: relative;
            }

            .info-box ul li::before {
                content: "•";
                position: absolute;
                left: 0;
                color: inherit;
                font-weight: bold;
            }

            .warning-box {
                background: #fff4e5;
                border-left: 4px solid #ff9800;
                padding: 15px;
                margin: 20px 0;
                border-radius: 5px;
            }

            .footer {
                background: #f8f9fa;
                padding: 20px;
                text-align: center;
                color: #666;
                font-size: 0.9em;
            }

            code {
                background: #f4f4f4;
                padding: 2px 6px;
                border-radius: 3px;
                font-family: 'Courier New', monospace;
                font-size: 0.9em;
            }
        </style>
        """

    @staticmethod
    def create_header(title, subtitle, run_name):
        """Create HTML header"""
        return f"""
        <div class="header">
            <h1>{title}</h1>
            {f"<p>{subtitle}</p>" if subtitle else ""}
            {f"<p>{run_name}</p>" if run_name else ""}
        </div>
        """

    @staticmethod
    def create_metrics_grid(metrics_dict):
        """Create a grid of metric cards"""
        html = '<div class="metrics-grid">\n'
        for label, value in metrics_dict.items():
            if isinstance(value, float):
                formatted_value = f"{value:.4f}"
            else:
                formatted_value = str(value)
            card_class = "metric-card metric-card-runtime" if "runtime" in label.lower() else "metric-card"
            html += f"""
            <div class="{card_class}">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{formatted_value}</div>
            </div>
            """
        html += "</div>\n"
        return html

    @staticmethod
    def create_section(title, content):
        """Create a section with title"""
        return f"""
        <div class="section">
            <h2 class="section-title">{title}</h2>
            {content}
        </div>
        """

    @staticmethod
    def create_chart(base64_img, caption=""):
        """Create a chart container"""
        return f"""
        <div class="chart-container">
            <img src="data:image/png;base64,{base64_img}" alt="{caption}">
            {f'<p style="text-align: center; margin-top: 10px; color: #666;">{caption}</p>' if caption else ""}
        </div>
        """

    @staticmethod
    def create_table(df, title=""):
        """Create an HTML table from a pandas DataFrame"""
        html = ""
        if title:
            html += f'<h3 style="margin-top: 20px; color: #667eea;">{title}</h3>\n'

        html += '<div class="table-responsive">\n<table>\n<thead>\n<tr>\n'
        for col in df.columns:
            html += f"<th>{col}</th>\n"
        html += "</tr>\n</thead>\n<tbody>\n"

        for i in range(len(df)):
            html += "<tr>\n"
            for col in df.columns:
                value = df[col].iloc[i]
                if isinstance(value, float):
                    formatted_value = f"{value:.4f}"
                else:
                    formatted_value = str(value)
                html += f"<td>{formatted_value}</td>\n"
            html += "</tr>\n"

        html += "</tbody>\n</table>\n</div>\n"
        return html

    @staticmethod
    def create_ranking_table(ranking_data, item_label="Entity", caption="MACRO, WEIGHTED and MICRO are computed over the classes of this evaluation set.", group_label=None):
        """Create a ranking table with rank badges (no Performance column).

        Entries can be:
        - normal: {"precision", "recall", "f1", "support"} -> ranked row with badge
        - aggregate: adds "aggregate": True (MACRO AVG / WEIGHTED AVG / MICRO AVG) -> no badge, shaded row
        - excluded: {"excluded": True} -> not in the evaluation set, no numbers
        With group_label, each entry also has a "group", shown once in a first column whose
        cell spans the rows of the group, with a line between the groups and no Rank column.
        """
        # Number of rows of each group, for the cell that spans them
        group_sizes = Counter(
            data.get("group") for _, data in ranking_data if group_label and not data.get("aggregate")
        )
        html = '<div class="table-responsive">\n<table>\n<thead>\n<tr>\n'
        first_header = f"<th>{group_label}</th>" if group_label else "<th>Rank</th>"
        html += f"{first_header}<th>{item_label}</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th>\n"
        html += "</tr>\n</thead>\n<tbody>\n"

        has_aggregate_rows = False
        rank, group = 0, None
        for entity, data in ranking_data:
            if data.get("aggregate"):
                has_aggregate_rows = True
                html += f"""
                <tr class="aggregate-row">
                    <td>&mdash;</td>
                    <td><strong>{entity}</strong></td>
                    <td>{data["precision"]:.4f}</td>
                    <td>{data["recall"]:.4f}</td>
                    <td>{data["f1"]:.4f}</td>
                    <td>&mdash;</td>
                </tr>
                """
                continue

            row_class, first_cell = "", ""
            if data.get("group") != group:
                # A new group: its cell spans its rows, and a line sets it apart from the one above
                if group_label:
                    row_class = ' class="group-start"' if group is not None else ""
                    first_cell = (
                        f'<td rowspan="{group_sizes[data.get("group")]}" class="group-cell">'
                        f'{data.get("group", "&mdash;")}</td>'
                    )
                group, rank = data.get("group"), 0

            if data.get("excluded"):
                if not group_label:
                    first_cell = "<td>&mdash;</td>"
                html += f"""
                <tr{row_class}>
                    {first_cell}
                    <td><strong>{entity}</strong></td>
                    <td colspan="4" style="text-align:center;color:#856404;">Not in this evaluation set</td>
                </tr>
                """
                continue

            rank += 1
            if not group_label:
                rank_class = {1: "rank-1", 2: "rank-2", 3: "rank-3"}.get(rank, "rank-other")
                first_cell = f'<td><span class="rank-badge {rank_class}">{rank}</span></td>'
            html += f"""
            <tr{row_class}>
                {first_cell}
                <td><strong>{entity}</strong></td>
                <td>{data["precision"]:.4f}</td>
                <td>{data["recall"]:.4f}</td>
                <td>{data["f1"]:.4f}</td>
                <td>{data["support"]}</td>
            </tr>
            """

        html += "</tbody>\n</table>\n</div>\n"
        if has_aggregate_rows:
            html += (
                '<p style="margin-top:0.5rem;font-size:0.85rem;color:#666;">'
                f"{caption}</p>\n"
            )
        return html

    @staticmethod
    def create_span_ranking_table(ranking_data, item_label="Class"):
        """Per-class justification metrics table.

        Entries can be:
        - normal: the six span metrics plus "support" -> ranked row with badge
        - aggregate: adds "aggregate": True (MACRO/WEIGHTED/MICRO AVG) -> no badge, shaded
        - excluded: {"excluded": True} -> not in the evaluation set, no numbers
        """
        columns = [
            ("Token Precision", "token_precision"), ("Token Recall", "token_recall"),
            ("Token F1", "token_f1"), ("Token IoU", "token_iou"),
            ("Accuracy", "span_accuracy"), ("Exact Match", "exact_match"),
        ]
        return HTMLBuilder._metric_ranking_table(
            ranking_data, item_label, columns, "support", "token_f1"
        )

    @staticmethod
    def create_class_span_ranking_table(ranking_data, item_label="Class"):
        """Per-class joint class-and-justification table, same shape as the span table."""
        columns = [("Joint Token F1", "joint_token_f1"), ("Joint Exact Match", "joint_exact_match")]
        return HTMLBuilder._metric_ranking_table(
            ranking_data, item_label, columns, "joint_support", "joint_token_f1"
        )

    @staticmethod
    def _metric_ranking_table(ranking_data, item_label, columns, support_key, _sort_key):
        """Shared renderer for the justification and joint ranking tables."""
        html = '<div class="table-responsive">\n<table>\n<thead>\n<tr>\n'
        html += f"<th>Rank</th><th>{item_label}</th>"
        html += "".join(f"<th>{label}</th>" for label, _ in columns)
        html += "<th>Support</th>\n</tr>\n</thead>\n<tbody>\n"

        has_aggregate_rows = False
        rank = 0
        for entity, data in ranking_data:
            if data.get("aggregate"):
                has_aggregate_rows = True
                values = "".join(f'<td>{data[key]:.4f}</td>' for _, key in columns)
                html += f"""
                <tr class="aggregate-row">
                    <td>&mdash;</td>
                    <td><strong>{entity}</strong></td>
                    {values}
                    <td>&mdash;</td>
                </tr>
                """
                continue

            if data.get("excluded"):
                html += f"""
                <tr>
                    <td>&mdash;</td>
                    <td><strong>{entity}</strong></td>
                    <td colspan="{len(columns) + 1}" style="text-align:center;color:#856404;">Not in this evaluation set</td>
                </tr>
                """
                continue

            rank += 1
            rank_class = {1: "rank-1", 2: "rank-2", 3: "rank-3"}.get(rank, "rank-other")
            # A metric that has no value comes through as None.
            values = "".join(
                "<td>&mdash;</td>" if data.get(key) is None else f'<td>{data[key]:.4f}</td>'
                for _, key in columns
            )
            html += f"""
            <tr>
                <td><span class="rank-badge {rank_class}">{rank}</span></td>
                <td><strong>{entity}</strong></td>
                {values}
                <td>{data[support_key]}</td>
            </tr>
            """

        html += "</tbody>\n</table>\n</div>\n"
        if has_aggregate_rows:
            html += (
                '<p style="margin-top:0.5rem;font-size:0.85rem;color:#666;">'
                "MACRO, WEIGHTED and MICRO are computed over the classes of this evaluation set.</p>\n"
            )
        return html

    @staticmethod
    def create_info_box(message, box_type="info"):
        """Create an info or warning box"""
        box_class = "info-box" if box_type == "info" else "warning-box"
        return f'<div class="{box_class}">{message}</div>\n'

    @staticmethod
    def create_grouped_bar_chart_matplotlib(
        df,
        metrics_columns,
        group_column="Class",
        max_value=1.0,
        dpi=300,
        figsize=None,
        title=None,
        ylabel="Score",
        excluded_categories=None,
        excluded_label="Not in this evaluation set",
        colors=None,
        legend_y=-0.32,
    ):
        """
        Build a vertical grouped bar chart with matplotlib.

        Suitable for direct inclusion in a paper or conference deck: clean sans-serif
        typography, no gradients/shadows, light gridlines only, legend below the plot.

        Args:
            df: DataFrame with one row per group (e.g. per class).
            metrics_columns: list of column names to plot as grouped bars.
            group_column: column used for the x-axis category labels.
            max_value: y-axis upper bound scale (metrics here are 0-1 scores).
            dpi: resolution for the embedded PNG.
            figsize: (width, height) in inches; auto-sized from category count if None.
            title: optional chart title.
            ylabel: label for the y-axis.
            excluded_categories: category names (e.g. classes) to render as a gray
                hatched placeholder bar instead of real values, in addition to those in df.
            excluded_label: legend label for the hatched placeholder bars.
            legend_y: position of the legend, lower for longer category labels.

        Returns:
            (base64_png_string, matplotlib.figure.Figure) - the base64 string can be
            passed straight into HTMLBuilder.create_chart() for embedding in the report.
        """
        excluded_categories = set(excluded_categories or [])

        if df.empty and not excluded_categories:
            return None, None

        palette = {
            "Precision": "#2196F3",#"#4C72B0",
            "Recall": "#FF9800",# "#DD8452",
            "F1-Score": "#8BC34A",#"#55A868",
            "Token F1": "#2196F3",
            "Span IoU": "#9C27B0",
            "Partial Match": "#FF9800",
            "Exact Match": "#8BC34A",
        }
        # An explicit list wins over the palette, so a chart whose series are named for the
        # run rather than for a known metric still gets distinct colors.
        bar_colors = list(colors) if colors else [palette.get(metric, "#6a9699") for metric in metrics_columns]

        # df can be empty-with-no-columns (e.g. every category is absent from the evaluation
        # set, all of them ending up in excluded_categories instead) - guard the
        # column lookup rather than assuming group_column always exists.
        eligible_categories = df[group_column].astype(str).tolist() if group_column in df.columns else []
        excluded_categories = sorted(excluded_categories - set(eligible_categories))
        categories = eligible_categories + excluded_categories
        n_categories = len(categories)
        n_metrics = len(metrics_columns)
        eligible_idx = np.arange(len(eligible_categories))
        excluded_idx = np.arange(len(eligible_categories), n_categories)

        x = np.arange(n_categories)
        total_group_width = 0.8
        bar_width = total_group_width / max(n_metrics, 1)

        if figsize is None:
            figsize = (max(6.0, n_categories * 1.4), 5.0)

        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 11,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "svg.fonttype": "none",  # keep text as editable text in exported SVG
        })

        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        fig.subplots_adjust(bottom=0.25)

        for i, metric in enumerate(metrics_columns):
            if metric in df.columns:
                values = df[metric].astype(float).values
            else:
                values = np.zeros(len(eligible_categories))

            offset = (i - (n_metrics - 1) / 2) * bar_width
            if len(eligible_idx):
                ax.bar(
                    x[eligible_idx] + offset,
                    values,
                    width=bar_width * 0.92,
                    label=metric,
                    color=bar_colors[i],
                    edgecolor="white",
                    linewidth=0.5,
                )

        if len(excluded_idx):
            ax.bar(
                x[excluded_idx],
                [max_value] * len(excluded_idx),
                total_group_width,
                color="lightgray",
                hatch="//",
                edgecolor="gray",
                alpha=0.5,
                label=excluded_label,
            )

        ax.set_ylim(0, max_value * 1.12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=30, ha="right", fontsize=10)

        if title:
            ax.set_title(title, fontsize=13, fontweight="bold", pad=14)

        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.yaxis.grid(True, linestyle="--", alpha=0.35, linewidth=0.6)
        ax.set_axisbelow(True)

        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, legend_y),
            ncol=min(n_metrics, 4),
            frameon=False,
            fontsize=10,
        )

        fig.tight_layout()

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
        buf.seek(0)
        base64_img = base64.b64encode(buf.read()).decode("utf-8")

        plt.close(fig)
        return base64_img, fig
