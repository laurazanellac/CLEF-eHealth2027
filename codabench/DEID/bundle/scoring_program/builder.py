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

        for idx, row in df.iterrows():
            html += "<tr>\n"
            for col in df.columns:
                value = row[col]
                if isinstance(value, float):
                    formatted_value = f"{value:.4f}"
                else:
                    formatted_value = str(value)
                html += f"<td>{formatted_value}</td>\n"
            html += "</tr>\n"

        html += "</tbody>\n</table>\n</div>\n"
        return html

    @staticmethod
    def create_ranking_table(ranking_data, item_label="Entity", caption=None):
        """Create a ranking table with badges.

        Entries can be:
        - normal: {"precision", "recall", "f1", "support"} -> ranked row with badge
        - aggregate: adds "aggregate": True (MACRO AVG / WEIGHTED AVG / MICRO AVG) -> no badge, shaded row
        - excluded: {"excluded": True} -> not in the evaluation set, no numbers
        """
        html = '<div class="table-responsive">\n<table>\n<thead>\n<tr>\n'
        html += f"<th>Rank</th><th>{item_label}</th><th>Precision</th><th>Recall</th><th>F1-Score</th><th>Support</th>\n"
        html += "</tr>\n</thead>\n<tbody>\n"

        rank = 0
        for entity, data in ranking_data:
            if data.get("aggregate"):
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

            if data.get("excluded"):
                html += f"""
                <tr>
                    <td>&mdash;</td>
                    <td><strong>{entity}</strong></td>
                    <td colspan="4" style="text-align:center;color:#856404;">Not in this evaluation set</td>
                </tr>
                """
                continue

            rank += 1
            if rank == 1:
                rank_class = "rank-1"
            elif rank == 2:
                rank_class = "rank-2"
            elif rank == 3:
                rank_class = "rank-3"
            else:
                rank_class = "rank-other"

            html += f"""
            <tr>
                <td><span class="rank-badge {rank_class}">{rank}</span></td>
                <td><strong>{entity}</strong></td>
                <td>{data["precision"]:.4f}</td>
                <td>{data["recall"]:.4f}</td>
                <td>{data["f1"]:.4f}</td>
                <td>{data["support"]}</td>
            </tr>
            """

        html += "</tbody>\n</table>\n</div>\n"
        if caption is None:
            caption = (
                "MACRO, WEIGHTED and MICRO are computed over the labels/instances this "
                "dataset contains. Labels the dataset "
                "never contains are listed, to show they were evaluated too, but are left "
                "out of the averages."
            )
        html += f'<p style="margin-top:0.5rem;font-size:0.85rem;color:#666;">{caption}</p>\n'
        return html

    @staticmethod
    def create_role_ranking_table(ranking_data, item_label="Detailed Type"):
        """Create a detailed type ranking table matching entity table style.

        Entries can be:
        - normal: {"accuracy_role_entities", "accuracy_role_total", "support"} -> ranked row with badge
        - aggregate: adds "aggregate": True (MACRO AVG / WEIGHTED AVG / MICRO AVG) -> no badge, shaded row
        - excluded: {"excluded": True} -> not in the evaluation set, no numbers
        """
        html = '<div class="table-responsive">\n<table>\n<thead>\n'
        # Each denominator carries its own Support, so the accuracy beside it can be read
        # against the population it was actually computed over.
        html += (
            '<tr>\n<th colspan="2"></th>'
            '<th colspan="2" style="text-align:center;">Total gold entities</th>'
            '<th colspan="2" style="text-align:center;">Detected entities</th>\n</tr>\n'
        )
        html += "<tr>\n"
        html += (
            f"<th>Rank</th><th>{item_label}</th><th>Accuracy</th><th>Support</th>"
            f"<th>Accuracy</th><th>Support</th>\n"
        )
        html += "</tr>\n</thead>\n<tbody>\n"

        rank = 0
        for role, data in ranking_data:
            if data.get("aggregate"):
                html += f"""
                <tr class="aggregate-row">
                    <td>&mdash;</td>
                    <td><strong>{role}</strong></td>
                    <td>{data["accuracy_role_total"]:.4f}</td>
                    <td>&mdash;</td>
                    <td>{data["accuracy_role_entities"]:.4f}</td>
                    <td>&mdash;</td>
                </tr>
                """
                continue

            if data.get("excluded"):
                html += f"""
                <tr>
                    <td>&mdash;</td>
                    <td><strong>{role}</strong></td>
                    <td colspan="4" style="text-align:center;color:#856404;">Not in this evaluation set</td>
                </tr>
                """
                continue

            rank += 1
            if rank == 1:
                rank_class = "rank-1"
            elif rank == 2:
                rank_class = "rank-2"
            elif rank == 3:
                rank_class = "rank-3"
            else:
                rank_class = "rank-other"

            # The detected-entity cells are blank when that smaller population is itself
            # empty.
            detected_accuracy = data["accuracy_role_entities"]
            detected_support = data["matched"]
            detected_cells = (
                f"<td>{detected_accuracy:.4f}</td><td>{detected_support}</td>"
                if detected_accuracy is not None
                else "<td>&mdash;</td><td>&mdash;</td>"
            )
            html += f"""
            <tr>
                <td><span class="rank-badge {rank_class}">{rank}</span></td>
                <td><strong>{role}</strong></td>
                <td>{data["accuracy_role_total"]:.4f}</td>
                <td>{data["support"]}</td>
                {detected_cells}
            </tr>
            """

        html += "</tbody>\n</table>\n</div>\n"
        html += (
            '<p style="margin-top:0.5rem;font-size:0.85rem;color:#666;">'
            "MACRO, WEIGHTED and MICRO are computed over the detailed types this "
            "dataset contains. Detailed types the "
            "dataset never contains are listed, to show they were evaluated too, but "
            "are left out of the averages.</p>\n"
        )
        return html

    @staticmethod
    def create_info_box(message, box_type="info"):
        """Create an info or warning box"""
        box_class = "info-box" if box_type == "info" else "warning-box"
        return f'<div class="{box_class}">{message}</div>\n'
