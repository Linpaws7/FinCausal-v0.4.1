from dataclasses import dataclass, asdict
from typing import Dict, Any
from html import escape

@dataclass
class DecisionReport:
    """Finance-style decision report comparing baseline and optimized thresholds."""
    baseline_threshold: float
    optimized_threshold: float
    baseline_total_cost: float
    optimized_total_cost: float
    absolute_savings: float
    savings_percent: float
    baseline_metrics: Dict[str, Any]
    optimized_metrics: Dict[str, Any]
    cost_assumptions: Dict[str, Any]
    threshold_rationale: str
    limitations: str

    def to_dict(self):
        return asdict(self)

    def _symbol(self):
        currency = self.cost_assumptions.get("currency", "")
        return {"GBP": "£", "USD": "$", "EUR": "€", "INR": "₹"}.get(str(currency).upper(), f"{currency} ")

    def summary_text(self):
        symbol = self._symbol()
        return (
            "FINCAUSAL DECISION REPORT\n"
            "==========================\n"
            f"Baseline threshold: {self.baseline_threshold:.3f}\n"
            f"Optimized threshold: {self.optimized_threshold:.3f}\n"
            f"Baseline expected loss: {symbol}{self.baseline_total_cost:,.2f}\n"
            f"Optimized expected loss: {symbol}{self.optimized_total_cost:,.2f}\n"
            f"Estimated savings: {symbol}{self.absolute_savings:,.2f} ({self.savings_percent:.2f}%)\n\n"
            "Threshold rationale:\n"
            f"{self.threshold_rationale}\n\n"
            "Limitations:\n"
            f"{self.limitations}"
        )

    def to_markdown(self):
        lines = [
            "# FinCausal Decision Report",
            "",
            "## Executive summary",
            "",
            "| Item | Value |",
            "|---|---:|",
            f"| Baseline threshold | {self.baseline_threshold:.3f} |",
            f"| Optimized threshold | {self.optimized_threshold:.3f} |",
            f"| Baseline expected loss | {self.baseline_total_cost:,.2f} |",
            f"| Optimized expected loss | {self.optimized_total_cost:,.2f} |",
            f"| Estimated savings | {self.absolute_savings:,.2f} |",
            f"| Savings percent | {self.savings_percent:.2f}% |",
            "",
            "## Cost assumptions",
            "",
            "| Outcome | Cost |",
            "|---|---:|",
            f"| False positive | {self.cost_assumptions.get('false_positive')} |",
            f"| False negative | {self.cost_assumptions.get('false_negative')} |",
            f"| Currency | {self.cost_assumptions.get('currency')} |",
            "",
            "## Threshold rationale",
            "",
            self.threshold_rationale,
            "",
            "## Limitations",
            "",
            self.limitations,
            "",
        ]
        return "\n".join(lines)

    def to_html(self):
        """Return a minimal standalone HTML report."""
        markdown = self.to_markdown()
        # Lightweight HTML export without external dependencies.
        lines = ["<!doctype html>", "<html>", "<head>", "<meta charset=\"utf-8\">", "<title>FinCausal Decision Report</title>",
                 "<style>body{font-family:Arial,sans-serif;max-width:900px;margin:40px auto;line-height:1.5} table{border-collapse:collapse;width:100%;margin:16px 0} th,td{border:1px solid #ddd;padding:8px} th{background:#f5f5f5;text-align:left} code{background:#f5f5f5;padding:2px 4px}</style>",
                 "</head>", "<body>"]
        in_table = False
        for raw in markdown.splitlines():
            line = raw.strip()
            if not line:
                if in_table:
                    lines.append("</tbody></table>"); in_table = False
                continue
            if line.startswith("# "):
                if in_table:
                    lines.append("</tbody></table>"); in_table = False
                lines.append(f"<h1>{escape(line[2:])}</h1>")
            elif line.startswith("## "):
                if in_table:
                    lines.append("</tbody></table>"); in_table = False
                lines.append(f"<h2>{escape(line[3:])}</h2>")
            elif line.startswith("|") and "---" not in line:
                cells = [escape(c.strip()) for c in line.strip("|").split("|")]
                if not in_table:
                    lines.append("<table><tbody>"); in_table = True
                tag = "th" if any(c.lower() in {"item", "value", "outcome", "cost"} for c in cells) else "td"
                lines.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
            elif "---" in line and line.startswith("|"):
                continue
            else:
                if in_table:
                    lines.append("</tbody></table>"); in_table = False
                lines.append(f"<p>{escape(line)}</p>")
        if in_table:
            lines.append("</tbody></table>")
        lines.extend(["</body>", "</html>"])
        return "\n".join(lines)

    def save_markdown(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_markdown())
        return path

    def save_html(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.to_html())
        return path
