"""Readable daily email. Secrets stay in the environment."""

from __future__ import annotations

import html
import smtplib
from email.message import EmailMessage
from pathlib import Path

import pandas as pd

from aim.data.env import env_value


def mail_settings() -> dict[str, str]:
    """SMTP settings. A blank recipient means the daily report is not mailed."""
    settings = {
        "host": env_value("SMTP_HOST", "smtp.gmail.com") or "smtp.gmail.com",
        "port": env_value("SMTP_PORT", "587") or "587",
        "user": env_value("SMTP_USER") or "",
        "password": (env_value("SMTP_PASSWORD") or "").replace(" ", ""),
        "sender": env_value("MAIL_FROM") or env_value("SMTP_USER") or "",
        "recipient": env_value("MAIL_TO") or "",
    }
    missing = [name for name, key in (("SMTP_USER", "user"), ("SMTP_PASSWORD", "password"), ("MAIL_TO", "recipient")) if not settings[key]]
    if missing:
        raise RuntimeError("Email is not configured. Set " + ", ".join(missing) + " in .env.")
    return settings


def round_trades(frame: pd.DataFrame) -> pd.DataFrame:
    """Show trade numbers to two decimal places and leave the symbol and side as text."""
    if frame is None or frame.empty:
        return pd.DataFrame(columns=["symbol", "current_weight", "target_weight", "delta", "side"])
    rounded = frame.copy()
    for column in rounded.columns:
        numbers = pd.to_numeric(rounded[column], errors="coerce")
        if int(numbers.notna().sum()) == 0:
            continue
        rounded[column] = [
            value if pd.isna(number) else f"{float(number):.2f}"
            for value, number in zip(rounded[column], numbers, strict=True)
        ]
    return rounded


def _latest(reports: Path, name: str) -> Path | None:
    found = [path for path in reports.glob(f"*/{name}") if path.is_file()]
    if not found:
        return None
    return max(found, key=lambda path: path.stat().st_mtime)


def _section(title: str, body: str) -> str:
    text = body.strip() if body.strip() else "Not available."
    return f"{title}\n{text}\n"


def compose_daily_report(cfg, mark: dict | None = None) -> tuple[str, str, str]:
    """Subject, plain text, and HTML for the latest nightly note, recommendations, trades, and performance."""
    reports = cfg.resolve(cfg.paths.reports_dir)
    nightly = _latest(reports, "nightly.md")
    recommendations = _latest(reports, "recommendations.md")
    trades_path = recommendations.with_name("trades.csv") if recommendations else _latest(reports, "trades.csv")
    performance = reports / "performance.md"
    parts = []
    if mark and mark.get("date"):
        portfolio = mark.get("portfolio_return")
        benchmark = mark.get("benchmark_return")
        parts.append(
            _section(
                "Daily mark",
                "\n".join(
                    [
                        f"Date: {mark.get('date')}",
                        f"Portfolio: {_percent(portfolio)}",
                        f"SPY: {_percent(benchmark)}",
                        f"Names held: {mark.get('held')}",
                        f"Targets as of: {mark.get('targets_as_of') or 'none'}",
                    ]
                ),
            )
        )
    parts.append(_section("Performance", _read(performance)))
    parts.append(_section("Nightly", _read(nightly) if nightly else ""))
    parts.append(_section("Recommendations", _read(recommendations) if recommendations else ""))
    trades = round_trades(pd.read_csv(trades_path) if trades_path and trades_path.exists() else pd.DataFrame())
    trade_text = "No trades." if trades.empty else trades.to_string(index=False)
    parts.append(_section("Trades", trade_text))
    plain = "\n".join(parts).strip() + "\n"
    subject_day = str(mark.get("date")) if mark and mark.get("date") else "latest"
    subject = f"Earnings model daily report {subject_day}"
    html_body = _html(parts[:-1], trades)
    return subject, plain, html_body


def send_daily_report(cfg, mark: dict | None = None) -> dict[str, str]:
    """Send the daily report. Returns the recipient and subject after the server accepts it."""
    settings = mail_settings()
    subject, plain, html_body = compose_daily_report(cfg, mark)
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = settings["sender"]
    message["To"] = settings["recipient"]
    message.set_content(plain)
    message.add_alternative(html_body, subtype="html")
    with smtplib.SMTP(settings["host"], int(settings["port"]), timeout=30) as smtp:
        smtp.ehlo()
        smtp.starttls()
        smtp.ehlo()
        smtp.login(settings["user"], settings["password"])
        smtp.send_message(message)
    return {"emailed": settings["recipient"], "subject": subject}


def _percent(value) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if number != number:
        return "n/a"
    return f"{number * 100:.2f}%"


def _read(path: Path | None) -> str:
    if path is None or not path.exists():
        return ""
    return path.read_text()


def _html(sections: list[str], trades: pd.DataFrame) -> str:
    blocks = []
    for section in sections:
        title, _, body = section.partition("\n")
        blocks.append(f"<h2>{html.escape(title)}</h2>")
        blocks.append(f"<pre>{html.escape(body.strip() or 'Not available.')}</pre>")
    blocks.append("<h2>Trades</h2>")
    if trades.empty:
        blocks.append("<p>No trades.</p>")
    else:
        headers = "".join(f"<th>{html.escape(str(column))}</th>" for column in trades.columns)
        rows = []
        for record in trades.itertuples(index=False):
            cells = "".join(f"<td>{html.escape(str(value))}</td>" for value in record)
            rows.append(f"<tr>{cells}</tr>")
        blocks.append(
            "<table><thead><tr>" + headers + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
        )
    style = (
        "body{font-family:Georgia,serif;color:#1c1c1c;line-height:1.45;}"
        "h2{font-family:Arial,sans-serif;font-size:18px;margin:24px 0 8px;}"
        "pre{white-space:pre-wrap;font-family:Arial,sans-serif;font-size:14px;}"
        "table{border-collapse:collapse;font-family:Arial,sans-serif;font-size:14px;}"
        "th,td{border:1px solid #ccc;padding:6px 10px;text-align:left;}"
        "th{background:#f4f4f4;}"
    )
    return "<html><head><style>" + style + "</style></head><body>" + "".join(blocks) + "</body></html>"
