"""
Alerts (email and/or Telegram) and the heartbeat ping for the off-Pi watchdog.

Settings come from the Pi's environment (its own .env). Any channel that is fully
set up is used; set up one or both:

    Email (owner's choice 2026-11-30; Python's built-in smtplib, no extra package):
    SMTP_USER       the sending account, e.g. you@gmail.com
    SMTP_PASSWORD   for Gmail: a 16-letter *app password* (Google account -> Security ->
                    2-Step Verification -> App passwords), never the normal password
    ALERT_EMAIL_TO  where alerts go (default: SMTP_USER)
    SMTP_HOST       default smtp.gmail.com
    SMTP_PORT       default 465 (SSL)

    Telegram:
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID

    Heartbeat:
    HEALTHCHECK_URL e.g. https://hc-ping.com/<uuid>

The watchdog runs OFF the Pi: a healthchecks.io check expects one ping per
trading day. If the Pi crashes, loses power or network, the ping never arrives
and healthchecks.io alerts you. Nothing is sent when a setting is missing
(the laptop has none), so this never fails a trading run.

Test from the Pi:  python -m live.notify --test
"""

from __future__ import annotations

import os
from dataclasses import dataclass

TIMEOUT = 10
SUBJECT_PREFIX = "[Pi trading] "


@dataclass(frozen=True)
class EmailSettings:
    user: str = ""
    password: str = ""
    to: str = ""
    host: str = "smtp.gmail.com"
    port: int = 465

    @property
    def enabled(self) -> bool:
        return bool(self.user and self.password and self.to)

    @classmethod
    def from_env(cls) -> "EmailSettings":
        user = os.environ.get("SMTP_USER", "")
        return cls(user=user, password=os.environ.get("SMTP_PASSWORD", ""),
                   to=os.environ.get("ALERT_EMAIL_TO", "") or user,
                   host=os.environ.get("SMTP_HOST", "") or "smtp.gmail.com",
                   port=int(os.environ.get("SMTP_PORT", "") or 465))


class Notifier:
    def __init__(self, token: str | None = None, chat_id: str | None = None,
                 email: EmailSettings | None = None):
        self.token = token if token is not None else os.environ.get("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id if chat_id is not None else os.environ.get("TELEGRAM_CHAT_ID", "")
        self.email = email if email is not None else EmailSettings.from_env()

    @property
    def telegram_enabled(self) -> bool:
        return bool(self.token and self.chat_id)

    @property
    def enabled(self) -> bool:
        return self.telegram_enabled or self.email.enabled

    def send(self, text: str) -> bool:
        """True if at least one channel delivered. Never raises."""
        if not self.enabled:
            print(f"[notify] alerts disabled (no email or Telegram settings); message was:\n{text}")
            return False
        sent = []
        if self.email.enabled:
            sent.append(self._send_email(text))
        if self.telegram_enabled:
            sent.append(self._send_telegram(text))
        return any(sent)

    def _send_telegram(self, text: str) -> bool:
        import requests

        try:
            r = requests.post(f"https://api.telegram.org/bot{self.token}/sendMessage",
                              json={"chat_id": self.chat_id, "text": text[:4000]}, timeout=TIMEOUT)
            return r.ok
        except Exception as e:                       # an alert failure must never stop trading logic
            print(f"[notify] could not send Telegram alert: {type(e).__name__}")
            return False

    def _send_email(self, text: str) -> bool:
        import smtplib
        from email.message import EmailMessage

        e = self.email
        first = next((l.strip() for l in text.splitlines() if l.strip()), "message")
        msg = EmailMessage()
        msg["Subject"] = SUBJECT_PREFIX + first[:120]
        msg["From"], msg["To"] = e.user, e.to
        msg.set_content(text)
        try:
            if e.port == 465:
                with smtplib.SMTP_SSL(e.host, e.port, timeout=TIMEOUT) as s:
                    s.login(e.user, e.password)
                    s.send_message(msg)
            else:                                    # e.g. 587: plain connection upgraded with STARTTLS
                with smtplib.SMTP(e.host, e.port, timeout=TIMEOUT) as s:
                    s.starttls()
                    s.login(e.user, e.password)
                    s.send_message(msg)
            return True
        except Exception as exc:                     # never print the password or the server's reply
            print(f"[notify] could not send email alert: {type(exc).__name__}")
            return False


def ping_heartbeat(ok: bool, url: str | None = None) -> bool:
    url = url if url is not None else os.environ.get("HEALTHCHECK_URL", "")
    if not url:
        return False
    import requests

    try:
        return requests.get(url if ok else url.rstrip("/") + "/fail", timeout=TIMEOUT).ok
    except Exception:
        return False


def summarize_run(result, events: list[dict], problems: list[str]) -> str | None:
    """Text for an alert, or None if the run was routine and needs no message."""
    payout_events = [e for e in events if e["kind"] == "payout"]
    bad_events = [e for e in events if e["level"] in ("error", "critical") and e["kind"] != "payout"]
    warn_events = [e for e in events if e["level"] == "warning" and e["kind"] != "payout"]
    if result.status in ("completed", "duplicate", "skipped") and not bad_events and not problems \
            and not warn_events and not payout_events:
        return None
    lines = [f"Trading run {result.run_date}: {result.status.upper()}", result.message]
    lines += [f"- {e['level']}: {e['kind']}: {e['message']}" for e in bad_events + warn_events]
    lines += [f"- payout: {e['message']}" for e in payout_events]
    lines += [f"- reconcile: {p}" for p in problems]
    return "\n".join(l for l in lines if l)


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Send a test alert through every configured channel.")
    ap.add_argument("--test", action="store_true", required=True)
    ap.parse_args(argv)
    try:
        from live.check_broker import load_pi_env
        load_pi_env()
    except Exception:
        pass                                         # no .env / python-dotenv: use the environment as is
    n = Notifier()
    channels = [c for c, on in (("email", n.email.enabled), ("telegram", n.telegram_enabled)) if on]
    if not channels:
        raise SystemExit("No alert channel set up: add SMTP_USER + SMTP_PASSWORD (and ALERT_EMAIL_TO) to .env")
    ok = n.send("Test alert from the trading Pi.\nIf you can read this, alerts work.")
    print(f"channels: {', '.join(channels)}; delivered: {'yes' if ok else 'NO (see the message above)'}")


if __name__ == "__main__":
    main()
