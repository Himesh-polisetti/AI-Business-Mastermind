"""SMTP delivery and verification primitives. Never log codes or credentials."""
from __future__ import annotations
import httpx
import hashlib
import hmac
import secrets
import smtplib
import ssl
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

from pydantic import EmailStr, TypeAdapter
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from backend.app.core.config import Settings
from backend.app.database.models import SignupThrottle

CODE_TTL = 600
RESEND_COOLDOWN = 60
CHALLENGE_TTL = 1800
MAX_ATTEMPTS = 5
MAX_SENDS = 3
EMAIL_SEND_LIMIT = 5
IP_SEND_LIMIT = 20
IP_VERIFY_LIMIT = 60


class EmailConfigurationError(RuntimeError):
    pass


class SignupRateLimited(RuntimeError):
    pass


def utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def configured(settings: Settings) -> None:
    if len(settings.signup_otp_secret.get_secret_value()) < 32:
        raise EmailConfigurationError(
            "Signup OTP secret is not configured."
        )

    if settings.email_provider == "brevo":
        if not settings.brevo_api_key.get_secret_value():
            raise EmailConfigurationError(
                "Brevo API key is not configured."
            )

        sender = settings.brevo_from_email

    else:
        if (
            not settings.smtp_host.strip()
            or not settings.smtp_username.strip()
            or not settings.smtp_password.get_secret_value()
        ):
            raise EmailConfigurationError(
                "SMTP is not configured."
            )

        sender = settings.smtp_from_email or settings.smtp_username

    try:
        TypeAdapter(EmailStr).validate_python(sender)
    except ValueError:
        raise EmailConfigurationError(
            "Sender must be a valid email address."
        ) from None

def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("ascii")).hexdigest()


def code_hash(settings: Settings, challenge_hash: str, code: str) -> str:
    return hmac.new(settings.signup_otp_secret.get_secret_value().encode(),
                    f"signup-code:{challenge_hash}:{code}".encode(), hashlib.sha256).hexdigest()


def make_code() -> str:
    return f"{secrets.randbelow(1_000_000):06d}"


def throttle(db, settings: Settings, purpose: str, value: str, limit: int, now: datetime) -> None:
    """Atomic, persisted hourly cap. MySQL row locks serialize existing keys."""
    key = hmac.new(settings.signup_otp_secret.get_secret_value().encode(),
                   f"signup-rate:{purpose}:{value}".encode(), hashlib.sha256).hexdigest()
    row = db.scalar(select(SignupThrottle).where(SignupThrottle.key_hash == key).with_for_update())
    if row is None:
        # A SAVEPOINT makes concurrent first-use inserts safe via the unique PK.
        try:
            with db.begin_nested():
                row = SignupThrottle(key_hash=key, count=0, expires_at=now + timedelta(hours=1))
                db.add(row)
                db.flush()
        except IntegrityError:
            row = db.scalar(select(SignupThrottle).where(SignupThrottle.key_hash == key).with_for_update())
            if row is None:
                raise SignupRateLimited() from None
    if utc(row.expires_at) <= now:
        row.count = 0
        row.expires_at = now + timedelta(hours=1)
    if row.count >= limit:
        raise SignupRateLimited()
    row.count += 1


def send_signup_code(
    settings: Settings, email: str, code: str
) -> None:

    configured(settings)

    subject = "Verify your AI Business Mastermind account"

    content = (
        f"Your verification code is: {code}\n\n"
        "Enter this code in the signup screen to verify your email. "
        "It expires within 10 minutes and can only be used once. "
        "Never share this code with anyone.\n\n"
        "If you did not request an account, you can ignore this email."
    )

    # Cloud email delivery using Brevo
    if settings.email_provider == "brevo":
        response = httpx.post(
            "https://api.brevo.com/v3/smtp/email",
            headers={
                "api-key": settings.brevo_api_key.get_secret_value(),
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            json={
                "sender": {
                    "name": settings.brevo_from_name,
                    "email": settings.brevo_from_email,
                },
                "to": [{"email": email}],
                "subject": subject,
                "textContent": content,
            },
            timeout=15.0,
        )

        response.raise_for_status()
        return

    # Existing local SMTP delivery
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = (
        settings.smtp_from_email or settings.smtp_username
    )
    message["To"] = email
    message.set_content(content)

    tls = ssl.create_default_context()
    password = settings.smtp_password.get_secret_value()

    if settings.smtp_security == "ssl":
        with smtplib.SMTP_SSL(
            settings.smtp_host,
            settings.smtp_port,
            timeout=settings.smtp_timeout_seconds,
            context=tls,
        ) as smtp:
            smtp.login(settings.smtp_username, password)
            smtp.send_message(message)
    else:
        with smtplib.SMTP(
            settings.smtp_host,
            settings.smtp_port,
            timeout=settings.smtp_timeout_seconds,
        ) as smtp:
            smtp.ehlo()
            smtp.starttls(context=tls)
            smtp.ehlo()
            smtp.login(settings.smtp_username, password)
            smtp.send_message(message)