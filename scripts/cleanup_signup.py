"""Remove expired pending registrations and throttle rows (no account data touched)."""
from datetime import timedelta

from sqlalchemy import delete

from backend.app.database.models import PendingSignup, SignupThrottle, utc_now
from backend.app.database.session import get_session_factory
from backend.app.services.signup_email import CHALLENGE_TTL


def main():
    now = utc_now()
    with get_session_factory()() as db:
        pending = db.execute(delete(PendingSignup).where(
            PendingSignup.created_at <= now - timedelta(seconds=CHALLENGE_TTL)
        )).rowcount
        throttles = db.execute(delete(SignupThrottle).where(SignupThrottle.expires_at <= now)).rowcount
        db.commit()
    print(f"Removed {pending} expired pending signups and {throttles} expired throttle records.")


if __name__ == "__main__":
    main()
