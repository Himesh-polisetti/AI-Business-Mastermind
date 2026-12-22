# Email-verified signup

## Workflow

1. Enter name, email and password, then select **Send verification code**.
2. `POST /api/v1/chat/signup` returns HTTP 202 and an opaque temporary challenge. The backend sends a random six-digit code to the address by authenticated TLS SMTP. No account is created yet.
3. Enter the code on the verification screen. `POST /api/v1/chat/signup/verify` checks challenge, expiry and attempt count on the server, then atomically creates the user, scrypt credential and login session and removes the pending registration.
4. Request a new code with `POST /api/v1/chat/signup/resend`. The previous code is invalidated, and the incorrect-attempt counter does not reset upon resend.

The original password sign-in, chat history, project folders and guest mode continue working. Existing registered accounts are not retroactively email-verified. Email verification confirms access to the inbox at signup; it is not two-factor sign-in.

## Local configuration

Back up the MySQL database and source directory. Overlay the new source files, preserving your real `.env`, `.venv`, `.git`, knowledge base and indexes. Use your usual PowerShell virtual environment.

```powershell
.\.venv\Scripts\Activate.ps1
python -m scripts.init_db
python -c "import secrets; print(secrets.token_hex(32))"
```

Copy the generated random value to `SIGNUP_OTP_SECRET` in your existing `.env`. Do not use a literal example secret and do not share the generated value. It is an application secret, distinct from the SMTP password. Changing it invalidates current pending codes and resets the derived throttle keys.

Configure an authenticated SMTP sender. For local development you can use a dedicated Gmail address if your account supports app passwords. Enable Google 2-Step Verification, create an app password at <https://myaccount.google.com/apppasswords>, and place that password (without displayed grouping spaces) in the server-only environment. Google documents account eligibility at <https://support.google.com/mail/answer/185833>. Never use your normal Gmail password or share the app password.

```dotenv
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_SECURITY=starttls
SMTP_USERNAME=your-sender@gmail.com
SMTP_PASSWORD=YOUR_GENERATED_APP_PASSWORD
SMTP_FROM_EMAIL=your-sender@gmail.com
SMTP_TIMEOUT_SECONDS=15
SIGNUP_OTP_SECRET=YOUR_GENERATED_RANDOM_SECRET
```

Other SMTP providers can be configured via the same settings. Use `SMTP_SECURITY=ssl` with the provider's implicit TLS port when necessary. TLS certificates are validated; no plaintext SMTP or bypass is supported. Gmail app passwords are unavailable for some account configurations; use a different provider if needed. Provider quotas and policies apply. Ensure the laptop can reach the provider's SMTP port.

Restart both services. Use Create account and enter an email you control. Check inbox and spam, then enter the code. An unconfigured or failing SMTP sender produces an error and cannot create an account. SMTP acceptance is not a guarantee of final inbox delivery.

## Security and operational limits

- Six digits from a cryptographic RNG, bound to a high-entropy challenge and stored only as a keyed HMAC. The browser never receives the code through the API. Passwords are scrypt-hashed before temporary storage.
- Codes expire after at most ten minutes; the overall challenge expires after thirty minutes. Code use, account creation, and issuance of the login session are one DB transaction.
- Five wrong attempts per challenge, 60-second resend cooldown, three deliveries per challenge, five deliveries per address per hourly window, 20 deliveries per peer IP per hourly window, and 60 verification requests per peer IP per hourly window. MySQL row locks and unique constraints enforce the persisted state; provider quotas still apply.
- `pending_signups` and `signup_throttles` are additive tables. To remove expired pending credentials and old rate rows periodically (e.g. daily scheduled task), run `python -m scripts.cleanup_signup`. No existing chats/users are removed.
- Keep `.env` out of Git. Do not log OTPs or share secrets. Use HTTPS and secure production cookies when deploying. Add upstream request limits, bot protection, delivery monitoring, secret rotation, and sign-in throttling before a public production launch. For deployments behind proxies, configure trusted forwarded addresses carefully; the app uses the server's peer address.
- Existing registration conflict responses can reveal that an email is registered. This local development implementation is not a complete production identity platform.

## Tests

```powershell
python -m pytest backend/tests/test_signup_verification.py -q
python -m pytest backend/tests -q
```

The test suite simulates SMTP, validates security-oriented signup transitions using SQLite, and does not send real messages. Verify actual MySQL locks and SMTP delivery on the target machine. There are no new model calls, paid LLM services, Python dependencies, or vector indexes required.
