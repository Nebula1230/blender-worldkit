#!/usr/bin/env python3
"""The run-end email, sent BY THE RENTED MACHINE when its job succeeds or fails (scripts/cloud_boot.sh): the laptop
sends nothing. Standard library only (it runs on the bare image, before the engine is checked out).

Settings, KEY=value lines (~/.config/worldkit/mail on the laptop, written by `cloud.py keys mail`; launch hands them
to the machine base64-encoded in WK_MAIL, like the storage keys):
    SMTP_HOST      e.g. smtp.gmail.com, smtp-relay.brevo.com
    SMTP_PORT      465 (TLS from the start) or 587 (STARTTLS)
    SMTP_SECURITY  ssl | starttls | none (default: ssl on 465, else starttls)
    SMTP_USER, SMTP_PASS   the sending account (use an app password or a dedicated sender, never a main password)
    MAIL_FROM      the sender address (default SMTP_USER)
    MAIL_TO        one or more addresses, comma separated

    python3 cloud_mail.py "subject" < body        # reads WK_MAIL; exit 0 = sent, 1 = failed, 0 + note = no settings
"""
import base64
import re
import smtplib
import ssl
import sys
from email.message import EmailMessage

KEYS = ("SMTP_HOST", "SMTP_PORT", "SMTP_USER", "SMTP_PASS", "MAIL_TO")
ADDR = re.compile(r"^[^@\s,]+@[^@\s,]+\.[^@\s,]+$")


def parse(text):
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            k, sep, v = line.partition("=")
            if sep:
                out[k.strip()] = v.strip()
    return out


def recipients(conf):
    return [x.strip() for x in conf.get("MAIL_TO", "").split(",") if x.strip()]


def check(conf):
    """The settings, completed with their defaults; ValueError naming what is wrong."""
    missing = [k for k in KEYS if not conf.get(k)]
    if missing:
        raise ValueError(f"missing {', '.join(missing)}")
    if not re.fullmatch(r"[A-Za-z0-9.-]+", conf["SMTP_HOST"]):
        raise ValueError(f"SMTP_HOST {conf['SMTP_HOST']!r} is not a host name")
    if not conf["SMTP_PORT"].isdigit():
        raise ValueError(f"SMTP_PORT {conf['SMTP_PORT']!r} is not a number")
    c = dict(conf)
    c.setdefault("SMTP_SECURITY", "ssl" if c["SMTP_PORT"] == "465" else "starttls")
    c["SMTP_SECURITY"] = c["SMTP_SECURITY"] or ("ssl" if c["SMTP_PORT"] == "465" else "starttls")
    if c["SMTP_SECURITY"] not in ("ssl", "starttls", "none"):
        raise ValueError("SMTP_SECURITY is ssl, starttls or none")
    c["MAIL_FROM"] = c.get("MAIL_FROM") or c["SMTP_USER"]
    for a in [c["MAIL_FROM"], *recipients(c)]:
        if not ADDR.match(a):
            raise ValueError(f"{a!r} is not an email address")
    if not recipients(c):
        raise ValueError("MAIL_TO has no address")
    return c


def encode(text):
    """Settings text -> the WK_MAIL value (base64: safe in Vast's --env whatever the password holds)."""
    return base64.b64encode(text.encode()).decode()


def decode(value):
    return parse(base64.b64decode(value.encode()).decode())


def send(conf, subject, body, timeout=30):
    c = check(conf)
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = c["MAIL_FROM"], ", ".join(recipients(c)), subject
    msg.set_content(body)
    host, port = c["SMTP_HOST"], int(c["SMTP_PORT"])
    ctx = ssl.create_default_context()
    if c["SMTP_SECURITY"] == "ssl":
        s = smtplib.SMTP_SSL(host, port, timeout=timeout, context=ctx)
    else:
        s = smtplib.SMTP(host, port, timeout=timeout)
    with s:
        if c["SMTP_SECURITY"] == "starttls":
            s.starttls(context=ctx)
        if c["SMTP_SECURITY"] != "none" or c.get("SMTP_PASS") not in (None, "", "-"):
            s.login(c["SMTP_USER"], c["SMTP_PASS"])
        s.send_message(msg)


def main(argv):
    import os
    if len(argv) != 2:
        raise SystemExit(__doc__)
    if not os.environ.get("WK_MAIL"):
        print("mail: no settings (WK_MAIL): nothing sent")
        return 0
    try:
        send(decode(os.environ["WK_MAIL"]), argv[1], sys.stdin.read())
    except (OSError, ValueError, smtplib.SMTPException) as e:
        print(f"mail: not sent ({type(e).__name__}: {e})")
        return 1
    print("mail: sent")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
