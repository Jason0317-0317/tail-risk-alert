import os
import smtplib
from email.message import EmailMessage

REQUIRED = ("SMTP_USER", "SMTP_PASSWORD", "MAIL_TO")


def missing_settings() -> list[str]:
    return [name for name in REQUIRED if not os.environ.get(name)]


def send(subject: str, text: str, html: str, files: dict[str, bytes]) -> None:
    missing = missing_settings()
    if missing:
        raise RuntimeError(f"缺少寄信設定：{', '.join(missing)}（請在 GitHub Secrets 新增）")
    user = os.environ["SMTP_USER"]
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = user
    message["To"] = os.environ["MAIL_TO"]
    message.set_content(text)
    message.add_alternative(html, subtype="html")
    for name, content in files.items():
        if name.endswith(".png"):  # html 以 cid:檔名 引用
            message.get_payload()[1].add_related(
                content, "image", "png", cid=f"<{name}>", filename=name, disposition="inline"
            )
    for name, content in files.items():
        if name.endswith(".pdf"):
            message.add_attachment(content, "application", "pdf", filename=name)

    host = os.environ.get("SMTP_HOST") or "smtp.gmail.com"
    port = int(os.environ.get("SMTP_PORT") or 465)
    if port == 465:
        server = smtplib.SMTP_SSL(host, port, timeout=30)
    else:
        server = smtplib.SMTP(host, port, timeout=30)
    with server:
        if port != 465:
            server.starttls()
        server.login(user, os.environ["SMTP_PASSWORD"])
        server.send_message(message)
