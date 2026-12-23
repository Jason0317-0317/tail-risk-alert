"""沒有設定信箱時的通知方式：開一則指派給 repo 擁有者的 Issue，由 GitHub 寄出通知信。"""

import json
import os
import urllib.request


def available() -> bool:
    return bool(os.environ.get("GITHUB_TOKEN") and os.environ.get("GITHUB_REPOSITORY"))


def send(subject: str, text: str) -> str:
    repository = os.environ["GITHUB_REPOSITORY"]
    owner = repository.split("/")[0]
    request = urllib.request.Request(
        f"https://api.github.com/repos/{repository}/issues",
        data=json.dumps(
            {"title": subject, "body": f"@{owner}\n\n{text}", "assignees": [owner]}
        ).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["html_url"]
