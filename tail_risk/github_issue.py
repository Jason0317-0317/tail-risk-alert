"""沒有設定信箱時的通知方式：開一則指派給 repo 擁有者的 Issue，由 GitHub 寄出通知信。"""

import base64
import json
import os
import urllib.error
import urllib.request

CHART_BRANCH = "charts"  # 圖片放在獨立分支，不弄亂 main 的歷史


def available() -> bool:
    return bool(os.environ.get("GITHUB_TOKEN") and os.environ.get("GITHUB_REPOSITORY"))


def _call(method: str, path: str, payload: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}/{path}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json",
        },
        method=method,
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def upload_images(images: dict[str, bytes], folder: str) -> dict[str, str]:
    """把圖片提交到 charts 分支，回傳固定在該次提交的網址（舊信件的圖不會被蓋掉）。"""
    try:
        parent = _call("GET", f"git/ref/heads/{CHART_BRANCH}")["object"]["sha"]
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        parent = None  # 第一次執行，分支還不存在

    tree = {"tree": []}
    if parent:
        tree["base_tree"] = _call("GET", f"git/commits/{parent}")["tree"]["sha"]
    for name, png in images.items():
        blob = _call(
            "POST", "git/blobs",
            {"content": base64.b64encode(png).decode(), "encoding": "base64"},
        )
        tree["tree"].append(
            {"path": f"{folder}/{name}.png", "mode": "100644", "type": "blob", "sha": blob["sha"]}
        )
    commit = _call(
        "POST", "git/commits",
        {
            "message": f"{folder} 圖表",
            "tree": _call("POST", "git/trees", tree)["sha"],
            "parents": [parent] if parent else [],
        },
    )["sha"]
    if parent:
        _call("PATCH", f"git/refs/heads/{CHART_BRANCH}", {"sha": commit})
    else:
        _call("POST", "git/refs", {"ref": f"refs/heads/{CHART_BRANCH}", "sha": commit})
    base = f"https://raw.githubusercontent.com/{os.environ['GITHUB_REPOSITORY']}/{commit}"
    return {name: f"{base}/{folder}/{name}.png" for name in images}


def send(subject: str, body: str) -> str:
    owner = os.environ["GITHUB_REPOSITORY"].split("/")[0]
    issue = {"title": subject, "body": f"{body}\n@{owner}\n", "assignees": [owner]}
    return _call("POST", "issues", issue)["html_url"]
