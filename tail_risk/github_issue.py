"""沒有設定信箱時的通知方式：開一則指派給 repo 擁有者的 Issue，由 GitHub 寄出通知信。"""

import base64
import json
import os
import time
import urllib.error
import urllib.request

CHART_BRANCH = "charts"  # 週報檔案放在獨立分支，不弄亂 main 的歷史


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


def upload(files: dict[str, bytes], folder: str) -> dict[str, str]:
    """把檔案提交到 charts 分支，回傳每個檔案的網址。

    網址固定在該次提交，舊信件的內容不會被之後的週報蓋掉。
    """
    try:
        parent = _call("GET", f"git/ref/heads/{CHART_BRANCH}")["object"]["sha"]
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        parent = None  # 第一次執行，分支還不存在

    # .nojekyll 讓 GitHub Pages 直接提供檔案，不經過網站產生器
    tree = {"tree": [{"path": ".nojekyll", "mode": "100644", "type": "blob", "content": ""}]}
    if parent:
        tree["base_tree"] = _call("GET", f"git/commits/{parent}")["tree"]["sha"]
    for name, content in files.items():
        blob = _call(
            "POST", "git/blobs",
            {"content": base64.b64encode(content).decode(), "encoding": "base64"},
        )
        tree["tree"].append(
            {"path": f"{folder}/{name}", "mode": "100644", "type": "blob", "sha": blob["sha"]}
        )
    commit = _call(
        "POST", "git/commits",
        {
            "message": f"{folder} 週報",
            "tree": _call("POST", "git/trees", tree)["sha"],
            "parents": [parent] if parent else [],
        },
    )["sha"]
    if parent:
        _call("PATCH", f"git/refs/heads/{CHART_BRANCH}", {"sha": commit})
    else:
        _call("POST", "git/refs", {"ref": f"refs/heads/{CHART_BRANCH}", "sha": commit})
    repository = os.environ["GITHUB_REPOSITORY"]
    return {
        name: f"https://raw.githubusercontent.com/{repository}/{commit}/{folder}/{name}"
        for name in files
    }


def publish_page(path: str, attempts: int = 24) -> str | None:
    """發布到 GitHub Pages，回傳可在瀏覽器直接開啟的網址。

    一般的 GitHub 檔案連結會強制下載 PDF，Pages 則會直接顯示。
    repo 沒有以 charts 分支開啟 Pages，或發布沒有成功時，回傳 None。
    """
    try:
        site = _call("GET", "pages")
        if (site.get("source") or {}).get("branch") != CHART_BRANCH:
            return None
        # Actions 內建權杖的提交不會自動觸發發布，要主動要求
        _call("POST", "pages/builds")
        for _ in range(attempts):
            time.sleep(5)
            status = _call("GET", "pages/builds/latest")["status"]
            if status == "built":
                return f"{site['html_url'].rstrip('/')}/{path}"
            if status == "errored":
                break
    except urllib.error.HTTPError as error:
        if error.code != 404:
            print(f"GitHub Pages 發布失敗（HTTP {error.code}），改用下載連結")
        return None
    print("GitHub Pages 發布未完成，改用下載連結")
    return None


def send(subject: str, body: str) -> str:
    owner = os.environ["GITHUB_REPOSITORY"].split("/")[0]
    issue = {"title": subject, "body": f"{body}\n@{owner}\n", "assignees": [owner]}
    return _call("POST", "issues", issue)["html_url"]
