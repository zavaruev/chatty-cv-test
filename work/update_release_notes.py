"""Update the 0.0.1 release notes from CHANGELOG.md (English)."""
import json
import urllib.request

PAT = open("/root/.git-pat").read().strip()
REPO = "zavaruev/chatty-cv-test"
HDR = {"Authorization": "token " + PAT, "Accept": "application/vnd.github+json"}


def api(url, data=None, method=None):
    body = json.dumps(data).encode() if data is not None else None
    req = urllib.request.Request(url, data=body, method=method or ("PATCH" if body else "GET"), headers=HDR)
    with urllib.request.urlopen(req, timeout=120) as r:
        txt = r.read()
        return json.loads(txt) if txt else {}


rel = api(f"https://api.github.com/repos/{REPO}/releases/tags/0.0.1")
notes = open("/w/CHANGELOG.md", encoding="utf-8").read()
rel = api(rel["url"], {"body": notes, "name": "0.0.1"})
print("updated", rel["html_url"], "body chars", len(rel["body"]))
