"""Create/replace the solution.tar.gz asset in the GitHub release."""
import json
import os
import sys
import urllib.request

PAT = open("/root/.git-pat").read().strip()
REPO = "zavaruev/chatty-cv-test"
TAR = sys.argv[1] if len(sys.argv) > 1 else "/w/submission/solution.tar.gz"
HDR = {"Authorization": f"token {PAT}", "Accept": "application/vnd.github+json"}


def api(url, data=None, method=None, headers=None, raw=False):
    h = dict(HDR)
    h.update(headers or {})
    body = None
    if data is not None:
        body = data if raw else json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, method=method or ("POST" if body else "GET"), headers=h)
    with urllib.request.urlopen(req, timeout=3600) as r:
        txt = r.read()
        return json.loads(txt) if txt else {}


try:
    rel = api(f"https://api.github.com/repos/{REPO}/releases/tags/v1")
except Exception:
    rel = api(f"https://api.github.com/repos/{REPO}/releases", {"tag_name": "v1", "name": "Chatty CV test submission",
                                                                "body": "solution.tar.gz - linux/arm64 container image (docker load)."})
print("release", rel["html_url"], flush=True)
for asset in rel.get("assets", []):
    if asset["name"] == os.path.basename(TAR):
        api(asset["url"], method="DELETE")
        print("deleted old", asset["id"], flush=True)
url = rel["upload_url"].split("{")[0] + "?name=" + os.path.basename(TAR)
with open(TAR, "rb") as f:
    data = f.read()
print("uploading", len(data) / 1e6, "MB", flush=True)
asset = api(url, data, headers={"Content-Type": "application/gzip"}, raw=True)
print("asset", asset["browser_download_url"])
