"""Replace solution.tar.gz in an existing GitHub release and remove a stray release.

  python work/upload_release.py 0.0.1
"""
import json
import os
import sys
import urllib.request

PAT = open("/root/.git-pat").read().strip()
REPO = "zavaruev/chatty-cv-test"
VERSION = sys.argv[1] if len(sys.argv) > 1 else "0.0.1"
TAR = "/w/submission/solution.tar.gz"
HDR = {"Authorization": "token " + PAT, "Accept": "application/vnd.github+json"}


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


# remove the stray v1 release + tag if present
try:
    old = api(f"https://api.github.com/repos/{REPO}/releases/tags/v1")
    api(old["url"], method="DELETE")
    api(f"https://api.github.com/repos/{REPO}/git/refs/tags/v1", method="DELETE")
    print("removed stray v1", flush=True)
except Exception as e:
    print("no stray v1:", e, flush=True)

rel = api(f"https://api.github.com/repos/{REPO}/releases/tags/{VERSION}")
print("release", rel["html_url"], flush=True)
for asset in rel.get("assets", []):
    if asset["name"] == os.path.basename(TAR):
        api(asset["url"], method="DELETE")
        print("deleted old asset", asset["id"], flush=True)
url = rel["upload_url"].split("{")[0] + "?name=" + os.path.basename(TAR)
data = open(TAR, "rb").read()
print("uploading", len(data) / 1e6, "MB", flush=True)
asset = api(url, data, headers={"Content-Type": "application/gzip"}, raw=True)
print("asset", asset["browser_download_url"])
