"""Create the 0.0.1 GitHub release: tag, release notes, solution.tar.gz asset.

Cleans up the earlier pre-release v1 (created during the session) and re-uploads the
final image under 0.0.1, so there is exactly one canonical release.
"""
import json
import os
import subprocess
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


# remove the earlier pre-release (tag + release) if it exists
try:
    old = api(f"https://api.github.com/repos/{REPO}/releases/tags/v1")
    api(old["url"], method="DELETE")
    api(f"https://api.github.com/repos/{REPO}/git/refs/tags/v1", method="DELETE")
    print("removed old v1 release/tag", flush=True)
except Exception as e:
    print("no v1 to remove:", e, flush=True)

subprocess.run(["git", "-C", "/w", "tag", "-f", VERSION], check=True)
subprocess.run(["git", "-C", "/w", "push", "-f", "origin", VERSION], check=True, capture_output=True)

notes = open("/w/CHANGELOG.md", encoding="utf-8").read()
rel = api(f"https://api.github.com/repos/{REPO}/releases",
          {"tag_name": VERSION, "name": VERSION, "body": notes, "make_latest": "true"})
print("release", rel["html_url"], flush=True)

url = rel["upload_url"].split("{")[0] + "?name=" + os.path.basename(TAR)
data = open(TAR, "rb").read()
print("uploading", len(data) / 1e6, "MB", flush=True)
asset = api(url, data, headers={"Content-Type": "application/gzip"}, raw=True)
print("asset", asset["browser_download_url"])
