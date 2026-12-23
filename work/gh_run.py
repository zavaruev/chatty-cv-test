import json
import sys
import urllib.request

pat = open("/root/.git-pat").read().strip()
h = {"Authorization": "token " + pat}
REPO = sys.argv[1]
rid = sys.argv[2]


class NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        newreq = super().redirect_request(req, fp, code, msg, headers, newurl)
        if newreq is not None:
            newreq.remove_header("Authorization")
        return newreq


opener = urllib.request.build_opener(NoAuthRedirect)
run = json.load(urllib.request.urlopen(urllib.request.Request(
    f"https://api.github.com/repos/{REPO}/actions/runs/{rid}", headers=h), timeout=30))
print("RUN", run["name"], run["head_sha"][:8], run["status"], run["conclusion"], run["head_branch"])
jobs = json.load(urllib.request.urlopen(urllib.request.Request(run["jobs_url"], headers=h), timeout=30))
for j in jobs["jobs"]:
    print("JOB", j["name"], j["conclusion"])
    if j["conclusion"] != "failure":
        continue
    u = f"https://api.github.com/repos/{REPO}/actions/jobs/{j['id']}/logs"
    txt = opener.open(urllib.request.Request(u, headers=h), timeout=120).read().decode("utf-8", "replace")
    lines = txt.splitlines()
    hits = [i for i, l in enumerate(lines) if ("error" in l.lower() or "failed" in l.lower() or "assert" in l.lower())
            and not l.startswith("Post")]
    out, seen = [], set()
    for i in hits:
        for k in range(max(0, i - 4), min(len(lines), i + 4)):
            if k not in seen:
                seen.add(k)
                out.append(lines[k])
    print("\n".join(out[-50:]))
