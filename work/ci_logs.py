import json
import urllib.request

pat = open("/root/.git-pat").read().strip()
h = {"Authorization": "token " + pat}


class NoAuthRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        newreq = super().redirect_request(req, fp, code, msg, headers, newurl)
        if newreq is not None:
            newreq.remove_header("Authorization")
        return newreq


opener = urllib.request.build_opener(NoAuthRedirect)
d = json.load(urllib.request.urlopen(urllib.request.Request(
    "https://api.github.com/repos/zavaruev/chatty-cv-test/actions/runs", headers=h), timeout=30))
run = d["workflow_runs"][0]
jobs = json.load(urllib.request.urlopen(urllib.request.Request(run["jobs_url"], headers=h), timeout=30))
job = [j for j in jobs["jobs"] if j["name"].startswith("Build")][0]
jid = job["id"]
u = "https://api.github.com/repos/zavaruev/chatty-cv-test/actions/jobs/" + str(jid) + "/logs"
txt = opener.open(urllib.request.Request(u, headers=h), timeout=120).read().decode("utf-8", "replace")
lines = txt.splitlines()
hits=[i for i,l in enumerate(lines) if ("error" in l.lower() or "failed" in l.lower()) and not l.startswith("Post")]
out=[]
seen=set()
for i in hits:
    for k in range(max(0,i-2), min(len(lines), i+3)):
        if k not in seen:
            seen.add(k); out.append(lines[k])
print("\n".join(out[-60:]))
