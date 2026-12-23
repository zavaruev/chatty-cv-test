import json
import urllib.request

pat = open("/root/.git-pat").read().strip()
h = {"Authorization": "token " + pat}
d = json.load(urllib.request.urlopen(urllib.request.Request(
    "https://api.github.com/repos/zavaruev/chatty-cv-test/actions/runs?per_page=5", headers=h), timeout=30))
for r in d["workflow_runs"]:
    print(r["head_sha"][:8], r["created_at"], r["name"], r["status"], r["conclusion"])
    jobs = json.load(urllib.request.urlopen(urllib.request.Request(r["jobs_url"], headers=h), timeout=30))
    for j in jobs["jobs"]:
        print("   JOB", j["name"], j["conclusion"])
        if j["conclusion"] == "failure":
            for s in j["steps"]:
                if s["conclusion"] == "failure":
                    print("      FAILED STEP:", s["name"])
