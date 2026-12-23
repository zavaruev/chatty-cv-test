import json
import sys
import urllib.request

pat = open("/root/.git-pat").read().strip()
h = {"Authorization": "token " + pat}
rid = sys.argv[1]
run = json.load(urllib.request.urlopen(urllib.request.Request(
    f"https://api.github.com/repos/zavaruev/chatty-cv-test/actions/runs/{rid}", headers=h), timeout=30))
print("RUN", run["id"], run["name"], run["head_sha"][:8], run["status"], run["conclusion"], run["created_at"])
jobs = json.load(urllib.request.urlopen(urllib.request.Request(run["jobs_url"], headers=h), timeout=30))
for j in jobs["jobs"]:
    print("JOB", j["name"], j["status"], j["conclusion"])
    for s in j["steps"]:
        print("   ", s["number"], s["name"], s["conclusion"])
