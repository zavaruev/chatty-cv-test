import subprocess

ADD = """work/logs/
work/*.onnx
work/*.npz
work/*.json
work/*.txt
work/minidata2/
work/bin/
work/answers/
work/models/
work/nb_lines/
work/nb_dbg/
work/nb_synth/
"""
p = "/w/.gitignore"
s = open(p).read()
if "work/logs/" not in s:
    open(p, "w").write(s + ADD)

# untrack files that match the new ignore rules but stay on disk
files = subprocess.check_output(["git", "-C", "/w", "ls-files"], text=True).splitlines()
patterns = ["work/logs/", "work/minidata2/", "work/bin/", "work/answers/", "work/models/",
            "work/nb_lines/", "work/nb_dbg/", "work/nb_synth/"]
drop = []
for f in files:
    if any(f.startswith(x) for x in patterns) or (f.startswith("work/") and f.endswith((".onnx", ".npz", ".json", ".txt"))):
        drop.append(f)
if drop:
    subprocess.run(["git", "-C", "/w", "rm", "--cached", "-q"] + drop, check=True)
print("untracked", len(drop), "files")
