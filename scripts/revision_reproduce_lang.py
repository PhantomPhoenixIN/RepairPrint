"""Reproduce pinned Defects4J Lang triggers with fixed tests on paired commits."""

import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "data/external/defects4j/framework/projects/Lang"
WORK = ROOT / "cache/historical_tests/lang"
MAVEN = ROOT / "cache/historical_tests/maven/apache-maven-3.9.11/bin/mvn"
MAVEN_REPO = ROOT / "cache/historical_tests/maven/repository"
RUNNER = WORK / "bug1/witness"
OUT = ROOT / "results/revision_v3/external"
OUT.mkdir(parents=True, exist_ok=True)


def checkout(commit, target):
    if (target / "pom.xml").exists():
        return
    target.mkdir(parents=True, exist_ok=True)
    archive = target.parent / (target.name + ".tar.gz")
    if not archive.exists():
        with urllib.request.urlopen("https://codeload.github.com/apache/commons-lang/tar.gz/" + commit,
                                    timeout=90) as response:
            archive.write_bytes(response.read())
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        prefix = members[0].name.split("/", 1)[0] + "/"
        for member in members:
            if not member.name.startswith(prefix):
                continue
            member.name = member.name[len(prefix):]
            if not member.name:
                continue
            resolved = (target / member.name).resolve()
            if not resolved.is_relative_to(target.resolve()):
                raise ValueError("unsafe archive path")
            tar.extract(member, target)


def command(args, cwd=None, timeout=180):
    try:
        result = subprocess.run(args, cwd=cwd, capture_output=True, text=True,
                                timeout=timeout, env=dict(os.environ, MAVEN_OPTS="-Xmx1g"))
        return result.returncode, (result.stdout + result.stderr)[-6000:]
    except subprocess.TimeoutExpired:
        return 124, "timeout after %d seconds" % timeout


def classpath():
    return ":".join(str(path) for path in MAVEN_REPO.rglob("*.jar"))


bugs = sorted(csv.DictReader((PROJECT / "active-bugs.csv").open(newline="")),
              key=lambda row: int(row["bug.id"]))[:12]
if len(sys.argv) > 1:
    bugs = [item for item in bugs if item["bug.id"] == sys.argv[1]]
output_name = "defects4j_lang_historical_tests_bug" + sys.argv[1] if len(sys.argv) > 1 else "defects4j_lang_historical_tests"
rows = []
for item in bugs:
    bug = item["bug.id"]
    paths = {revision: WORK / ("bug" + bug) / revision for revision in ("buggy", "fixed")}
    commits = {"buggy": item["revision.id.buggy"], "fixed": item["revision.id.fixed"]}
    trigger_text = (PROJECT / "trigger_tests" / bug).read_text()
    triggers = re.findall(r"^--- ([\w.$]+)::([\w$]+)$", trigger_text, re.M)
    if not triggers:
        raise AssertionError("no trigger tests for bug " + bug)
    try:
        checkout(commits["fixed"], paths["fixed"])
    except Exception as exc:
        rows.append(dict(bug_id=bug, revision="fixed", trigger="", commit=commits["fixed"],
                         stage="checkout", exit_code=2, outcome=str(exc)[:1000]))
        print(bug, "fixed checkout error", flush=True)
        continue
    for revision in ("buggy", "fixed"):
        try:
            checkout(commits[revision], paths[revision])
        except Exception as exc:
            rows.append(dict(bug_id=bug, revision=revision, trigger="", commit=commits[revision],
                             stage="checkout", exit_code=2, outcome=str(exc)[:1000]))
            print(bug, revision, "checkout error", flush=True)
            continue
        code, output = command([str(MAVEN), "-q", "-Dmaven.repo.local=" + str(MAVEN_REPO),
                                "-Dmaven.test.skip=true", "package"], cwd=paths[revision], timeout=300)
        if code:
            rows.append(dict(bug_id=bug, revision=revision, trigger="", commit=commits[revision],
                             stage="production_build", exit_code=code, outcome=output))
            print(bug, revision, "build", code, flush=True)
            continue
        for cls, method in triggers:
            relative = Path("src/test/java") / Path(*cls.split(".")).with_suffix(".java")
            test_source = paths["fixed"] / relative
            if not test_source.exists():
                rows.append(dict(bug_id=bug, revision=revision, trigger=cls + "::" + method,
                                 commit=commits[revision], stage="test_source", exit_code=2,
                                 outcome="fixed test source missing"))
                continue
            test_classes = paths[revision] / "target/single-test-classes"
            test_classes.mkdir(parents=True, exist_ok=True)
            cp = str(paths[revision] / "target/classes") + ":" + classpath()
            compile_code, compile_output = command(["javac", "-cp", cp, "-sourcepath",
                                                    str(paths["fixed"] / "src/test/java"),
                                                    "-d", str(test_classes), str(test_source)], timeout=120)
            if compile_code:
                rows.append(dict(bug_id=bug, revision=revision, trigger=cls + "::" + method,
                                 commit=commits[revision], stage="test_compile", exit_code=compile_code,
                                 outcome=compile_output))
                print(bug, revision, method, "compile", compile_code, flush=True)
                continue
            run_cp = ":".join((str(paths[revision] / "target/classes"), str(test_classes),
                               str(RUNNER), classpath()))
            test_code, test_output = command(["java", "-cp", run_cp, "SingleJUnit", cls, method], timeout=120)
            rows.append(dict(bug_id=bug, revision=revision, trigger=cls + "::" + method,
                             commit=commits[revision], stage="test_run", exit_code=test_code,
                             outcome=test_output))
            print(bug, revision, method, "test", test_code, flush=True)
    # Persist each bug so an interrupted long run keeps the evidence.
    with (OUT / (output_name + ".jsonl")).open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

reproduced = []
for item in bugs:
    bug = item["bug.id"]
    subset = [r for r in rows if r["bug_id"] == bug and r["stage"] == "test_run"]
    triggers = {r["trigger"] for r in subset}
    paired = bool(triggers) and all(any(r["trigger"] == trigger and r["revision"] == "buggy" and r["exit_code"] == 1 for r in subset)
                                    and any(r["trigger"] == trigger and r["revision"] == "fixed" and r["exit_code"] == 0 for r in subset)
                                    for trigger in triggers)
    reproduced.append(dict(bug_id=bug, reproduced=paired, test_runs=len(subset)))
summary = dict(bugs=len(bugs), reproduced=sum(r["reproduced"] for r in reproduced),
               details=reproduced,
               method="Fixed-revision JUnit trigger compiled separately against buggy and fixed production classes; Java 8; Maven production build")
(OUT / (output_name + ".json")).write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
