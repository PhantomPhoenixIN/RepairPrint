"""Fail-closed, networkless execution of benchmark programs using Bubblewrap."""
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
import uuid

from .data import ROOT

BWRAP = ROOT / "cache/bwrap/bin/bwrap"
PYTHON = "/usr/bin/python3.6"
JDK = next(iter(sorted(Path("/usr/lib/jvm").glob("java-11-openjdk-*x86_64"))))
JAVAC = str(JDK / "bin/javac")
JAVA = str(JDK / "bin/java")
JAVA_ENV = ["/usr/bin/env", "LD_LIBRARY_PATH=" + str(JDK / "lib/jli")]

def isolated(directory, command, seconds, memory, nproc_limit=1024):
    foundation = [
        str(BWRAP), "--unshare-all", "--unshare-user", "--disable-userns", "--die-with-parent",
        "--clearenv", "--uid", "65534", "--gid", "65534",
        "--ro-bind", "/usr", "/usr", "--tmpfs", "/usr/local",
        "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/lib", "/lib", "--symlink", "usr/bin", "/bin",
        "--symlink", str(Path("/usr/bin/ld").resolve()), "/etc/alternatives/ld",
        "--dev", "/dev", "--size", "16777216", "--tmpfs", "/tmp",
        "--bind", str(directory), "/work", "--chdir", "/work",
        "--setenv", "HOME", "/tmp", "--setenv", "PATH", "/usr/bin:/bin",
        "--setenv", "LC_ALL", "C", "--setenv", "OMP_NUM_THREADS", "1",
        "--", "/usr/bin/prlimit", f"--as={memory}", f"--cpu={seconds + 1}",
        f"--nproc={nproc_limit}", "--fsize=1048576", "--nofile=64", "--core=0", "--",
    ]
    with TemporaryDirectory(prefix="repairprint_output_") as staging:
        path = Path(staging) / "output"
        with path.open("wb") as stream:
            process = subprocess.Popen(foundation + command, stdin=subprocess.DEVNULL,
                                       stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True, env={"PATH": "/usr/bin:/bin"})
            try:
                code = process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                return "timeout", ""
        result = path.read_bytes().decode(errors="replace")
    if result.startswith(("bwrap:", "prlimit:")):
        raise RuntimeError(result[:1500])
    return code, result

def preflight():
    with TemporaryDirectory(prefix="repairprint_probe_") as temporary:
        work = Path(temporary)
        code, evidence = isolated(work, [PYTHON, "-I", "-c", """
import os, socket
assert os.getuid() == 65534
assert not os.path.exists('/home')
assert not os.path.exists('/proc/1')
assert not os.path.exists('/etc/passwd')
assert set(os.environ) <= {'HOME', 'PATH', 'LC_ALL', 'OMP_NUM_THREADS', 'PWD'}
try:
    socket.create_connection(('192.0.2.1', 80), 0.2)
except OSError:
    pass
else:
    raise AssertionError('unexpected network connectivity')
with open('/work/probe', 'w') as output:
    output.write('isolation verified')
"""], 4, 512 * 1024**2)
        if code != 0 or not (work / "probe").exists():
            raise RuntimeError(f"isolation self-test failed with {code}: {evidence}")

def test_program(language, source, tests, setup="", entry_point=None):
    with TemporaryDirectory(prefix="repairprint_subject_") as temporary:
        work = Path(temporary)
        nonce = f"REPAIRPRINT_TESTS_{uuid.uuid4().hex}"
        if language == "python":
            (work / "check.py").write_text(f"{setup}\n{source}\n{tests}\nprint({nonce!r})\n")
            code, out = isolated(work, [PYTHON, "-I", "check.py"], 5, 512 * 1024**2)
            if code == 0:
                return "passed" if nonce in out.splitlines() else "test_completion_unobserved"
            if "SyntaxError:" in out or "IndentationError:" in out:
                return "compile_failure"
            return "timeout" if code == "timeout" else "test_failure"
        if language == "java":
            invocation = f'class RepairPrintRunner {{ public static void main(String[] args) throws Exception {{ Main.main(args); System.out.println("{nonce}"); }} }}'
            (work / "Main.java").write_text(f"{setup}\n{source}\n{tests}\n{invocation}\n")
            javac = [*JAVA_ENV, JAVAC, "-J-Xmx256m", "-J-XX:ActiveProcessorCount=1", "Main.java"]
            java = [*JAVA_ENV, JAVA, "-ea", "-Xmx256m", "-XX:ActiveProcessorCount=1", "-cp", ".", "RepairPrintRunner"]
            code, _ = isolated(work, javac, 25, 4 * 1024**3)
            if code != 0:
                return "compile_timeout" if code == "timeout" else "compile_failure"
            code, out = isolated(work, java, 5, 4 * 1024**3)
        elif language == "cpp":
            from .representation import parser
            data = tests.encode()
            declarations = parser("cpp").parse(data).root_node.named_children
            body = next((node.child_by_field_name("body") for node in declarations
                         if node.type == "function_definition"
                         and node.child_by_field_name("declarator")
                         and node.child_by_field_name("declarator").text.startswith(b"main(")), None)
            if body is None:
                return "unsupported_test_harness"
            boundary = body.end_byte - 1
            wrapped = (data[:boundary] + b"\nreturn 0;\n" + data[boundary:]).decode()
            runner = f'int main() {{ int result = repairprint_benchmark_main(); if (result == 0) puts("{nonce}"); return result; }}'
            (work / "main.cpp").write_text(f'{setup}\n{source}\n#include <cstdio>\n#define main repairprint_benchmark_main\n{wrapped}\n#undef main\n{runner}\n')
            code, _ = isolated(work, ["/usr/bin/g++", "-std=c++17", "-O0", "main.cpp", "-o", "main"],
                               25, 1024**3)
            if code != 0:
                return "compile_timeout" if code == "timeout" else "compile_failure"
            code, out = isolated(work, ["/work/main"], 5, 512 * 1024**2)
        else:
            raise ValueError(language)
        if code == 0:
            return "passed" if nonce in out.splitlines() else "test_completion_unobserved"
        return "timeout" if code == "timeout" else "test_failure"
