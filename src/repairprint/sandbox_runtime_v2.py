"""Preserve host Java policy files read-only inside the existing sandbox.

Some nodes keep java.security beneath /etc through a JDK symlink, whereas
others keep it under /usr. This version exposes only the existing public Java
runtime policy files. It does not change their contents, relax policies, expose
the host /etc tree, enable networking or execute generated programs on the host.
"""
import hashlib
import os
from pathlib import Path
import signal
import subprocess
from tempfile import TemporaryDirectory
import types

from . import sandbox as original

VERSION='sandbox-v2-readonly-java-policy-bindings'


def bindings():
    paths=[]
    security=original.JDK/'conf/security/java.security'
    if not security.is_file():raise RuntimeError('JDK java.security file is unavailable')
    resolved=security.resolve()
    if not resolved.is_relative_to('/usr'):
        if not str(resolved).startswith('/etc/java/'):raise RuntimeError('Unexpected Java security configuration location')
        paths.append((resolved,resolved))
    policy=Path('/etc/crypto-policies/back-ends/java.config')
    if policy.is_file():paths.append((policy.resolve(),policy))
    return paths


def fingerprint():
    return dict(version=VERSION,jdk=str(original.JDK),
        policy_files=[dict(destination=str(dest),sha256=hashlib.sha256(source.read_bytes()).hexdigest()) for source,dest in bindings()])


def isolated(directory,command,seconds,memory,nproc_limit=1024):
    foundation=[str(original.BWRAP),'--unshare-all','--unshare-user','--disable-userns','--die-with-parent',
        '--clearenv','--uid','65534','--gid','65534','--ro-bind','/usr','/usr','--tmpfs','/usr/local',
        '--symlink','usr/lib64','/lib64','--symlink','usr/lib','/lib','--symlink','usr/bin','/bin',
        '--symlink',str(Path('/usr/bin/ld').resolve()),'/etc/alternatives/ld',
        '--dev','/dev','--size','16777216','--tmpfs','/tmp','--bind',str(directory),'/work','--chdir','/work',
        '--setenv','HOME','/tmp','--setenv','PATH','/usr/bin:/bin','--setenv','LC_ALL','C','--setenv','OMP_NUM_THREADS','1']
    for source,dest in bindings():foundation.extend(['--ro-bind',str(source),str(dest)])
    foundation+=['--','/usr/bin/prlimit',f'--as={memory}',f'--cpu={seconds+1}',f'--nproc={nproc_limit}',
        '--fsize=1048576','--nofile=64','--core=0','--']
    with TemporaryDirectory(prefix='repairprint_output_v2_') as staging:
        path=Path(staging)/'output'
        with path.open('wb') as stream:
            process=subprocess.Popen(foundation+command,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,
                start_new_session=True,env={'PATH':'/usr/bin:/bin'})
            try:code=process.wait(timeout=seconds)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait();return 'timeout',''
        result=path.read_bytes().decode(errors='replace')
    if result.startswith(('bwrap:','prlimit:')):raise RuntimeError(result[:1500])
    return code,result


# Reuse the frozen harness and isolation self-test code with the explicitly
# versioned runtime boundary; original source/functions remain untouched.
namespace=dict(vars(original));namespace['isolated']=isolated
test_program=types.FunctionType(original.test_program.__code__,namespace,'test_program',original.test_program.__defaults__)
preflight=types.FunctionType(original.preflight.__code__,namespace,'preflight',original.preflight.__defaults__)
