"""Travailleur isolé. Appelé uniquement avec python3 -ISB, sans secrets."""
import contextlib
import ctypes
import io
import json
import resource
import sys

# Précharger avant de fermer l'accès au système de fichiers.
import array, bisect, calendar, collections.abc, copy, dataclasses, datetime
import decimal, fractions, functools, heapq, itertools, math, operator
import random, re, statistics, string, typing, unicodedata


def confiner():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 3))
    resource.setrlimit(resource.RLIMIT_AS, (192 << 20, 192 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 10, 256 << 10))
    lib = ctypes.CDLL('libseccomp.so.2')
    ptr, num, uint = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint
    lib.seccomp_init.argtypes = [uint]
    lib.seccomp_init.restype = ptr
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ptr, uint, num, uint]
    lib.seccomp_load.argtypes = [ptr]
    ctx = lib.seccomp_init(0x00050001)  # SCMP_ACT_ERRNO(EPERM)
    if not ctx:
        raise RuntimeError("seccomp_init")
    for name in ('write brk munmap mmap mremap mprotect madvise futex clock_gettime '
                 'gettimeofday getpid gettid getrandom rt_sigaction rt_sigreturn '
                 'rt_sigprocmask exit exit_group').split():
        nr = lib.seccomp_syscall_resolve_name(name.encode())
        if nr < 0 or lib.seccomp_rule_add(ctx, 0x7fff0000, nr, 0):
            raise RuntimeError(name)
    resource.setrlimit(resource.RLIMIT_NOFILE, (3, 3))
    if lib.seccomp_load(ctx):
        raise RuntimeError("seccomp_load")


def run():
    data = json.load(sys.stdin)
    try:
        confiner()
    except Exception:
        sys.exit(78)  # Pas d'exécution sans confinement.
    scope = {'__name__': 'candidate'}
    report = {}
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            exec(compile(data['source'], '<candidate>', 'exec'), scope)
            func = scope[data['name']]
            report['values'] = []
            for args in data['args']:
                value = func(*args)
                report['values'].append(json.loads(json.dumps(value, allow_nan=False)))
        except BaseException as exc:
            report['error'] = type(exc).__name__[:70]
    sys.stdout.write(json.dumps(report, allow_nan=False))


if __name__ == '__main__':
    run()
