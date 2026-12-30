"""Restrict model workers to reads of installed dependencies on the target Linux host."""
import ctypes
import os


def libraries_only():
    libc = ctypes.CDLL(None, use_errno=True)

    def checked(result):
        if result < 0:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        return result

    # Linux arm64 Landlock ABI v3, all filesystem rights through TRUNCATE.
    # Keep inherited input/output pipes, grant read and traversal for libraries.
    class PathRule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [('allowed_access', ctypes.c_uint64), ('parent_fd', ctypes.c_int)]

    rights = ctypes.c_uint64((1 << 15) - 1)
    rules = checked(libc.syscall(444, ctypes.byref(rights), ctypes.sizeof(rights), 0))
    try:
        for path in ('/usr', '/etc', '/opt', '/sys/devices/system/cpu', '/proc/cpuinfo'):
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
            try:
                read = PathRule(12 if os.path.isdir(path) else 4, fd)
                checked(libc.syscall(445, rules, 1, ctypes.byref(read), 0))
            finally:
                os.close(fd)
        checked(libc.prctl(38, 1, 0, 0, 0))
        checked(libc.syscall(446, rules, 0))
    finally:
        os.close(rules)
