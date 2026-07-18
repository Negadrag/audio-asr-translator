import os
import site

# CTranslate2 (the engine behind faster-whisper) links against the CUDA 12
# runtime, and loads cuBLAS/cuDNN with LoadLibrary — which searches PATH and
# ignores os.add_dll_directory(). The `nvidia-cublas-cu12` / `nvidia-cudnn-cu12`
# wheels drop those DLLs inside site-packages, so we put those folders on PATH
# ourselves before faster_whisper is imported.
#
# Note this is independent of any PyTorch CUDA build you may have installed:
# a CUDA 13 torch ships cublas64_13.dll, which CTranslate2 cannot use.
_SUBDIRS = ('cublas', 'cudnn', 'cuda_nvrtc')


def enable_cuda_libs():
    """Add the pip-installed CUDA 12 library folders to PATH. Safe to call
    more than once, and a no-op if the wheels aren't installed."""
    bases = list(site.getsitepackages())
    try:
        bases.append(site.getusersitepackages())
    except Exception:
        pass

    found = []
    for base in bases:
        for sub in _SUBDIRS:
            path = os.path.join(base, 'nvidia', sub, 'bin')
            if os.path.isdir(path) and path not in found:
                found.append(path)

    if found:
        os.environ['PATH'] = os.pathsep.join(found + [os.environ.get('PATH', '')])
    return found
