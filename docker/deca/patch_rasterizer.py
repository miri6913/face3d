"""Make upstream DECA use the rasterizer compiled into the image instead of compiling it on every run.

Upstream's own comment in renderer.py suggests this import.
"""
import re
from pathlib import Path

path = Path("decalib/utils/renderer.py")
source = path.read_text(encoding="utf-8")
patched, count = re.subn(
    r"standard_rasterize_cuda = \\\n.*?from standard_rasterize_cuda import standard_rasterize",
    "from .rasterizer.standard_rasterize_cuda import standard_rasterize",
    source,
    flags=re.DOTALL,
)
if count != 1:
    raise SystemExit(f"Expected to patch one block in {path}, found {count}")
path.write_text(patched, encoding="utf-8")
