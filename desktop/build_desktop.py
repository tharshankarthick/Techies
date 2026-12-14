"""Build the HydraQ Windows desktop bundle (portable, offline, < 100 MB download).

    .venv\\Scripts\\python.exe desktop\\build_desktop.py

Output: dist\\HydraQ-Desktop\\ (HydraQ.exe, payload.tar.xz.001/.002/..., build_id.txt, README.txt); copy it to release\\.

The bundle carries its own Python (copied from the interpreter that runs this script) and every package
in requirements.txt, pruned of tests, headers, caches and build tools. On first start HydraQ.exe unpacks the
payload with Windows' built-in tar into %LOCALAPPDATA%\\HydraQ\\<build id>, runs the Streamlit app on a free
local port and opens it in an Edge (or Chrome) app window. Closing the window stops the server.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "dist"
STAGE = ROOT / "build" / "desktop" / "HydraQ"
BASE = Path(sys.base_prefix)            # the installed CPython the venv was made from
SITE = Path(sys.prefix) / "Lib" / "site-packages"
SYS_TAR = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "tar.exe"
CSC = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "Microsoft.NET" / "Framework64" / "v4.0.30319" / "csc.exe"

# Only things never needed at run time are removed; every requirements.txt package stays.
DROP_DIRS = {"tests", "test", "__pycache__", "include", "benchmarks", "idlelib", "tkinter", "turtledemo", "ensurepip", "tcl", "lib2to3"}
KEEP_DIRS_NAMED_INCLUDE = set()  # no runtime package needs its C headers
DROP_SUFFIXES = {".map", ".pyc", ".pyi", ".pxd", ".pyx", ".h", ".hpp", ".c", ".cpp", ".lib", ".a", ".pdb", ".exp", ".cmake", ".typed"}
DROP_SITE = {"pip", "_pytest", "pytest", "pluggy", "iniconfig", "py.py", "debugpy", "pip-", "pytest-", "pluggy-", "iniconfig-"}
# Jupyter/notebook front-end assets and Arrow/Pillow extras the server app never loads (each is an optional import).
DROP_PATHS = ["pydeck/nbextension", "plotly/labextension", "plotly/package_data/widgetbundle.js", "pyarrow/arrow_flight.dll",
              "pyarrow/_flight.cp314-win_amd64.pyd", "pyarrow/arrow_substrait.dll", "pyarrow/_substrait.cp314-win_amd64.pyd",
              "PIL/_avif.cp314-win_amd64.pyd"]
APP_FILES = ["app.py", "requirements.txt", "README.md", ".streamlit/config.toml"]
APP_DIRS = ["hydraq", "aquaq", "data", "results/ml_training"]
DATASET1 = ["chennaiwatertransmissionline.kml", "chnadminboundaries.kml", "chnwardwise.csv", "chennai_reservoir_levels.csv", "chennai_reservoir_rainfall.csv"]


def _ignore(directory: str, names: list[str]) -> set[str]:
    drop = set()
    for name in names:
        path = Path(directory) / name
        if path.is_dir():
            if name in DROP_DIRS:
                drop.add(name)
        elif path.suffix.lower() in DROP_SUFFIXES:
            drop.add(name)
    return drop


def stage_runtime() -> None:
    rt = STAGE / "runtime"
    for name in ["python.exe", "pythonw.exe", "python3.dll", f"python{sys.version_info.major}{sys.version_info.minor}.dll", "vcruntime140.dll", "vcruntime140_1.dll", "LICENSE.txt"]:
        if (BASE / name).exists():
            shutil.copy2(BASE / name, rt / name)
    shutil.copytree(BASE / "DLLs", rt / "DLLs", ignore=lambda d, n: _ignore(d, n) | {x for x in n if x.startswith(("_tkinter", "tcl", "tk"))})
    shutil.copytree(BASE / "Lib", rt / "Lib", ignore=lambda d, n: _ignore(d, n) | ({"site-packages"} if Path(d) == BASE / "Lib" else set()))
    site_out = rt / "Lib" / "site-packages"
    site_out.mkdir(parents=True, exist_ok=True)
    for entry in SITE.iterdir():
        if any(entry.name == d or entry.name.startswith(d) for d in DROP_SITE if d.endswith("-")) or entry.name in DROP_SITE or entry.name == "__pycache__":
            continue
        if entry.is_dir():
            shutil.copytree(entry, site_out / entry.name, ignore=_ignore)
        elif entry.suffix.lower() not in DROP_SUFFIXES:
            shutil.copy2(entry, site_out / entry.name)
    for rel in DROP_PATHS:
        target = site_out / rel
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()


def stage_app() -> None:
    app = STAGE / "app"
    for rel in APP_FILES:
        if (ROOT / rel).exists():
            (app / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, app / rel)
    for rel in APP_DIRS:
        shutil.copytree(ROOT / rel, app / rel, ignore=_ignore)
    (app / "dataset1").mkdir(parents=True, exist_ok=True)
    for name in DATASET1:  # the second copy of the KML (cd391c0a-...kml) and of the ward CSV are byte-identical duplicates
        shutil.copy2(ROOT / "dataset1" / name, app / "dataset1" / name)
    # Desktop runs stay offline and quiet.
    cfg = app / ".streamlit" / "config.toml"
    cfg.write_text(cfg.read_text(encoding="utf-8") + "\n[browser]\ngatherUsageStats = false\n\n[server]\nheadless = true\nfileWatcherType = \"none\"\n\n[client]\ntoolbarMode = \"minimal\"\n", encoding="utf-8")


def size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 2**20


def compress(build_id: str) -> Path:
    out_dir = DIST / "HydraQ-Desktop"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = out_dir / "payload.tar.xz"
    # Windows' bsdtar: multithreaded xz at the highest preset; the launcher unpacks with the same tool.
    subprocess.run([str(SYS_TAR), "-c", "-J", "--options", "xz:compression-level=9,xz:threads=0", "-f", str(payload), "-C", str(STAGE.parent), STAGE.name], check=True)
    (out_dir / "build_id.txt").write_text(build_id, encoding="ascii")
    return payload


def split_payload(payload: Path, part_mb: int = 15) -> None:
    """GitHub drops single pushes near 100 MB, so the payload ships as payload.tar.xz.001, .002, ...; HydraQ.exe rejoins them."""
    data = payload.read_bytes()
    size = part_mb * 2**20
    for i in range(0, len(data), size):
        payload.with_name(f"{payload.name}.{i // size + 1:03d}").write_bytes(data[i:i + size])
    payload.unlink()


def compile_launcher(out_dir: Path) -> None:
    src = Path(__file__).with_name("HydraQLauncher.cs")
    ico = Path(__file__).with_name("hydraq.ico")
    cmd = [str(CSC), "/nologo", "/optimize+", "/target:winexe", "/platform:x64", f"/out:{out_dir / 'HydraQ.exe'}",
           "/reference:System.Windows.Forms.dll", "/reference:System.Drawing.dll", str(src)]
    if ico.exists():
        cmd.insert(5, f"/win32icon:{ico}")
    subprocess.run(cmd, check=True)


def make_icon() -> None:
    """Small navy water-drop icon drawn with Pillow (already a dependency)."""
    from PIL import Image, ImageDraw
    ico = Path(__file__).with_name("hydraq.ico")
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([8, 8, 248, 248], radius=56, fill=(11, 43, 72, 255))
    d.polygon([(128, 40), (78, 130), (178, 130)], fill=(93, 178, 240, 255))
    d.ellipse([70, 92, 186, 208], fill=(93, 178, 240, 255))
    d.ellipse([96, 130, 126, 160], fill=(223, 243, 255, 255))
    img.save(ico, sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def main() -> None:
    if STAGE.parent.exists():
        shutil.rmtree(STAGE.parent)
    (STAGE / "runtime").mkdir(parents=True)
    stage_runtime()
    stage_app()
    digest = hashlib.sha256()
    for p in sorted((STAGE / "app").rglob("*")):
        if p.is_file():
            digest.update(p.read_bytes())
    build_id = f"{sys.version_info.major}{sys.version_info.minor}-{digest.hexdigest()[:12]}"
    (STAGE / "build_id.txt").write_text(build_id, encoding="ascii")
    print(f"staged runtime {size_mb(STAGE / 'runtime'):.0f} MB, app {size_mb(STAGE / 'app'):.0f} MB, build {build_id}")
    out_dir = DIST / "HydraQ-Desktop"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    payload = compress(build_id)
    make_icon()
    compile_launcher(out_dir)
    shutil.copy2(Path(__file__).with_name("README_DESKTOP.txt"), out_dir / "README.txt")
    split_payload(payload)
    total = sum(p.stat().st_size for p in out_dir.iterdir()) / 2**20
    print(f"desktop folder {total:.1f} MB -> {out_dir}: " + ", ".join(f"{p.name} {p.stat().st_size / 2**20:.1f} MB" for p in sorted(out_dir.iterdir())))


if __name__ == "__main__":
    main()
