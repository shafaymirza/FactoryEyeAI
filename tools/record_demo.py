"""Screen-record the live app (Windows). Starts `factoryeye demo` on the given clips and records only
the app window with ffmpeg's gdigrab (no audio, no mouse cursor), from the moment the window opens
until the app exits. Nothing is cut or re-timed.

    python tools/record_demo.py --out release/factoryeye_demo_raw.mp4 VIDEO [VIDEO ...]
"""
import argparse
import ctypes
import os
import subprocess
import sys
import time

import imageio_ffmpeg

TITLE = "FactoryEye"


def find_window():
    return ctypes.windll.user32.FindWindowW(None, TITLE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--config", default="configs/lines.yaml")
    a = ap.parse_args()
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    app = subprocess.Popen([sys.executable, "-m", "factoryeye", "demo", "--config", a.config, *a.videos],
                           env={**os.environ, "PYTHONPATH": "src"})
    hwnd = 0
    for _ in range(600):
        hwnd = find_window()
        if hwnd:
            break
        time.sleep(0.05)
    if not hwnd:
        app.kill()
        sys.exit("app window did not appear")
    # keep the app window on top and in the middle of the screen so nothing else can cover it
    u = ctypes.windll.user32
    u.SetWindowPos(hwnd, -1, 200, 40, 0, 0, 0x0001)  # HWND_TOPMOST, SWP_NOSIZE
    rec = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                            "-f", "gdigrab", "-framerate", str(a.fps), "-draw_mouse", "0", "-i", f"title={TITLE}",
                            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "16", "-pix_fmt", "yuv420p",
                            a.out], stdin=subprocess.PIPE)
    app.wait()
    try:  # ffmpeg usually stops by itself when the window closes
        rec.stdin.write(b"q")
        rec.stdin.flush()
    except OSError:
        pass
    rec.wait(timeout=60)
    print("recorded", a.out)


if __name__ == "__main__":
    main()
