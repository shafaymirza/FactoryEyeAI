"""Make the README preview GIF and a 720p copy of the screen recording.

    python tools/make_media.py release/factoryeye_demo.mp4 --gif-start 2 --gif-len 10
"""
import argparse
import os
import subprocess

import imageio_ffmpeg


def ff(*args):
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--gif", default="assets/demo.gif")
    ap.add_argument("--gif-start", type=float, default=0)
    ap.add_argument("--gif-len", type=float, default=10)
    ap.add_argument("--gif-width", type=int, default=960)
    ap.add_argument("--p720", default=None)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.gif), exist_ok=True)
    pal = a.gif + ".palette.png"
    clip = ["-ss", str(a.gif_start), "-t", str(a.gif_len), "-i", a.video]
    filt = f"fps=12,scale={a.gif_width}:-1:flags=lanczos"
    ff(*clip, "-vf", f"{filt},palettegen=stats_mode=diff", pal)
    ff(*clip, "-i", pal, "-lavfi", f"{filt}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4", a.gif)
    os.remove(pal)
    out = a.p720 or os.path.splitext(a.video)[0] + "_720p.mp4"
    ff("-i", a.video, "-vf", "scale=1280:-2", "-c:v", "libx264", "-crf", "20", "-preset", "slow",
       "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", out)
    print(a.gif, os.path.getsize(a.gif) // 1024, "KB;", out, os.path.getsize(out) // 1024, "KB")


if __name__ == "__main__":
    main()
