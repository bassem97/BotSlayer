"""Crop landscape videos down to the game screen, for channels that show the game in a strip beside a facecam and
overlays (Mohamed Light: the iPad game on the left, camera, links and deck panel on the right).

    python -m recording.crop_game "data/youtube/Mohamed_Light*.mp4" --box 0.037,0,0.457,0.989
    python -m recording.crop_game video.mp4 --box <arena> --box <card panel>   # panel moved beside the facecam

The cropped video replaces the original in its folder, so split_matches treats it like any portrait recording; the
original moves to --keep for you to delete. Portrait videos are skipped, so a re-run only does what is left, and a run
stopped mid-video picks that video up again from --keep. Output: H.264 (GPU encoder when there is one), 30 fps like the
other recordings, a keyframe every 2 s so match cuts land close to the match.
"""
import argparse
import glob
import shutil
import subprocess
from pathlib import Path

from tqdm import tqdm


def size(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True).stdout
    w, h = out.split(",")[:2]
    return int(w), int(h)


def even(v):
    return round(v / 2) * 2  # H.264 needs even sizes


def pieces(boxes, w, h):
    """ffmpeg filter graph: crop each frame-normalized box and stack them top to bottom at the first one's width."""
    width = even((boxes[0][2] - boxes[0][0]) * w)
    chains = [f"crop={even((x2 - x1) * w)}:{even((y2 - y1) * h)}:{round(x1 * w)}:{round(y1 * h)}"
              + (f",scale={width}:-2" if i else "") for i, (x1, y1, x2, y2) in enumerate(boxes)]
    if len(chains) == 1:
        return f"[0:v]{chains[0]},fps=30[out]"
    n = len(chains)
    return (f"[0:v]split={n}" + "".join(f"[s{i}]" for i in range(n)) + ";"
            + ";".join(f"[s{i}]{c}[p{i}]" for i, c in enumerate(chains)) + ";"
            + "".join(f"[p{i}]" for i in range(n)) + f"vstack=inputs={n},fps=30[out]")


def crop_video(video, boxes, keep):
    """Cut `video` in place down to the game: one frame-normalized box [x1, y1, x2, y2] per piece of the game screen,
    stacked top to bottom (a card panel a channel moved beside its facecam goes back under the arena). The original
    goes to `keep`. False if there was nothing to do (already portrait)."""
    video, keep = Path(video), Path(keep)
    original = keep / video.name
    if video.exists():
        w, h = size(video)
        if w <= h:
            return False
        if not original.exists():
            keep.mkdir(parents=True, exist_ok=True)
            shutil.move(video, original)
    graph = pieces(boxes, *size(original))
    tmp = video.with_suffix(".part.mp4")
    # ponytail: one video at a time; run two terminals on halves of the list if the GPU has room.
    for codec in (["h264_nvenc", "-preset", "p5", "-cq", "23"], ["libx264", "-preset", "veryfast", "-crf", "23"]):
        run = subprocess.run(["ffmpeg", "-v", "error", "-y", "-hwaccel", "auto", "-i", str(original),
                              "-filter_complex", graph, "-map", "[out]", "-an", "-c:v", *codec, "-g", "60",
                              "-movflags", "+faststart", str(tmp)], capture_output=True, text=True)
        if run.returncode == 0:
            tmp.replace(video)
            return True
    raise RuntimeError(f"{video.name}: {run.stderr[-400:]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", help="video files (globs are expanded)")
    ap.add_argument("--box", required=True, action="append",
                    help="x1,y1,x2,y2 of the game screen, frame-normalized. Repeat it for a screen cut in pieces "
                         "(arena first, then the card panel): the pieces are stacked top to bottom")
    ap.add_argument("--keep", default="data/youtube_uncropped", help="where the originals go")
    args = ap.parse_args()
    boxes = [tuple(float(v) for v in b.split(",")) for b in args.box]
    videos = sorted({v for p in args.videos for v in (glob.glob(p) or [p]) if not v.endswith(".part.mp4")})
    done = sum(crop_video(v, boxes, args.keep) for v in tqdm(videos, desc="crop"))
    print(f"{done} cropped, {len(videos) - done} already portrait; originals in {args.keep}/")


if __name__ == "__main__":
    main()
