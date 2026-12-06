"""Assemble actual team recordings and verify the presentation's media limits.

No footage is generated or assumed to exist. Missing clips and missing audio
are errors. FFmpeg must already be installed or explicitly supplied.
"""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def find_ffmpeg(configured=None):
    candidate = configured or os.getenv("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if candidate:
        path = Path(candidate).expanduser()
        if not path.is_file() or not os.access(path, os.X_OK):
            raise ValueError(f"FFmpeg executable is not usable: {path}")
        return str(path)
    # Reuse an existing imageio-ffmpeg binary from the user's package cache.
    # This reads installed/cache software only and downloads nothing.
    cached = sorted((Path.home() / ".cache" / "uv" / "archive-v0").glob(
        "*/imageio_ffmpeg/binaries/ffmpeg*"
    ))
    for path in cached:
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    raise ValueError("FFmpeg is unavailable. Supply --ffmpeg /path/to/ffmpeg or set FFMPEG_BINARY; no installation was attempted.")


def run(command):
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        raise ValueError(f"Media command failed (exit {result.returncode}):\n{result.stderr[-4000:]}")
    return result


def probe(path, ffmpeg, ffprobe=None):
    inspector = ffprobe or shutil.which("ffprobe")
    if inspector:
        result = run([inspector, "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)])
        metadata = json.loads(result.stdout)
        streams = metadata.get("streams", [])
        duration = float(metadata.get("format", {}).get("duration", 0))
        video = any(stream.get("codec_type") == "video" for stream in streams)
        audio_streams = sum(stream.get("codec_type") == "audio" for stream in streams)
        dimensions = next(((stream.get("width"), stream.get("height")) for stream in streams
                           if stream.get("codec_type") == "video"), (None, None))
    else:
        # FFmpeg itself can inspect media when a separate ffprobe is absent.
        env = dict(os.environ, LC_ALL="C")
        result = subprocess.run([ffmpeg, "-hide_banner", "-i", str(path)],
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
        text = result.stderr
        match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
        if not match:
            raise ValueError(f"Cannot read media duration for {path.name}. Check that the recording is a complete video file.")
        hours, minutes, seconds = map(float, match.groups())
        duration = hours * 3600 + minutes * 60 + seconds
        video = bool(re.search(r"Stream .*Video:", text))
        audio_streams = len(re.findall(r"Stream .*Audio:", text))
        resolution = re.search(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b", text)
        dimensions = tuple(map(int, resolution.groups())) if resolution else (None, None)
    if not video or not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"{path.name} has no valid video stream or duration")
    return {"file": path.name, "duration_seconds": duration, "has_audio": bool(audio_streams),
            "audio_streams": audio_streams, "width": dimensions[0], "height": dimensions[1],
            "size_bytes": path.stat().st_size}


def read_manifest(path):
    data = json.loads(Path(path).read_text())
    segments = data.get("segments", [])
    if not segments or any(not isinstance(item, dict) or not item.get("file") for item in segments):
        raise ValueError("Recording manifest needs a nonempty segments list, each with a file")
    directory = Path(path).resolve().parent / data.get("recording_directory", "recordings")
    paths = [directory / item["file"] for item in segments]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        names = "\n".join(f"  - {path}" for path in missing)
        raise ValueError("Record or supply these clips before assembly:\n" + names +
                         "\nEdit the manifest if your actual filenames differ. No footage was fabricated.")
    if len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("The recording manifest contains a duplicate clip")
    return data, paths


def limits(data, minimum=None, maximum=None, size=None):
    rubric = data.get("rubric", {})
    minimum = float(minimum if minimum is not None else rubric.get("minimum_seconds", 900))
    maximum = float(maximum if maximum is not None else rubric.get("maximum_seconds", 1200))
    size = int(size if size is not None else rubric.get("maximum_bytes", 500_000_000))
    if not (math.isfinite(minimum) and math.isfinite(maximum) and 0 <= minimum <= maximum and maximum > 0 and size > 0):
        raise ValueError("Media limits must have 0 <= minimum <= maximum and a positive byte limit")
    return minimum, maximum, size


def verify_duration(duration, minimum, maximum, description):
    if not minimum <= duration <= maximum:
        raise ValueError(f"{description} is {duration / 60:.2f} minutes. Required range: "
                         f"{minimum / 60:.2f}-{maximum / 60:.2f} minutes. Adjust the recordings before submission.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "presentation" / "recording_manifest.json")
    parser.add_argument("--output", type=Path, default=ROOT / "output" / "presentation" / "final_presentation.mp4")
    parser.add_argument("--ffmpeg")
    parser.add_argument("--ffprobe")
    parser.add_argument("--minimum-seconds", type=float)
    parser.add_argument("--maximum-seconds", type=float)
    parser.add_argument("--maximum-bytes", type=int)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        data, paths = read_manifest(args.manifest)
        if args.output.suffix.lower() != ".mp4":
            raise ValueError("Use an .mp4 output filename for the encoded presentation")
        if args.output.resolve() in {path.resolve() for path in paths}:
            raise ValueError("Output must differ from every source recording; raw team recordings are preserved")
        minimum, maximum, max_bytes = limits(data, args.minimum_seconds, args.maximum_seconds, args.maximum_bytes)
        ffmpeg = find_ffmpeg(args.ffmpeg)
        clips = [probe(path, ffmpeg, args.ffprobe) for path in paths]
        silent = [clip["file"] for clip in clips if not clip["has_audio"]]
        if silent:
            raise ValueError("These clips have no narration/audio track: " + ", ".join(silent) +
                             ". Supply the actual narrated recordings. Silent footage is not substituted.")
        duration = sum(clip["duration_seconds"] for clip in clips)
        verify_duration(duration, minimum, maximum, "Combined source recordings")
        if args.check_only:
            print(json.dumps({"inputs_ready": True, "duration_seconds": duration, "clips": clips,
                              "note": "No output encoded. Camera presence and narration content still require human review."}, indent=2))
            return 0
        args.output.parent.mkdir(parents=True, exist_ok=True)
        audio_bitrate = 128_000
        video_bitrate = int(max_bytes * .94 * 8 / duration) - audio_bitrate - 10_000
        if video_bitrate < 200_000:
            raise ValueError("The size limit leaves too little bitrate for readable slides. Raise the limit only if the rubric allows it.")
        with tempfile.TemporaryDirectory(prefix="presentation-assembly-", dir=args.output.parent) as directory:
            temporary = Path(directory)
            normalized = []
            for index, path in enumerate(paths, 1):
                destination = temporary / f"clip-{index:02d}.mp4"
                print(f"Normalizing clip {index}/{len(paths)}: {path.name}", flush=True)
                count = clips[index - 1]["audio_streams"]
                if count == 1:
                    audio_args = ["-map", "0:a:0", "-af", "aresample=48000:async=1:first_pts=0"]
                else:
                    inputs = "".join(f"[0:a:{track}]" for track in range(count))
                    audio_args = ["-filter_complex", inputs + f"amix=inputs={count}:duration=longest:normalize=1,aresample=48000:async=1:first_pts=0[audio]",
                                  "-map", "[audio]"]
                run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(path),
                     "-map", "0:v:0", *audio_args, "-vf",
                     "scale=1280:720:force_original_aspect_ratio=decrease:force_divisible_by=2,pad=1280:720:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30",
                     "-c:v", "libx264", "-preset", "medium", "-pix_fmt", "yuv420p",
                     "-b:v", str(video_bitrate), "-maxrate", str(video_bitrate), "-bufsize", str(video_bitrate * 2),
                     "-c:a", "aac", "-b:a", "128k", "-ac", "2",
                     "-movflags", "+faststart", str(destination)])
                normalized.append(destination)
            listing = temporary / "concat.txt"
            listing.write_text("".join("file '" + str(path).replace("'", "'\\''") + "'\n" for path in normalized))
            candidate = temporary / "final.mp4"
            run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                 "-i", str(listing), "-c", "copy", "-movflags", "+faststart", str(candidate)])
            final = probe(candidate, ffmpeg, args.ffprobe)
            verify_duration(final["duration_seconds"], minimum, maximum, "Encoded presentation")
            if final["size_bytes"] > max_bytes:
                raise ValueError(f"Encoded video is {final['size_bytes']} bytes, above the {max_bytes}-byte limit. "
                                 "Re-encode at a lower bitrate; the existing output was not replaced.")
            if not final["has_audio"]:
                raise ValueError("Encoded presentation lost its audio track")
            if (final["width"], final["height"]) != (1280, 720):
                raise ValueError("Encoded presentation does not have the expected 1280x720 dimensions")
            os.replace(candidate, args.output)
        evidence = {
            "passed_media_checks": True, "output": args.output.name,
            "duration_seconds": final["duration_seconds"], "size_bytes": final["size_bytes"],
            "minimum_seconds": minimum, "maximum_seconds": maximum, "maximum_bytes": max_bytes,
            "clips_in_order": clips, "video_dimensions": "1280x720, letterboxed without stretching",
            "human_review": "Required: verify team members, camera presence, audible narration, slide order and content.",
        }
        args.output.with_suffix(".verification.json").write_text(json.dumps(evidence, indent=2) + "\n")
        print(json.dumps(evidence, indent=2))
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as error:
        print(f"Presentation assembly blocked: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
