# Submission media and package tools

These tools prepare supplied files. They do not create missing team footage,
simulate an on-camera appearance, or upload anything to Canvas.

## Record the team presentation

Use the order in `presentation/recording_manifest.json`. Put actual recordings
under `presentation/recordings/`:

| Recording | Slides | Target |
|---|---|---|
| `01_anish_intro_data.mp4` | 1–5 | 4:45 |
| `06_esemfon_methods_results.mp4` | 6–9 | 5:10 |
| `10_mark_error_analysis.mp4` | 10 | 1:30 |
| `11_shailesh_demo_ethics.mp4` | 11–13 | 4:30, including the live demo |
| `14_mark_conclusion.mp4` | 14–15 | 1:10 |

The total target is **17:05**. Edit the manifest if the actual filenames use MOV
or another name. The required final duration is **15–20 minutes**, and the final
MP4/MOV must be **500,000,000 bytes or less**. Review human narration and camera
presence yourself; software can only verify media properties.

First check the recordings:

```bash
python scripts/assemble_presentation.py --check-only
```

Then assemble:

```bash
python scripts/assemble_presentation.py \
  --output output/presentation/final_presentation.mp4
```

FFmpeg must already exist. The script uses `--ffmpeg /path/to/ffmpeg`,
`FFMPEG_BINARY`, the system PATH, or an existing imageio-ffmpeg package-cache
binary. It installs nothing. A separate ffprobe is optional; FFmpeg can inspect
the files itself. Use `--ffprobe /path/to/ffprobe` if desired.

The script reports every missing clip, rejects silent recordings and checks
the combined source duration before encoding. It normalizes video to 1280×720
with letterboxing, preserving the original aspect ratio. It retains audio as
stereo AAC and mixes multiple source audio tracks if a recorder saved them
separately. It encodes H.264 MP4 with a bitrate budget below the size limit,
then verifies the final duration, audio, dimensions and actual byte size.
Only a passing candidate replaces the requested output. The accompanying
`.verification.json` records these checks and the clip order.

The duration/size override flags are for testing or a changed rubric. Do not
override the actual course requirements to make a noncompliant recording pass.

## Captioned screenshot demo asset

If recording a continuous walkthrough is inconvenient, capture actual browser
screenshots and write a small JSON manifest beside them:

```json
{
  "mode": "real_model",
  "evidence_file": "../../results/app_e2e.json",
  "frames": [
    {"image": "01-ready.png", "caption": "The trained detector reports ready.", "seconds": 4},
    {"image": "02-image-result.png", "caption": "An image upload returns its model estimate and limitations.", "seconds": 7},
    {"image": "03-video-result.png", "caption": "The short video shows an experimental aggregate frame score.", "seconds": 7}
  ]
}
```

Then run:

```bash
python scripts/render_demo_video.py --manifest presentation/demo_captures/manifest.json \
  --output output/presentation/demo_walkthrough.mp4
```

This uses the existing OpenCV dependency, preserves screenshot proportions and
adds readable captions. It produces a **silent demo asset**, not the complete
presentation. Add actual narration while integrating it into Shailesh's section.
Real-model mode requires passing E2E evidence and records its checkpoint digest.
If the screenshots show the fixed placeholder instead, set `"mode": "demo"`;
the video will display an explicit placeholder banner. Do not relabel demo
screenshots as real predictions. Review screenshot contents and captions before
recording the final presentation.

## Build the handoff/submission archive

Supply the actual reviewed artifacts, including the exact checkpoint verified
by the app's real-model E2E run:

```bash
python scripts/build_submission.py \
  --report /path/to/final_report.pdf \
  --slides /path/to/final_presentation.pptx \
  --checkpoint checkpoints/resnet50_best.pth \
  --video output/presentation/final_presentation.mp4 \
  --app-evidence results/app_e2e.json \
  --output output/submission/project_submission.zip
```

The archive contains explicit final artifacts, app/model/evaluation source,
report and presentation sources, split manifests, compact result summaries and
charts, the locked dependency list and the course's original presentation
template needed to rebuild the slides. It excludes presentation build/preview
intermediates, datasets, feature/model caches, `.git`, virtual environments,
per-image prediction dumps and private raw recordings. Raw recordings are only
included when `--include-recordings` is deliberately supplied.

The default is a compact handoff, not a complete benchmark-reproduction archive.
Use `--include-benchmark-predictions` to retain the original per-image/frame
CSV/GZ predictions as well. Datasets remain excluded even with this flag. Restore
the documented training/evaluation data before running the entire benchmark
test suite, since some data-integrity tests require the real image files.

`SUBMISSION_STATUS.json` lists missing components, and `FILE_MANIFEST.json`
records the size and SHA256 of each packaged file. App evidence must confirm a
passing real-model run and match the checkpoint digest. The final video is
checked for the 15–20-minute, audio and 500 MB limits. Without all components,
the default action writes a `.components.json` report and refuses to create a
submission archive. `--allow-incomplete` creates a clearly marked partial handoff
for the team; it does not make that archive submission-ready.

Large checkpoints, videos and generated archives should be handed off as local
artifacts or through the team's approved file-sharing route, not committed to
Git history. Before Canvas upload, review the complete PDF, listen to the entire
presentation and confirm the course's required filenames and upload receipt.
