# Project handoff — December 6, 2026

The app runs with the recreated ResNet-50 checkpoint at
`checkpoints/resnet50_best.pth`. Start from the project root:

```bash
source .venv/bin/activate
python -m uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000. `/health` must report `ready: true`,
`is_placeholder: false`, and checkpoint SHA256
`a6d7345892a29ca6da813cb99e2662c5d6cce33943f7443dc7c7f104ed9086f5`.
Weights are supplied locally and in the handoff archive; they are excluded from Git.

## Delivered work

- Validated image and short-video uploads, previews, errors, actual model scores,
  mean/top-k frame aggregation, and limitations in the web interface.
- Recovered all 121,500 split images with matching committed hashes, preserved
  split boundaries, and trained three ResNet epochs. Epoch 3 was selected using
  validation loss (validation accuracy 98.2647%).
- Recreated checkpoint test accuracy: 98.0053% on 18,148 images; ROC-AUC 0.998124.
  Official unseen Midjourney holdout: 66.8% on 500 images; ROC-AUC 0.774304,
  real accuracy 89.6%, fake recall 44.0%, accuracy drop 31.21 percentage points.
- Historical report benchmarks remain 98.15%/71.8% for the original ResNet and
  95.34%/64.4% for CLIP on clean/shared holdout sets. Their original checkpoints
  were unavailable; these are saved benchmark outputs, not claims about the
  recreated deployment weights. CLIP's original checkpoint remains unavailable.
- `results/app_e2e.json` confirms repository HTTP image/video scores match direct
  inference with the final checkpoint. `results/browser_validation.json` records
  the actual browser checks. Synthetic video fixtures verify software behavior,
  not video detection accuracy; no FF++ accuracy has been measured.
- `report/final_report.pdf`: six main-text pages, one reference page, one appendix;
  official course style retained and every page visually checked.
- `presentation/output/AI_Content_Detector_Course_Presentation_v3.pptx`: editable
  course-template deck with 15 slides, notes, citations, and actual app screenshot.
- `docs/presentation_narration.md` and `presentation/recording_manifest.json`:
  full narration and five planned recording segments totaling 17:05.
- `output/presentation/demo_walkthrough.mp4`: 47-second silent captioned browser
  screenshot walkthrough; includes the generated-image miss rather than hiding it.
- Assembly, media checks, and SHA256 submission-archive scripts are documented in
  `docs/submission_tools.md`.

## Remaining human inputs and submission

Put the team's real narration/camera clips in `presentation/recordings/` using
its manifest filenames. None were present when this handoff was prepared.
Then run the assembly/check commands in `docs/submission_tools.md`, watch the
complete result, and verify all required camera appearances. The final must be
15–20 minutes, MP4/MOV, and below 500,000,000 bytes.

The report uses Shailesh's supplied UNT email and the other three requested
`[email here]` contact placeholders. Replace those before the final course upload.
The instructor-approved AI-assistance exception was reported by the user and is
disclosed in the report and slides.

Canvas deadline: December 7, 2026 at 11:59 p.m. America/Chicago.
Report assignment: https://unt.instructure.com/courses/149735/assignments/3278791
Video assignment: https://unt.instructure.com/courses/149735/assignments/3278790

Neither file has been submitted to Canvas by this work. Issues requiring actual
on-camera presentation, the full video, and upload receipts remain incomplete.
