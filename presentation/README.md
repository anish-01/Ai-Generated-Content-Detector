# Final presentation and recordings

Use `output/AI_Content_Detector_Course_Presentation_v3.pptx`. It fills the course's
required `Final_Presentation_Template.pptx` and keeps its 15-slide sequence,
dimensions, colors and layout. The earlier generic eight-slide Spaces draft is
superseded and is not the submission deck.

The complete 2,156-word script is in `../docs/presentation_narration.md` and in
each slide's editable speaker notes. `narration.json` is the source for the notes.
Rehearse at a natural pace and leave time for actual app interactions. The planned
chapter timing is 17:05; a practical target with pauses is 17–19 minutes.

## Course constraints

- Deadline: December 7, 2026, 11:59 p.m., as verified on Canvas by the main agent.
- Use the supplied final-presentation template.
- Final video must run 15–20 minutes.
- Accepted video formats: MP4 or MOV, maximum 500 MB. Keep below 500,000,000 bytes
  to avoid ambiguity about the platform's size units.
- Use the team's actual narration and camera footage. No synthetic voice or
  impersonated on-camera footage has been generated.
- Slide 13 discloses external code/models and OpenAI Codex assistance.

## Save recordings in the project directory

Put the real clips in `presentation/recordings/` inside the working repository.
Use these filenames, or update the assembly manifest to match your actual names:

| Order | Filename | Suggested speaker | Slides | Target |
|---|---|---|---|---|
| 1 | `01_anish_intro_data.mp4` | Anish | 1–5 | 4:45 |
| 2 | `06_esemfon_methods_results.mp4` | Esemfon | 6–9 | 5:10 |
| 3 | `10_shailesh_demo_ethics.mp4` | Shailesh | 10–13 | 6:00 |
| 4 | `14_mark_conclusion.mp4` | Mark | 14–15 | 1:10 |

This is the split the team agreed on:

- **Anish**, slides 1–5: introduction, motivation, related work, project objectives and dataset preparation.
- **Esemfon**, slides 6–9: model architecture, implementation, evaluation setup and results.
- **Shailesh**, slides 10–13: error analysis, app demo with image/video uploads, limitations, ethics, contributions and reproducibility.
- **Mark**, slides 14–15: conclusion, future work and references. Every speaker must review the
claims they present. The contribution table describes tracker work areas and
explicitly identifies the final AI-assisted integration; it does not assert
that every teammate independently wrote the final generated material.

Record at 1280×720 or better, with readable slides and clear microphone audio.
Keep camera placement outside the slide's content. Avoid visible passwords,
private browser tabs and notifications. Leave a short pause at the start and end
of each clip. MP4 with H.264 video and AAC audio is a portable choice.

## Demonstration sequence for slides 11–13

1. Start the app with the recreated trained ResNet checkpoint and confirm its
   readiness. Its identity and evaluation record differ from the original
   benchmark checkpoint. Do not imply their measured scores are identical.
2. Select a real image or a generated image and show the actual returned score.
   Explain that `probability` consistently means P(fake).
3. Submit an invalid file and show the validation message.
4. Upload a short video and demonstrate mean and top-k pooling. Explain that
   this validates an upload/scoring flow, not face-video detection accuracy.
5. Explain the limitations and false-positive risks, then show the AI assistance
   disclosure on slide 13. Shailesh still needs to record/present this part.

If the trained detector is not ready, show that state honestly. An explicit
placeholder demonstration must be identified before showing its fixed score.

## Verified demo asset

`../output/presentation/demo_walkthrough.mp4` is a 47-second captioned, silent
walkthrough made from actual browser captures of the final checkpoint. It shows
image preview/results, a generated-image miss, invalid-file feedback, and both
video pooling methods. Add actual narration when incorporating it into the team
presentation. This clip is not the required 15–20-minute on-camera video.

## Assembly and verification

The app agent supplies `scripts/assemble_presentation.py` and the recording
manifest. Follow `docs/submission_tools.md` for assembly and media validation.
The final output must include all five segments in order, audible speech and
readable slides. Play the full result and check duration, size and audio/video
synchronization before submitting. A valid media file cannot establish that
each required person appeared on camera; inspect that manually.

## Evidence and editable sources

- Slides 8, 9 and 13 use native editable tables.
- Slide 10 uses actual saved ResNet holdout examples. Its two probabilities come
  from the original benchmark, not the recreated deployment checkpoint.
- Accuracy comparisons use the same 500-image holdout. The 6,000-image CLIP-only
  result is described separately in the narration.
- The robustness experiment uses `CenterCropArea` in
  `scripts/evaluate_robustness.py`; its percentages denote retained area.
- Dataset illustrations come from the recovered CIFAKE/GenImage data. Their
  source paths and labels are in `assets/sources.json`.
- Full citations are in slide notes and `report/references.bib`.

`build_presentation.mjs` imports a fresh copy of the course template each time.
It requires the Codex bundled Artifact Tool and presentation-skill runtime paths,
not extra app dependencies. Set `RUNTIME_NODE_MODULES`,
`PRESENTATIONS_SKILL_DIR` and `RUNTIME_PYTHON` from the workspace dependency
locator, then run the builder with the bundled Node executable. Use
`FINAL_PRESENTATION_NAME` for a new revision filename because validation does
not overwrite an existing final output.

The source template and every completed slide were rendered and inspected.
Package, layout, font, saved-notes and first-party import checks passed. These
checks do not claim native PowerPoint execution. The final human recording and
Canvas upload remain separate actions.
