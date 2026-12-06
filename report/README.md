# Final report

The report follows the official CSCE 4201 final-project template obtained from
the course: NeurIPS 2026 preprint style, **4–6 pages of main text**, excluding
references and the optional appendix. Do not alter the style file, margins,
fonts, font sizes or line spacing to force a page count. The course deadline is
December 7, 2026 at 11:59 p.m.

## Source and build

The report keeps the six required sections: Introduction, Background and Related
Work, Approach, Experiments and Results, Discussion, and Conclusion and Future
Work. It includes Team Contributions and an explicit approved-AI-assistance
disclosure. The abstract is within the course's 150–250-word range.

```bash
cd report
latexmk -pdf main.tex
# Or, with Tectonic:
tectonic main.tex
```

For Overleaf, upload this directory and choose `main.tex` as the main document.
The source requires `amsmath` for its equations. Bibliography entries are in
`references.bib`; figures are copied from recorded experiment outputs.

## Results and scope

The main report contains clean-model results, the paired official Midjourney
comparison (ResNet 71.8%, CLIP 64.4%), and a compact matched-subset robustness
table. The complete 13-condition robustness sweep and figure are in the optional
appendix. Crop percentages in that experiment mean retained **area**.

The original recorded benchmark results are distinct from any newly recreated
deployment checkpoint. Update the app paragraph only after actual checkpoint
and browser tests have passed; do not transfer original accuracy claims to new
weights without evaluating them. Video aggregation tests establish plumbing,
not video benchmark accuracy.

## Verified PDF

`final_report.pdf` was compiled from the course style and visually inspected on
every page: six pages of main text, one page of references, and one appendix
page. No unresolved citations or clipped figures were found. The three teammate
email placeholders remain at the user's request.

## Before submitting

- Replace the three author `[email here]` placeholders requested by the user.
  Shailesh's supplied address is already present; no other addresses were invented.
- Compile the final source and verify 4–6 main-text pages; references and appendix
  do not count. Recheck after author and final app-status edits.
- Render and inspect every PDF page for clipped tables, unreadable labels,
  unresolved citations and missing figures.
- Verify the 500-image holdout comparison uses the same images; the 6,000-image
  and JPEG-control runs are CLIP-only.
- Keep the truthful AI-assistance disclosure. The user reported instructor
  approval under the project exception; the team is responsible for final review.
- Upload the reviewed PDF and required presentation video to Canvas. The repo
  does not itself establish that a submission occurred.
