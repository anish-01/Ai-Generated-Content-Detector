# Final report

**Real or Generated? A Practical Detector for AI-Generated Images and Video on Social Media**
(CSCE 4201, Fall 2026, Group 10). The compiled report is [`final_report.pdf`](final_report.pdf).

It uses the NeurIPS 2026 preprint style (`neurips_2026.sty`) and has six sections: Introduction,
Background and Related Work, Approach, Experiments and Results, Discussion, and Conclusion and
Future Work, followed by Team Contributions, references and a short appendix with the full
robustness sweep.

## Build

```bash
cd report
latexmk -pdf main.tex     # or: tectonic main.tex
```

On Overleaf, upload this folder and set `main.tex` as the main document. Citations are in
`references.bib`, and the figures in `figures/` are copied from `results/`.

## Where the numbers come from

Every number in the report is computed from saved per-image predictions in `results/`:

| Report section | Source |
|---|---|
| In-distribution (Table 1) | `results/in_distribution_evaluation.csv` |
| Cross-generator, Midjourney (Table 2, Figure 1) | `results/cross_generator_evaluation.csv` |
| Robustness (Table 3, Figure 2, appendix) | `results/robustness_summary.csv`, `results/robustness_evaluation.csv` |
| Subgroups | `results/subgroup_accuracy.csv` |

The 6,000-image Midjourney and JPEG-control runs are CLIP-only. The 500-image holdout is the
paired comparison between the two models. Video aggregation in the app is tested for correctness,
not for detection accuracy on a video benchmark.
