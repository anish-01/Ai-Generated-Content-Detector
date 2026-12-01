# Final report (#24)

NeurIPS 2026 format (official `neurips_2026.sty`, `[preprint]` option so our names show and there are no line numbers; the footer is swapped for the course name).

## Building it

No LaTeX needed locally. Easiest is Overleaf:

1. Zip this `report/` folder (or download the repo zip and grab `report/`).
2. Overleaf → New Project → Upload Project → pick the zip.
3. Make sure the main document is `main.tex` (Menu → Main document). Compiler: pdfLaTeX.

Or locally with any TeX install: `latexmk -pdf main.tex`.

## What's left (red TODO boxes in the PDF)

Everything from our eval results is already in, with the real numbers (#13, #14, #15, #16, #22). These sections still need their owner:

| section | who | issue |
|---|---|---|
| ResNet-50 row in the cross-generator table + one paragraph | Esemfon / Anish | #15 (needs `resnet50_best.pth`) |
| Model comparison discussion (~half a page) | Mark | #17 |
| Video data sentence (or say video wasn't evaluated) | Mark | #5 / #6 / #18 |

Each red box says what goes there. Delete the box once it's filled in. **The submitted PDF should have no red text.**

Shailesh's demo application and ethics sections are filled in. The demo text
distinguishes implementation from validation: real checkpoints are still needed,
and video aggregation is experimental pending Mark's comparison. Update those
statements only after the checks in `docs/demo_app.md` pass. The final PDF still
needs compilation and a page-count review after all contributors finish.

When the ResNet holdout result lands, rerun `python scripts/evaluate_cross_generator.py --models resnet50` and copy the new `results/cross_generator_accuracy.png` into `report/figures/`.

## Before submitting (#23)

- [ ] no red TODO boxes left (search the PDF for "TODO")
- [ ] main text (everything before References) is **9 pages or fewer**. References don't count.
- [ ] every table/figure is referenced in the text and readable when printed
- [ ] numbers match `results/*.csv` (all of them come from there right now)
- [ ] margins untouched (don't change `\textwidth`, font sizes or spacing; that's what the NeurIPS style checks)
- [ ] references compile with no `??` (run BibTeX: Overleaf does this automatically)

## Files

- `main.tex`: the paper
- `references.bib`: all citations (the proposal's 7 + ResNet, ImageNet, CIFAR-10, Stable Diffusion, BigGAN, OpenCLIP)
- `neurips_2026.sty`: official style file from neurips.cc, unmodified
- `figures/`: copies of `results/cross_generator_accuracy.png` and `results/robustness_comparison.png`
