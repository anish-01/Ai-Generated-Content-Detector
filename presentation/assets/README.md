# Illustration provenance

The files in this directory are selected dataset examples used as evidence in
the course presentation, not new images generated for the slides.

`sources.json` records the original dataset paths and real/generated labels for
the motivation and data examples. CIFAKE is described by Bird and Lotfi (2024).
GenImage is described by Zhu et al. (2023). The project bibliography contains
the complete citations.

`benchmark_success.png` is the GenImage Midjourney generated image
`data/genimage/midjourney/fake/0_midjourney_100.png`. The recorded ResNet holdout
prediction has P(fake) = 0.857422531 and predicts the generated class.

`benchmark_failure.png` is the generated image
`data/genimage/midjourney/fake/0_midjourney_169.png`. The recorded ResNet holdout
prediction has P(fake) = 0.0589774624 and incorrectly predicts the real class.

Both are selected illustrations from
`results/cross_generator_predictions/resnet50_holdout.csv.gz`, which has 500
examples. They do not by themselves estimate accuracy. These probabilities
belong to the original benchmark checkpoint, not a subsequently recreated model.

If `app-demo.png` is added, it must be an actual verified application screenshot.
The builder will place it in slide 11's existing demonstration frame. Its
active model mode should be visible, and placeholder results must remain labeled.
