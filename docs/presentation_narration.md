# Final presentation narration

Use the required 15-slide course-template deck in `presentation/output/`.
This script has 2,156 words. Planned chapter timing is 17:05; rehearse for 17–19 minutes with the live demonstration. The final video must be 15–20 minutes and no larger than 500 MB. Deadline: December 7, 2026, 11:59 p.m.

Human speakers must review and record their own parts. No synthetic narration or on-camera impersonation has been produced. Save actual clips in `presentation/recordings/`; see `presentation/README.md` for filenames and assembly instructions.

The benchmark results below refer to the original saved evaluation outputs. The recreated deployment checkpoint has its own identity and verification record. Do not present a newly trained checkpoint as the original benchmark model.

| Section | Suggested speaker | Slides | Target |
|---|---|---|---|
| Introduction, motivation, related work, objectives and data | Anish | 1–5 | 4:45 |
| Model architecture, implementation, evaluation setup and results | Esemfon | 6–9 | 5:10 |
| Error analysis, app demo (image/video uploads), limitations, ethics, contributions and reproducibility | Shailesh | 10–13 | 6:00 |
| Conclusion, future work and references | Mark | 14–15 | 1:10 |

## Slide 1: Project introduction

Suggested speaker: Anish. Planned chapter: 0:00–0:30.

Our project asks whether a detector can distinguish real images from AI-generated images, and how much that ability changes when the images come from a new generator or pass through social-media processing. We compare a fine-tuned ResNet-50 with a classifier built on frozen CLIP features. We also built an upload application and examined the risks of treating a detector score as evidence about a creator.

## Slide 2: Problem and motivation

Suggested speaker: Anish. Planned chapter: 0:30–1:30.

The problem is useful to frame from the perspective of someone encountering an unfamiliar image online. The image may look plausible, and its metadata may be missing. A viewer, moderator, or researcher would like another signal about how it was produced. Pixel-based detection can provide that signal without requiring the original generation file. However, an incorrect accusation can also harm a real creator. The two example images illustrate why a confident visual impression is not enough: one comes from the real class and the other from the generated class of our held-out dataset. Their dataset labels establish the source for this experiment. Our goal is to measure a detector's behavior rather than assume that realistic appearance or a high numerical score settles authenticity.

## Slide 3: Background and related work

Suggested speaker: Anish. Planned chapter: 1:30–2:30.

Earlier work showed that a convolutional neural network trained to distinguish real images from one generator can sometimes transfer to other generators. Later studies also found important limitations, particularly with newer diffusion models and image processing. A different approach freezes an image encoder such as CLIP and fits a small classifier to its embeddings. The intended benefit is to reuse broad visual features instead of changing the entire network for one detection task. These are different learning strategies, and neither should be assumed to generalize automatically. Our contribution is a controlled comparison using shared train, validation, and test boundaries. We examine clean in-distribution accuracy, an unseen Midjourney holdout, and common distortions. This lets us ask where each method succeeds and where the evidence remains weak.

## Slide 4: Project objective and scope

Suggested speaker: Anish. Planned chapter: 2:30–3:15.

The objective is to compare detection accuracy and robustness, then expose the resulting score through a working application with clear limits. For an image, the input is a file and the output is the model's estimated probability of the generated class. Success is a fair comparison on the same evaluation examples, not a claim of perfect detection. Accuracy and ROC-AUC measure different aspects: accuracy depends on our fixed decision threshold, while ROC-AUC measures ranking across thresholds. We also support short-video uploads by aggregating frame scores. That is an integration feature. It does not establish accuracy on a video benchmark, because the planned face-video evaluation was not completed.

## Slide 5: Data and split design

Suggested speaker: Anish. Planned chapter: 3:15–4:45.

Our training sources are CIFAKE and a subset of GenImage. CIFAKE contributes one hundred twenty thousand images, evenly divided between real CIFAR-10 images and generated counterparts. The smaller GenImage subset includes Stable Diffusion one point four, BigGAN, and Midjourney. The eligible training sources are pooled and split into eighty-four thousand seven hundred training images, eighteen thousand one hundred fifty-two validation images, and eighteen thousand one hundred forty-eight in-distribution test images. Midjourney is excluded from training and forms a separate five hundred-image holdout. The real and generated labels are balanced in each split. We group byte-identical files and reused ImageNet source photographs so they stay in one partition. This matters because repeated real photographs can appear under multiple GenImage generators. Otherwise, train-test overlap could make the result look stronger than it is. An important limitation is source imbalance: ninety-nine point two percent of the in-distribution test set comes from CIFAKE, whose images are only thirty-two by thirty-two pixels. Overall accuracy therefore mostly describes that source, not every image people upload online. During recovery of the missing local data, we checked each file against the hashes already stored in those manifests. Exact matches let us restore the existing partition instead of generating a new split that would make the earlier measurements harder to compare. Those integrity checks establish file identity; they do not establish that every source label is free of noise.

## Slide 6: AI approach and system design

Suggested speaker: Esemfon. Planned chapter: 4:45–5:55.

The workflow begins by decoding and validating the file. The image then passes through deterministic preprocessing: resize the short side, center crop to two hundred twenty-four pixels, and normalize using the selected model's statistics. ResNet is fine-tuned end to end. The CLIP image encoder stays frozen, and a logistic regression supplies the trained detection head. Both produce two logits. A softmax turns these into class scores, and the application consistently reports the probability for the fake class. For video, we decode sampled frames, score each frame through the same image pipeline, and combine those probabilities with mean or top-k pooling. Reusing the same preprocessing and score convention is important. A working interface could still give inconsistent results if it quietly used a different normalization, label order, or transform from the evaluation scripts.

## Slide 7: Implementation

Suggested speaker: Esemfon. Planned chapter: 5:55–7:05.

The implementation uses Python and PyTorch for the models, torchvision and OpenCLIP for the encoders, Pillow and OpenCV for decoding, and FastAPI for the backend. The browser uses ordinary HTML, CSS, and JavaScript to submit a multipart upload and display a result without reloading the page. In the original ResNet experiment, training used three epochs, a batch size of thirty-two, AdamW, and a learning rate of one times ten to the minus four. The best epoch was chosen by validation loss. The CLIP experiment selected regularization using validation log-loss. One concrete integration challenge was that trained checkpoints are not stored in Git. We therefore make model availability explicit and keep placeholder mode opt-in. A missing checkpoint must not produce an invented prediction. Blocking decoding and inference also run outside the event loop so an expensive upload does not directly occupy the asynchronous request coordinator.

## Slide 8: Evaluation design

Suggested speaker: Esemfon. Planned chapter: 7:05–8:25.

The comparison has three evaluation conditions. First, both models see the same eighteen thousand one hundred forty-eight in-distribution test images. Second, both see the official five hundred-image Midjourney holdout, which contains two hundred fifty real and two hundred fifty generated images. A separate CLIP-only run uses all six thousand downloaded Midjourney images; we keep that cohort distinct. Third, the robustness comparison uses the same class-balanced two thousand-image subset for both models. We apply one distortion at a time before the standard preprocessing. Accuracy uses a fixed zero point five threshold, and ROC-AUC uses continuous fake-class scores. The scripts also retain predictions and image-list fingerprints, so the reported metrics can be independently recomputed. Hyperparameters are selected using validation data. We do not use the holdout labels to choose the deployed threshold. These experiments are single recorded runs, and they do not establish variability across multiple retraining seeds. We distinguish a percentage-point drop from a relative percentage change. We also distinguish a comparison on matched images from a larger, separate cohort. Those definitions prevent a favorable-looking headline from hiding a change in the population or denominator being evaluated.

## Slide 9: Main results

Suggested speaker: Esemfon. Planned chapter: 8:25–9:55.

ResNet performs better on the clean test distribution. Its accuracy is ninety-eight point one five percent, compared with ninety-five point three four percent for CLIP. Their ROC-AUC values are approximately zero point nine nine eight and zero point nine nine one. On the exact same five hundred Midjourney holdout images, ResNet reaches seventy-one point eight percent and CLIP sixty-four point four percent. That is a seven point four percentage-point advantage for ResNet on this cohort, although both lose substantial accuracy compared with their in-distribution results. The table's runtime entries refer only to those saved holdout runs, fifty and sixty-one seconds. They are single-machine observations rather than a controlled throughput study. The broader CLIP-only cohort reaches sixty-five point three two percent on six thousand images. We do not substitute that value into the matched five hundred-image comparison. The practical conclusion is that ResNet is a defensible default for the demo based on these clean and holdout measurements, while the next analysis shows why CLIP remains relevant under image processing.

## Slide 10: Error analysis and lessons

Suggested speaker: Shailesh. Planned chapter: 9:55–11:25.

These are two actual examples from the saved ResNet Midjourney holdout predictions. Both images have the generated label. The left example is a success: the model assigns about eighty-five point seven percent to the fake class, which is above the threshold. The right example is a failure: the model assigns only about five point nine percent and therefore calls a generated image real. These are selected illustrations, not a representative sample or a new accuracy estimate. The full holdout shows the wider pattern. ResNet catches fifty-four point four percent of generated images, and CLIP catches forty-one point two percent. The robustness experiment adds another lesson. At JPEG quality seventy, the accuracy drop is small for both models. Resizing to one hundred ninety-two pixels and back costs ResNet twelve point eight percentage points and CLIP about six point one. A center crop retaining half the area costs ResNet thirty-seven point three points and CLIP eighteen point nine on the matched subset. These results suggest sensitivity to processing and source changes. They do not prove which visual feature caused a particular error.

## Slide 11: System demonstration

Suggested speaker: Shailesh. Planned chapter: 11:25–13:35.

For the demonstration, first check the app's model status. The normal configuration should report a loaded trained detector. If it is unavailable, explain that state rather than changing to a placeholder without disclosure. Select an image and submit it. The interface shows a loading state, then the estimated probability of the generated class and a statement of the model's limitations. The probability keeps the same meaning even when the score is below fifty percent and the predicted label is real. A low score does not prove authenticity. Next, demonstrate an invalid file so viewers can see that the backend checks decoded contents instead of trusting the filename. Finally, select a short video and show how mean and top-k aggregation differ in definition. Mean averages all sampled frames. Top-k averages only the highest-scoring sampled frames, or all frames when fewer than k are available. Point out that this is an experimental frame aggregation feature. A successful upload does not show that the model detects manipulated face videos reliably. The recreated deployment checkpoint has its own verification record and should not be presented as the exact original checkpoint that produced the benchmark table. During this section, allow time for the actual uploads and explain the observed outputs instead of reading a predetermined score.

Recording cue: perform the actual uploads and explain the observed outputs. Do not read a predetermined probability. Keep the active model status and limitations visible.

## Slide 12: Limitations and responsible AI

Suggested speaker: Shailesh. Planned chapter: 13:35–15:05.

The main limitation is coverage. The in-distribution data is dominated by small CIFAKE images, only one generator is fully held out, and the robustness experiments apply one transformation at a time. Real uploads may combine resizing, cropping, and recompression. We also lack demographic annotations, so the project cannot establish equal performance across age, gender, or skin-tone groups. A separate risk is harm from false positives. On the same nine thousand seventy-four real test images, ResNet flags one hundred twenty as generated and CLIP flags four hundred sixteen. Those are about one point three and four point six percent. A confident score can therefore still be wrong in a consequential way. The app mitigates overreliance by describing the output as an estimate, showing limitations, marking any explicit demo score, and refusing to silently replace missing model weights with a fake result. These measures help users interpret the tool, but they do not eliminate error. A reasonable use combines the score with provenance, context, independent evidence, and an opportunity for a creator to challenge an accusation. Scores may shift as generators change, so a threshold that works on one validation set may not keep the same error rate later. Responsible deployment would need continuing independent evaluation, clear records of the model version, and a way to inspect or challenge consequential decisions rather than relying on an unexplained automated label.

## Slide 13: Contributions and reproducibility

Suggested speaker: Shailesh. Planned chapter: 15:05–15:55.

Here’s who did what. Anish built the data pipeline and the CLIP model, and ran the cross-generator and robustness tests. Esemfon trained and evaluated ResNet-50 and checked accuracy across subgroups. Mark wrote the model comparison and coordinated the video. I built the upload app, connected the real model to it and wrote the ethics section. All our code is on GitHub, together with the data splits and the scripts that reproduce every number in this talk. We also want to be upfront: we used two AI coding assistants, OpenAI Codex and Claude, for parts of the code, testing, writing and these slides. Every result we showed comes from our own saved experiment runs. One more note: the original ResNet file wasn’t on the demo machine, so the app runs a retrained copy, and we keep its numbers separate from the benchmark results.

## Slide 14: Conclusion and next step

Suggested speaker: Mark. Planned chapter: 15:55–16:45.

The central finding is a tradeoff. ResNet is more accurate on clean in-distribution images and on the matched Midjourney holdout. CLIP loses less accuracy under the tested resizing and cropping operations. Neither result supports a universal authenticity verdict. The detector can provide another signal, but its usefulness depends on whether the new upload resembles the conditions we evaluated. The next experiment should expand full-resolution generator coverage and evaluate combinations of processing, with thresholds chosen on validation data. A video benchmark would also be needed before making claims about video detection accuracy. Thank you for watching. The final slide lists the papers, datasets, and model sources that informed this project.

## Slide 15: References

Suggested speaker: Mark. Planned chapter: 16:45–17:05.

These references cover convolutional image detectors, CLIP-based generalization, the datasets, and the underlying image encoders. The repository includes the complete bibliography and the saved evaluation outputs used in the presentation. This concludes our project presentation.

## Final recording checks

- Keep all fifteen slides in the course template and record the actual team members.
- Show the verified trained-model demo or explicitly disclose any unavailable/placeholder state.
- Leave the video accuracy limitation and AI-tool disclosure visible.
- Play the entire assembled video, confirm clear audio, and verify 15–20 minutes and ≤500 MB.
- Upload the final report and video to the correct Canvas assignment before the deadline.
