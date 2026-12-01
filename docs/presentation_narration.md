# Shailesh's presentation narration

Approximately two minutes at a conversational pace. Confirm the Canvas limit
and your allocated share before recording. This script describes the current
state, including the checkpoint and video-method blockers.

## Narration

My contribution is the demo application and the discussion of responsible use.
The app uses FastAPI for the backend and a simple browser interface. A user
selects an image, submits it, and receives an estimated probability of AI
generation along with the model's limitations. The interface handles invalid
uploads and makes loading and server errors visible.

The backend supports our ResNet-50 and CLIP classifiers, using the same
preprocessing as the evaluation scripts. CLIP is the provisional default because
it handles resizing and cropping better in our tests. ResNet is more accurate
on clean images. That is a tradeoff, rather than one model winning everywhere.

The trained checkpoint still needs to be installed and verified in this app.
Until then, the default reports that the detector is unavailable. An explicit
demo mode tests the upload flow with a fixed score, clearly labeled as a
placeholder. That score is not a detection result.

We also added an experimental short-video upload path. It samples roughly one
frame per second and can average all frame scores or the highest-scoring frames.
Its settings still need comparison with the team's video scorer. We have not
established video detection accuracy.

Our evaluation results explain why the disclaimer matters. On real test images,
ResNet incorrectly flagged about 1.3 percent as generated, while CLIP flagged
about 4.6 percent. CLIP's accuracy also fell to about 65 percent on the unseen
Midjourney generator. The data has no demographic annotations, so we cannot
claim fairness across demographic groups.

These scores should support further investigation, alongside provenance and
other evidence. They should not be treated as proof that a creator used AI,
and a low score does not prove an image is authentic.

## Recording notes

1. Open the app. Without weights, show the unavailable state.
2. For a plumbing-only walkthrough, start with `DETECTOR_MODEL=demo` and explain
   that the score is a fixed placeholder before uploading an image.
3. Point out the percentage, placeholder badge and limitations. Demonstrate an
   invalid upload if time allows.
4. If including video, explain that pooling is experimental and accuracy unvalidated.
5. Present your part on camera as required by #28. The coding agent cannot
   perform this recording on your behalf.

After a real checkpoint is installed and verified, replace the checkpoint/demo
paragraph with the following **only once the checks pass**:

> The app now loads the selected trained checkpoint once at startup. This
> walkthrough uses that checkpoint, rather than the fixed demo score. It returns
> the model's estimate, which can still be wrong and is not a calibrated certainty.

Name the actual selected architecture. Retain unseen-generator and video
limitations unless new experiments establish otherwise. Coordinate the final
script with Mark's comparison and the presentation editor.
