"use strict";

const form = document.getElementById("upload-form");
const input = document.getElementById("image");
const button = document.getElementById("analyze");
const result = document.getElementById("result");
const status = document.getElementById("model-status");
const preview = document.getElementById("preview");
const videoOptions = document.getElementById("video-options");
let ready = false;
let busy = false;
let previewUrl = null;

function isVideo(file) {
  return file.type.startsWith("video/") || /\.(mp4|mov|avi)$/i.test(file.name);
}

function paragraph(text, className = "") {
  const element = document.createElement("p");
  element.textContent = text;
  element.className = className;
  return element;
}

async function checkStatus() {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error("Could not check detector availability. Refresh to try again.");
    const data = await response.json();
    ready = data.ready === true;
    const names = { demo: "Demo mode", clip_linear: "CLIP + linear classifier", resnet50: "ResNet-50" };
    status.textContent = `${names[data.model] || "Detector"}: ${data.message}`;
  } catch (error) {
    status.textContent = error.message;
    ready = false;
  }
  button.disabled = !ready || busy;
}

input.addEventListener("change", () => {
  result.replaceChildren(paragraph("Ready to analyze your selected file."));
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  preview.hidden = true;
  preview.removeAttribute("src");
  const file = input.files[0];
  const video = file && isVideo(file);
  videoOptions.hidden = !video;
  videoOptions.disabled = !video;
  if (file && /image\/(png|jpeg|webp|gif|bmp)/i.test(file.type) && file.size <= 20 * 1024 * 1024) {
    previewUrl = URL.createObjectURL(file);
    preview.src = previewUrl;
    preview.hidden = false;
  }
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (busy || !ready) return;
  const file = input.files[0];
  if (!file) {
    result.replaceChildren(paragraph("Choose a file first.", "error"));
    return;
  }
  const video = isVideo(file);
  const maxMB = video ? 50 : 20;
  if (file.size === 0 || file.size > maxMB * 1024 * 1024) {
    result.replaceChildren(paragraph(`Choose a nonempty file no larger than ${maxMB} MB.`, "error"));
    return;
  }
  if (video && !document.getElementById("top-k").checkValidity()) {
    document.getElementById("top-k").reportValidity();
    return;
  }
  const body = new FormData();
  body.append("file", file);
  const pooling = document.getElementById("pooling").value;
  const topK = document.getElementById("top-k").value;
  const endpoint = video ? `/predict/video?pooling=${pooling}&top_k=${topK}` : "/predict";
  busy = true;
  button.disabled = true;
  input.disabled = true;
  result.setAttribute("aria-busy", "true");
  result.replaceChildren(paragraph(video ? "Sampling frames and analyzing your video…" : "Analyzing your image…"));
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 180000);
  try {
    const response = await fetch(endpoint, { method: "POST", body, signal: controller.signal });
    let data;
    try { data = await response.json(); }
    catch { throw new Error("The server returned an unreadable response. Please try again."); }
    if (!response.ok) {
      if (response.status === 503) await checkStatus();
      throw new Error(typeof data.detail === "string" ? data.detail : "The upload could not be processed.");
    }
    if (typeof data.probability !== "number" || !Number.isFinite(data.probability) || data.probability < 0 || data.probability > 1) {
      throw new Error("The server returned an invalid score.");
    }
    const nodes = [];
    if (data.is_placeholder) nodes.push(paragraph("DEMO PLACEHOLDER · NO MODEL PREDICTION", "badge"));
    nodes.push(paragraph(`${(data.probability * 100).toFixed(1)}%`, "score"));
    nodes.push(paragraph(data.is_placeholder ? "Fixed test value for the upload demonstration." : data.media_type === "video" ? "Aggregated AI-generation frame score" : "Estimated probability of AI generation"));
    if (!data.is_placeholder) nodes.push(paragraph(data.label === "ai_generated" ? "The score meets or exceeds the 50% decision threshold." : "The score is below the 50% decision threshold. This does not prove authenticity."));
    nodes.push(paragraph(`File: ${data.filename}`));
    if (data.media_type === "video") nodes.push(paragraph(`${data.sampled_frames} sampled frames · ${data.pooling === "topk" ? `top ${data.top_k} mean` : "mean pooling"}. ${data.video_warning}`, "hint"));
    nodes.push(paragraph(data.disclaimer, "hint"));
    result.replaceChildren(...nodes);
  } catch (error) {
    result.replaceChildren(paragraph(error.name === "AbortError" ? "Analysis took too long. Try a smaller file." : error.message || "Could not reach the server. Please try again.", "error"));
  } finally {
    clearTimeout(timeout);
    busy = false;
    input.disabled = false;
    button.disabled = !ready;
    result.removeAttribute("aria-busy");
  }
});

checkStatus();
