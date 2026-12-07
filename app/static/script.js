const $ = (id) => document.getElementById(id);
const frame = $("frame"), drop = $("drop"), preview = $("preview"), video = $("video");
const fileInput = $("file"), canvas = $("canvas"), statusEl = $("status");
const cameraBtn = $("cameraBtn"), captureBtn = $("captureBtn"), resetBtn = $("resetBtn");
let stream = null;

function setStatus(msg, isError = false) {
  statusEl.textContent = msg;
  statusEl.classList.toggle("error", isError);
}

function stopCamera() {
  if (stream) stream.getTracks().forEach((t) => t.stop());
  stream = null;
  video.hidden = true;
  captureBtn.hidden = true;
}

function reset() {
  stopCamera();
  preview.hidden = true;
  preview.removeAttribute("src");
  drop.hidden = false;
  cameraBtn.hidden = false;
  resetBtn.hidden = true;
  $("result").hidden = true;
  fileInput.value = "";
  setStatus("");
}

async function analyse(blob) {
  stopCamera();
  preview.src = URL.createObjectURL(blob);
  preview.hidden = false;
  drop.hidden = true;
  cameraBtn.hidden = true;
  resetBtn.hidden = false;
  $("result").hidden = true;
  setStatus("Reading expression…");

  const body = new FormData();
  body.append("file", blob, "photo.jpg");
  try {
    const res = await fetch("/api/predict", { method: "POST", body });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Something went wrong.");
    render(data);
  } catch (err) {
    setStatus(err.message, true);
  }
}

function render(data) {
  const top = data.scores[0];
  $("topEmotion").textContent = data.emotion;
  $("topScore").textContent = `${(top.score * 100).toFixed(1)}% confidence`;
  setStatus(data.face_detected ? "" : "No face found, so the whole photo was used. Try a clearer, front-facing shot.");

  const bars = $("bars");
  bars.innerHTML = "";
  data.scores.forEach((s, i) => {
    const li = document.createElement("li");
    if (i === 0) li.className = "top";
    li.innerHTML = `<span class="name"></span><div class="track"><div class="fill"></div></div><span class="pct"></span>`;
    li.querySelector(".name").textContent = s.label;
    li.querySelector(".pct").textContent = `${Math.round(s.score * 100)}%`;
    bars.appendChild(li);
    requestAnimationFrame(() => (li.querySelector(".fill").style.width = `${s.score * 100}%`));
  });
  $("result").hidden = false;
}

fileInput.addEventListener("change", () => fileInput.files[0] && analyse(fileInput.files[0]));

["dragenter", "dragover"].forEach((ev) =>
  frame.addEventListener(ev, (e) => { e.preventDefault(); frame.classList.add("dragging"); }));
["dragleave", "drop"].forEach((ev) =>
  frame.addEventListener(ev, (e) => { e.preventDefault(); frame.classList.remove("dragging"); }));
frame.addEventListener("drop", (e) => {
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) analyse(f);
  else setStatus("Please drop an image file.", true);
});

cameraBtn.addEventListener("click", async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "user" } });
    video.srcObject = stream;
    video.hidden = false;
    drop.hidden = true;
    cameraBtn.hidden = true;
    captureBtn.hidden = false;
    resetBtn.hidden = false;
    setStatus("");
  } catch {
    setStatus("Camera access was blocked. Allow it in your browser, or upload a photo instead.", true);
  }
});

captureBtn.addEventListener("click", () => {
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => blob && analyse(blob), "image/jpeg", 0.92);
});

resetBtn.addEventListener("click", reset);
