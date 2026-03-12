const video = document.getElementById("video");
const overlay = document.getElementById("overlay");
const usernameInput = document.getElementById("username");
const statusEl = document.getElementById("status");

const startBtn = document.getElementById("startBtn");
const registerBtn = document.getElementById("registerBtn");
const registerCard = document.getElementById("registerCard");
const successView = document.getElementById("successView");

const hiddenCanvas = document.createElement("canvas");
let streamStarted = false;
let latestBoxes = [];
let detectInFlight = false;

function setStatus(message, isError = false, variant = null) {
  statusEl.textContent = `Status: ${message}`;
  const resolved = variant || (isError ? "error" : "idle");
  statusEl.className = `status ${resolved}`;
}

function setLoading(isLoading) {
  registerBtn.disabled = isLoading;
  startBtn.disabled = isLoading;
  usernameInput.disabled = isLoading;
}

async function startCamera() {
  if (streamStarted) {
    setStatus("Camera already running.");
    return;
  }

  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    await video.play();
    streamStarted = true;
    setStatus("Camera started.");
    requestAnimationFrame(drawPinkGuide);
    requestAnimationFrame(detectFacesLoop);
  } catch (error) {
    setStatus(`Could not access webcam: ${error.message}`, true);
  }
}

function drawPinkGuide() {
  if (!streamStarted) {
    return;
  }

  const ctx = overlay.getContext("2d");
  overlay.width = video.videoWidth || 640;
  overlay.height = video.videoHeight || 480;

  ctx.clearRect(0, 0, overlay.width, overlay.height);
  ctx.lineWidth = 4;
  ctx.strokeStyle = "rgb(255, 105, 180)";

  for (const box of latestBoxes) {
    ctx.strokeRect(box.x, box.y, box.w, box.h);
  }

  requestAnimationFrame(drawPinkGuide);
}

async function detectFacesLoop() {
  if (!streamStarted) {
    return;
  }

  if (!detectInFlight) {
    const image = captureFrameAsDataUrl();
    if (image) {
      detectInFlight = true;
      try {
        const response = await fetch("/api/detect", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image })
        });
        const data = await response.json();
        latestBoxes = Array.isArray(data.boxes) ? data.boxes : [];
      } catch (_) {
        latestBoxes = [];
      } finally {
        detectInFlight = false;
      }
    }
  }

  setTimeout(() => requestAnimationFrame(detectFacesLoop), 180);
}

function captureFrameAsDataUrl() {
  if (!streamStarted || !video.videoWidth || !video.videoHeight) {
    return null;
  }

  hiddenCanvas.width = video.videoWidth;
  hiddenCanvas.height = video.videoHeight;
  const ctx = hiddenCanvas.getContext("2d");
  ctx.drawImage(video, 0, 0, hiddenCanvas.width, hiddenCanvas.height);
  return hiddenCanvas.toDataURL("image/jpeg", 0.92);
}

async function registerFace() {
  const username = usernameInput.value.trim();
  if (!username) {
    setStatus("Please enter a username.", true);
    return;
  }

  const image = captureFrameAsDataUrl();
  if (!image) {
    setStatus("Start camera before capture.", true);
    return;
  }

  setLoading(true);
  setStatus("Registering face...", false, "loading");

  try {
    const response = await fetch("/api/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, image })
    });

    const data = await response.json();
    setStatus(data.message, !data.ok, data.ok ? "success" : "error");

    if (data.ok) {
      registerCard.classList.add("hidden");
      successView.classList.remove("hidden");
      setTimeout(() => {
        window.location.href = "/";
      }, 1800);
    }
  } catch (error) {
    setStatus(`Request failed: ${error.message}`, true);
  } finally {
    setLoading(false);
  }
}

startBtn.addEventListener("click", startCamera);
registerBtn.addEventListener("click", registerFace);
