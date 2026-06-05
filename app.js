import { HandLandmarker, FilesetResolver } from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

// DOM Elements
const video = document.getElementById("webcam");
const canvas = document.getElementById("output-canvas");
const ctx = canvas.getContext("2d");
const loadingOverlay = document.getElementById("loading-overlay");
const loadingDetails = document.getElementById("loading-details");
const errorOverlay = document.getElementById("error-overlay");
const errorDetails = document.getElementById("error-details");
const modelStatus = document.getElementById("model-status");
const modelStatusIndicator = modelStatus.querySelector(".indicator");
const modelStatusText = modelStatus.querySelector(".status-text");

const fingerCountNumber = document.getElementById("finger-count-number");
const handLeftRow = document.getElementById("hand-left");
const countLeftText = document.getElementById("count-left");
const handRightRow = document.getElementById("hand-right");
const countRightText = document.getElementById("count-right");
const systemFeedback = document.getElementById("system-feedback");

const toggleSkeleton = document.getElementById("toggle-skeleton");
const toggleFps = document.getElementById("toggle-fps");
const fpsDisplay = document.getElementById("fps-display");

// Hand skeletal connections for custom drawing
const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],      // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],      // Index
  [5, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [9, 13], [13, 14], [14, 15], [15, 16],// Ring
  [13, 17], [17, 18], [18, 19], [19, 20],// Pinky
  [0, 17]                              // Palm base
];

// App State Variables
let handLandmarker = null;
let lastVideoTime = -1;
let lastFrameTime = performance.now();
let fpsArray = [];
let averageFps = 0;

// Update loading status helper
function updateLoadingStatus(message) {
  if (loadingDetails) {
    loadingDetails.textContent = message;
  }
  console.log(`[Status] ${message}`);
}

// Show Error Helper
function showError(title, message) {
  loadingOverlay.classList.add("hidden");
  errorOverlay.classList.remove("hidden");
  if (errorOverlay.querySelector(".error-title")) {
    errorOverlay.querySelector(".error-title").textContent = title;
  }
  errorDetails.textContent = message;
  modelStatusIndicator.className = "indicator red";
  modelStatusText.textContent = "Error";
}

// 1. Initialize Neural Network (MediaPipe Hand Landmarker)
async function initMediaPipe() {
  try {
    updateLoadingStatus("Initializing WebAssembly vision resolvers...");
    const vision = await FilesetResolver.forVisionTasks(
      "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
    );

    updateLoadingStatus("Loading Hand Landmarker model...");
    try {
      // Try local path first
      handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "hand_landmarker.task",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.7,
        minHandPresenceConfidence: 0.5
      });
    } catch (localErr) {
      console.warn("Failed to load local model, falling back to Google CDN...", localErr);
      updateLoadingStatus("Local model not found. Fetching from Google CDN...");
      
      // Fallback to Google CDN
      handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 2,
        minHandDetectionConfidence: 0.7,
        minHandPresenceConfidence: 0.5
      });
    }

    updateLoadingStatus("MediaPipe initialized successfully.");
    
    // Update header status
    modelStatusIndicator.className = "indicator green";
    modelStatusText.textContent = "Ready";
    
    // Request Camera access now that the model is ready
    await initWebcam();
  } catch (err) {
    console.error("Failed to initialize MediaPipe:", err);
    showError("Model Loading Failed", `Error: ${err.message || err}. Please check the console or network tab for details.`);
  }
}

// 2. Initialize Web Camera Access
async function initWebcam() {
  updateLoadingStatus("Accessing webcam...");
  systemFeedback.textContent = "Requesting webcam permissions...";

  const constraints = {
    video: {
      width: { ideal: 640 },
      height: { ideal: 480 },
      facingMode: "user"
    },
    audio: false
  };

  try {
    const stream = await navigator.mediaDevices.getUserMedia(constraints);
    video.srcObject = stream;
    
    video.addEventListener("loadedmetadata", () => {
      // Fit canvas size to webcam stream aspect ratio
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      
      // Hide loading screen, update system feedback
      loadingOverlay.classList.add("hidden");
      systemFeedback.textContent = "Webcam active. Hold up your hands!";
      
      // Start render loop
      requestAnimationFrame(renderLoop);
    });
  } catch (err) {
    console.error("Webcam access error:", err);
    showError("Camera Access Denied", "Could not start system camera. Ensure camera permissions are granted and no other app is using it.");
    systemFeedback.textContent = "Camera access failed.";
  }
}

// 3. Render Loop (Frame-by-frame inference & drawing)
function renderLoop() {
  if (video.paused || video.ended) {
    requestAnimationFrame(renderLoop);
    return;
  }

  // Calculate real-time FPS
  const now = performance.now();
  const delta = now - lastFrameTime;
  lastFrameTime = now;
  const currentFps = 1000 / delta;
  
  fpsArray.push(currentFps);
  if (fpsArray.length > 30) {
    fpsArray.shift();
  }
  averageFps = Math.round(fpsArray.reduce((a, b) => a + b, 0) / fpsArray.length);

  if (toggleFps.checked) {
    fpsDisplay.style.display = "block";
    fpsDisplay.textContent = `FPS: ${averageFps}`;
  } else {
    fpsDisplay.style.display = "none";
  }

  // Draw the video frame onto the canvas, flipped horizontally (mirror view)
  ctx.save();
  ctx.translate(canvas.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
  ctx.restore();

  // Run hand landmarks detection if new video frame is available
  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    
    try {
      // Pass the canvas (which is already drawn and mirrored!) to detectForVideo
      const result = handLandmarker.detectForVideo(canvas, now);
      processDetectionResults(result);
    } catch (err) {
      console.error("Inference Error:", err);
    }
  }

  requestAnimationFrame(renderLoop);
}

// 4. Process and Draw Detection Results
function processDetectionResults(result) {
  let totalFingers = 0;
  let leftHandFound = false;
  let leftHandCount = 0;
  let rightHandFound = false;
  let rightHandCount = 0;

  if (result && result.handLandmarks && result.handLandmarks.length > 0) {
    const landmarksList = result.handLandmarks;
    const handednessList = result.handedness;

    for (let i = 0; i < landmarksList.length; i++) {
      const landmarks = landmarksList[i];
      // Get hand category name ("Left" or "Right")
      // Since the canvas is already flipped, handedness returned by MediaPipe corresponds to visual hand
      const handLabel = handednessList[i][0].categoryName;
      
      // Calculate extended fingers
      const fingers = calculateFingers(landmarks, handLabel);
      const handCount = fingers.reduce((a, b) => a + b, 0);
      totalFingers += handCount;

      if (handLabel === "Left") {
        leftHandFound = true;
        leftHandCount = handCount;
      } else if (handLabel === "Right") {
        rightHandFound = true;
        rightHandCount = handCount;
      }

      // Draw skeleton and landmarks if enabled
      if (toggleSkeleton.checked) {
        drawHandSkeletal(landmarks, handLabel);
      }
    }
  }

  // Update UI Elements
  fingerCountNumber.textContent = totalFingers;
  if (totalFingers > 0) {
    fingerCountNumber.classList.add("has-count");
  } else {
    fingerCountNumber.classList.remove("has-count");
  }

  // Left Hand Row update
  if (leftHandFound) {
    handLeftRow.classList.remove("inactive");
    countLeftText.textContent = leftHandCount;
  } else {
    handLeftRow.classList.add("inactive");
    countLeftText.textContent = "-";
  }

  // Right Hand Row update
  if (rightHandFound) {
    handRightRow.classList.remove("inactive");
    countRightText.textContent = rightHandCount;
  } else {
    handRightRow.classList.add("inactive");
    countRightText.textContent = "-";
  }

  // Update system feedback
  if (leftHandFound && rightHandFound) {
    systemFeedback.textContent = `Both hands detected: Left (${leftHandCount}), Right (${rightHandCount}). Total: ${totalFingers}.`;
  } else if (leftHandFound) {
    systemFeedback.textContent = `Left Hand detected showing ${leftHandCount} fingers.`;
  } else if (rightHandFound) {
    systemFeedback.textContent = `Right Hand detected showing ${rightHandCount} fingers.`;
  } else {
    systemFeedback.textContent = "Show your hands to the camera to count fingers.";
  }
}

// 5. Finger Counting Logic (Parity with detector.py)
function calculateFingers(landmarks, handLabel) {
  const fingers = [];

  // 1. Thumb Logic
  // Under mirror view:
  // - "Left" hand on screen (visual Left, physical Right):
  //   Open if thumb tip x-coordinate is less than IP joint x-coordinate (tip.x < ip.x)
  // - "Right" hand on screen (visual Right, physical Left):
  //   Open if thumb tip x-coordinate is greater than IP joint x-coordinate (tip.x > ip.x)
  const thumbTip = landmarks[4];
  const thumbIp = landmarks[3];
  
  if (handLabel === "Left") {
    if (thumbTip.x < thumbIp.x) {
      fingers.push(1);
    } else {
      fingers.push(0);
    }
  } else { // Right
    if (thumbTip.x > thumbIp.x) {
      fingers.push(1);
    } else {
      fingers.push(0);
    }
  }

  // 2. Index (Tip 8 vs PIP 6)
  if (landmarks[8].y < landmarks[6].y) {
    fingers.push(1);
  } else {
    fingers.push(0);
  }

  // 3. Middle (Tip 12 vs PIP 10)
  if (landmarks[12].y < landmarks[10].y) {
    fingers.push(1);
  } else {
    fingers.push(0);
  }

  // 4. Ring (Tip 16 vs PIP 14)
  if (landmarks[16].y < landmarks[14].y) {
    fingers.push(1);
  } else {
    fingers.push(0);
  }

  // 5. Pinky (Tip 20 vs PIP 18)
  if (landmarks[20].y < landmarks[18].y) {
    fingers.push(1);
  } else {
    fingers.push(0);
  }

  return fingers;
}

// 6. Draw Skeletal Connections and joints
function drawHandSkeletal(landmarks, handLabel) {
  const w = canvas.width;
  const h = canvas.height;

  // Decide colors based on hand category (matching UI glow colors)
  // Left: Magenta, Right: Cyan
  const strokeStyle = handLabel === "Left" ? "#ff007f" : "#00f2fe";
  const jointColor = "#00ff87"; // Bright neon green for joint dots

  // 1. Draw Connections (Lines)
  ctx.beginPath();
  for (const connection of HAND_CONNECTIONS) {
    const startIdx = connection[0];
    const endIdx = connection[1];
    
    const startPt = landmarks[startIdx];
    const endPt = landmarks[endIdx];

    ctx.moveTo(startPt.x * w, startPt.y * h);
    ctx.lineTo(endPt.x * w, endPt.y * h);
  }
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = 3;
  ctx.lineCap = "round";
  ctx.shadowColor = strokeStyle;
  ctx.shadowBlur = 8;
  ctx.stroke();
  ctx.shadowBlur = 0; // Reset shadow

  // 2. Draw Landmark Joints (Points)
  for (const lm of landmarks) {
    ctx.beginPath();
    ctx.arc(lm.x * w, lm.y * h, 5, 0, 2 * Math.PI);
    ctx.fillStyle = jointColor;
    ctx.shadowColor = jointColor;
    ctx.shadowBlur = 6;
    ctx.fill();
    ctx.shadowBlur = 0; // Reset shadow
  }
}

// Start Initialization
initMediaPipe();
