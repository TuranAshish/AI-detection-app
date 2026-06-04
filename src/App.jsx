import { useEffect, useRef, useState } from "react";
import * as ort from "onnxruntime-web";
import {
  Camera,
  CameraOff,
  Cpu,
  ScanLine,
  ShieldCheck,
  Zap,
} from "lucide-react";
import "./App.css";

const MODEL_PATH = "/models/yolov9-c.onnx";
const INPUT_SIZE = 640;

const COCO_CLASSES = [
  "person",
  "bicycle",
  "car",
  "motorcycle",
  "airplane",
  "bus",
  "train",
  "truck",
  "boat",
  "traffic light",
  "fire hydrant",
  "stop sign",
  "parking meter",
  "bench",
  "bird",
  "cat",
  "dog",
  "horse",
  "sheep",
  "cow",
  "elephant",
  "bear",
  "zebra",
  "giraffe",
  "backpack",
  "umbrella",
  "handbag",
  "tie",
  "suitcase",
  "frisbee",
  "skis",
  "snowboard",
  "sports ball",
  "kite",
  "baseball bat",
  "baseball glove",
  "skateboard",
  "surfboard",
  "tennis racket",
  "bottle",
  "wine glass",
  "cup",
  "fork",
  "knife",
  "spoon",
  "bowl",
  "banana",
  "apple",
  "sandwich",
  "orange",
  "broccoli",
  "carrot",
  "hot dog",
  "pizza",
  "donut",
  "cake",
  "chair",
  "couch",
  "potted plant",
  "bed",
  "dining table",
  "toilet",
  "tv",
  "laptop",
  "mouse",
  "remote",
  "keyboard",
  "cell phone",
  "microwave",
  "oven",
  "toaster",
  "sink",
  "refrigerator",
  "book",
  "clock",
  "vase",
  "scissors",
  "teddy bear",
  "hair drier",
  "toothbrush",
];

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, value));
}

function iou(a, b) {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);

  const interArea = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  const areaA = Math.max(0, a.x2 - a.x1) * Math.max(0, a.y2 - a.y1);
  const areaB = Math.max(0, b.x2 - b.x1) * Math.max(0, b.y2 - b.y1);

  return interArea / (areaA + areaB - interArea + 1e-6);
}

function nms(boxes, threshold = 0.45) {
  const sorted = [...boxes].sort((a, b) => b.score - a.score);
  const selected = [];

  while (sorted.length > 0) {
    const best = sorted.shift();
    selected.push(best);

    for (let i = sorted.length - 1; i >= 0; i--) {
      if (iou(best, sorted[i]) > threshold) {
        sorted.splice(i, 1);
      }
    }
  }

  return selected.slice(0, 60);
}

function getColor(index) {
  const colors = [
    "#22c55e",
    "#38bdf8",
    "#a78bfa",
    "#fb7185",
    "#facc15",
    "#34d399",
    "#60a5fa",
    "#f97316",
  ];

  return colors[index % colors.length];
}

function drawRoundedRect(ctx, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2);

  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + width - r, y);
  ctx.quadraticCurveTo(x + width, y, x + width, y + r);
  ctx.lineTo(x + width, y + height - r);
  ctx.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
  ctx.lineTo(x + r, y + height);
  ctx.quadraticCurveTo(x, y + height, x, y + height - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

function preprocess(video, canvas) {
  const ctx = canvas.getContext("2d", { willReadFrequently: true });

  canvas.width = INPUT_SIZE;
  canvas.height = INPUT_SIZE;

  const videoW = video.videoWidth;
  const videoH = video.videoHeight;

  const scale = Math.min(INPUT_SIZE / videoW, INPUT_SIZE / videoH);
  const newW = Math.round(videoW * scale);
  const newH = Math.round(videoH * scale);
  const padX = Math.floor((INPUT_SIZE - newW) / 2);
  const padY = Math.floor((INPUT_SIZE - newH) / 2);

  ctx.fillStyle = "#000000";
  ctx.fillRect(0, 0, INPUT_SIZE, INPUT_SIZE);
  ctx.drawImage(video, padX, padY, newW, newH);

  const imageData = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const data = imageData.data;

  const floatData = new Float32Array(3 * INPUT_SIZE * INPUT_SIZE);

  for (let i = 0; i < INPUT_SIZE * INPUT_SIZE; i++) {
    floatData[i] = data[i * 4] / 255;
    floatData[INPUT_SIZE * INPUT_SIZE + i] = data[i * 4 + 1] / 255;
    floatData[2 * INPUT_SIZE * INPUT_SIZE + i] = data[i * 4 + 2] / 255;
  }

  const tensor = new ort.Tensor("float32", floatData, [
    1,
    3,
    INPUT_SIZE,
    INPUT_SIZE,
  ]);

  return {
    tensor,
    meta: {
      videoW,
      videoH,
      scale,
      padX,
      padY,
    },
  };
}

function parseDetections(outputTensor, meta, confidenceThreshold) {
  const data = outputTensor.data;
  const dims = outputTensor.dims;

  let rows = [];
  let numBoxes = 0;
  let features = 0;
  let transposed = false;

  if (dims.length === 3) {
    const a = dims[1];
    const b = dims[2];

    if (a <= 120 && b > a) {
      features = a;
      numBoxes = b;
      transposed = true;
    } else {
      numBoxes = a;
      features = b;
      transposed = false;
    }
  } else if (dims.length === 2) {
    numBoxes = dims[0];
    features = dims[1];
    transposed = false;
  } else {
    return [];
  }

  for (let i = 0; i < numBoxes; i++) {
    const row = [];

    for (let j = 0; j < features; j++) {
      row.push(transposed ? data[j * numBoxes + i] : data[i * features + j]);
    }

    rows.push(row);
  }

  const boxes = [];

  for (const row of rows) {
    if (row.length < 6) continue;

    let x;
    let y;
    let w;
    let h;
    let score;
    let classId;

    if (row.length === 6) {
      x = (row[0] + row[2]) / 2;
      y = (row[1] + row[3]) / 2;
      w = row[2] - row[0];
      h = row[3] - row[1];
      score = row[4];
      classId = Math.round(row[5]);
    } else {
      x = row[0];
      y = row[1];
      w = row[2];
      h = row[3];

      const hasObjectness = row.length === 85;
      const classStart = hasObjectness ? 5 : 4;
      const objectness = hasObjectness ? row[4] : 1;

      let bestScore = 0;
      let bestClass = 0;

      for (let c = classStart; c < row.length; c++) {
        if (row[c] > bestScore) {
          bestScore = row[c];
          bestClass = c - classStart;
        }
      }

      score = objectness * bestScore;
      classId = bestClass;
    }

    if (score < confidenceThreshold) continue;

    let x1 = (x - w / 2 - meta.padX) / meta.scale;
    let y1 = (y - h / 2 - meta.padY) / meta.scale;
    let x2 = (x + w / 2 - meta.padX) / meta.scale;
    let y2 = (y + h / 2 - meta.padY) / meta.scale;

    x1 = clamp(x1, 0, meta.videoW);
    y1 = clamp(y1, 0, meta.videoH);
    x2 = clamp(x2, 0, meta.videoW);
    y2 = clamp(y2, 0, meta.videoH);

    if (x2 <= x1 || y2 <= y1) continue;

    boxes.push({
      x1,
      y1,
      x2,
      y2,
      score,
      classId,
      label: COCO_CLASSES[classId] || `object ${classId}`,
    });
  }

  return nms(boxes, 0.45);
}

function drawDetections(canvas, detections) {
  const ctx = canvas.getContext("2d");

  ctx.clearRect(0, 0, canvas.width, canvas.height);

  detections.forEach((det, index) => {
    const color = getColor(det.classId || index);
    const x = det.x1;
    const y = det.y1;
    const width = det.x2 - det.x1;
    const height = det.y2 - det.y1;
    const label = `${det.label} ${(det.score * 100).toFixed(0)}%`;

    ctx.lineWidth = 3;
    ctx.strokeStyle = color;
    ctx.shadowColor = color;
    ctx.shadowBlur = 14;
    ctx.strokeRect(x, y, width, height);
    ctx.shadowBlur = 0;

    ctx.font = "700 15px Inter, system-ui, sans-serif";
    const textWidth = ctx.measureText(label).width;
    const labelHeight = 28;
    const labelY = Math.max(0, y - labelHeight);

    ctx.fillStyle = color;
    drawRoundedRect(ctx, x, labelY, textWidth + 18, labelHeight, 8);
    ctx.fill();

    ctx.fillStyle = "#020617";
    ctx.fillText(label, x + 9, labelY + 19);
  });
}

export default function App() {
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const inputCanvasRef = useRef(null);
  const sessionRef = useRef(null);
  const streamRef = useRef(null);
  const runningRef = useRef(false);

  const [status, setStatus] = useState("Ready. Load model and start camera.");
  const [cameraOn, setCameraOn] = useState(false);
  const [modelReady, setModelReady] = useState(false);
  const [detections, setDetections] = useState([]);
  const [confidence, setConfidence] = useState(0.35);
  const [fps, setFps] = useState(0);
  const [devices, setDevices] = useState([]);
  const [deviceId, setDeviceId] = useState("");

  async function loadModel() {
    try {
      setStatus("Loading YOLOv9 model...");

      ort.env.wasm.numThreads = 1;
      ort.env.wasm.simd = true;
      ort.env.wasm.wasmPaths =
        "https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/";

      const session = await ort.InferenceSession.create(MODEL_PATH, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });

      sessionRef.current = session;
      setModelReady(true);
      setStatus("YOLOv9 model loaded. Camera is ready.");
    } catch (error) {
      console.error("Model loading error:", error);
      setModelReady(false);
      setStatus("Model failed. Check public/models/yolov9-c.onnx.");
    }
  }

  async function listCameras() {
    try {
      const mediaDevices = await navigator.mediaDevices.enumerateDevices();
      const cams = mediaDevices.filter((device) => device.kind === "videoinput");
      setDevices(cams);
    } catch (error) {
      console.error("Camera list error:", error);
    }
  }

  async function startCamera(selectedDeviceId = deviceId) {
    try {
      setStatus("Opening laptop camera...");

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setStatus("Camera API not supported. Use Chrome, Edge, or Safari.");
        return;
      }

      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }

      const constraints = {
        audio: false,
        video: selectedDeviceId
          ? {
              deviceId: { exact: selectedDeviceId },
              width: { ideal: 1280 },
              height: { ideal: 720 },
              frameRate: { ideal: 30, max: 30 },
            }
          : {
              facingMode: "user",
              width: { ideal: 1280 },
              height: { ideal: 720 },
              frameRate: { ideal: 30, max: 30 },
            },
      };

      let stream;

      try {
        stream = await navigator.mediaDevices.getUserMedia(constraints);
      } catch {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: true,
        });
      }

      streamRef.current = stream;

      const video = videoRef.current;
      video.srcObject = stream;
      video.setAttribute("playsinline", true);
      video.muted = true;

      await video.play();

      const overlay = overlayRef.current;
      overlay.width = video.videoWidth || 1280;
      overlay.height = video.videoHeight || 720;

      setCameraOn(true);

      if (modelReady) {
        setStatus("Camera running. Detecting objects.");
      } else {
        setStatus("Camera running. Model is not loaded yet.");
      }

      await listCameras();
      runDetectionLoop();
    } catch (error) {
      console.error("Camera error:", error);

      if (error.name === "NotAllowedError") {
        setStatus("Camera blocked. Allow camera permission in browser and macOS settings.");
      } else if (error.name === "NotFoundError") {
        setStatus("No camera found. Check your webcam.");
      } else if (error.name === "NotReadableError") {
        setStatus("Camera is busy. Close Zoom, Meet, Teams, OBS, or Photo Booth.");
      } else {
        setStatus(`Camera error: ${error.name}: ${error.message}`);
      }
    }
  }

  function stopCamera() {
    runningRef.current = false;

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    const ctx = overlayRef.current?.getContext("2d");

    if (ctx && overlayRef.current) {
      ctx.clearRect(0, 0, overlayRef.current.width, overlayRef.current.height);
    }

    setCameraOn(false);
    setDetections([]);
    setFps(0);
    setStatus("Camera stopped.");
  }

  async function runDetectionLoop() {
    if (runningRef.current) return;

    runningRef.current = true;

    let lastTime = performance.now();

    const loop = async () => {
      if (!runningRef.current) return;

      const video = videoRef.current;
      const overlay = overlayRef.current;
      const inputCanvas = inputCanvasRef.current;
      const session = sessionRef.current;

      if (!session) {
        requestAnimationFrame(loop);
        return;
      }

      if (
        video &&
        overlay &&
        inputCanvas &&
        video.readyState >= 2 &&
        video.videoWidth > 0
      ) {
        try {
          overlay.width = video.videoWidth;
          overlay.height = video.videoHeight;

          const { tensor, meta } = preprocess(video, inputCanvas);

          const feeds = {
            [session.inputNames[0]]: tensor,
          };

          const results = await session.run(feeds);
          const output = results[session.outputNames[0]];
          const parsed = parseDetections(output, meta, confidence);

          drawDetections(overlay, parsed);
          setDetections(parsed);

          const now = performance.now();
          setFps(Math.round(1000 / Math.max(1, now - lastTime)));
          lastTime = now;

          setStatus("Camera running. Detecting objects.");
        } catch (error) {
          console.error("Detection error:", error);
          setStatus("Detection error. Model output shape may not match this parser.");
        }
      }

      requestAnimationFrame(loop);
    };

    requestAnimationFrame(loop);
  }

  useEffect(() => {
    loadModel();
    listCameras();

    return () => {
      runningRef.current = false;

      if (streamRef.current) {
        streamRef.current.getTracks().forEach((track) => track.stop());
      }
    };
  }, []);

  const topDetections = detections.slice(0, 6);

  return (
    <main className="app">
      <section className="hero">
        <div className="badge">
          <ScanLine size={18} />
          YOLOv9 Real-Time Vision
        </div>

        <h1>
          AI Object Detection
          <span>with Laptop Camera</span>
        </h1>

        <p>
          Modern webcam object detection using YOLOv9, ONNX Runtime Web,
          and a premium glass UI.
        </p>
      </section>

      <section className="dashboard">
        <div className="cameraPanel">
          <div className="cameraTop">
            <div>
              <h2>Live Camera</h2>
              <p>{status}</p>
            </div>

            <div className={`statusDot ${cameraOn ? "active" : ""}`}>
              {cameraOn ? "LIVE" : "OFF"}
            </div>
          </div>

          <div className="videoShell">
            {!cameraOn && (
              <div className="cameraPlaceholder">
                <Camera size={54} />
                <h3>Camera preview will appear here</h3>
                <p>Click Start Camera and allow browser permission.</p>
              </div>
            )}

            <video ref={videoRef} className="video" autoPlay playsInline muted />
            <canvas ref={overlayRef} className="overlay" />
            <canvas ref={inputCanvasRef} className="hiddenCanvas" />
          </div>

          <div className="controls">
            {!cameraOn ? (
              <button className="primaryBtn" onClick={() => startCamera()}>
                <Camera size={19} />
                Start Camera
              </button>
            ) : (
              <button className="dangerBtn" onClick={stopCamera}>
                <CameraOff size={19} />
                Stop Camera
              </button>
            )}

            <select
              value={deviceId}
              onChange={(event) => {
                setDeviceId(event.target.value);

                if (cameraOn) {
                  startCamera(event.target.value);
                }
              }}
            >
              <option value="">Default laptop camera</option>

              {devices.map((device, index) => (
                <option key={device.deviceId} value={device.deviceId}>
                  {device.label || `Camera ${index + 1}`}
                </option>
              ))}
            </select>
          </div>
        </div>

        <aside className="sidePanel">
          <div className="metricGrid">
            <div className="metricCard">
              <Cpu size={21} />
              <span>Model</span>
              <strong>{modelReady ? "Ready" : "Missing"}</strong>
            </div>

            <div className="metricCard">
              <Zap size={21} />
              <span>FPS</span>
              <strong>{fps}</strong>
            </div>

            <div className="metricCard">
              <ShieldCheck size={21} />
              <span>Objects</span>
              <strong>{detections.length}</strong>
            </div>
          </div>

          <div className="glassCard">
            <h3>Confidence</h3>
            <p>
              Increase this if boxes are wrong. Decrease it if objects are missed.
            </p>

            <div className="sliderRow">
              <input
                type="range"
                min="0.15"
                max="0.75"
                step="0.05"
                value={confidence}
                onChange={(event) => setConfidence(Number(event.target.value))}
              />

              <strong>{Math.round(confidence * 100)}%</strong>
            </div>
          </div>

          <div className="glassCard">
            <h3>Detected Objects</h3>

            {topDetections.length === 0 ? (
              <p>No objects detected yet.</p>
            ) : (
              <div className="detectionsList">
                {topDetections.map((det, index) => (
                  <div className="detItem" key={`${det.label}-${index}`}>
                    <span
                      style={{
                        background: getColor(det.classId || index),
                      }}
                    />

                    <div>
                      <strong>{det.label}</strong>
                      <small>{Math.round(det.score * 100)}% confidence</small>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="tipCard">
            <strong>Camera Fix Status</strong>
            <p>
              Camera is allowed now. If detection boxes do not appear, the issue
              is the ONNX model file or output format, not your webcam.
            </p>
          </div>
        </aside>
      </section>
    </main>
  );
}