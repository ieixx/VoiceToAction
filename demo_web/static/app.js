import * as THREE from "/static/vendor/three.module.js";

const EVENT_TYPES = [
  "planner_started",
  "step_planned",
  "step_validated",
  "step_execution_started",
  "step_execution_finished",
  "state_updated",
  "stream_error",
  "task_finished",
  "chunk_received",
  "precondition_snapshot",
  "precondition_resolved",
  "vla_step",
  "sim_started",
  "sim_ready",
  "physics_busy",
];

const REALTIME_EVENT_TYPES = new Set(["chunk_received"]);

const FOV_SCAN_ACTIONS = new Set([
  "detect_object",
  "search_landmark",
  "lock_speaker",
  "approach_person",
]);

const ISO_X = 0.62;
const ISO_Y = 0.34;
const ROOM_WALL_HEIGHT = 34;
const THREE_SCALE = 0.02;
const THREE_WALL_HEIGHT = 1.25;
const THREE_WALL_THICKNESS = 0.08;
const THREE_CAMERA_POSITION_LERP = 0.045;
const THREE_CAMERA_LOOK_LERP = 0.055;
const THREE_TURN_LERP = 0.045;
const THREE_ORBIT_MIN_PITCH = 0.25;
const THREE_ORBIT_MAX_PITCH = 1.25;
const THREE_ORBIT_MIN_DISTANCE = 2.0;
const THREE_ORBIT_MAX_DISTANCE = 9.0;
const NAV_GRID_SIZE = 16;
const NAV_ROBOT_RADIUS = 18;
const NAV_WALL_THICKNESS = 12;

const ui = {
  scene: document.getElementById("scene"),
  threeSceneHost: document.getElementById("threeSceneHost"),
  miniMap: document.getElementById("miniMap"),
  sceneInner: document.getElementById("sceneInner"),
  sceneSvg: document.getElementById("sceneSvg"),
  worldLayer: document.getElementById("worldLayer"),
  sceneHud: document.getElementById("sceneHud"),
  sceneStatusBar: document.getElementById("sceneStatusBar"),
  timeline: document.getElementById("timeline"),
  techLog: document.getElementById("techLog"),
  viewModeBtn: document.getElementById("viewModeBtn"),
  sessionStatus: document.getElementById("sessionStatus"),
  currentStep: document.getElementById("currentStep"),
  goalInput: document.getElementById("goalInput"),
  modeSelect: document.getElementById("modeSelect"),
  maxIterationsInput: document.getElementById("maxIterationsInput"),
  playbackSpeedSelect: document.getElementById("playbackSpeedSelect"),
  runBtn: document.getElementById("runBtn"),
  cancelBtn: document.getElementById("cancelBtn"),
  resetBtn: document.getElementById("resetBtn"),
  clearMemoryBtn: document.getElementById("clearMemoryBtn"),
  clearLogBtn: document.getElementById("clearLogBtn"),
  examplesList: document.getElementById("examplesList"),
  resultOverlay: document.getElementById("resultOverlay"),
  resultTitle: document.getElementById("resultTitle"),
  resultSummary: document.getElementById("resultSummary"),
  retryBtn: document.getElementById("retryBtn"),
  focusGoalBtn: document.getElementById("focusGoalBtn"),
  closeResultBtn: document.getElementById("closeResultBtn"),
  pendingStack: document.getElementById("pendingStack"),
  stackList: document.querySelector("#pendingStack .stack-list"),
  stackCount: document.querySelector("#pendingStack .stack-count"),
  vlaPip: document.getElementById("vlaPip"),
  vlaPipCanvas: document.getElementById("vlaPipCanvas"),
  vlaStepTick: document.getElementById("vlaStepTick"),
  vlaActionText: document.getElementById("vlaActionText"),
};

const ICONS = {
  table: "🪑",
  sofa: "🛋",
  bed: "🛏",
  desk: "🧰",
  shelf: "🗄",
  phone: "📱",
  apple: "🍎",
  remote: "🎛",
  book: "📘",
  cup: "☕",
  person: "🧑",
  user: "👤",
  robot: "🤖",
  square: "⬛",
  circle: "⚪",
};

function resolveClientId() {
  try {
    const existing = localStorage.getItem("clientId");
    if (existing) {
      return existing;
    }
    const generator =
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? () => crypto.randomUUID()
        : () =>
            "client-" +
            Date.now().toString(36) +
            "-" +
            Math.random().toString(36).slice(2, 10);
    const next = generator();
    localStorage.setItem("clientId", next);
    return next;
  } catch (err) {
    // localStorage 不可用时退化到内存级 client_id（同标签页内一致即可）
    return (
      "client-mem-" +
      Date.now().toString(36) +
      "-" +
      Math.random().toString(36).slice(2, 10)
    );
  }
}

const appState = {
  clientId: resolveClientId(),
  sessionId: null,
  source: null,
  world: null,
  sceneBounds: { width: 1100, height: 520 },
  scene: {
    currentRoom: null,
    detectedLandmarks: new Set(),
    nearLandmarks: new Set(),
    detectedObjects: new Set(),
    graspedObjects: new Set(),
    deliveredObjects: new Set(),
    speakerLocked: false,
    speakerId: null,
    nearPersons: new Set(),
    robotPos: { x: 80, y: 330 },
    robotVisualPos: { x: 80, y: 330 },
    headingDeg: 0,
    threeHeadingRad: 0,
    lastActivated: { landmarks: new Set(), objects: new Set() },
  },
  dom: {
    rooms: new Map(),
    landmarks: new Map(),
    objects: new Map(),
    persons: new Map(),
    robot: null,
    particlesLayer: null,
    roomFloorLayer: null,
    roomWallLayer: null,
    pathLayer: null,
    fovLayer: null,
    fovCone: null,
  },
  playback: {
    queue: [],
    timerId: null,
    processing: false,
    speed: 0.7,
    lastAction: null,
  },
  worldMemory: {
    object_locations: {},
    object_holders: {},
    speaker_id: null,
  },
  isSessionRunning: false,
  sessionMode: null,
  executorBackend: "mock",
  viewMode: "25d",
  projection: {
    offsetX: 0,
    offsetY: 0,
    paddingX: 160,
    paddingY: 80,
  },
  timeline: {
    steps: new Map(),
    order: [],
    currentStepId: null,
    lastFinishedStepId: null,
  },
  reasoning: {
    activeStreamStepId: null,
    currentIter: null,
    buffersByStepId: new Map(),
    rafScheduled: false,
    unflushedChunks: "",
    chunkCountSinceLastLog: 0,
    chunkLogTimerId: null,
  },
  actionStack: {
    items: [],
    currentStepId: null,
  },
  fov: {
    rafId: null,
    stopTimerId: null,
    hitTimerId: null,
  },
  hud: {
    startedAt: null,
    timerId: null,
    elapsedMs: 0,
    iteration: null,
  },
  statusMachine: {
    mode: "idle",
    timeoutId: null,
  },
  scenePaths: [],
  navigation: {
    doors: [],
    wallSegments: [],
    obstacles: [],
    walkableAreas: [],
    grid: null,
  },
  three: {
    renderer: null,
    scene: null,
    camera: null,
    worldGroup: null,
    renderRafId: null,
    tweenRafId: null,
    effectTimers: [],
    cameraMode: "follow",
    origin: { x: 0, y: 0 },
    cameraHeadingRad: null,
    cameraLookAt: null,
    controlsReady: false,
    orbitYaw: 0,
    orbitPitch: 0.72,
    orbitDistance: 4.4,
    orbitTarget: null,
    orbitDragging: false,
    orbitLastPointer: null,
    meshes: {
      landmarks: new Map(),
      objects: new Map(),
      persons: new Map(),
      robot: null,
      scanCone: null,
      highlights: [],
      plannedPaths: [],
      labels: new Map(),
    },
  },
};

function setStatus(text) {
  ui.sessionStatus.textContent = text;
}

function setCurrentStep(text) {
  ui.currentStep.textContent = `step: ${text || "-"}`;
}

function applyViewMode({ rerender = true } = {}) {
  const enabled = appState.viewMode === "25d";
  ui.scene.classList.toggle("is-25d", enabled);
  ui.viewModeBtn.textContent = enabled ? "等距视角" : "平面视角";
  ui.viewModeBtn.setAttribute("aria-pressed", String(enabled));
  if (!rerender || !appState.world) return;
  appState.sceneBounds = computeSceneBounds(appState.world);
  renderWorld();
  renderSceneState();
  renderSceneHud();
  updateFov();
}

function toggleViewMode() {
  if (appState.isSessionRunning) {
    appendTechLog("[warn] 任务运行中，暂不能切换视角");
    return;
  }
  appState.viewMode = appState.viewMode === "25d" ? "2d" : "25d";
  applyViewMode();
}

function setMotionDurationBySpeed() {
  const speed = Math.max(0.2, Number(appState.playback.speed || 1));
  const moveMs = Math.round(1000 / speed);
  document.documentElement.style.setProperty("--move-ms", `${moveMs}ms`);
}

function isMovementAction(action) {
  return action === "move_to_room" || action === "approach_landmark" || action === "approach_person";
}

function appendTechLog(line) {
  ui.techLog.textContent += `${line}\n`;
  ui.techLog.scrollTop = ui.techLog.scrollHeight;
}

function isVlaBackend() {
  return appState.executorBackend === "physics" || appState.executorBackend === "hybrid";
}

function resetVlaPip() {
  if (!ui.vlaPip) return;
  ui.vlaPip.classList.remove("show");
  if (ui.vlaStepTick) ui.vlaStepTick.textContent = "t=-";
  if (ui.vlaActionText) ui.vlaActionText.textContent = "等待 VLA 启动…";
  const ctx = ui.vlaPipCanvas?.getContext("2d");
  if (ctx) {
    ctx.clearRect(0, 0, ui.vlaPipCanvas.width, ui.vlaPipCanvas.height);
    ctx.fillStyle = "#0e1828";
    ctx.fillRect(0, 0, ui.vlaPipCanvas.width, ui.vlaPipCanvas.height);
  }
}

function updateVlaPip(packet) {
  if (!isVlaBackend() || !ui.vlaPip) return;
  ui.vlaPip.classList.add("show");
  const payload = packet?.payload || {};
  const t = payload.t ?? 0;
  if (ui.vlaStepTick) ui.vlaStepTick.textContent = `t=${t}`;
  const action = Array.isArray(payload.action) ? payload.action : [];
  if (action.length >= 7 && ui.vlaActionText) {
    const xyz = action
      .slice(0, 3)
      .map((v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(3)}`)
      .join(" ");
    const rpy = action
      .slice(3, 6)
      .map((v) => `${v >= 0 ? "+" : ""}${Number(v).toFixed(3)}`)
      .join(" ");
    const grip = Number(action[6]) > 0.5 ? "open" : "close";
    ui.vlaActionText.textContent = `Δxyz: ${xyz}\nΔrpy: ${rpy}\ngrip: ${grip} (${Number(action[6]).toFixed(3)})`;
  }
  if (payload.rgb_jpg_b64 && ui.vlaPipCanvas) {
    const img = new Image();
    img.onload = () => {
      const ctx = ui.vlaPipCanvas.getContext("2d");
      if (!ctx) return;
      ctx.drawImage(img, 0, 0, ui.vlaPipCanvas.width, ui.vlaPipCanvas.height);
    };
    img.src = `data:image/jpeg;base64,${payload.rgb_jpg_b64}`;
  }
}

function formatClock(ts) {
  const d = new Date(ts * 1000);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}

function formatElapsed(ms) {
  const sec = Math.max(0, ms) / 1000;
  return `${sec.toFixed(1)}s`;
}

function resolveIcon(kind, explicitIcon) {
  if (explicitIcon && ICONS[explicitIcon]) return ICONS[explicitIcon];
  if (kind === "landmark") return ICONS.square;
  if (kind === "object") return ICONS.circle;
  if (kind === "person") return ICONS.user;
  if (kind === "robot") return ICONS.robot;
  return "•";
}

function buildNodeLabel(kind, item) {
  const icon = resolveIcon(kind, item.icon);
  const label = kind === "landmark" ? `地标:${item.name}` : kind === "object" ? `物体:${item.name}` : kind === "person" ? `人物:${item.name}` : item.name;
  return `<span class="node-icon">${icon}</span>${label}`;
}

function furnitureType(item) {
  const icon = item.icon || "";
  const name = item.name || "";
  if (icon === "bed") return "bed";
  if (icon === "sofa") return "sofa";
  if (icon === "table") return "table";
  if (icon === "desk") return "desk";
  if (icon === "shelf") return "shelf";
  if (icon === "bed" || name.includes("床")) return "bed";
  if (icon === "sofa" || name.includes("沙发")) return "sofa";
  if (icon === "table" || name.includes("桌") || name.includes("茶几")) return "table";
  if (icon === "shelf" || name.includes("架") || name.includes("柜")) return "shelf";
  if (icon === "desk" || name.includes("台")) return "desk";
  return "generic";
}

const FURNITURE_DIMS_BY_TYPE = {
  bed: [1.5, 0.32, 0.92],
  sofa: [1.2, 0.36, 0.55],
  table: [0.78, 0.26, 0.55],
  desk: [0.9, 0.34, 0.55],
  shelf: [0.72, 0.9, 0.3],
  generic: [0.72, 0.36, 0.5],
};

const FURNITURE_COLORS_BY_TYPE = {
  bed: 0x6d86b9,
  sofa: 0x7d6fa6,
  table: 0xb58b5a,
  desk: 0x9b7350,
  shelf: 0x647a9f,
  generic: 0x7288a9,
};

function furnitureDims(item) {
  return FURNITURE_DIMS_BY_TYPE[furnitureType(item)] || FURNITURE_DIMS_BY_TYPE.generic;
}

function createFurnitureNode(item) {
  const node = createNode("landmark", item, item.position2d.x, item.position2d.y);
  node.classList.add("furniture", `furniture-${furnitureType(item)}`);
  return node;
}

function worldToIsoRaw(x, y) {
  return {
    x: (x - y) * ISO_X,
    y: (x + y) * ISO_Y,
  };
}

function worldToIso(x, y) {
  const raw = worldToIsoRaw(x, y);
  return {
    x: raw.x + appState.projection.offsetX,
    y: raw.y + appState.projection.offsetY,
  };
}

function isoToWorld(sx, sy) {
  const { offsetX, offsetY } = appState.projection;
  return {
    x: ((sx - offsetX) / ISO_X + (sy - offsetY) / ISO_Y) / 2,
    y: ((sy - offsetY) / ISO_Y - (sx - offsetX) / ISO_X) / 2,
  };
}

function projectPoint(pos) {
  if (!pos) return null;
  return appState.viewMode === "25d" ? worldToIso(pos.x, pos.y) : { x: pos.x, y: pos.y };
}

function unprojectPoint(screenPos) {
  if (!screenPos) return null;
  return appState.viewMode === "25d" ? isoToWorld(screenPos.x, screenPos.y) : { x: screenPos.x, y: screenPos.y };
}

function getSceneScale() {
  return parseFloat(getComputedStyle(document.documentElement).getPropertyValue("--scale")) || 1;
}

function screenPointFromEvent(event) {
  const rect = ui.miniMap.getBoundingClientRect();
  const scale = getSceneScale();
  return {
    x: (event.clientX - rect.left) / scale,
    y: (event.clientY - rect.top) / scale,
  };
}

function roomCorners(room) {
  return [
    { x: room.position2d.x, y: room.position2d.y },
    { x: room.position2d.x + room.position2d.w, y: room.position2d.y },
    { x: room.position2d.x + room.position2d.w, y: room.position2d.y + room.position2d.h },
    { x: room.position2d.x, y: room.position2d.y + room.position2d.h },
  ];
}

function rectToProjectedPolygon(room) {
  return roomCorners(room).map(projectPoint);
}

function polygonPoints(points) {
  return points.map((p) => `${p.x.toFixed(2)},${p.y.toFixed(2)}`).join(" ");
}

function wallPolygonPoints(from, to, height = ROOM_WALL_HEIGHT) {
  return polygonPoints([
    from,
    to,
    { x: to.x, y: to.y - height },
    { x: from.x, y: from.y - height },
  ]);
}

function roomCenterWorld(room) {
  return {
    x: room.position2d.x + room.position2d.w / 2,
    y: room.position2d.y + room.position2d.h / 2,
  };
}

function positionRoomLabel(room, labelEl) {
  const screen = projectPoint(roomCenterWorld(room));
  if (!screen || !labelEl) return;
  labelEl.style.left = `${screen.x}px`;
  labelEl.style.top = `${screen.y}px`;
}

function setProjectedNodePosition(node, pos) {
  const screen = projectPoint(pos);
  if (!node || !screen) return;
  node.style.left = `${screen.x}px`;
  node.style.top = `${screen.y}px`;
}

function roomForPoint(pos) {
  if (!pos || !appState.world) return null;
  return appState.world.rooms.find(
    (room) =>
      pos.x >= room.position2d.x &&
      pos.x <= room.position2d.x + room.position2d.w &&
      pos.y >= room.position2d.y &&
      pos.y <= room.position2d.y + room.position2d.h,
  ) || null;
}

function resolveObjectVisualPos(object) {
  return object?.position2d || null;
}

function objectSurfaceSlot(objectName, landmarkName) {
  const landmark = appState.world?.landmarks.find((x) => x.name === landmarkName);
  if (!landmark) return null;
  const [w, h, d] = furnitureDims(landmark);
  const names = (appState.world?.objects || [])
    .filter((item) => {
      const memoryLandmark = appState.worldMemory?.object_locations?.[item.name]?.landmark;
      return (memoryLandmark || item.landmark) === landmarkName;
    })
    .map((item) => item.name)
    .sort((a, b) => a.localeCompare(b, "zh-Hans-CN"));
  const index = Math.max(0, names.indexOf(objectName));
  const halfW = w / THREE_SCALE / 2;
  const halfD = d / THREE_SCALE / 2;
  const maxX = clamp(halfW - 8, 5, 12);
  const maxY = clamp(halfD - 8, 4, 8);
  const slots = [
    { x: -maxX, y: -maxY },
    { x: maxX, y: -maxY },
    { x: -maxX, y: maxY },
    { x: maxX, y: maxY },
    { x: 0, y: -maxY },
    { x: 0, y: maxY },
  ];
  const offset = slots[index % slots.length];
  return {
    pos: { x: landmark.position2d.x + offset.x, y: landmark.position2d.y + offset.y },
    height: h + 0.15,
  };
}

function objectMemoryPos(objectName) {
  const object = appState.world?.objects.find((x) => x.name === objectName);
  const location = appState.worldMemory?.object_locations?.[objectName];
  if (!location?.landmark || !appState.world) return null;
  if (object?.landmark === location.landmark) return null;
  return objectSurfaceSlot(objectName, location.landmark)?.pos || null;
}

function speakerIdForHolder(holder) {
  if (!holder) return null;
  const holderId = String(holder);
  if (holderId === "当前说话人") return appState.worldMemory?.speaker_id || "speaker_1";
  if (holderId === appState.worldMemory?.speaker_id || holderId.startsWith("speaker_")) return holderId;
  return null;
}

function getObjectDisplayPos(objectName, options = {}) {
  const object = appState.world?.objects.find((x) => x.name === objectName);
  if (!object) return null;
  if (!options.ignoreRuntimeState) {
    if (appState.scene.deliveredObjects.has(objectName)) {
      const p = personPos(appState.scene.speakerId || "speaker_1");
      if (p) return { x: p.x + 42, y: p.y - 8 };
    }
    if (appState.scene.graspedObjects.has(objectName)) {
      const robotPos = robotDisplayPos();
      return { x: robotPos.x + 16, y: robotPos.y - 16 };
    }
    const holder = appState.worldMemory?.object_holders?.[objectName];
    if (holder === "robot") {
      const robotPos = robotDisplayPos();
      return { x: robotPos.x + 16, y: robotPos.y - 16 };
    }
    const speakerId = speakerIdForHolder(holder);
    if (speakerId) {
      const p = personPos(speakerId);
      if (p) return { x: p.x + 42, y: p.y - 8 };
    }
    const memoryPos = objectMemoryPos(objectName);
    if (memoryPos) return memoryPos;
  }
  return resolveObjectVisualPos(object);
}

function objectThreeDisplayPos(objectName, options = {}) {
  const object = appState.world?.objects.find((x) => x.name === objectName);
  if (!object) return null;
  if (!options.ignoreRuntimeState) {
    if (appState.scene.deliveredObjects.has(objectName)) {
      const p = personPos(appState.scene.speakerId || "speaker_1");
      return p ? { pos: { x: p.x + 42, y: p.y - 8 }, height: 0.78 } : null;
    }
    if (appState.scene.graspedObjects.has(objectName)) {
      const robotPos = robotDisplayPos();
      return robotPos ? { pos: { x: robotPos.x + 16, y: robotPos.y - 16 }, height: 0.35 } : null;
    }
    const holder = appState.worldMemory?.object_holders?.[objectName];
    if (holder === "robot") {
      const robotPos = robotDisplayPos();
      return robotPos ? { pos: { x: robotPos.x + 16, y: robotPos.y - 16 }, height: 0.35 } : null;
    }
    const speakerId = speakerIdForHolder(holder);
    if (speakerId) {
      const p = personPos(speakerId);
      return p ? { pos: { x: p.x + 42, y: p.y - 8 }, height: 0.78 } : null;
    }
    const memoryLandmark = appState.worldMemory?.object_locations?.[objectName]?.landmark;
    if (memoryLandmark && object.landmark !== memoryLandmark) {
      const surface = objectSurfaceSlot(objectName, memoryLandmark);
      if (surface) return surface;
    }
  }
  return objectSurfaceSlot(objectName, object.landmark) || { pos: object.position2d, height: object.position3d?.y ?? 0.25 };
}

function computeSceneBounds(world) {
  if (appState.viewMode === "25d") {
    const rawPoints = [];
    world.rooms.forEach((room) => {
      roomCorners(room).forEach((p) => rawPoints.push(worldToIsoRaw(p.x, p.y)));
    });
    world.landmarks.forEach((x) => rawPoints.push(worldToIsoRaw(x.position2d.x, x.position2d.y)));
    world.objects.forEach((x) => rawPoints.push(worldToIsoRaw(x.position2d.x, x.position2d.y)));
    world.persons.forEach((x) => rawPoints.push(worldToIsoRaw(x.position2d.x, x.position2d.y)));
    rawPoints.push(worldToIsoRaw(world.robot.position2d.x, world.robot.position2d.y));

    const minX = Math.min(...rawPoints.map((p) => p.x));
    const minY = Math.min(...rawPoints.map((p) => p.y)) - ROOM_WALL_HEIGHT;
    const maxX = Math.max(...rawPoints.map((p) => p.x));
    const maxY = Math.max(...rawPoints.map((p) => p.y));
    const { paddingX, paddingY } = appState.projection;
    appState.projection.offsetX = -minX + paddingX;
    appState.projection.offsetY = -minY + paddingY;
    return {
      width: Math.max(1100, maxX - minX + paddingX * 2),
      height: Math.max(520, maxY - minY + paddingY * 2),
    };
  }

  appState.projection.offsetX = 0;
  appState.projection.offsetY = 0;
  const maxRoomX = Math.max(...world.rooms.map((r) => r.position2d.x + r.position2d.w));
  const maxRoomY = Math.max(...world.rooms.map((r) => r.position2d.y + r.position2d.h));
  const maxNodeX = Math.max(
    ...world.landmarks.map((x) => x.position2d.x),
    ...world.objects.map((x) => x.position2d.x),
    ...world.persons.map((x) => x.position2d.x),
    world.robot.position2d.x,
  );
  const maxNodeY = Math.max(
    ...world.landmarks.map((x) => x.position2d.y),
    ...world.objects.map((x) => x.position2d.y),
    ...world.persons.map((x) => x.position2d.y),
    world.robot.position2d.y,
  );
  return {
    width: Math.max(1100, maxRoomX + 120, maxNodeX + 120),
    height: Math.max(520, maxRoomY + 120, maxNodeY + 140),
  };
}

function updateSceneScale() {
  if (!appState.world) return;
  const { width, height } = appState.sceneBounds;
  const vw = ui.miniMap.clientWidth;
  const vh = ui.miniMap.clientHeight;
  const scale = Math.min(vw / width, vh / height, 1);
  document.documentElement.style.setProperty("--scale", `${scale}`);
  ui.sceneInner.style.width = `${width}px`;
  ui.sceneInner.style.height = `${height}px`;
  ui.sceneSvg.setAttribute("viewBox", `0 0 ${width} ${height}`);
}

function disposeObject3D(object) {
  if (!object) return;
  object.traverse((child) => {
    if (child.geometry) child.geometry.dispose();
    const materials = Array.isArray(child.material) ? child.material : [child.material];
    materials.filter(Boolean).forEach((material) => {
      if (material.map) material.map.dispose();
      material.dispose();
    });
  });
}

function clearThreeEffects() {
  const three = appState.three;
  three.effectTimers.forEach((timerId) => clearTimeout(timerId));
  three.effectTimers = [];
  three.meshes.highlights.forEach((mesh) => {
    mesh.parent?.remove(mesh);
    disposeObject3D(mesh);
  });
  three.meshes.highlights = [];
  three.meshes.plannedPaths.forEach((mesh) => {
    mesh.parent?.remove(mesh);
    disposeObject3D(mesh);
  });
  three.meshes.plannedPaths = [];
  if (three.meshes.scanCone) {
    three.meshes.scanCone.parent?.remove(three.meshes.scanCone);
    disposeObject3D(three.meshes.scanCone);
    three.meshes.scanCone = null;
  }
}

function cancelThreeTweens() {
  if (appState.three.tweenRafId !== null) {
    cancelAnimationFrame(appState.three.tweenRafId);
    appState.three.tweenRafId = null;
  }
}

function disposeThreeWorld() {
  const three = appState.three;
  clearThreeEffects();
  cancelThreeTweens();
  if (three.worldGroup) {
    three.scene?.remove(three.worldGroup);
    disposeObject3D(three.worldGroup);
  }
  three.worldGroup = null;
  three.meshes.landmarks.clear();
  three.meshes.objects.clear();
  three.meshes.persons.clear();
  three.meshes.labels.clear();
  three.meshes.robot = null;
}

function resizeThreeRenderer() {
  const three = appState.three;
  if (!three.renderer || !three.camera || !ui.threeSceneHost) return;
  const width = Math.max(1, ui.threeSceneHost.clientWidth);
  const height = Math.max(1, ui.threeSceneHost.clientHeight);
  three.renderer.setSize(width, height, false);
  three.camera.aspect = width / height;
  three.camera.updateProjectionMatrix();
}

function initThreeScene() {
  if (appState.three.renderer || !ui.threeSceneHost) return;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x0b111d);
  scene.fog = new THREE.Fog(0x0b111d, 8, 24);

  const camera = new THREE.PerspectiveCamera(62, 1, 0.05, 80);
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  ui.threeSceneHost.appendChild(renderer.domElement);

  const ambient = new THREE.HemisphereLight(0xb9d6ff, 0x182033, 1.1);
  scene.add(ambient);

  const key = new THREE.DirectionalLight(0xffffff, 1.8);
  key.position.set(-5, 7, 5);
  key.castShadow = true;
  key.shadow.mapSize.set(1024, 1024);
  scene.add(key);

  const fill = new THREE.PointLight(0x67ffc8, 1.3, 12);
  fill.position.set(3, 3, -4);
  scene.add(fill);

  appState.three.scene = scene;
  appState.three.camera = camera;
  appState.three.renderer = renderer;
  resizeThreeRenderer();
  setupThreeCameraControls();
  startThreeLoop();
}

function startThreeLoop() {
  if (appState.three.renderRafId !== null) return;
  const loop = () => {
    const three = appState.three;
    three.renderRafId = requestAnimationFrame(loop);
    if (three.renderer && three.scene && three.camera) {
      syncRobotCamera();
      syncThreeLabels();
      three.renderer.render(three.scene, three.camera);
    }
  };
  appState.three.renderRafId = requestAnimationFrame(loop);
}

function setupThreeCameraControls() {
  const three = appState.three;
  if (three.controlsReady || !ui.threeSceneHost) return;
  three.controlsReady = true;

  const ensureOrbitTarget = () => {
    if (!three.orbitTarget) three.orbitTarget = worldToThree(robotDisplayPos(), 0.45);
    return three.orbitTarget;
  };

  const cursorGroundPoint = (event) => {
    if (!three.camera || !ui.threeSceneHost) return null;
    const rect = ui.threeSceneHost.getBoundingClientRect();
    if (!rect.width || !rect.height) return null;
    const pointer = new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -(((event.clientY - rect.top) / rect.height) * 2 - 1),
    );
    const raycaster = new THREE.Raycaster();
    raycaster.setFromCamera(pointer, three.camera);
    const ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
    const hit = new THREE.Vector3();
    if (!raycaster.ray.intersectPlane(ground, hit)) return null;
    hit.y = 0.45;
    return hit;
  };

  ui.threeSceneHost.addEventListener("pointerdown", (event) => {
    if (event.button !== 0) return;
    three.cameraMode = "orbit";
    ensureOrbitTarget();
    three.orbitDragging = true;
    three.orbitLastPointer = { x: event.clientX, y: event.clientY };
    ui.threeSceneHost.classList.add("is-orbiting");
    ui.threeSceneHost.setPointerCapture(event.pointerId);
  });

  ui.threeSceneHost.addEventListener("pointermove", (event) => {
    if (!three.orbitDragging || !three.orbitLastPointer) return;
    const dx = event.clientX - three.orbitLastPointer.x;
    const dy = event.clientY - three.orbitLastPointer.y;
    three.orbitLastPointer = { x: event.clientX, y: event.clientY };
    three.orbitYaw -= dx * 0.006;
    three.orbitPitch = clamp(three.orbitPitch + dy * 0.0045, THREE_ORBIT_MIN_PITCH, THREE_ORBIT_MAX_PITCH);
    updateOrbitCamera({ immediate: true });
  });

  const stopDrag = (event) => {
    if (!three.orbitDragging) return;
    three.orbitDragging = false;
    three.orbitLastPointer = null;
    ui.threeSceneHost.classList.remove("is-orbiting");
    if (event?.pointerId !== undefined && ui.threeSceneHost.hasPointerCapture(event.pointerId)) {
      ui.threeSceneHost.releasePointerCapture(event.pointerId);
    }
  };
  ui.threeSceneHost.addEventListener("pointerup", stopDrag);
  ui.threeSceneHost.addEventListener("pointercancel", stopDrag);
  ui.threeSceneHost.addEventListener("lostpointercapture", stopDrag);

  ui.threeSceneHost.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      three.cameraMode = "orbit";
      const target = ensureOrbitTarget();
      const cursorTarget = cursorGroundPoint(event);
      const previousDistance = three.orbitDistance;
      three.orbitDistance = clamp(
        three.orbitDistance + Math.sign(event.deltaY) * 0.35,
        THREE_ORBIT_MIN_DISTANCE,
        THREE_ORBIT_MAX_DISTANCE,
      );
      if (cursorTarget && previousDistance > 0) {
        const zoomShift = clamp(1 - three.orbitDistance / previousDistance, -0.22, 0.42);
        target.lerp(cursorTarget, zoomShift);
      }
      updateOrbitCamera({ immediate: true });
    },
    { passive: false },
  );

  ui.threeSceneHost.addEventListener("dblclick", () => {
    three.cameraMode = "follow";
    three.cameraHeadingRad = null;
    three.cameraLookAt = null;
    three.orbitTarget = null;
    syncRobotCamera(robotDisplayPos(), appState.scene.threeHeadingRad || 0, { immediate: true });
    appendTechLog("[view] 已恢复机器人跟随视角");
  });
}

function computeThreeOrigin(world) {
  const minX = Math.min(...world.rooms.map((room) => room.position2d.x));
  const minY = Math.min(...world.rooms.map((room) => room.position2d.y));
  const maxX = Math.max(...world.rooms.map((room) => room.position2d.x + room.position2d.w));
  const maxY = Math.max(...world.rooms.map((room) => room.position2d.y + room.position2d.h));
  return {
    x: (minX + maxX) / 2,
    y: (minY + maxY) / 2,
  };
}

function worldToThree(pos, height = 0) {
  const origin = appState.three.origin;
  return new THREE.Vector3((pos.x - origin.x) * THREE_SCALE, height, (pos.y - origin.y) * THREE_SCALE);
}

function setObjectThreePosition(object, pos, height = 0) {
  if (!object || !pos) return;
  object.position.copy(worldToThree(pos, height));
}

function robotDisplayPos() {
  return appState.scene.robotVisualPos || appState.scene.robotPos;
}

function shortestAngleDelta(from, to) {
  return Math.atan2(Math.sin(to - from), Math.cos(to - from));
}

function dampAngle(current, target, amount) {
  if (current === null || current === undefined) return target;
  return current + shortestAngleDelta(current, target) * amount;
}

function clamp(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function makeThreeMaterial(color, options = {}) {
  return new THREE.MeshStandardMaterial({
    color,
    roughness: options.roughness ?? 0.68,
    metalness: options.metalness ?? 0.04,
    transparent: options.transparent ?? false,
    opacity: options.opacity ?? 1,
  });
}

function roomByName(name) {
  return appState.world?.rooms.find((room) => room.name === name || room.id === name) || null;
}

function openingCenter(room, opening) {
  const p = room.position2d;
  const offset = Math.min(1, Math.max(0, Number(opening.offset ?? 0.5)));
  if (opening.wall === "top") return { x: p.x + p.w * offset, y: p.y };
  if (opening.wall === "bottom") return { x: p.x + p.w * offset, y: p.y + p.h };
  if (opening.wall === "left") return { x: p.x, y: p.y + p.h * offset };
  return { x: p.x + p.w, y: p.y + p.h * offset };
}

function isHorizontalWall(wall) {
  return wall === "top" || wall === "bottom";
}

function rectFromBounds(x1, y1, x2, y2) {
  const x = Math.min(x1, x2);
  const y = Math.min(y1, y2);
  return { x, y, w: Math.abs(x2 - x1), h: Math.abs(y2 - y1) };
}

function inflateRect(rect, amount) {
  return {
    x: rect.x - amount,
    y: rect.y - amount,
    w: rect.w + amount * 2,
    h: rect.h + amount * 2,
  };
}

function pointInRect(point, rect) {
  return point.x >= rect.x && point.x <= rect.x + rect.w && point.y >= rect.y && point.y <= rect.y + rect.h;
}

function rectForLineSegment(from, to, thickness) {
  if (Math.abs(from.x - to.x) >= Math.abs(from.y - to.y)) {
    return rectFromBounds(from.x, from.y - thickness / 2, to.x, to.y + thickness / 2);
  }
  return rectFromBounds(from.x - thickness / 2, from.y, to.x + thickness / 2, to.y);
}

function rectCenter(rect) {
  return { x: rect.x + rect.w / 2, y: rect.y + rect.h / 2 };
}

function resolveDoors(world) {
  return (world.doors || []).map((door) => {
    const openings = (door.openings || [])
      .map((opening) => {
        const room = roomByName(opening.room);
        if (!room) return null;
        const center = openingCenter(room, opening);
        return {
          ...opening,
          doorId: door.id,
          width: door.width,
          room: room.name,
          center,
          horizontal: isHorizontalWall(opening.wall),
        };
      })
      .filter(Boolean);

    const connectors = [];
    for (let i = 0; i < openings.length - 1; i += 1) {
      const a = openings[i].center;
      const b = openings[i + 1].center;
      connectors.push(rectForLineSegment(a, b, door.width));
    }

    return { ...door, openings, connectors };
  });
}

function doorGapsForRoom(room, wall, resolvedDoors) {
  const gaps = [];
  resolvedDoors.forEach((door) => {
    door.openings.forEach((opening) => {
      if (opening.room !== room.name || opening.wall !== wall) return;
      const half = door.width / 2;
      const axis = isHorizontalWall(wall) ? opening.center.x : opening.center.y;
      gaps.push({ start: axis - half, end: axis + half, opening, door });
    });
  });
  return gaps.sort((a, b) => a.start - b.start);
}

function getRoomWallsWithDoorGaps(room, resolvedDoors = resolveDoors(appState.world)) {
  const p = room.position2d;
  const walls = [
    { wall: "top", fixed: p.y, start: p.x, end: p.x + p.w },
    { wall: "right", fixed: p.x + p.w, start: p.y, end: p.y + p.h },
    { wall: "bottom", fixed: p.y + p.h, start: p.x, end: p.x + p.w },
    { wall: "left", fixed: p.x, start: p.y, end: p.y + p.h },
  ];

  const segments = [];
  walls.forEach((edge) => {
    let cursor = edge.start;
    const gaps = doorGapsForRoom(room, edge.wall, resolvedDoors);
    gaps.forEach((gap) => {
      const gapStart = Math.max(edge.start, gap.start);
      const gapEnd = Math.min(edge.end, gap.end);
      if (gapStart - cursor > 1) segments.push(createWallSegment(room, edge, cursor, gapStart));
      cursor = Math.max(cursor, gapEnd);
    });
    if (edge.end - cursor > 1) segments.push(createWallSegment(room, edge, cursor, edge.end));
  });
  return segments;
}

function createWallSegment(room, edge, start, end) {
  const horizontal = isHorizontalWall(edge.wall);
  const from = horizontal ? { x: start, y: edge.fixed } : { x: edge.fixed, y: start };
  const to = horizontal ? { x: end, y: edge.fixed } : { x: edge.fixed, y: end };
  return {
    room: room.name,
    wall: edge.wall,
    from,
    to,
    horizontal,
    rect: rectForLineSegment(from, to, NAV_WALL_THICKNESS),
  };
}

function furnitureObstacleSize(item) {
  const type = furnitureType(item);
  const sizes = {
    bed: { w: 150, h: 95 },
    sofa: { w: 130, h: 75 },
    table: { w: 90, h: 70 },
    desk: { w: 90, h: 70 },
    shelf: { w: 90, h: 55 },
    generic: { w: 80, h: 60 },
  };
  return sizes[type] || sizes.generic;
}

function buildNavigationState(world) {
  if (!world) return;
  const doors = resolveDoors(world);
  const wallSegments = world.rooms.flatMap((room) => getRoomWallsWithDoorGaps(room, doors));
  const walkableAreas = world.rooms.map((room) => ({ ...room.position2d, kind: "room", name: room.name }));

  doors.forEach((door) => {
    door.connectors.forEach((rect) => walkableAreas.push({ ...rect, kind: "connector", name: door.name }));
  });

  const publicPoints = [];
  doors.forEach((door) => {
    door.openings
      .filter((opening) => opening.wall === "bottom")
      .forEach((opening) => publicPoints.push(opening.center));
  });
  world.persons.forEach((person) => publicPoints.push(person.position2d));
  if (publicPoints.length > 1) {
    const minX = Math.min(...publicPoints.map((p) => p.x)) - 70;
    const maxX = Math.max(...publicPoints.map((p) => p.x)) + 70;
    const minY = Math.min(...publicPoints.map((p) => p.y)) - 20;
    const maxY = Math.max(...publicPoints.map((p) => p.y)) + 70;
    walkableAreas.push({ x: minX, y: minY, w: maxX - minX, h: maxY - minY, kind: "public", name: "公共通行区" });
  }

  const obstacles = wallSegments.map((segment) => ({
    ...inflateRect(segment.rect, NAV_ROBOT_RADIUS),
    kind: "wall",
  }));
  world.landmarks.forEach((item) => {
    const size = furnitureObstacleSize(item);
    obstacles.push(
      inflateRect(
        {
          x: item.position2d.x - size.w / 2,
          y: item.position2d.y - size.h / 2,
          w: size.w,
          h: size.h,
        },
        NAV_ROBOT_RADIUS,
      ),
    );
  });

  appState.navigation = {
    doors,
    wallSegments,
    obstacles,
    walkableAreas,
    grid: buildNavigationGrid(walkableAreas, obstacles),
  };
}

function pointIsWalkable(point, walkableAreas = appState.navigation.walkableAreas, obstacles = appState.navigation.obstacles) {
  return walkableAreas.some((area) => pointInRect(point, area)) && !obstacles.some((obstacle) => pointInRect(point, obstacle));
}

function buildNavigationGrid(walkableAreas, obstacles) {
  if (!walkableAreas.length) return null;
  const minX = Math.floor((Math.min(...walkableAreas.map((area) => area.x)) - NAV_GRID_SIZE) / NAV_GRID_SIZE) * NAV_GRID_SIZE;
  const minY = Math.floor((Math.min(...walkableAreas.map((area) => area.y)) - NAV_GRID_SIZE) / NAV_GRID_SIZE) * NAV_GRID_SIZE;
  const maxX = Math.ceil((Math.max(...walkableAreas.map((area) => area.x + area.w)) + NAV_GRID_SIZE) / NAV_GRID_SIZE) * NAV_GRID_SIZE;
  const maxY = Math.ceil((Math.max(...walkableAreas.map((area) => area.y + area.h)) + NAV_GRID_SIZE) / NAV_GRID_SIZE) * NAV_GRID_SIZE;
  return { minX, minY, maxX, maxY, gridSize: NAV_GRID_SIZE, walkableAreas, obstacles };
}

function snapToCell(point, grid = appState.navigation.grid) {
  if (!point || !grid) return null;
  return {
    x: Math.round((point.x - grid.minX) / grid.gridSize) * grid.gridSize + grid.minX,
    y: Math.round((point.y - grid.minY) / grid.gridSize) * grid.gridSize + grid.minY,
  };
}

function cellKey(point) {
  return `${point.x},${point.y}`;
}

function nearestWalkablePoint(point) {
  const grid = appState.navigation.grid;
  if (!point || !grid) return point;
  if (pointIsWalkable(point)) return point;
  const start = snapToCell(point, grid);
  const queue = [start];
  const seen = new Set([cellKey(start)]);
  const dirs = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
    [1, 1],
    [1, -1],
    [-1, 1],
    [-1, -1],
  ];
  while (queue.length) {
    const cur = queue.shift();
    if (pointIsWalkable(cur)) return cur;
    for (const [dx, dy] of dirs) {
      const next = { x: cur.x + dx * grid.gridSize, y: cur.y + dy * grid.gridSize };
      if (next.x < grid.minX || next.x > grid.maxX || next.y < grid.minY || next.y > grid.maxY) continue;
      const key = cellKey(next);
      if (seen.has(key)) continue;
      seen.add(key);
      queue.push(next);
    }
  }
  return point;
}

function heuristic(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function reconstructPath(cameFrom, currentKey) {
  const path = [];
  let key = currentKey;
  while (key) {
    const [x, y] = key.split(",").map(Number);
    path.push({ x, y });
    key = cameFrom.get(key);
  }
  return path.reverse();
}

function findPathAStar(from, to) {
  const grid = appState.navigation.grid;
  if (!grid) return null;
  const start = nearestWalkablePoint(from);
  const goal = nearestWalkablePoint(to);
  let startCell = snapToCell(start, grid);
  let goalCell = snapToCell(goal, grid);
  if (startCell && !pointIsWalkable(startCell)) startCell = nearestWalkablePoint(startCell);
  if (goalCell && !pointIsWalkable(goalCell)) goalCell = nearestWalkablePoint(goalCell);
  if (!startCell || !goalCell || !pointIsWalkable(startCell) || !pointIsWalkable(goalCell)) return null;

  const open = new Map([[cellKey(startCell), startCell]]);
  const cameFrom = new Map();
  const gScore = new Map([[cellKey(startCell), 0]]);
  const fScore = new Map([[cellKey(startCell), heuristic(startCell, goalCell)]]);
  const dirs = [
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
    [1, 1],
    [1, -1],
    [-1, 1],
    [-1, -1],
  ];

  while (open.size) {
    let currentKey = null;
    let current = null;
    let best = Infinity;
    open.forEach((point, key) => {
      const score = fScore.get(key) ?? Infinity;
      if (score < best) {
        best = score;
        currentKey = key;
        current = point;
      }
    });

    if (currentKey === cellKey(goalCell)) {
      const path = reconstructPath(cameFrom, currentKey);
      path[0] = start;
      if (Math.hypot(from.x - start.x, from.y - start.y) > 1) {
        path.unshift(from);
      }
      path[path.length - 1] = goal;
      return smoothPath(path);
    }

    open.delete(currentKey);
    for (const [dx, dy] of dirs) {
      const neighbor = { x: current.x + dx * grid.gridSize, y: current.y + dy * grid.gridSize };
      if (neighbor.x < grid.minX || neighbor.x > grid.maxX || neighbor.y < grid.minY || neighbor.y > grid.maxY) continue;
      if (!pointIsWalkable(neighbor)) continue;
      const neighborKey = cellKey(neighbor);
      const tentativeG = (gScore.get(currentKey) ?? Infinity) + Math.hypot(dx, dy) * grid.gridSize;
      if (tentativeG >= (gScore.get(neighborKey) ?? Infinity)) continue;
      cameFrom.set(neighborKey, currentKey);
      gScore.set(neighborKey, tentativeG);
      fScore.set(neighborKey, tentativeG + heuristic(neighbor, goalCell));
      open.set(neighborKey, neighbor);
    }
  }
  return null;
}

function hasLineOfSight(a, b) {
  const dist = Math.max(1, Math.hypot(a.x - b.x, a.y - b.y));
  const steps = Math.ceil(dist / (NAV_GRID_SIZE / 2));
  for (let i = 0; i <= steps; i += 1) {
    const t = i / steps;
    const p = { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
    if (!pointIsWalkable(p)) return false;
  }
  return true;
}

function smoothPath(path) {
  if (!path || path.length <= 2) return path;
  const result = [path[0]];
  let anchor = 0;
  while (anchor < path.length - 1) {
    let next = path.length - 1;
    while (next > anchor + 1 && !hasLineOfSight(path[anchor], path[next])) next -= 1;
    result.push(path[next]);
    anchor = next;
  }
  return result;
}

function buildNavigationPath(from, to) {
  if (!from || !to) return null;
  if (!appState.navigation.grid) buildNavigationState(appState.world);
  const path = findPathAStar(from, to);
  if (path && path.length >= 2) return path;
  appendTechLog("[warn] A* 未找到可通行路径，降级为直线动画");
  return [from, to];
}

function rectToProjectedPolygonFromRect(rect) {
  return [
    { x: rect.x, y: rect.y },
    { x: rect.x + rect.w, y: rect.y },
    { x: rect.x + rect.w, y: rect.y + rect.h },
    { x: rect.x, y: rect.y + rect.h },
  ].map(projectPoint);
}

function addRoomMeshes(group, room) {
  const w = room.position2d.w * THREE_SCALE;
  const h = room.position2d.h * THREE_SCALE;
  const center = worldToThree(roomCenterWorld(room), 0);

  const floor = new THREE.Mesh(new THREE.BoxGeometry(w, 0.05, h), makeThreeMaterial(room.name === "卧室" ? 0x29456f : 0x314767));
  floor.position.copy(center);
  floor.receiveShadow = true;
  group.add(floor);

  getRoomWallsWithDoorGaps(room).forEach((segment) => {
    const length = Math.hypot(segment.to.x - segment.from.x, segment.to.y - segment.from.y) * THREE_SCALE;
    const geometry = segment.horizontal
      ? new THREE.BoxGeometry(length, THREE_WALL_HEIGHT, THREE_WALL_THICKNESS)
      : new THREE.BoxGeometry(THREE_WALL_THICKNESS, THREE_WALL_HEIGHT, length);
    const wall = new THREE.Mesh(geometry, makeThreeMaterial(segment.horizontal ? 0x465f8c : 0x334a75, { opacity: 0.82, transparent: true }));
    wall.position.copy(worldToThree(rectCenter(rectFromBounds(segment.from.x, segment.from.y, segment.to.x, segment.to.y)), THREE_WALL_HEIGHT / 2));
    wall.castShadow = true;
    wall.receiveShadow = true;
    group.add(wall);
  });

  appState.navigation.doors.forEach((door) => {
    door.openings
      .filter((opening) => opening.room === room.name)
      .forEach((opening) => {
        const geometry = opening.horizontal
          ? new THREE.BoxGeometry(door.width * THREE_SCALE, 0.035, 0.18)
          : new THREE.BoxGeometry(0.18, 0.035, door.width * THREE_SCALE);
        const threshold = new THREE.Mesh(geometry, makeThreeMaterial(0x58e6aa, { opacity: 0.62, transparent: true }));
        threshold.position.copy(worldToThree(opening.center, 0.04));
        group.add(threshold);
      });
  });
}

function createFurnitureMesh(item) {
  const type = furnitureType(item);
  const [w, h, d] = furnitureDims(item);
  const mesh = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), makeThreeMaterial(FURNITURE_COLORS_BY_TYPE[type] || FURNITURE_COLORS_BY_TYPE.generic));
  setObjectThreePosition(mesh, item.position2d, h / 2 + 0.03);
  mesh.castShadow = true;
  mesh.receiveShadow = true;
  return mesh;
}

function createObjectMesh(item) {
  const mesh = new THREE.Mesh(new THREE.SphereGeometry(0.12, 20, 14), makeThreeMaterial(0x5ff0b1));
  const display = objectThreeDisplayPos(item.name);
  setObjectThreePosition(mesh, display?.pos || item.position2d, display?.height ?? 0.25);
  mesh.castShadow = true;
  mesh.userData.baseColor = 0x5ff0b1;
  mesh.userData.activeColor = 0xffd166;
  mesh.userData.deliveredColor = 0x8ef6ff;
  return mesh;
}

function createPersonMesh(item) {
  const group = new THREE.Group();
  const skin = makeThreeMaterial(0xffc2a1, { roughness: 0.72 });
  const shirt = makeThreeMaterial(0x58e6aa, { roughness: 0.66 });
  const pants = makeThreeMaterial(0x263a5f, { roughness: 0.7 });

  const torso = new THREE.Mesh(new THREE.CapsuleGeometry(0.17, 0.38, 6, 12), shirt);
  torso.position.y = 0.48;
  torso.castShadow = true;
  group.add(torso);

  const head = new THREE.Mesh(new THREE.SphereGeometry(0.14, 20, 14), skin);
  head.position.y = 0.86;
  head.castShadow = true;
  group.add(head);

  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.06, 0.08, 12), skin);
  neck.position.y = 0.69;
  group.add(neck);

  const armGeometry = new THREE.CapsuleGeometry(0.045, 0.34, 5, 10);
  const leftArm = new THREE.Mesh(armGeometry, skin);
  leftArm.position.set(-0.24, 0.48, 0.02);
  leftArm.rotation.z = -0.22;
  leftArm.castShadow = true;
  group.add(leftArm);

  const rightArm = new THREE.Mesh(armGeometry.clone(), skin);
  rightArm.position.set(0.24, 0.48, 0.02);
  rightArm.rotation.z = 0.22;
  rightArm.castShadow = true;
  group.add(rightArm);

  const legGeometry = new THREE.CapsuleGeometry(0.055, 0.36, 5, 10);
  const leftLeg = new THREE.Mesh(legGeometry, pants);
  leftLeg.position.set(-0.08, 0.17, 0);
  leftLeg.castShadow = true;
  group.add(leftLeg);

  const rightLeg = new THREE.Mesh(legGeometry.clone(), pants);
  rightLeg.position.set(0.08, 0.17, 0);
  rightLeg.castShadow = true;
  group.add(rightLeg);

  const face = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.035, 0.012), makeThreeMaterial(0x172030));
  face.position.set(0, 0.88, 0.13);
  group.add(face);

  setObjectThreePosition(group, item.position2d, 0);
  return group;
}

function createRobotMesh() {
  const group = new THREE.Group();
  const shell = makeThreeMaterial(0x8fc5ff, { metalness: 0.18, roughness: 0.38 });
  const joint = makeThreeMaterial(0x2d456d, { metalness: 0.22, roughness: 0.46 });
  const glow = makeThreeMaterial(0x58e6aa, { metalness: 0.04, roughness: 0.24 });

  const body = new THREE.Mesh(new THREE.BoxGeometry(0.34, 0.42, 0.24), shell);
  body.position.y = 0.45;
  body.castShadow = true;
  group.add(body);

  const chestLight = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.06, 0.014), glow);
  chestLight.position.set(0, 0.48, 0.127);
  group.add(chestLight);

  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.07, 0.08, 0.08, 16), joint);
  neck.position.y = 0.7;
  group.add(neck);

  const head = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.24, 0.24), makeThreeMaterial(0xb7dcff, { metalness: 0.12, roughness: 0.36 }));
  head.position.y = 0.86;
  head.castShadow = true;
  group.add(head);

  const screen = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.08, 0.014), makeThreeMaterial(0x101827));
  screen.position.set(0, 0.88, 0.127);
  group.add(screen);

  const eyeLeft = new THREE.Mesh(new THREE.SphereGeometry(0.018, 10, 8), glow);
  eyeLeft.position.set(-0.055, 0.89, 0.138);
  group.add(eyeLeft);
  const eyeRight = new THREE.Mesh(new THREE.SphereGeometry(0.018, 10, 8), glow);
  eyeRight.position.set(0.055, 0.89, 0.138);
  group.add(eyeRight);

  const armGeometry = new THREE.CapsuleGeometry(0.045, 0.34, 5, 10);
  const leftArm = new THREE.Mesh(armGeometry, joint);
  leftArm.position.set(-0.25, 0.45, 0);
  leftArm.rotation.z = -0.18;
  leftArm.castShadow = true;
  group.add(leftArm);

  const rightArm = new THREE.Mesh(armGeometry.clone(), joint);
  rightArm.position.set(0.25, 0.45, 0);
  rightArm.rotation.z = 0.18;
  rightArm.castShadow = true;
  group.add(rightArm);

  const handGeometry = new THREE.SphereGeometry(0.06, 12, 8);
  const leftHand = new THREE.Mesh(handGeometry, glow);
  leftHand.position.set(-0.29, 0.25, 0.04);
  group.add(leftHand);
  const rightHand = new THREE.Mesh(handGeometry.clone(), glow);
  rightHand.position.set(0.29, 0.25, 0.04);
  group.add(rightHand);

  const legGeometry = new THREE.CapsuleGeometry(0.055, 0.28, 5, 10);
  const leftLeg = new THREE.Mesh(legGeometry, joint);
  leftLeg.position.set(-0.1, 0.16, 0);
  leftLeg.castShadow = true;
  group.add(leftLeg);

  const rightLeg = new THREE.Mesh(legGeometry.clone(), joint);
  rightLeg.position.set(0.1, 0.16, 0);
  rightLeg.castShadow = true;
  group.add(rightLeg);

  const footGeometry = new THREE.BoxGeometry(0.14, 0.045, 0.22);
  const leftFoot = new THREE.Mesh(footGeometry, shell);
  leftFoot.position.set(-0.1, 0.025, 0.04);
  leftFoot.castShadow = true;
  group.add(leftFoot);
  const rightFoot = new THREE.Mesh(footGeometry.clone(), shell);
  rightFoot.position.set(0.1, 0.025, 0.04);
  rightFoot.castShadow = true;
  group.add(rightFoot);

  return group;
}

function drawRoundedRect(context, x, y, width, height, radius) {
  const r = Math.min(radius, width / 2, height / 2);
  context.beginPath();
  context.moveTo(x + r, y);
  context.lineTo(x + width - r, y);
  context.quadraticCurveTo(x + width, y, x + width, y + r);
  context.lineTo(x + width, y + height - r);
  context.quadraticCurveTo(x + width, y + height, x + width - r, y + height);
  context.lineTo(x + r, y + height);
  context.quadraticCurveTo(x, y + height, x, y + height - r);
  context.lineTo(x, y + r);
  context.quadraticCurveTo(x, y, x + r, y);
  context.closePath();
}

function createLabelTexture(text, accentColor = "#58e6aa") {
  const canvas = document.createElement("canvas");
  const context = canvas.getContext("2d");
  const pixelRatio = Math.min(2, window.devicePixelRatio || 1);
  const width = 256;
  const height = 96;
  canvas.width = width * pixelRatio;
  canvas.height = height * pixelRatio;
  context.scale(pixelRatio, pixelRatio);
  context.clearRect(0, 0, width, height);

  context.fillStyle = "rgba(9, 15, 28, 0.84)";
  context.strokeStyle = accentColor;
  context.lineWidth = 2;
  drawRoundedRect(context, 14, 18, width - 28, 48, 16);
  context.fill();
  context.stroke();

  context.font = '700 24px "Inter", "Noto Sans SC", sans-serif';
  context.textAlign = "center";
  context.textBaseline = "middle";
  context.fillStyle = "#f5fbff";
  context.fillText(text, width / 2, 42, width - 48);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.needsUpdate = true;
  return texture;
}

function createSceneLabel({ text, type, color = "#58e6aa" }) {
  const group = new THREE.Group();
  const pinColor = new THREE.Color(color).getHex();
  const pin = new THREE.Mesh(
    new THREE.ConeGeometry(0.055, 0.18, 18),
    makeThreeMaterial(pinColor, { roughness: 0.32 }),
  );
  pin.material.depthTest = false;
  pin.material.depthWrite = false;
  pin.rotation.x = Math.PI;
  pin.position.y = -0.12;
  pin.renderOrder = 9;
  group.add(pin);

  const texture = createLabelTexture(text, color);
  const sprite = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: texture,
      transparent: true,
      depthTest: false,
      depthWrite: false,
    }),
  );
  sprite.position.y = 0.12;
  sprite.scale.set(0.78, 0.3, 1);
  sprite.renderOrder = 10;
  group.add(sprite);

  group.userData = { text, type, color, pinColor, active: false, pin, sprite };
  return group;
}

function setLabelPosition(label, pos, height) {
  if (!label || !pos) return;
  label.position.copy(worldToThree(pos, height));
  const camera = appState.three.camera;
  if (camera) {
    const distance = label.position.distanceTo(camera.position);
    label.scale.setScalar(clamp(distance / 4.8, 0.82, 1.45));
  }
}

function labelHeight(type, name) {
  if (type === "robot" || type === "person") return 1.18;
  if (type === "landmark") return 0.72;
  if (type === "object") {
    const carried = appState.scene.graspedObjects.has(name) && !appState.scene.deliveredObjects.has(name);
    return carried ? 0.98 : 0.58;
  }
  return 0.7;
}

function setLabelActive(label, active) {
  if (!label || label.userData.active === active) return;
  label.userData.active = active;
  const color = active ? "#ffd166" : label.userData.color;
  const oldMap = label.userData.sprite.material.map;
  label.userData.sprite.material.map = createLabelTexture(label.userData.text, color);
  label.userData.sprite.material.needsUpdate = true;
  if (oldMap) oldMap.dispose();
  label.userData.pin.material.color.set(active ? 0xffd166 : label.userData.pinColor);
}

function syncThreeLabels() {
  const three = appState.three;
  if (!three.worldGroup) return;

  const robotLabel = three.meshes.labels.get("robot");
  setLabelPosition(robotLabel, robotDisplayPos(), labelHeight("robot"));
  setLabelActive(robotLabel, false);

  appState.world?.persons.forEach((person) => {
    const label = three.meshes.labels.get(`person:${person.id}`);
    setLabelPosition(label, person.position2d, labelHeight("person"));
    setLabelActive(label, false);
  });

  appState.world?.landmarks.forEach((item) => {
    const label = three.meshes.labels.get(`landmark:${item.name}`);
    setLabelPosition(label, item.position2d, labelHeight("landmark"));
    setLabelActive(label, appState.scene.detectedLandmarks.has(item.name));
  });

  appState.world?.objects.forEach((item) => {
    const label = three.meshes.labels.get(`object:${item.name}`);
    const display = objectThreeDisplayPos(item.name);
    setLabelPosition(label, display?.pos || item.position2d, (display?.height ?? 0.25) + 0.42);
    setLabelActive(label, appState.scene.detectedObjects.has(item.name) || appState.scene.graspedObjects.has(item.name));
    if (label) label.visible = true;
  });
}

function buildThreeWorld() {
  if (!appState.world) return;
  initThreeScene();
  disposeThreeWorld();
  buildNavigationState(appState.world);

  const three = appState.three;
  const group = new THREE.Group();
  three.origin = computeThreeOrigin(appState.world);
  three.cameraHeadingRad = null;
  three.cameraLookAt = null;

  appState.world.rooms.forEach((room) => addRoomMeshes(group, room));
  appState.world.landmarks.forEach((item) => {
    const mesh = createFurnitureMesh(item);
    group.add(mesh);
    three.meshes.landmarks.set(item.name, mesh);
    const label = createSceneLabel({ text: item.name, type: "landmark", color: "#7ab1ff" });
    group.add(label);
    three.meshes.labels.set(`landmark:${item.name}`, label);
  });
  appState.world.objects.forEach((item) => {
    const mesh = createObjectMesh(item);
    group.add(mesh);
    three.meshes.objects.set(item.name, mesh);
    const label = createSceneLabel({ text: item.name, type: "object", color: "#5ff0b1" });
    group.add(label);
    three.meshes.labels.set(`object:${item.name}`, label);
  });
  appState.world.persons.forEach((item) => {
    const mesh = createPersonMesh(item);
    group.add(mesh);
    three.meshes.persons.set(item.id, mesh);
    three.meshes.persons.set(item.name, mesh);
    const label = createSceneLabel({ text: item.name, type: "person", color: "#58e6aa" });
    group.add(label);
    three.meshes.labels.set(`person:${item.id}`, label);
  });

  const robot = createRobotMesh();
  group.add(robot);
  three.meshes.robot = robot;
  const robotLabel = createSceneLabel({ text: appState.world.robot?.name || "机器人", type: "robot", color: "#8fc5ff" });
  group.add(robotLabel);
  three.meshes.labels.set("robot", robotLabel);
  three.worldGroup = group;
  three.scene.add(group);
  updateThreeSceneState();
  syncRobotCamera(robotDisplayPos(), appState.scene.threeHeadingRad || 0, { immediate: true });
}

function updateThreeSceneState() {
  const three = appState.three;
  if (!three.worldGroup) return;

  three.meshes.landmarks.forEach((mesh, name) => {
    mesh.material.color.setHex(appState.scene.detectedLandmarks.has(name) ? 0xffd166 : 0x7288a9);
  });

  three.meshes.objects.forEach((mesh, name) => {
    const display = objectThreeDisplayPos(name);
    setObjectThreePosition(mesh, display?.pos, display?.height ?? 0.25);
    const delivered = appState.scene.deliveredObjects.has(name);
    const detected = appState.scene.detectedObjects.has(name);
    mesh.material.color.setHex(delivered ? mesh.userData.deliveredColor : detected ? mesh.userData.activeColor : mesh.userData.baseColor);
    mesh.scale.setScalar(appState.scene.graspedObjects.has(name) && !delivered ? 0.82 : 1);
  });

  if (three.meshes.robot && three.tweenRafId === null) {
    setObjectThreePosition(three.meshes.robot, robotDisplayPos(), 0);
    three.meshes.robot.rotation.y = appState.scene.threeHeadingRad || 0;
    syncRobotCamera();
  }
  syncThreeLabels();
}

function updateOrbitCamera(options = {}) {
  const three = appState.three;
  if (!three.camera) return;
  const target = three.orbitTarget || worldToThree(robotDisplayPos(), 0.45);
  const yaw = three.orbitYaw;
  const pitch = three.orbitPitch;
  const distance = three.orbitDistance;
  const cameraPos = new THREE.Vector3(
    target.x + Math.sin(yaw) * Math.cos(pitch) * distance,
    target.y + Math.sin(pitch) * distance,
    target.z + Math.cos(yaw) * Math.cos(pitch) * distance,
  );
  const lookAt = new THREE.Vector3(target.x, target.y + 0.1, target.z);
  if (options.immediate || !three.cameraLookAt) {
    three.camera.position.copy(cameraPos);
    three.cameraLookAt = lookAt.clone();
  } else {
    three.camera.position.lerp(cameraPos, THREE_CAMERA_POSITION_LERP);
    three.cameraLookAt.lerp(lookAt, THREE_CAMERA_LOOK_LERP);
  }
  three.camera.lookAt(three.cameraLookAt);
}

function syncRobotCamera(pos = robotDisplayPos(), headingRad = appState.scene.threeHeadingRad || 0, options = {}) {
  const three = appState.three;
  if (!three.camera || !pos) return;
  if (three.cameraMode === "orbit" && !options.immediateFollow) {
    updateOrbitCamera(options);
    return;
  }
  const immediate = !!options.immediate || three.cameraHeadingRad === null || !three.cameraLookAt;
  three.cameraHeadingRad = immediate ? headingRad : dampAngle(three.cameraHeadingRad, headingRad, THREE_TURN_LERP);

  const target = worldToThree(pos, 0.45);
  const forward = new THREE.Vector3(Math.sin(three.cameraHeadingRad), 0, Math.cos(three.cameraHeadingRad));
  const behind = target.clone().addScaledVector(forward, -2.5);
  const targetCameraPos = new THREE.Vector3(behind.x, target.y + 1.75, behind.z);
  const targetLookAt = new THREE.Vector3(target.x + forward.x * 1.3, target.y + 0.15, target.z + forward.z * 1.3);

  if (immediate) {
    three.camera.position.copy(targetCameraPos);
    three.cameraLookAt = targetLookAt.clone();
  } else {
    three.camera.position.lerp(targetCameraPos, THREE_CAMERA_POSITION_LERP);
    three.cameraLookAt.lerp(targetLookAt, THREE_CAMERA_LOOK_LERP);
  }
  three.camera.lookAt(three.cameraLookAt);
}

function setThreeScanning(on) {
  const three = appState.three;
  const robot = three.meshes.robot;
  if (!three.worldGroup || !robot) return;

  if (!on) {
    if (three.meshes.scanCone) {
      robot.remove(three.meshes.scanCone);
      disposeObject3D(three.meshes.scanCone);
      three.meshes.scanCone = null;
    }
    return;
  }

  if (three.meshes.scanCone) return;
  const cone = new THREE.Mesh(
    new THREE.ConeGeometry(0.52, 1.45, 32, 1, true),
    makeThreeMaterial(0x58e6aa, { opacity: 0.2, transparent: true, roughness: 0.35 }),
  );
  cone.rotation.x = -Math.PI / 2;
  cone.position.set(0, 0.42, 0.86);
  robot.add(cone);
  three.meshes.scanCone = cone;
}

function flashThreeTarget(worldPos) {
  if (!appState.three.worldGroup || !worldPos) return;
  const marker = new THREE.Mesh(
    new THREE.SphereGeometry(0.2, 20, 14),
    makeThreeMaterial(0x9dffce, { opacity: 0.78, transparent: true }),
  );
  setObjectThreePosition(marker, worldPos, 0.45);
  appState.three.worldGroup.add(marker);
  appState.three.meshes.highlights.push(marker);
  const timerId = window.setTimeout(() => {
    marker.parent?.remove(marker);
    disposeObject3D(marker);
    appState.three.meshes.highlights = appState.three.meshes.highlights.filter((x) => x !== marker);
  }, 800);
  appState.three.effectTimers.push(timerId);
}

function spawnThreeArrivalPulse(worldPos) {
  if (!appState.three.worldGroup || !worldPos) return;
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(0.22, 0.018, 8, 36),
    makeThreeMaterial(0x7ab1ff, { opacity: 0.76, transparent: true }),
  );
  ring.rotation.x = Math.PI / 2;
  setObjectThreePosition(ring, worldPos, 0.06);
  appState.three.worldGroup.add(ring);
  appState.three.meshes.highlights.push(ring);

  const startedAt = performance.now();
  const animate = (now) => {
    const t = Math.min(1, (now - startedAt) / 600);
    ring.scale.setScalar(1 + t * 2.8);
    ring.material.opacity = 0.76 * (1 - t);
    if (t < 1) {
      requestAnimationFrame(animate);
      return;
    }
    ring.parent?.remove(ring);
    disposeObject3D(ring);
    appState.three.meshes.highlights = appState.three.meshes.highlights.filter((x) => x !== ring);
  };
  requestAnimationFrame(animate);
}

function animateThreeRobot(from, to) {
  const three = appState.three;
  const robot = three.meshes.robot;
  if (!robot || !from || !to) return;

  cancelThreeTweens();
  const fromVec = worldToThree(from, 0);
  const toVec = worldToThree(to, 0);
  const headingRad = appState.scene.threeHeadingRad || 0;
  const speed = Math.max(0.2, Number(appState.playback.speed || 1));
  const duration = Math.round(1000 / speed);
  const startedAt = performance.now();

  const step = (now) => {
    const t = Math.min(1, (now - startedAt) / duration);
    const eased = t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
    robot.position.lerpVectors(fromVec, toVec, eased);
    robot.rotation.y = dampAngle(robot.rotation.y, headingRad, THREE_TURN_LERP);
    syncRobotCamera({ x: from.x + (to.x - from.x) * eased, y: from.y + (to.y - from.y) * eased }, headingRad);
    three.meshes.objects.forEach((mesh, name) => {
      if (appState.scene.graspedObjects.has(name) && !appState.scene.deliveredObjects.has(name)) {
        mesh.position.set(robot.position.x + 0.24, 0.35, robot.position.z - 0.12);
      }
    });
    if (t < 1) {
      three.tweenRafId = requestAnimationFrame(step);
      return;
    }
    three.tweenRafId = null;
    updateThreeSceneState();
  };
  three.tweenRafId = requestAnimationFrame(step);
}

function setRobotVisualPosition(pos, headingFrom = null) {
  if (!pos) return;
  if (headingFrom) setRobotHeading(headingFrom, pos);
  appState.scene.robotVisualPos = { ...pos };
  moveNode(appState.dom.robot, pos);
  appState.dom.robot?.style.setProperty("--heading-deg", `${appState.scene.headingDeg}deg`);
  updateFov();

  const robotMesh = appState.three.meshes.robot;
  if (robotMesh) {
    setObjectThreePosition(robotMesh, pos, 0);
    robotMesh.rotation.y = dampAngle(robotMesh.rotation.y, appState.scene.threeHeadingRad || 0, THREE_TURN_LERP);
    syncRobotCamera(pos, appState.scene.threeHeadingRad || 0);
  }

  appState.dom.objects.forEach((node, name) => {
    if (appState.scene.graspedObjects.has(name) && !appState.scene.deliveredObjects.has(name)) {
      moveNode(node, getObjectDisplayPos(name));
    }
  });
  appState.three.meshes.objects.forEach((mesh, name) => {
    if (appState.scene.graspedObjects.has(name) && !appState.scene.deliveredObjects.has(name) && robotMesh) {
      mesh.position.set(robotMesh.position.x + 0.24, 0.35, robotMesh.position.z - 0.12);
    }
  });
  syncThreeLabels();
}

function animateRobotAlongPath(path, finalLookTarget = null) {
  if (!path || path.length < 2) return;
  cancelThreeTweens();
  const distances = [0];
  for (let i = 1; i < path.length; i += 1) {
    distances[i] = distances[i - 1] + Math.hypot(path[i].x - path[i - 1].x, path[i].y - path[i - 1].y);
  }
  const total = distances[distances.length - 1] || 1;
  const speed = Math.max(0.2, Number(appState.playback.speed || 1));
  const duration = Math.max(700, Math.round((total * 5) / speed));
  const startedAt = performance.now();

  const step = (now) => {
    const t = Math.min(1, (now - startedAt) / duration);
    const targetDistance = total * (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);
    let segmentIndex = 1;
    while (segmentIndex < distances.length - 1 && distances[segmentIndex] < targetDistance) {
      segmentIndex += 1;
    }
    const from = path[segmentIndex - 1];
    const to = path[segmentIndex];
    const segmentLength = Math.max(1, distances[segmentIndex] - distances[segmentIndex - 1]);
    const localT = Math.min(1, Math.max(0, (targetDistance - distances[segmentIndex - 1]) / segmentLength));
    const pos = { x: from.x + (to.x - from.x) * localT, y: from.y + (to.y - from.y) * localT };
    setRobotVisualPosition(pos, from);
    if (t < 1) {
      appState.three.tweenRafId = requestAnimationFrame(step);
      return;
    }
    appState.three.tweenRafId = null;
    const finalPos = { ...path[path.length - 1] };
    appState.scene.robotVisualPos = finalPos;
    appState.scene.robotPos = { ...finalPos };
    if (finalLookTarget) setRobotHeading(finalPos, finalLookTarget);
    renderSceneState();
    appState.dom.robot?.classList.remove("moving");
  };
  appState.three.tweenRafId = requestAnimationFrame(step);
}

function createNode(kind, item, x, y) {
  const node = document.createElement("div");
  node.className = kind;
  setProjectedNodePosition(node, { x, y });
  node.innerHTML = buildNodeLabel(kind, item);
  return node;
}

function createSvgLayer(id) {
  const layer = document.createElementNS("http://www.w3.org/2000/svg", "g");
  layer.setAttribute("id", id);
  ui.sceneSvg.appendChild(layer);
  return layer;
}

function createRoomWall(className, points) {
  const wall = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
  wall.setAttribute("class", `room-wall ${className}`);
  wall.setAttribute("points", points);
  return wall;
}

function renderRoomWalls(room) {
  if (!appState.dom.roomWallLayer) return null;
  const segments = getRoomWallsWithDoorGaps(room);
  const walls = segments.map((segment) => {
    const wall = createRoomWall(segment.wall, polygonPoints(rectToProjectedPolygonFromRect(segment.rect)));
    appState.dom.roomWallLayer.appendChild(wall);
    return wall;
  });
  return walls;
}

function positionRoomWalls(room, walls) {
  if (!walls) return;
  const segments = getRoomWallsWithDoorGaps(room);
  walls.forEach((wall, index) => {
    if (!segments[index]) return;
    wall.setAttribute("points", polygonPoints(rectToProjectedPolygonFromRect(segments[index].rect)));
  });
}

function ensureParticlesLayer() {
  if (appState.dom.particlesLayer) return;
  const layer = document.createElement("div");
  layer.className = "particles-layer";
  ui.sceneInner.appendChild(layer);
  appState.dom.particlesLayer = layer;
}

function enableRoomDrag(dragTargetEl, room) {
  let dragging = false;
  let startWorldPointer = { x: 0, y: 0 };
  let startRoom = { x: 0, y: 0 };
  let children = [];
  dragTargetEl.addEventListener("pointerdown", (e) => {
    if (appState.isSessionRunning) return;

    e.preventDefault();
    dragging = true;
    dragTargetEl.classList.add("is-dragging");
    dragTargetEl.setPointerCapture(e.pointerId);

    startWorldPointer = unprojectPoint(screenPointFromEvent(e));
    startRoom = { x: room.position2d.x, y: room.position2d.y };

    const inRoom = (p) =>
      p.x >= startRoom.x && p.x <= startRoom.x + room.position2d.w &&
      p.y >= startRoom.y && p.y <= startRoom.y + room.position2d.h;

    children = [];
    const lists = [
      [appState.world.landmarks, appState.dom.landmarks],
      [appState.world.objects, appState.dom.objects],
      [appState.world.persons, appState.dom.persons],
    ];
    for (const [items, domMap] of lists) {
      items.forEach((item) => {
        if (!inRoom(item.position2d)) return;
        const dom = domMap.get(item.name) || domMap.get(item.id);
        if (dom) children.push({ item, dom, baseX: item.position2d.x, baseY: item.position2d.y });
      });
    }

    const robot = appState.world.robot;
    if (robot && appState.dom.robot && inRoom(robot.position2d)) {
      children.push({
        item: robot,
        dom: appState.dom.robot,
        baseX: robot.position2d.x,
        baseY: robot.position2d.y,
      });
    }
  });

  dragTargetEl.addEventListener("pointermove", (e) => {
    if (!dragging) return;
    const curWorldPointer = unprojectPoint(screenPointFromEvent(e));
    const dx = curWorldPointer.x - startWorldPointer.x;
    const dy = curWorldPointer.y - startWorldPointer.y;

    room.position2d.x = startRoom.x + dx;
    room.position2d.y = startRoom.y + dy;
    positionRoom(room);

    for (const c of children) {
      c.item.position2d.x = c.baseX + dx;
      c.item.position2d.y = c.baseY + dy;
      if (c.item === appState.world.robot) {
        appState.scene.robotPos = { ...c.item.position2d };
        appState.scene.robotVisualPos = { ...c.item.position2d };
      }
      if (appState.world.objects.includes(c.item)) {
        setProjectedNodePosition(c.dom, getObjectDisplayPos(c.item.name) || c.item.position2d);
      } else {
        setProjectedNodePosition(c.dom, c.item.position2d);
      }
    }
    updateFov();
  });

  const end = () => {
    if (!dragging) return;
    dragging = false;
    dragTargetEl.classList.remove("is-dragging");
    appState.sceneBounds = computeSceneBounds(appState.world);
    renderWorld();
    buildThreeWorld();
    renderSceneState();
    updateFov();
  };
  dragTargetEl.addEventListener("pointerup", end);
  dragTargetEl.addEventListener("pointercancel", end);
  dragTargetEl.addEventListener("lostpointercapture", end);
}

function positionRoom(room) {
  const entry = appState.dom.rooms.get(room.name);
  if (!entry) return;
  entry.floor.setAttribute("points", polygonPoints(rectToProjectedPolygon(room)));
  positionRoomLabel(room, entry.label);
  positionRoomWalls(room, entry.walls);
}

function renderWorld() {
  buildNavigationState(appState.world);
  ui.sceneSvg.innerHTML = "";
  ui.worldLayer.innerHTML = "";
  appState.dom.rooms.clear();
  appState.dom.landmarks.clear();
  appState.dom.objects.clear();
  appState.dom.persons.clear();
  appState.dom.roomFloorLayer = null;
  appState.dom.roomWallLayer = null;
  appState.dom.pathLayer = null;
  appState.dom.fovLayer = null;
  appState.dom.fovCone = null;
  appState.dom.particlesLayer = null;
  appState.scenePaths.forEach((path) => path.remove());
  appState.scenePaths = [];

  appState.dom.roomFloorLayer = createSvgLayer("roomFloorLayer");
  appState.dom.roomWallLayer = createSvgLayer("roomWallLayer");
  appState.dom.pathLayer = createSvgLayer("pathLayer");

  appState.world.rooms.forEach((room) => {
    const floor = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    floor.setAttribute("class", "room-floor");
    floor.dataset.room = room.name;
    floor.setAttribute("points", polygonPoints(rectToProjectedPolygon(room)));
    const label = document.createElement("div");
    label.className = "room-label";
    label.textContent = room.name;
    appState.dom.roomFloorLayer.appendChild(floor);
    ui.worldLayer.appendChild(label);
    const walls = renderRoomWalls(room);
    appState.dom.rooms.set(room.name, { floor, label, walls });
    positionRoomLabel(room, label);
    enableRoomDrag(floor, room);
  });

  appState.world.landmarks.forEach((item) => {
    const node = createFurnitureNode(item);
    ui.worldLayer.appendChild(node);
    appState.dom.landmarks.set(item.name, node);
  });

  appState.world.objects.forEach((item) => {
    const pos = getObjectDisplayPos(item.name) || item.position2d;
    const node = createNode("object", item, pos.x, pos.y);
    ui.worldLayer.appendChild(node);
    appState.dom.objects.set(item.name, node);
  });

  appState.world.persons.forEach((item) => {
    const node = createNode("person", item, item.position2d.x, item.position2d.y);
    ui.worldLayer.appendChild(node);
    appState.dom.persons.set(item.id, node);
    appState.dom.persons.set(item.name, node);
  });

  appState.dom.robot = createNode("robot", appState.world.robot, appState.world.robot.position2d.x, appState.world.robot.position2d.y);
  ui.worldLayer.appendChild(appState.dom.robot);

  ensureFovLayer();
  ensureParticlesLayer();
  updateSceneScale();
}

function ensureFovLayer() {
  const layer = createSvgLayer("fovLayer");
  const cone = document.createElementNS("http://www.w3.org/2000/svg", "path");
  cone.setAttribute("class", "fov-cone");
  layer.appendChild(cone);
  appState.dom.fovLayer = layer;
  appState.dom.fovCone = cone;
}

function buildFovPath(cx, cy, r, headingDeg, spreadDeg) {
  const half = spreadDeg / 2;
  const toRad = (deg) => ((deg - 90) * Math.PI) / 180;
  const start = toRad(headingDeg - half);
  const end = toRad(headingDeg + half);
  const x1 = cx + r * Math.cos(start);
  const y1 = cy + r * Math.sin(start);
  const x2 = cx + r * Math.cos(end);
  const y2 = cy + r * Math.sin(end);
  const largeArc = spreadDeg > 180 ? 1 : 0;
  return `M ${cx.toFixed(2)} ${cy.toFixed(2)} L ${x1.toFixed(2)} ${y1.toFixed(2)} A ${r} ${r} 0 ${largeArc} 1 ${x2.toFixed(2)} ${y2.toFixed(2)} Z`;
}

function updateFov() {
  const cone = appState.dom.fovCone;
  if (!cone) return;
  const center = projectPoint(robotDisplayPos());
  if (!center) return;
  const heading = appState.scene.headingDeg || 0;
  cone.setAttribute("d", buildFovPath(center.x, center.y, 90, heading, 60));
}

function startFovLoop() {
  if (appState.fov.rafId !== null) return;
  const loop = () => {
    updateFov();
    appState.fov.rafId = requestAnimationFrame(loop);
  };
  appState.fov.rafId = requestAnimationFrame(loop);
}

function stopFovLoopImmediate() {
  if (appState.fov.rafId !== null) {
    cancelAnimationFrame(appState.fov.rafId);
    appState.fov.rafId = null;
  }
  if (appState.fov.stopTimerId !== null) {
    clearTimeout(appState.fov.stopTimerId);
    appState.fov.stopTimerId = null;
  }
  if (appState.fov.hitTimerId !== null) {
    clearTimeout(appState.fov.hitTimerId);
    appState.fov.hitTimerId = null;
  }
  const cone = appState.dom.fovCone;
  if (cone) cone.classList.remove("scanning", "hit");
}

function scheduleFovStop() {
  const speed = Math.max(0.2, Number(appState.playback.speed || 1));
  const moveMs = Math.round(1000 / speed);
  const delay = moveMs + 200;
  if (appState.fov.stopTimerId !== null) {
    clearTimeout(appState.fov.stopTimerId);
  }
  appState.fov.stopTimerId = window.setTimeout(() => {
    appState.fov.stopTimerId = null;
    stopFovLoopImmediate();
  }, delay);
}

function setFovScanning(on) {
  const cone = appState.dom.fovCone;
  setThreeScanning(on);
  if (!cone) return;
  cone.classList.toggle("scanning", !!on);
  if (on) cone.classList.remove("hit");
}

function triggerFovHit(rayTo) {
  const cone = appState.dom.fovCone;
  const layer = appState.dom.fovLayer;
  setThreeScanning(false);
  flashThreeTarget(rayTo);
  if (!cone || !layer) return;
  cone.classList.remove("scanning");
  cone.classList.add("hit");
  if (appState.fov.hitTimerId !== null) clearTimeout(appState.fov.hitTimerId);
  appState.fov.hitTimerId = window.setTimeout(() => {
    appState.fov.hitTimerId = null;
    cone.classList.remove("hit");
  }, 520);

  if (rayTo) {
    const fromScreen = projectPoint(robotDisplayPos());
    const toScreen = projectPoint(rayTo);
    if (!fromScreen || !toScreen) return;
    const ray = document.createElementNS("http://www.w3.org/2000/svg", "line");
    ray.setAttribute("class", "detect-ray");
    ray.setAttribute("x1", String(fromScreen.x));
    ray.setAttribute("y1", String(fromScreen.y));
    ray.setAttribute("x2", String(toScreen.x));
    ray.setAttribute("y2", String(toScreen.y));
    layer.appendChild(ray);
    ray.addEventListener("animationend", () => ray.remove(), { once: true });
    window.setTimeout(() => ray.remove(), 900);
  }
}

function defaultRobotPos() {
  return {
    x: appState.world?.robot?.position2d?.x ?? 80,
    y: appState.world?.robot?.position2d?.y ?? 330,
  };
}

function resetSceneState() {
  appState.three.orbitTarget = null;
  appState.scene = {
    currentRoom: null,
    detectedLandmarks: new Set(),
    nearLandmarks: new Set(),
    detectedObjects: new Set(),
    graspedObjects: new Set(),
    deliveredObjects: new Set(),
    speakerLocked: false,
    speakerId: null,
    nearPersons: new Set(),
    robotPos: defaultRobotPos(),
    robotVisualPos: defaultRobotPos(),
    headingDeg: 0,
    threeHeadingRad: 0,
    lastActivated: { landmarks: new Set(), objects: new Set() },
  };
  appState.scenePaths = [];
  setCurrentStep("-");
}

function applyWorldMemoryToScene() {
  const holders = appState.worldMemory?.object_holders || {};
  Object.entries(holders).forEach(([objectName, holder]) => {
    if (holder === "robot") {
      appState.scene.graspedObjects.add(objectName);
      appState.scene.deliveredObjects.delete(objectName);
    } else {
      const speakerId = speakerIdForHolder(holder);
      if (!speakerId) return;
      appState.scene.deliveredObjects.add(objectName);
      appState.scene.graspedObjects.delete(objectName);
      appState.scene.speakerId = speakerId;
    }
  });
}

function resetTimelineState() {
  appState.timeline.steps.clear();
  appState.timeline.order.length = 0;
  appState.timeline.currentStepId = null;
  appState.timeline.lastFinishedStepId = null;
  appState.reasoning.buffersByStepId.clear();
  appState.reasoning.activeStreamStepId = null;
  appState.reasoning.currentIter = null;
  appState.reasoning.unflushedChunks = "";
  appState.reasoning.rafScheduled = false;
  appState.reasoning.chunkCountSinceLastLog = 0;
  if (appState.reasoning.chunkLogTimerId) {
    clearTimeout(appState.reasoning.chunkLogTimerId);
    appState.reasoning.chunkLogTimerId = null;
  }
  renderTimeline();
}

function resetActionStackState() {
  appState.actionStack.items = [];
  appState.actionStack.currentStepId = null;
  if (ui.stackList) ui.stackList.innerHTML = "";
  if (ui.stackCount) ui.stackCount.textContent = "0";
}

const PRECOND_LABELS = {
  robot_in_room: "进入房间",
  landmark_detected: "识别地标",
  robot_near_landmark: "靠近地标",
  object_detected: "识别物体",
  speaker_locked: "锁定说话人",
  robot_near_person: "靠近人物",
  object_grasped: "抓取物体",
};

function precondLabel(type, value) {
  const prefix = PRECOND_LABELS[type] || type;
  return value ? `${prefix}：${value}` : prefix;
}

function stepLabelFromPayload(payload) {
  const stepId = payload.step_id || "";
  const action = payload.action || "unknown";
  const icon = timelineIconByAction(action);
  return `${icon} ${action}${stepId ? ` · ${stepId.replace(/^step_/, "#")}` : ""}`;
}

function renderActionStack() {
  if (!ui.stackList) return;
  const items = appState.actionStack.items;
  if (ui.stackCount) ui.stackCount.textContent = String(items.length);
  const existing = new Map();
  ui.stackList.querySelectorAll("li[data-stack-id]").forEach((node) => {
    existing.set(node.dataset.stackId, node);
  });
  const desired = new Set(items.map((it) => it.id));
  existing.forEach((node, id) => {
    if (!desired.has(id)) node.remove();
  });
  const frag = document.createDocumentFragment();
  items.forEach((item) => {
    let li = existing.get(item.id);
    if (!li) {
      li = document.createElement("li");
      li.dataset.stackId = item.id;
    }
    li.className = `${item.kind} ${item.status}`;
    li.textContent = item.label;
    frag.appendChild(li);
  });
  ui.stackList.innerHTML = "";
  ui.stackList.appendChild(frag);
}

function addStackStep(stepId, payload) {
  if (!stepId) return;
  const items = appState.actionStack.items;
  if (items.some((it) => it.kind === "step" && it.stepId === stepId)) return;
  items.push({
    id: `step:${stepId}`,
    kind: "step",
    stepId,
    label: stepLabelFromPayload(payload),
    status: "pending",
  });
  appState.actionStack.currentStepId = stepId;
  renderActionStack();
}

function addStackPreconds(stepId, snapshotItems) {
  if (!stepId || !Array.isArray(snapshotItems)) return;
  if (!appState.actionStack.items.some((it) => it.kind === "step" && it.stepId === stepId)) {
    // 防御性：收到无对应 step 的 snapshot 不崩，仅警告
    console.warn("[actionStack] orphan precondition_snapshot", stepId, snapshotItems);
    return;
  }
  const items = appState.actionStack.items;
  snapshotItems.forEach((entry) => {
    if (!entry || entry.satisfied) return;
    const id = `pre:${stepId}:${entry.type}:${entry.value}`;
    if (items.some((it) => it.id === id)) return;
    items.push({
      id,
      kind: "precond",
      stepId,
      precondKey: `${entry.type}:${entry.value}`,
      label: precondLabel(entry.type, entry.value),
      status: "pending",
    });
  });
  renderActionStack();
}

function markStackStepStatus(stepId, status) {
  if (!stepId) return;
  const item = appState.actionStack.items.find((it) => it.kind === "step" && it.stepId === stepId);
  if (!item) return;
  item.status = status;
  renderActionStack();
}

function resolveStackPreconds(stepId, resolved) {
  if (!stepId || !Array.isArray(resolved)) return;
  const items = appState.actionStack.items;
  resolved.forEach((entry) => {
    const id = `pre:${stepId}:${entry.type}:${entry.value}`;
    const item = items.find((it) => it.id === id);
    if (!item) return;
    item.status = "done";
  });
  renderActionStack();
  window.setTimeout(() => {
    resolved.forEach((entry) => {
      const id = `pre:${stepId}:${entry.type}:${entry.value}`;
      const idx = appState.actionStack.items.findIndex((it) => it.id === id);
      if (idx >= 0) appState.actionStack.items.splice(idx, 1);
    });
    renderActionStack();
  }, 320);
}

function fadeStackStepAfterFinish(stepId, success) {
  if (!stepId) return;
  if (!success) return;
  window.setTimeout(() => {
    const idx = appState.actionStack.items.findIndex(
      (it) => it.kind === "step" && it.stepId === stepId,
    );
    if (idx < 0) return;
    appState.actionStack.items.splice(idx, 1);
    // 同步清残留的同 step precond（理论上已被 resolve 清掉，兜底）
    appState.actionStack.items = appState.actionStack.items.filter(
      (it) => !(it.kind === "precond" && it.stepId === stepId),
    );
    renderActionStack();
  }, 400);
}

function fadeStackAllOnFinish(payload) {
  const success = !!payload?.success;
  const reason = payload?.terminated_reason;
  const delay = success ? 1000 : reason === "cancelled" ? 0 : 2000;
  window.setTimeout(() => {
    appState.actionStack.items = [];
    appState.actionStack.currentStepId = null;
    renderActionStack();
  }, delay);
}

// Z1: start/stop/finish 三处入口都调一次，统一重置 reasoning/actionStack/fov，避免散落各处漏掉
function resetUpgradeState() {
  resetTimelineState();
  resetActionStackState();
  stopFovLoopImmediate();
}

function renderTimeline() {
  ui.timeline.innerHTML = "";
  if (appState.timeline.order.length === 0) {
    const empty = document.createElement("div");
    empty.className = "timeline-empty";
    empty.textContent = "等待任务执行...";
    ui.timeline.appendChild(empty);
    return;
  }

  appState.timeline.order.forEach((stepId) => {
    const step = appState.timeline.steps.get(stepId);
    if (!step) return;
    const card = document.createElement("div");
    card.className = `timeline-card ${step.status}`;
    card.dataset.stepId = stepId;

    const head = document.createElement("div");
    head.className = "timeline-head";
    head.innerHTML = `<div>${step.icon} ${step.title}</div><div class="timeline-tag">${step.status}</div>`;

    const info = document.createElement("div");
    const duration = step.startedAt && step.finishedAt ? ` | 用时 ${((step.finishedAt - step.startedAt) / 1000).toFixed(1)}s` : "";
    info.textContent = `${step.stepId}${duration}`;

    const detail = document.createElement("details");
    const summary = document.createElement("summary");
    summary.textContent = "展开 payload";
    const pre = document.createElement("pre");
    pre.textContent = JSON.stringify(
      {
        action: step.action,
        params: step.params,
        outputs: step.outputs,
        error: step.error,
        deltas: step.deltas,
      },
      null,
      2,
    );
    detail.appendChild(summary);
    detail.appendChild(pre);

    card.appendChild(head);
    card.appendChild(info);
    card.appendChild(detail);

    // A4.b: reasoning 打字机 details。真源是 buffer.text；每次渲染都 hydrate 回填、并把新 pre 引用写回 buffer.dom。
    const buffer = appState.reasoning.buffersByStepId.get(stepId);
    if (buffer) {
      const reasoningDetails = document.createElement("details");
      reasoningDetails.className = "timeline-reasoning";
      if (buffer.opened) reasoningDetails.open = true;
      const reasoningSummary = document.createElement("summary");
      reasoningSummary.textContent = "LLM 推理流";
      const reasoningPre = document.createElement("pre");
      reasoningPre.className = "reasoning-stream";
      if (buffer.err) reasoningPre.classList.add("reasoning-err");
      if (stepId === appState.reasoning.activeStreamStepId && appState.isSessionRunning) {
        reasoningPre.classList.add("streaming");
      }
      reasoningPre.textContent = buffer.text;
      reasoningDetails.appendChild(reasoningSummary);
      reasoningDetails.appendChild(reasoningPre);
      card.appendChild(reasoningDetails);
      buffer.dom = reasoningPre;
    }

    ui.timeline.appendChild(card);

    if (step.status === "running") {
      card.scrollIntoView({ block: "nearest" });
    }
  });
}

function handleChunkRealtime(packet) {
  const payload = packet?.payload || {};
  const chunk = typeof payload.chunk === "string" ? payload.chunk : "";
  if (!chunk) return;
  const sid = appState.reasoning.activeStreamStepId;
  if (!sid) return;
  const buf = appState.reasoning.buffersByStepId.get(sid);
  if (!buf) return;
  buf.text += chunk;
  appState.reasoning.unflushedChunks += chunk;
  bumpChunkCount(chunk.length);
  if (appState.reasoning.rafScheduled) return;
  appState.reasoning.rafScheduled = true;
  requestAnimationFrame(() => {
    appState.reasoning.rafScheduled = false;
    appState.reasoning.unflushedChunks = "";
    const cur = appState.reasoning.activeStreamStepId;
    if (!cur) return;
    const buffer = appState.reasoning.buffersByStepId.get(cur);
    if (!buffer?.dom) return;
    buffer.dom.textContent = buffer.text;
    buffer.dom.scrollTop = buffer.dom.scrollHeight;
  });
}

function flushReasoningRaf() {
  appState.reasoning.rafScheduled = false;
  appState.reasoning.unflushedChunks = "";
  appState.reasoning.buffersByStepId.forEach((buffer) => {
    if (buffer.dom) {
      buffer.dom.textContent = buffer.text;
      buffer.dom.classList.remove("streaming");
    }
  });
}

function bumpChunkCount(len) {
  appState.reasoning.chunkCountSinceLastLog += len;
  if (appState.reasoning.chunkLogTimerId) return;
  appState.reasoning.chunkLogTimerId = setTimeout(() => {
    const n = appState.reasoning.chunkCountSinceLastLog;
    appState.reasoning.chunkCountSinceLastLog = 0;
    appState.reasoning.chunkLogTimerId = null;
    if (n > 0) appendTechLog(`[chunk] +${n} tokens`);
  }, 1000);
}

function renameReasoningStep(oldId, newId) {
  if (!oldId || !newId || oldId === newId) return;
  const tl = appState.timeline;
  const step = tl.steps.get(oldId);
  if (step) {
    step.stepId = newId;
    tl.steps.set(newId, step);
    tl.steps.delete(oldId);
  }
  const idx = tl.order.indexOf(oldId);
  if (idx !== -1) tl.order[idx] = newId;
  if (tl.currentStepId === oldId) tl.currentStepId = newId;
  if (tl.lastFinishedStepId === oldId) tl.lastFinishedStepId = newId;

  const buf = appState.reasoning.buffersByStepId.get(oldId);
  if (buf) {
    appState.reasoning.buffersByStepId.set(newId, buf);
    appState.reasoning.buffersByStepId.delete(oldId);
  }
  if (appState.reasoning.activeStreamStepId === oldId) {
    appState.reasoning.activeStreamStepId = newId;
  }
}

function upsertTimelineStep(stepId, patch) {
  let step = appState.timeline.steps.get(stepId);
  if (!step) {
    step = {
      stepId,
      action: patch.action || "unknown",
      params: {},
      outputs: {},
      error: null,
      status: "planned",
      startedAt: null,
      finishedAt: null,
      deltas: [],
      icon: "•",
      title: stepId,
    };
    appState.timeline.steps.set(stepId, step);
    appState.timeline.order.push(stepId);
  }
  Object.assign(step, patch);
  renderTimeline();
}

function timelineIconByAction(action) {
  if (action === "place_object") return "🧱";
  if (action?.includes("move") || action?.includes("approach")) return "🧭";
  if (action?.includes("detect") || action?.includes("search") || action?.includes("lock")) return "🔎";
  if (action?.includes("pick") || action?.includes("handover")) return "🦾";
  return "⚙️";
}

function roomCenter(roomName) {
  const room = appState.world.rooms.find((x) => x.name === roomName);
  if (!room) return null;
  return {
    x: room.position2d.x + room.position2d.w / 2,
    y: room.position2d.y + room.position2d.h / 2 + 40,
  };
}

function landmarkPos(landmarkName) {
  const item = appState.world.landmarks.find((x) => x.name === landmarkName);
  if (!item) return null;
  return { x: item.position2d.x, y: item.position2d.y + 38 };
}

function landmarkLookPos(landmarkName) {
  const item = appState.world.landmarks.find((x) => x.name === landmarkName);
  return item ? { ...item.position2d } : null;
}

function objectLookTarget(objectName) {
  const object = appState.world?.objects.find((x) => x.name === objectName);
  if (!object) return null;
  const landmark = appState.world.landmarks.find((x) => x.name === object.landmark);
  return landmark ? { ...landmark.position2d } : getObjectDisplayPos(objectName, { ignoreRuntimeState: true });
}

function interactionLookTargetForDelta(delta) {
  const grasped = delta.grasped_objects || [];
  if (grasped.length) return objectLookTarget(grasped[grasped.length - 1]);

  const detectedObjects = delta.detected_objects || [];
  if (detectedObjects.length) return objectLookTarget(detectedObjects[detectedObjects.length - 1]);

  const nearLandmarks = delta.near_landmarks || [];
  if (nearLandmarks.length) return landmarkLookPos(nearLandmarks[nearLandmarks.length - 1]);

  const detectedLandmarks = delta.detected_landmarks || [];
  if (detectedLandmarks.length) return landmarkLookPos(detectedLandmarks[detectedLandmarks.length - 1]);

  return null;
}

function personPos(personKey) {
  const item = appState.world.persons.find((x) => x.id === personKey || x.name === personKey);
  if (!item) return null;
  return { x: item.position2d.x - 40, y: item.position2d.y + 28 };
}

function moveNode(node, pos) {
  if (!node || !pos) return;
  setProjectedNodePosition(node, pos);
}

function setRobotHeading(from, to) {
  if (!from || !to) return;
  const worldDx = to.x - from.x;
  const worldDz = to.y - from.y;
  if (Math.abs(worldDx) + Math.abs(worldDz) >= 1) {
    appState.scene.threeHeadingRad = Math.atan2(worldDx, worldDz);
  }
  const screenFrom = projectPoint(from);
  const screenTo = projectPoint(to);
  if (!screenFrom || !screenTo) return;
  const dx = screenTo.x - screenFrom.x;
  const dy = screenTo.y - screenFrom.y;
  if (Math.abs(dx) + Math.abs(dy) < 1) return;
  const deg = Math.atan2(dy, dx) * (180 / Math.PI) + 90;
  appState.scene.headingDeg = deg;
  appState.dom.robot?.style.setProperty("--heading-deg", `${deg}deg`);
}

function triggerActivated(node) {
  if (!node) return;
  node.classList.add("just-activated");
  window.setTimeout(() => node.classList.remove("just-activated"), 650);
}

function spawnPickupParticles(objectName, startWorldPos = null) {
  const layer = appState.dom.particlesLayer;
  if (!layer) return;

  const objScreen = projectPoint(startWorldPos || getObjectDisplayPos(objectName, { ignoreRuntimeState: true }));
  const robotScreen = projectPoint(robotDisplayPos());
  if (!objScreen || !robotScreen) return;

  for (let i = 0; i < 8; i += 1) {
    const p = document.createElement("span");
    p.className = "particle";
    p.style.left = `${objScreen.x + (Math.random() * 16 - 8)}px`;
    p.style.top = `${objScreen.y + (Math.random() * 16 - 8)}px`;
    p.style.setProperty("--tx", `${robotScreen.x - objScreen.x + (Math.random() * 8 - 4)}px`);
    p.style.setProperty("--ty", `${robotScreen.y - objScreen.y + (Math.random() * 8 - 4)}px`);
    p.addEventListener("animationend", () => p.remove(), { once: true });
    layer.appendChild(p);
  }
}

function spawnArrivalPulse(worldPos) {
  const layer = appState.dom.particlesLayer;
  const screen = projectPoint(worldPos);
  if (!layer || !screen) return;
  const pulse = document.createElement("span");
  pulse.className = "arrival-pulse";
  pulse.style.left = `${screen.x}px`;
  pulse.style.top = `${screen.y}px`;
  pulse.addEventListener("animationend", () => pulse.remove(), { once: true });
  layer.appendChild(pulse);
}

function spawnDeliveredBurst() {
  const layer = appState.dom.particlesLayer;
  const p = personPos(appState.scene.speakerId || "speaker_1");
  if (!layer || !p) return;
  const screen = projectPoint(p);
  if (!screen) return;
  const mark = document.createElement("span");
  mark.className = "check-burst";
  mark.textContent = "✓";
  mark.style.left = `${screen.x + 42}px`;
  mark.style.top = `${screen.y - 4}px`;
  mark.addEventListener("animationend", () => mark.remove(), { once: true });
  layer.appendChild(mark);
}

function summarizeDelta(delta) {
  const parts = [];
  if (delta.current_room) parts.push(`进入 ${delta.current_room}`);
  if ((delta.detected_landmarks || []).length) parts.push(`识别地标 ${delta.detected_landmarks.join(",")}`);
  if ((delta.detected_objects || []).length) parts.push(`识别物体 ${delta.detected_objects.join(",")}`);
  if ((delta.grasped_objects || []).length) parts.push(`抓取 ${delta.grasped_objects.join(",")}`);
  if ((delta.delivered_objects || []).length) parts.push(`交付 ${delta.delivered_objects.join(",")}`);
  if ((delta.near_persons || []).length) parts.push(`靠近人物 ${delta.near_persons.join(",")}`);
  if (typeof delta.speaker_locked === "boolean") parts.push(`说话人锁定:${delta.speaker_locked ? "是" : "否"}`);
  return parts.join(" | ");
}

function applyStateDelta(delta) {
  if (!delta) return { summary: "", prevRobot: robotDisplayPos() };
  const prevRobot = { ...robotDisplayPos() };

  if (delta.current_room) {
    appState.scene.currentRoom = delta.current_room;
    const roomPos = roomCenter(delta.current_room);
    if (roomPos) appState.scene.robotPos = roomPos;
  }

  (delta.detected_landmarks || []).forEach((x) => {
    if (!appState.scene.detectedLandmarks.has(x)) {
      triggerActivated(appState.dom.landmarks.get(x));
    }
    appState.scene.detectedLandmarks.add(x);
  });
  (delta.near_landmarks || []).forEach((x) => appState.scene.nearLandmarks.add(x));
  (delta.detected_objects || []).forEach((x) => {
    if (!appState.scene.detectedObjects.has(x)) {
      triggerActivated(appState.dom.objects.get(x));
    }
    appState.scene.detectedObjects.add(x);
  });
  const pickupStartPositions = new Map();
  (delta.grasped_objects || []).forEach((x) => {
    pickupStartPositions.set(x, getObjectDisplayPos(x, { ignoreRuntimeState: true }));
  });
  (delta.grasped_objects || []).forEach((x) => {
    appState.scene.graspedObjects.add(x);
    spawnPickupParticles(x, pickupStartPositions.get(x));
  });
  (delta.grasped_objects_removed || []).forEach((x) => {
    appState.scene.graspedObjects.delete(x);
  });
  (delta.delivered_objects || []).forEach((x) => {
    appState.scene.deliveredObjects.add(x);
    spawnDeliveredBurst();
  });
  (delta.near_persons || []).forEach((x) => appState.scene.nearPersons.add(x));

  if (typeof delta.speaker_locked === "boolean") {
    appState.scene.speakerLocked = delta.speaker_locked;
  }
  if (delta.speaker_id) {
    appState.scene.speakerId = delta.speaker_id;
  }

  if ((delta.near_landmarks || []).length > 0) {
    const last = delta.near_landmarks[delta.near_landmarks.length - 1];
    const pos = landmarkPos(last);
    if (pos) appState.scene.robotPos = pos;
  }

  if ((delta.near_persons || []).length > 0) {
    const last = delta.near_persons[delta.near_persons.length - 1];
    const pos = personPos(last);
    if (pos) appState.scene.robotPos = pos;
  }

  return {
    summary: summarizeDelta(delta),
    prevRobot,
    lookTarget: interactionLookTargetForDelta(delta),
  };
}

function renderSceneState() {
  moveNode(appState.dom.robot, robotDisplayPos());
  appState.dom.robot?.style.setProperty("--heading-deg", `${appState.scene.headingDeg}deg`);

  appState.dom.landmarks.forEach((node, name) => {
    node.classList.toggle("active", appState.scene.detectedLandmarks.has(name));
  });

  appState.dom.objects.forEach((node, name) => {
    const detected = appState.scene.detectedObjects.has(name);
    const carried = appState.scene.graspedObjects.has(name) && !appState.scene.deliveredObjects.has(name);
    const delivered = appState.scene.deliveredObjects.has(name);
    node.classList.toggle("active", detected);
    node.classList.toggle("carried", carried);
    node.classList.toggle("delivered", delivered);
    moveNode(node, getObjectDisplayPos(name));
  });

  appState.dom.persons.forEach((node) => {
    node.classList.toggle("locked", appState.scene.speakerLocked);
  });
  updateThreeSceneState();
}

function drawPathSegment(from, to) {
  if (!from || !to) return;
  const fromScreen = projectPoint(from);
  const toScreen = projectPoint(to);
  if (!fromScreen || !toScreen) return;
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  path.setAttribute("d", `M ${fromScreen.x} ${fromScreen.y} L ${toScreen.x} ${toScreen.y}`);
  path.setAttribute("class", "path-segment");

  const len = Math.hypot(toScreen.x - fromScreen.x, toScreen.y - fromScreen.y);
  path.style.strokeDasharray = `${len}`;
  path.style.strokeDashoffset = `${len}`;

  appState.dom.pathLayer?.appendChild(path);
  appState.scenePaths.push(path);

  while (appState.scenePaths.length > 8) {
    const old = appState.scenePaths.shift();
    old?.remove();
  }

  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      path.style.strokeDashoffset = "0";
    }),
  );

  path.addEventListener(
    "transitionend",
    () => {
      path.classList.add("path-fade");
    },
    { once: true },
  );

  path.addEventListener(
    "animationend",
    () => {
      path.remove();
      appState.scenePaths = appState.scenePaths.filter((x) => x !== path);
    },
    { once: true },
  );
}

function drawPlannedPath(path) {
  if (!path || path.length < 2) return;
  const screenPoints = path.map(projectPoint).filter(Boolean);
  if (screenPoints.length < 2) return;
  const d = screenPoints.map((p, index) => `${index === 0 ? "M" : "L"} ${p.x.toFixed(2)} ${p.y.toFixed(2)}`).join(" ");
  const svgPath = document.createElementNS("http://www.w3.org/2000/svg", "path");
  svgPath.setAttribute("d", d);
  svgPath.setAttribute("class", "path-segment planned-path");
  const len = screenPoints.slice(1).reduce((sum, p, index) => {
    const prev = screenPoints[index];
    return sum + Math.hypot(p.x - prev.x, p.y - prev.y);
  }, 0);
  svgPath.style.strokeDasharray = `${len}`;
  svgPath.style.strokeDashoffset = `${len}`;
  appState.dom.pathLayer?.appendChild(svgPath);
  appState.scenePaths.push(svgPath);

  path.slice(1, -1).forEach((point) => {
    const screen = projectPoint(point);
    if (!screen) return;
    const marker = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    marker.setAttribute("class", "path-waypoint");
    marker.setAttribute("cx", String(screen.x));
    marker.setAttribute("cy", String(screen.y));
    marker.setAttribute("r", "4");
    appState.dom.pathLayer?.appendChild(marker);
    appState.scenePaths.push(marker);
  });

  while (appState.scenePaths.length > 18) {
    const old = appState.scenePaths.shift();
    old?.remove();
  }

  requestAnimationFrame(() =>
    requestAnimationFrame(() => {
      svgPath.style.strokeDashoffset = "0";
    }),
  );
  svgPath.addEventListener("transitionend", () => svgPath.classList.add("path-fade"), { once: true });
  window.setTimeout(() => {
    svgPath.remove();
    appState.scenePaths = appState.scenePaths.filter((x) => x !== svgPath);
  }, 3600);
}

function drawThreePlannedPath(path) {
  if (!appState.three.worldGroup || !path || path.length < 2) return;
  appState.three.meshes.plannedPaths.forEach((mesh) => {
    mesh.parent?.remove(mesh);
    disposeObject3D(mesh);
  });
  appState.three.meshes.plannedPaths = [];

  const points = path.map((point) => worldToThree(point, 0.08));
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  const material = new THREE.LineBasicMaterial({ color: 0x7ab1ff, transparent: true, opacity: 0.95 });
  const line = new THREE.Line(geometry, material);
  appState.three.worldGroup.add(line);
  appState.three.meshes.plannedPaths.push(line);

  path.slice(1, -1).forEach((point) => {
    const marker = new THREE.Mesh(
      new THREE.SphereGeometry(0.07, 12, 8),
      makeThreeMaterial(0x58e6aa, { opacity: 0.86, transparent: true }),
    );
    setObjectThreePosition(marker, point, 0.1);
    appState.three.worldGroup.add(marker);
    appState.three.meshes.plannedPaths.push(marker);
  });
}

function clearPlaybackQueue() {
  appState.playback.queue.length = 0;
  appState.playback.processing = false;
  if (appState.playback.timerId !== null) {
    clearTimeout(appState.playback.timerId);
    appState.playback.timerId = null;
  }
}

function getPacketDelayMs(packet) {
  const speed = Math.max(0.2, Number(appState.playback.speed || 1));
  const action = packet?.payload?.action || appState.playback.lastAction;
  if (packet.type === "task_finished" || packet.type === "stream_error") {
    return 120;
  }
  if (packet.type === "step_execution_started") {
    return isMovementAction(action) ? Math.round(420 / speed) : Math.round(260 / speed);
  }
  if (packet.type === "state_updated") {
    return isMovementAction(action) ? Math.round(1400 / speed) : Math.round(900 / speed);
  }
  return Math.round(250 / speed);
}

function processPlaybackQueue() {
  if (appState.playback.processing) return;
  if (appState.playback.queue.length === 0) return;

  appState.playback.processing = true;
  const packet = appState.playback.queue.shift();
  renderPacket(packet);
  const delay = getPacketDelayMs(packet);
  appState.playback.timerId = window.setTimeout(() => {
    appState.playback.processing = false;
    appState.playback.timerId = null;
    processPlaybackQueue();
  }, delay);
}

function enqueuePacket(packet) {
  appState.playback.queue.push(packet);
  processPlaybackQueue();
}

function setSceneMode(mode, text) {
  if (appState.statusMachine.timeoutId) {
    clearTimeout(appState.statusMachine.timeoutId);
    appState.statusMachine.timeoutId = null;
  }
  appState.statusMachine.timeoutId = window.setTimeout(() => {
    appState.statusMachine.mode = mode;
    ui.sceneStatusBar.classList.remove("idle", "planning", "executing", "done");
    ui.sceneStatusBar.classList.add(mode);
    ui.sceneStatusBar.textContent = text;
  }, 150);
}

function startHudTimer() {
  if (appState.hud.timerId) return;
  appState.hud.timerId = window.setInterval(() => {
    if (!appState.hud.startedAt) return;
    appState.hud.elapsedMs = Date.now() - appState.hud.startedAt;
    renderSceneHud();
  }, 200);
}

function stopHudTimer() {
  if (appState.hud.timerId) {
    clearInterval(appState.hud.timerId);
    appState.hud.timerId = null;
  }
}

function renderSceneHud() {
  const carried = [...appState.scene.graspedObjects].filter((x) => !appState.scene.deliveredObjects.has(x));
  const speakerText = appState.scene.speakerLocked ? `是 (${appState.scene.speakerId || "未知"})` : "否";
  const recentLocations = Object.entries(appState.worldMemory.object_locations || {})
    .map(([name, location]) => {
      const landmark = location?.landmark || "-";
      const room = location?.room ? `${location.room}/` : "";
      return `${name}:${room}${landmark}`;
    })
    .slice(0, 3)
    .join(" ; ");
  ui.sceneHud.innerHTML = [
    ["房间", appState.scene.currentRoom || "-"],
    ["持物", carried.join(",") || "-"],
    ["最近定位", recentLocations || "-"],
    ["说话人", speakerText],
    ["迭代", appState.hud.iteration ?? "-"],
    ["耗时", formatElapsed(appState.hud.elapsedMs)],
  ]
    .map(([k, v]) => `<div class="hud-line"><span>${k}</span><strong>${v}</strong></div>`)
    .join("");
}

function statusFromTaskFinished(payload) {
  const reason = payload?.terminated_reason;
  if (reason === "cancelled") return "cancelled";
  return payload?.success ? "success" : "failed";
}

function isQaAnswerPayload(payload) {
  return payload?.terminated_reason === "qa_answer";
}

function resultTitleFromPayload(payload) {
  if (isQaAnswerPayload(payload)) return "回答";
  const finalStatus = statusFromTaskFinished(payload);
  if (finalStatus === "success") return "任务成功";
  if (finalStatus === "cancelled") return "任务已取消";
  return "任务无法完成";
}

function fallbackResultMessage(reason) {
  const messages = {
    goal_satisfied: "任务已完成。",
    cancelled: "任务已取消。",
    max_iterations_reached: "任务无法完成：多次规划后仍未达成目标。",
    fallback_stop: "任务无法完成：执行过程中触发停止策略。",
    planner_error: "任务无法完成：规划结果异常。",
    stream_invalid_json: "任务无法完成：规划结果异常。",
    demo_server_error: "任务无法完成：演示服务内部错误。",
    unsupported_goal: "任务无法执行：该请求不属于机器人可执行范围。",
    object_not_found: "任务无法完成：没有找到目标物体。",
    max_iterations: "任务无法完成：多次规划后仍未达成目标。",
    qa_answer: "已回答问题。",
  };
  return messages[reason] || "任务无法完成，请检查指令或稍后重试。";
}

function resultMessageFromPayload(payload) {
  const finalStatus = statusFromTaskFinished(payload);
  const reason = payload?.terminated_reason;
  if (
    payload?.message
    && (finalStatus === "success" || finalStatus === "cancelled" || reason === "unsupported_goal" || reason === "object_not_found" || reason === "qa_answer")
  ) {
    return payload.message;
  }
  return fallbackResultMessage(payload?.terminated_reason);
}

function technicalReasonFromPayload(payload) {
  return payload?.terminated_reason || payload?.error_type || "unknown";
}

function updateTimelineForPacket(packet, deltaSummary) {
  const payload = packet.payload || {};
  if (packet.type === "step_planned") {
    const stepId = payload.step_id || `step_${appState.timeline.order.length + 1}`;
    const prior = appState.reasoning.activeStreamStepId;
    if (prior && typeof prior === "string" && prior.endsWith("_pending") && prior !== stepId) {
      renameReasoningStep(prior, stepId);
    }
    upsertTimelineStep(stepId, {
      action: payload.action,
      params: payload.params || {},
      status: "planned",
      icon: timelineIconByAction(payload.action),
      title: `${payload.action || "unknown"}`,
    });
    appState.reasoning.activeStreamStepId = stepId;
    appState.timeline.lastFinishedStepId = null;
  }

  if (packet.type === "step_validated") {
    const stepId = payload.step_id;
    if (stepId) {
      upsertTimelineStep(stepId, { status: "validated" });
    }
  }

  if (packet.type === "step_execution_started") {
    const stepId = payload.step_id || appState.timeline.currentStepId;
    if (stepId) {
      appState.timeline.currentStepId = stepId;
      upsertTimelineStep(stepId, {
        status: "running",
        startedAt: Date.now(),
      });
    }
  }

  if (packet.type === "step_execution_finished") {
    const stepId = payload.step_id || appState.timeline.currentStepId;
    if (stepId) {
      appState.timeline.lastFinishedStepId = stepId;
      upsertTimelineStep(stepId, {
        status: payload.success ? "success" : "failed",
        outputs: payload.outputs || {},
        error: payload.error || null,
        finishedAt: Date.now(),
      });
      appState.timeline.currentStepId = null;
    }
  }

  if (packet.type === "state_updated") {
    const running = appState.timeline.currentStepId;
    if (running && appState.timeline.steps.get(running)?.status === "running") {
      const step = appState.timeline.steps.get(running);
      step.deltas.push(deltaSummary || "状态更新");
      renderTimeline();
      return;
    }
    if (appState.timeline.lastFinishedStepId) {
      const step = appState.timeline.steps.get(appState.timeline.lastFinishedStepId);
      step.deltas.push(`(余音) ${deltaSummary || "状态更新"}`);
      renderTimeline();
      return;
    }
  }
}

function closeSource() {
  if (appState.source) {
    appState.source.close();
    appState.source = null;
  }
}

function showResultOverlay(payload) {
  ui.resultTitle.textContent = resultTitleFromPayload(payload);

  if (isQaAnswerPayload(payload)) {
    ui.resultSummary.textContent = resultMessageFromPayload(payload);
    ui.resultOverlay.classList.add("open");
    return;
  }

  const stepCount = appState.timeline.order.length;
  const successCount = appState.timeline.order.filter((id) => appState.timeline.steps.get(id)?.status === "success").length;
  const failedCount = appState.timeline.order.filter((id) => appState.timeline.steps.get(id)?.status === "failed").length;
  ui.resultSummary.textContent = [
    `结果说明: ${resultMessageFromPayload(payload)}`,
    `技术原因: ${technicalReasonFromPayload(payload)}`,
    `总步数: ${stepCount}`,
    `成功/失败: ${successCount}/${failedCount}`,
    `总耗时: ${formatElapsed(appState.hud.elapsedMs)}`,
  ].join("\n");
  ui.resultOverlay.classList.add("open");
}

function hideResultOverlay() {
  ui.resultOverlay.classList.remove("open");
}

function renderPacket(packet) {
  const ts = packet.ts ? `[${formatClock(packet.ts)}] ` : "";
  const line = packet.message ? `${ts}${packet.message}` : `${ts}${packet.type}`;
  appendTechLog(line);

  const payload = packet.payload || {};
  if (payload.iteration !== undefined) appState.hud.iteration = payload.iteration;

  if (packet.type === "step_planned" || packet.type === "step_execution_started") {
    setCurrentStep(`${payload.step_id || "-"} ${payload.action || ""}`.trim());
  }
  if (payload.action) {
    appState.playback.lastAction = payload.action;
  }

  if (packet.type === "sim_started") {
    if (isVlaBackend() && ui.vlaPip) {
      ui.vlaPip.classList.add("show");
      if (ui.vlaActionText) {
        ui.vlaActionText.textContent = payload?.vla_warmup ? "VLA 预热中…" : "仿真启动中…";
      }
    }
  }

  if (packet.type === "sim_ready") {
    if (isVlaBackend() && ui.vlaActionText && ui.vlaActionText.textContent.includes("启动")) {
      ui.vlaActionText.textContent = "等待首帧 VLA 输出…";
    }
  }

  if (packet.type === "vla_step") {
    updateVlaPip(packet);
  }

  if (packet.type === "physics_busy") {
    appendTechLog("[busy] 物理仿真已被其他 session 占用，请稍后重试");
  }

  if (packet.type === "planner_started") {
    if (!appState.hud.startedAt) {
      appState.hud.startedAt = Date.now();
      startHudTimer();
    }
    if (payload.mode === "qa_answer") {
      setSceneMode("planning", "正在回答问题...");
      appState.dom.robot?.classList.remove("thinking", "moving");
      renderSceneHud();
      return;
    }
    if (appState.statusMachine.mode === "idle" || appState.statusMachine.mode === "executing") {
      setSceneMode("planning", "系统思考中...");
      appState.dom.robot?.classList.add("thinking");
      appState.dom.robot?.classList.remove("moving");
    }
    // 仅在 LLM 模式下创建 reasoning 占位卡；mock_only 瞬间规划，无 chunk_received，也不需要推理区
    if (appState.sessionMode !== "mock_only") {
      const iter = payload.iteration ?? (appState.reasoning.currentIter ?? 0) + 1;
      appState.reasoning.currentIter = iter;
      const placeholderId = `iter_${iter}_pending`;
      appState.reasoning.buffersByStepId.set(placeholderId, {
        text: "",
        dom: null,
        opened: true,
      });
      appState.reasoning.activeStreamStepId = placeholderId;
      upsertTimelineStep(placeholderId, {
        action: "planning",
        params: {},
        status: "planning",
        icon: "🧠",
        title: `规划中 · 迭代 ${iter}`,
      });
    }
  }

  if (packet.type === "step_execution_started") {
    setSceneMode("executing", "系统执行中...");
    appState.dom.robot?.classList.remove("thinking");
    if (isMovementAction(payload.action)) {
      appState.dom.robot?.classList.add("moving");
    }
    if (FOV_SCAN_ACTIONS.has(payload.action)) {
      setFovScanning(true);
    }
  }

  if (packet.type === "step_execution_finished") {
    const outputs = payload.outputs || {};
    const detectedLandmark = outputs.detected_landmark;
    const detectedObject = outputs.detected_object;
    if (payload.success && (detectedLandmark || detectedObject)) {
      let rayTo = null;
      if (detectedLandmark) rayTo = landmarkPos(detectedLandmark);
      if (!rayTo && detectedObject) {
        rayTo = getObjectDisplayPos(detectedObject, { ignoreRuntimeState: true });
      }
      triggerFovHit(rayTo);
    } else {
      setFovScanning(false);
    }
    const finishedStepId = payload.step_id;
    if (finishedStepId) {
      markStackStepStatus(finishedStepId, payload.success ? "done" : "failed");
      fadeStackStepAfterFinish(finishedStepId, payload.success);
    }
  }

  if (packet.type === "step_planned") {
    const stepId = payload.step_id;
    addStackStep(stepId, payload);
  }

  if (packet.type === "step_validated") {
    markStackStepStatus(payload.step_id, "running");
  }

  if (packet.type === "precondition_snapshot") {
    addStackPreconds(payload.step_id, payload.items);
  }

  if (packet.type === "precondition_resolved") {
    resolveStackPreconds(payload.step_id, payload.resolved);
  }

  let deltaSummary = "";
  if (packet.type === "state_updated") {
    const from = { ...robotDisplayPos() };
    const { summary, prevRobot, lookTarget } = applyStateDelta(payload.state_delta || {});
    deltaSummary = summary;
    const to = { ...appState.scene.robotPos };
    setRobotHeading(lookTarget ? to : prevRobot, lookTarget || to);
    if (isMovementAction(appState.playback.lastAction)) {
      const path = buildNavigationPath(from, to);
      const end = path?.[path.length - 1] || to;
      renderSceneState();
      drawPlannedPath(path);
      drawThreePlannedPath(path);
      animateRobotAlongPath(path, lookTarget);
      spawnArrivalPulse(end);
      spawnThreeArrivalPulse(end);
    } else {
      renderSceneState();
    }
  }

  updateTimelineForPacket(packet, deltaSummary);
  renderSceneHud();

  if (packet.type === "task_finished") {
    finalizeSessionUI(payload);
    fadeStackAllOnFinish(payload);
    // SSE 已在 connectStream 收到 task_finished 时关闭，避免 EventSource 自动重连重放
  }

  if (packet.type === "stream_error") {
    setStatus("error");
    setSceneMode("done", "任务无法完成：规划或执行过程出现异常。");
    appState.dom.robot?.classList.remove("thinking");
    appState.dom.robot?.classList.remove("moving");
    handleReasoningError(payload);
  }
}

function handleReasoningError(payload) {
  const errorType = payload?.error_type || "";
  const message = payload?.message || "unknown";
  const r = appState.reasoning;
  let sid = r.activeStreamStepId;
  if (!sid || !r.buffersByStepId.has(sid)) {
    const ids = Array.from(r.buffersByStepId.keys());
    sid = ids.length ? ids[ids.length - 1] : null;
  }
  if (!sid) {
    // 没有任何占位卡，造一张作为错误承载
    const iter = (r.currentIter ?? 0) + 1;
    sid = `iter_${iter}_pending`;
    r.buffersByStepId.set(sid, { text: "", dom: null, opened: true });
    r.activeStreamStepId = sid;
    upsertTimelineStep(sid, {
      action: "planning",
      params: {},
      status: "planning",
      icon: "🧠",
      title: `规划失败 · 迭代 ${iter}`,
    });
  }
  const buffer = r.buffersByStepId.get(sid);
  if (!buffer) return;
  buffer.opened = true;
  buffer.err = true;
  buffer.text += `\n[error] (${errorType}) ${message}`;
  if (buffer.dom) {
    buffer.dom.textContent = buffer.text;
    buffer.dom.classList.remove("streaming");
    buffer.dom.classList.add("reasoning-err");
  }
  upsertTimelineStep(sid, { status: "failed", error: message });
}

function finalizePlaceholderStatuses(payload) {
  const reason = payload?.terminated_reason;
  let fallbackStatus = "failed";
  if (reason === "cancelled") {
    fallbackStatus = "cancelled";
  } else if (payload?.success || reason === "goal_satisfied") {
    fallbackStatus = "success";
  }
  appState.reasoning.buffersByStepId.forEach((_, sid) => {
    const step = appState.timeline.steps.get(sid);
    if (step && step.status === "planning") {
      upsertTimelineStep(sid, { status: fallbackStatus });
    }
  });
}

async function createSession() {
  const mode = ui.modeSelect.value;
  appState.sessionMode = mode;
  appState.executorBackend = mode === "mock_only" ? "mock" : "hybrid";
  const goal = ui.goalInput.value.trim();
  const isSwapGoal = ["互换", "交换", "对调", "换位置"].some((keyword) => goal.includes(keyword));
  const requestedMaxIterations = Number(ui.maxIterationsInput.value || "10");
  const payload = {
    goal,
    mode,
    max_iterations: isSwapGoal ? Math.max(requestedMaxIterations, 20) : requestedMaxIterations,
    client_id: appState.clientId,
    executor_backend: appState.executorBackend,
  };
  const resp = await fetch("/api/demo/session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!resp.ok) {
    throw new Error(`create_session failed: ${resp.status}`);
  }
  return resp.json();
}

async function startSession(sessionId) {
  const resp = await fetch(`/api/demo/session/${sessionId}/start`, { method: "POST" });
  if (!resp.ok) {
    throw new Error(`start_session failed: ${resp.status}`);
  }
  return resp.json();
}

async function cancelSession(sessionId) {
  const resp = await fetch(`/api/demo/session/${sessionId}/cancel`, { method: "POST" });
  if (!resp.ok) {
    throw new Error(`cancel_session failed: ${resp.status}`);
  }
  return resp.json();
}

async function loadWorldMemory() {
  const resp = await fetch(
    `/api/demo/world_memory?client_id=${encodeURIComponent(appState.clientId)}`,
  );
  if (!resp.ok) {
    throw new Error(`load_world_memory failed: ${resp.status}`);
  }
  appState.worldMemory = await resp.json();
}

async function clearWorldMemory() {
  const resp = await fetch(
    `/api/demo/world_memory/reset?client_id=${encodeURIComponent(appState.clientId)}`,
    { method: "POST" },
  );
  if (!resp.ok) {
    const detail = await resp.text();
    throw new Error(`clear_world_memory failed: ${resp.status} ${detail}`);
  }
  appState.worldMemory = await resp.json();
}

function connectStream(sessionId) {
  closeSource();
  const source = new EventSource(`/api/demo/stream?session_id=${encodeURIComponent(sessionId)}`);
  appState.source = source;

  let lastSeq = 0;
  let streamClosed = false;

  const safeCloseStream = () => {
    streamClosed = true;
    if (appState.source === source) {
      appState.source.close();
      appState.source = null;
    }
  };

  let started = false;
  source.onopen = async () => {
    if (started) return;
    started = true;
    await startSession(sessionId);
    setStatus("running");
  };

  EVENT_TYPES.forEach((eventType) => {
    source.addEventListener(eventType, (ev) => {
      if (streamClosed) return;
      const packet = JSON.parse(ev.data);
      if (typeof packet.seq === "number") {
        if (packet.seq <= lastSeq) return;
        lastSeq = packet.seq;
      }
      // 实时通道：chunk_received 旁路 playback queue 直接处理，避免 40 个 chunk 堆 10+s 把主线堵死
      if (REALTIME_EVENT_TYPES.has(packet.type)) {
        handleChunkRealtime(packet);
        return;
      }
      // 仅 task_finished 时立即关流：服务端在 stream_error 后仍会发 task_finished，提前关会丢包
      if (packet.type === "task_finished") {
        safeCloseStream();
      }
      enqueuePacket(packet);
    });
  });

  source.onerror = () => {
    if (appState.isSessionRunning && !streamClosed) {
      appendTechLog("[warn] SSE 连接中断");
    }
  };
}

async function loadExamples() {
  const resp = await fetch("/api/demo/examples");
  if (!resp.ok) return;
  const data = await resp.json();
  ui.examplesList.innerHTML = "";
  (data.examples || []).forEach((text) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "chip";
    btn.textContent = text;
    btn.addEventListener("click", () => {
      ui.goalInput.value = text;
    });
    ui.examplesList.appendChild(btn);
  });
}

async function loadWorld() {
  const resp = await fetch("/api/demo/world");
  if (!resp.ok) {
    throw new Error("load world failed");
  }
  appState.world = await resp.json();
  appState.sceneBounds = computeSceneBounds(appState.world);
}

function resetHud() {
  stopHudTimer();
  appState.hud.startedAt = null;
  appState.hud.elapsedMs = 0;
  appState.hud.iteration = null;
}

function resetAll(options = {}) {
  const { applyMemory = true } = options;
  appState.isSessionRunning = false;
  closeSource();
  clearPlaybackQueue();
  hideResultOverlay();
  appState.sessionId = null;
  appState.playback.lastAction = null;
  ui.runBtn.disabled = false;
  ui.cancelBtn.disabled = true;
  ui.clearMemoryBtn.disabled = false;
  ui.viewModeBtn.disabled = false;
  setStatus("idle");
  resetVlaPip();
  ui.techLog.textContent = "";
  resetHud();
  resetUpgradeState();
  resetSceneState();
  if (applyMemory) applyWorldMemoryToScene();
  appState.sceneBounds = computeSceneBounds(appState.world);
  renderWorld();
  buildThreeWorld();
  renderSceneState();
  renderSceneHud();
  appState.dom.robot?.classList.remove("moving", "thinking", "just-activated");
  clearThreeEffects();
  cancelThreeTweens();
  setSceneMode("idle", "系统空闲");
}

async function resetToInitialWorld(options = {}) {
  const {
    successMessage = "已重置到初始世界",
    logMessage = "[control] 已重置页面并清空世界记忆",
    failureMessage = "重置失败，请稍后重试",
  } = options;
  try {
    const pendingSessionId = appState.sessionId;
    if (pendingSessionId) {
      closeSource();
      clearPlaybackQueue();
      cancelSession(pendingSessionId).catch((err) => {
        appendTechLog(`[warn] cancel 请求失败：${String(err)}`);
      });
    }
    await clearWorldMemory();
    resetAll({ applyMemory: false });
    renderSceneHud();
    setSceneMode("idle", successMessage);
    appendTechLog(logMessage);
  } catch (err) {
    setSceneMode("done", failureMessage);
    appendTechLog(`[error] ${String(err)}`);
  }
}

async function runDemo() {
  try {
    if (!ui.goalInput.value.trim()) {
      appendTechLog("[error] 请输入任务指令");
      return;
    }
    await loadWorldMemory();
    resetAll();
    const session = await createSession();
    appState.sessionId = session.session_id;
    appState.isSessionRunning = true;
    ui.runBtn.disabled = true;
    ui.cancelBtn.disabled = false;
    ui.clearMemoryBtn.disabled = true;
    ui.viewModeBtn.disabled = true;
    setStatus("streaming");
    startFovLoop();
    connectStream(session.session_id);
  } catch (err) {
    const msg = String(err || "");
    if (msg.includes("physics_busy")) {
      appendTechLog("[busy] 当前有其他 physics/hybrid 会话正在运行，请稍后重试");
    } else {
      appendTechLog(`[error] ${msg}`);
    }
    appState.isSessionRunning = false;
    ui.runBtn.disabled = false;
    ui.cancelBtn.disabled = true;
    ui.clearMemoryBtn.disabled = false;
    ui.viewModeBtn.disabled = false;
  }
}

function finalizeSessionUI(payload) {
  appState.isSessionRunning = false;
  stopHudTimer();
  // A5.c: flush 未渲染的 chunk + 去 streaming 光标；兜底把残留 "planning" 占位卡按任务最终 reason 升级
  flushReasoningRaf();
  appState.reasoning.activeStreamStepId = null;
  finalizePlaceholderStatuses(payload);
  setStatus(statusFromTaskFinished(payload));
  ui.cancelBtn.disabled = true;
  ui.runBtn.disabled = false;
  ui.clearMemoryBtn.disabled = false;
  ui.viewModeBtn.disabled = false;
  setSceneMode("done", isQaAnswerPayload(payload) ? "回答完成" : `${resultTitleFromPayload(payload)}：${resultMessageFromPayload(payload)}`);
  appState.dom.robot?.classList.remove("thinking");
  appState.dom.robot?.classList.remove("moving");
  clearThreeEffects();
  cancelThreeTweens();
  // C3: 延 move-ms+200ms 再停 rAF，让最后一段 transition 跑完避免扇形定在半路
  scheduleFovStop();
  showResultOverlay(payload);
  loadWorldMemory()
    .then(() => renderSceneHud())
    .catch((err) => appendTechLog(`[warn] ${String(err)}`));
}

async function stopDemo() {
  if (!appState.isSessionRunning) return;

  // 前端立刻收尾：清掉缓存动画、关 SSE，避免播完后再弹 goal_satisfied
  clearPlaybackQueue();
  closeSource();
  appState.dom.robot?.classList.remove("moving", "thinking");

  const cancelledPayload = {
    terminated_reason: "cancelled",
    success: false,
    message: "任务已取消",
  };
  finalizeSessionUI(cancelledPayload);
  fadeStackAllOnFinish(cancelledPayload);
  setSceneMode("done", "任务已取消");
  appendTechLog("[control] 已取消任务");

  // fire-and-forget cancel：覆盖"后端 loop 尚未结束"的极端情况
  if (appState.sessionId) {
    const pendingSessionId = appState.sessionId;
    cancelSession(pendingSessionId).catch((err) => {
      appendTechLog(`[warn] cancel 请求失败：${String(err)}`);
    });
  }
}

function setupResizeObserver() {
  const observer = new ResizeObserver(() => {
    updateSceneScale();
    updateFov();
    resizeThreeRenderer();
  });
  observer.observe(ui.scene);
  observer.observe(ui.miniMap);
  observer.observe(ui.threeSceneHost);
}

function registerEvents() {
  ui.runBtn.addEventListener("click", runDemo);
  ui.cancelBtn.addEventListener("click", stopDemo);
  ui.resetBtn.addEventListener("click", () => resetToInitialWorld());
  ui.viewModeBtn.addEventListener("click", toggleViewMode);
  ui.retryBtn.addEventListener("click", () => {
    hideResultOverlay();
    runDemo();
  });
  ui.focusGoalBtn.addEventListener("click", () => {
    hideResultOverlay();
    ui.goalInput.focus();
  });
  ui.closeResultBtn.addEventListener("click", hideResultOverlay);
  ui.playbackSpeedSelect.addEventListener("change", () => {
    appState.playback.speed = Number(ui.playbackSpeedSelect.value || "1");
    setMotionDurationBySpeed();
  });
  ui.clearLogBtn.addEventListener("click", () => {
    ui.techLog.textContent = "";
  });
  ui.clearMemoryBtn.addEventListener("click", async () => {
    if (appState.isSessionRunning) {
      setSceneMode("executing", "任务运行中，暂不能清空世界记忆");
      appendTechLog("[warn] 任务运行中，暂不能清空记忆");
      return;
    }
    await resetToInitialWorld({
      successMessage: "已清空世界记忆，后续任务将按初始世界重新推理",
      logMessage: "[control] 已清空世界记忆",
      failureMessage: "清空世界记忆失败，请稍后重试",
    });
  });

  document.addEventListener("keydown", (event) => {
    if (event.ctrlKey && event.key === "Enter") {
      event.preventDefault();
      runDemo();
    }
    if (event.key === "Escape") {
      event.preventDefault();
      stopDemo();
    }
  });

  // A4.c: toggle 不冒泡，必须捕获阶段委托；把用户的折叠意图写回 buffer.opened，防止 renderTimeline 重建时丢失
  ui.timeline.addEventListener(
    "toggle",
    (event) => {
      const target = event.target;
      if (!(target instanceof HTMLElement) || !target.classList.contains("timeline-reasoning")) return;
      const card = target.closest(".timeline-card");
      const stepId = card?.dataset?.stepId;
      if (!stepId) return;
      const buffer = appState.reasoning.buffersByStepId.get(stepId);
      if (buffer) buffer.opened = target.open;
    },
    true,
  );
}

async function init() {
  await loadWorld();
  await loadWorldMemory();
  applyViewMode({ rerender: false });
  resetSceneState();
  applyWorldMemoryToScene();
  renderWorld();
  initThreeScene();
  buildThreeWorld();
  renderSceneState();
  renderSceneHud();
  resetTimelineState();
  await loadExamples();
  setMotionDurationBySpeed();
  setupResizeObserver();
  registerEvents();
}

init().catch((err) => {
  appendTechLog(`[error] init failed: ${String(err)}`);
});
