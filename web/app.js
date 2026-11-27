import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const NUM_AGENTS = 250;
const container = document.getElementById("canvas-container");

// --- Scene, Camera, Renderer with Shadows & Tone Mapping ---
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x09111e);
scene.fog = new THREE.FogExp2(0x09111e, 0.0011);

const camera = new THREE.PerspectiveCamera(52, container.clientWidth / container.clientHeight, 0.5, 1800);
camera.position.set(0, 115, 210);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.1;
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.maxPolarAngle = Math.PI * 0.47;
controls.minDistance = 12;
controls.maxDistance = 420;

// --- Lighting ---
const hemiLight = new THREE.HemisphereLight(0xdbeafe, 0x1e3a2f, 0.85);
scene.add(hemiLight);

const sun = new THREE.DirectionalLight(0xfff1d6, 1.8);
sun.position.set(140, 240, 120);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.near = 20;
sun.shadow.camera.far = 650;
const d = 240;
sun.shadow.camera.left = -d;
sun.shadow.camera.right = d;
sun.shadow.camera.top = d;
sun.shadow.camera.bottom = -d;
scene.add(sun);

// --- Procedural Grass Texture ---
function createGrassTexture() {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#2b7a4b";
  ctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 14000; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    const shade = Math.random();
    ctx.fillStyle = shade > 0.66 ? "#36945b" : shade > 0.33 ? "#24683f" : "#1e5735";
    ctx.fillRect(x, y, 2 + Math.random() * 2, 3 + Math.random() * 4);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(28, 28);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

// --- Detailed Baseplate + Cliff Rim ---
const baseGeo = new THREE.BoxGeometry(540, 10, 540);
const baseMat = new THREE.MeshStandardMaterial({
  map: createGrassTexture(),
  roughness: 0.92,
  metalness: 0.02,
});
const baseplate = new THREE.Mesh(baseGeo, baseMat);
baseplate.position.y = -5;
baseplate.receiveShadow = true;
scene.add(baseplate);

const rimGeo = new THREE.BoxGeometry(552, 12, 552);
const rimMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.95 });
const rimBase = new THREE.Mesh(rimGeo, rimMat);
rimBase.position.y = -6.2;
scene.add(rimBase);

// Subtle tactical distance rings on grass
[50, 100, 150, 205].forEach((r) => {
  const g = new THREE.RingGeometry(r - 0.35, r + 0.35, 96).rotateX(-Math.PI / 2);
  const m = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.08, side: THREE.DoubleSide });
  const mesh = new THREE.Mesh(g, m);
  mesh.position.y = 0.04;
  scene.add(mesh);
});

// --- Environmental Props (Trees, Rocks, Grab-Anchor Pillars) ---
function addSceneryProps() {
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x5c3a21, roughness: 0.9 });
  const leafMat = new THREE.MeshStandardMaterial({ color: 0x1b6e3c, roughness: 0.8 });
  const rockMat = new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.85, flatShading: true });
  const anchorMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, metalness: 0.7, roughness: 0.3 });

  // Deterministic pseudo-random placement
  let seed = 1337;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  for (let i = 0; i < 48; i++) {
    const angle = rand() * Math.PI * 2;
    const dist = 35 + rand() * 195;
    const x = Math.cos(angle) * dist;
    const z = Math.sin(angle) * dist;

    if (i < 24) {
      // Stylized Pine Tree
      const tree = new THREE.Group();
      const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.65, 3.2, 6), trunkMat);
      trunk.position.y = 1.6;
      trunk.castShadow = true;
      const c1 = new THREE.Mesh(new THREE.ConeGeometry(2.6, 4.5, 7), leafMat);
      c1.position.y = 4.5;
      c1.castShadow = true;
      const c2 = new THREE.Mesh(new THREE.ConeGeometry(1.9, 3.6, 7), leafMat);
      c2.position.y = 6.8;
      c2.castShadow = true;
      tree.add(trunk, c1, c2);
      tree.position.set(x, 0, z);
      tree.scale.setScalar(0.85 + rand() * 0.5);
      scene.add(tree);
    } else if (i < 40) {
      // Low-poly Boulder
      const rock = new THREE.Mesh(new THREE.DodecahedronGeometry(1.4 + rand() * 1.4, 0), rockMat);
      rock.position.set(x, 0.8, z);
      rock.rotation.set(rand() * 3, rand() * 3, 0);
      rock.castShadow = true;
      rock.receiveShadow = true;
      scene.add(rock);
    } else {
      // Metal Grab-Anchor Pillar
      const pillar = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.7, 3.8, 12), anchorMat);
      pillar.position.set(x, 1.9, z);
      pillar.castShadow = true;
      scene.add(pillar);
    }
  }
}
addSceneryProps();

// --- 410m Red Ring (Ground Ring + Glowing Energy Wall) ---
const ringGround = new THREE.Mesh(
  new THREE.RingGeometry(0.985, 1.0, 128).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xff2222, side: THREE.DoubleSide })
);
ringGround.position.y = 0.12;
ringGround.scale.setScalar(205);
scene.add(ringGround);

const ringWall = new THREE.Mesh(
  new THREE.CylinderGeometry(1, 1, 14, 128, 1, true),
  new THREE.MeshBasicMaterial({
    color: 0xff1e1e,
    transparent: true,
    opacity: 0.18,
    side: THREE.DoubleSide,
    depthWrite: false,
  })
);
ringWall.position.y = 7;
ringWall.scale.set(205, 1, 205);
scene.add(ringWall);

// --- 250 Articulated Ragdoll Agents (5 InstancedMeshes = 60 FPS!) ---
const torsoMesh = new THREE.InstancedMesh(
  new THREE.BoxGeometry(0.95, 1.2, 0.55),
  new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.1 }),
  NUM_AGENTS
);
torsoMesh.castShadow = true;

const headMesh = new THREE.InstancedMesh(
  new THREE.SphereGeometry(0.42, 10, 10),
  new THREE.MeshStandardMaterial({ roughness: 0.4 }),
  NUM_AGENTS
);
headMesh.castShadow = true;

const legGeo = new THREE.BoxGeometry(0.32, 0.85, 0.32);
const legMat = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.6 });
const legLMesh = new THREE.InstancedMesh(legGeo, legMat, NUM_AGENTS);
const legRMesh = new THREE.InstancedMesh(legGeo, legMat, NUM_AGENTS);
legLMesh.castShadow = true;
legRMesh.castShadow = true;

const armGeo = new THREE.BoxGeometry(0.26, 0.78, 0.26);
const armMat = new THREE.MeshStandardMaterial({ roughness: 0.5 });
const armLMesh = new THREE.InstancedMesh(armGeo, armMat, NUM_AGENTS);
const armRMesh = new THREE.InstancedMesh(armGeo, armMat, NUM_AGENTS);

scene.add(torsoMesh, headMesh, legLMesh, legRMesh, armLMesh, armRMesh);

// Custom Agent #000 Golden Crown & Ground Aura
const customGroup = new THREE.Group();
const crownMesh = new THREE.Mesh(
  new THREE.TorusGeometry(0.85, 0.12, 8, 24).rotateX(Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xf59e0b })
);
crownMesh.position.y = 2.2;
const auraMesh = new THREE.Mesh(
  new THREE.RingGeometry(1.4, 2.0, 32).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.65, side: THREE.DoubleSide })
);
auraMesh.position.y = 0.15;
customGroup.add(crownMesh, auraMesh);
scene.add(customGroup);

// --- Detailed NPC Chaos Cars (up to 6) ---
function createDetailedCar() {
  const car = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(3.2, 1.1, 5.8),
    new THREE.MeshStandardMaterial({ color: 0xe11d48, metalness: 0.5, roughness: 0.3 })
  );
  body.position.y = 0.85;
  body.castShadow = true;

  const cabin = new THREE.Mesh(
    new THREE.BoxGeometry(2.5, 0.85, 2.9),
    new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.8, roughness: 0.15 })
  );
  cabin.position.set(0, 1.7, -0.3);
  cabin.castShadow = true;

  const wheelGeo = new THREE.CylinderGeometry(0.55, 0.55, 0.45, 14);
  wheelGeo.rotateZ(Math.PI / 2);
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.8 });
  [
    [-1.65, 0.55, 1.8],
    [1.65, 0.55, 1.8],
    [-1.65, 0.55, -1.8],
    [1.65, 0.55, -1.8],
  ].forEach(([wx, wy, wz]) => {
    const w = new THREE.Mesh(wheelGeo, wheelMat);
    w.position.set(wx, wy, wz);
    car.add(w);
  });

  const headlightMat = new THREE.MeshBasicMaterial({ color: 0xfef08a });
  [-1.0, 1.0].forEach((lx) => {
    const hl = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.25, 0.15), headlightMat);
    hl.position.set(lx, 0.9, 2.92);
    car.add(hl);
  });

  car.add(body, cabin);
  car.visible = false;
  return car;
}

const carMeshes = Array.from({ length: 6 }, () => {
  const c = createDetailedCar();
  scene.add(c);
  return c;
});
const prevCarPos = Array.from({ length: 6 }, () => new THREE.Vector3());

// --- 3D Disaster Visuals ---
const disGroup = new THREE.Group();
scene.add(disGroup);

const disMarker = new THREE.Mesh(
  new THREE.RingGeometry(10, 13, 48).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xf97316, side: THREE.DoubleSide, transparent: true, opacity: 0.75 })
);
disMarker.position.y = 0.22;

const tornadoFunnel = new THREE.Mesh(
  new THREE.ConeGeometry(22, 65, 24, 1, true),
  new THREE.MeshBasicMaterial({ color: 0x94a3b8, transparent: true, opacity: 0.28, wireframe: true })
);
tornadoFunnel.rotation.x = Math.PI;
tornadoFunnel.position.y = 32;

const blackHole = new THREE.Mesh(
  new THREE.SphereGeometry(5.5, 24, 24),
  new THREE.MeshBasicMaterial({ color: 0x000000 })
);
blackHole.position.y = 6;
const bhDisk = new THREE.Mesh(
  new THREE.RingGeometry(6.5, 14, 48).rotateX(-Math.PI / 2.4),
  new THREE.MeshBasicMaterial({ color: 0xf97316, side: THREE.DoubleSide, transparent: true, opacity: 0.8 })
);
bhDisk.position.y = 6;

const sweepBeam = new THREE.Mesh(
  new THREE.BoxGeometry(200, 2.2, 3.2),
  new THREE.MeshStandardMaterial({ color: 0xef4444, emissive: 0x991b1b })
);
sweepBeam.position.set(100, 1.4, 0);
const sweepPivot = new THREE.Group();
sweepPivot.add(sweepBeam);
scene.add(sweepPivot);

disGroup.add(disMarker, tornadoFunnel, blackHole, bhDisk);

let followCustom = false;
let demoActive = false;
let ws = null;
const dummy = new THREE.Object3D();
const color = new THREE.Color();

function applyTelemetryFrame(frame) {
  document.getElementById("round-num").textContent = frame.round;
  document.getElementById("alive-count").textContent = `${frame.aliveCount} / 250`;
  document.getElementById("ring-diam").textContent = `${(frame.ringRadius * 2).toFixed(1)} m`;
  document.getElementById("shrink-timer").textContent = `${frame.shrinkTimer.toFixed(1)} s`;

  ringGround.scale.setScalar(frame.ringRadius);
  ringWall.scale.set(frame.ringRadius, 1, frame.ringRadius);

  if (frame.disaster) {
    document.getElementById("disaster-name").textContent = frame.disaster.name;
    document.getElementById("disaster-timer").textContent = `${frame.disaster.timer.toFixed(1)}s`;
    disGroup.position.set(frame.disaster.origin[0], 0, frame.disaster.origin[2]);
    const cat = frame.disaster.category ?? 0;
    tornadoFunnel.visible = cat === 0;
    sweepPivot.visible = cat === 2;
    blackHole.visible = cat === 3;
    bhDisk.visible = cat === 3;
  }

  if (frame.customAgent) {
    document.getElementById("custom-hp").textContent = frame.customAgent.hp.toFixed(1);
    document.getElementById("custom-wins").textContent = frame.customAgent.wins;
    document.getElementById("custom-alive").textContent = frame.customAgent.alive ? "ALIVE" : "ELIMINATED";
    const attn = frame.customAgent.attn || [0.25, 0.25, 0.25, 0.25];
    for (let i = 0; i < 4; i++) {
      document.getElementById(`attn-${i}`).value = attn[i];
    }
  }

  const agents = frame.agents || [];
  for (let i = 0; i < agents.length && i < NUM_AGENTS; i++) {
    const [x, y, z, yaw, hp, alive, grabTarget, legL = 0, legR = 0] = agents[i];
    if (!alive) {
      dummy.position.set(0, -100, 0);
      dummy.scale.setScalar(0.001);
      dummy.updateMatrix();
      torsoMesh.setMatrixAt(i, dummy.matrix);
      headMesh.setMatrixAt(i, dummy.matrix);
      legLMesh.setMatrixAt(i, dummy.matrix);
      legRMesh.setMatrixAt(i, dummy.matrix);
      armLMesh.setMatrixAt(i, dummy.matrix);
      armRMesh.setMatrixAt(i, dummy.matrix);
      if (i === 0) customGroup.visible = false;
      continue;
    }

    const sinY = Math.sin(yaw);
    const cosY = Math.cos(yaw);

    // Torso
    dummy.position.set(x, y + 0.35, z);
    dummy.rotation.set(0, yaw, 0);
    dummy.scale.setScalar(1);
    dummy.updateMatrix();
    torsoMesh.setMatrixAt(i, dummy.matrix);

    // Head
    dummy.position.set(x, y + 1.32, z);
    dummy.rotation.set(0, yaw, 0);
    dummy.updateMatrix();
    headMesh.setMatrixAt(i, dummy.matrix);

    // Legs (animated from limb_angles)
    dummy.position.set(x - cosY * 0.25, y - 0.5, z + sinY * 0.25);
    dummy.rotation.set(legL, yaw, 0);
    dummy.updateMatrix();
    legLMesh.setMatrixAt(i, dummy.matrix);

    dummy.position.set(x + cosY * 0.25, y - 0.5, z - sinY * 0.25);
    dummy.rotation.set(legR, yaw, 0);
    dummy.updateMatrix();
    legRMesh.setMatrixAt(i, dummy.matrix);

    // Arms (raised forward if grabbing!)
    const armPitch = grabTarget >= 0 ? -1.35 : -legR * 0.7;
    dummy.position.set(x - cosY * 0.65, y + 0.42, z + sinY * 0.65);
    dummy.rotation.set(armPitch, yaw, 0);
    dummy.updateMatrix();
    armLMesh.setMatrixAt(i, dummy.matrix);

    dummy.position.set(x + cosY * 0.65, y + 0.42, z - sinY * 0.65);
    dummy.rotation.set(grabTarget >= 0 ? -1.35 : -legL * 0.7, yaw, 0);
    dummy.updateMatrix();
    armRMesh.setMatrixAt(i, dummy.matrix);

    if (i === 0) {
      color.setHex(0xf59e0b);
      customGroup.visible = true;
      customGroup.position.set(x, y, z);
      if (followCustom) {
        controls.target.set(x, y + 1, z);
      }
    } else {
      color.setHSL(0.36 * (hp / 100), 0.85, 0.52);
    }
    torsoMesh.setColorAt(i, color);
    headMesh.setColorAt(i, color);
    armLMesh.setColorAt(i, color);
    armRMesh.setColorAt(i, color);
  }

  [torsoMesh, headMesh, legLMesh, legRMesh, armLMesh, armRMesh].forEach((m) => {
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
  });

  // Update NPC cars with heading rotation
  const cars = frame.cars || [];
  for (let c = 0; c < carMeshes.length; c++) {
    if (c < cars.length) {
      const cx = cars[c][0];
      const cz = cars[c][1];
      const dx = cx - prevCarPos[c].x;
      const dz = cz - prevCarPos[c].z;
      if (dx * dx + dz * dz > 0.01) {
        carMeshes[c].rotation.y = Math.atan2(dx, dz);
      }
      prevCarPos[c].set(cx, 0, cz);
      carMeshes[c].visible = true;
      carMeshes[c].position.set(cx, 0, cz);
    } else {
      carMeshes[c].visible = false;
    }
  }

  const lbBody = document.getElementById("leaderboard-body");
  lbBody.innerHTML = (frame.leaderboard || [])
    .map(
      (row) => `<tr class="${row.isCustom ? "custom-row" : ""}">
        <td>${row.isCustom ? "★ CUSTOM #000" : `Agent #${String(row.id).padStart(3, "0")}`}</td>
        <td>${row.hp.toFixed(0)}</td>
        <td>${row.wins}</td>
        <td>${row.alive ? "ALIVE" : "OUT"}</td>
      </tr>`
    )
    .join("");

  const kf = document.getElementById("kill-feed");
  kf.innerHTML = (frame.events || []).slice().reverse().map((ev) => `<li>${ev}</li>`).join("");
}

// --- WebSocket Connection ---
const wsInput = document.getElementById("ws-url");
if (location.protocol === "https:" || location.protocol === "http:") {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  wsInput.value = `${proto}//${location.host}/ws`;
}

function connectWs(url) {
  if (!url) return;
  demoActive = false;
  if (ws) ws.close();
  ws = new WebSocket(url);
  ws.onopen = () => {
    document.getElementById("status-dot").className = "dot live";
  };
  ws.onclose = () => {
    document.getElementById("status-dot").className = "dot offline";
  };
  ws.onmessage = (evt) => {
    try {
      applyTelemetryFrame(JSON.parse(evt.data));
    } catch {}
  };
}

document.getElementById("btn-connect").addEventListener("click", () => {
  connectWs(wsInput.value.trim());
});

if (wsInput.value) {
  connectWs(wsInput.value);
}

document.getElementById("btn-follow").addEventListener("click", () => {
  followCustom = !followCustom;
  document.getElementById("btn-follow").textContent = followCustom ? "Free Camera" : "Follow Custom #000";
});

document.getElementById("btn-demo").addEventListener("click", () => {
  demoActive = !demoActive;
});

let demoTick = 0;
function runDemoStep() {
  demoTick += 0.05;
  const ringR = Math.max(205 - Math.floor(demoTick / 20) * 2.5, 25);
  const agents = [];
  for (let i = 0; i < NUM_AGENTS; i++) {
    const a = (i / NUM_AGENTS) * Math.PI * 2 + demoTick * (0.08 + (i % 5) * 0.015);
    const r = (18 + (i % 175)) * (ringR / 205);
    const swing = Math.sin(demoTick * 7 + i) * 0.65;
    agents.push([Math.cos(a) * r, 1.1, Math.sin(a) * r, -a, 100 - (i % 30), 1, i % 19 === 0 ? 1 : -1, swing, -swing]);
  }
  applyTelemetryFrame({
    round: 1,
    aliveCount: 250,
    ringRadius: ringR,
    shrinkTimer: 20 - (demoTick % 20),
    disaster: { name: "#036 3 NPC Drift Cars", category: 1, origin: [0, 0, 0], timer: 12 - (demoTick % 12) },
    customAgent: { id: 0, alive: true, hp: 100, wins: 3, attn: [0.15, 0.25, 0.45, 0.15] },
    cars: [
      [Math.cos(demoTick * 1.4) * 90, Math.sin(demoTick * 1.4) * 90],
      [Math.cos(demoTick * 1.4 + 2.1) * 90, Math.sin(demoTick * 1.4 + 2.1) * 90],
      [Math.cos(demoTick * 1.4 + 4.2) * 90, Math.sin(demoTick * 1.4 + 4.2) * 90],
    ],
    agents,
    leaderboard: [{ id: 0, isCustom: true, hp: 100, wins: 3, alive: true }],
    events: ["Demo Mode active — Connect Worker WS for live TPU v5e stream."],
  });
}

window.addEventListener("resize", () => {
  camera.aspect = container.clientWidth / container.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(container.clientWidth, container.clientHeight);
});

function animate() {
  requestAnimationFrame(animate);
  tornadoFunnel.rotation.y += 0.08;
  bhDisk.rotation.z += 0.04;
  sweepPivot.rotation.y += 0.04;
  crownMesh.rotation.z += 0.03;
  if (demoActive) runDemoStep();
  controls.update();
  renderer.render(scene, camera);
}
animate();
