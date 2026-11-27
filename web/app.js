import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const NUM_AGENTS = 250;
const container = document.getElementById("canvas-container");

// Scene, Camera, Renderer
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x0b1220);
scene.fog = new THREE.FogExp2(0x0b1220, 0.0012);

const camera = new THREE.PerspectiveCamera(55, container.clientWidth / container.clientHeight, 0.5, 1500);
camera.position.set(0, 140, 240);

const renderer = new THREE.WebGLRenderer({ antialias: true });
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.maxPolarAngle = Math.PI * 0.48;

// Lighting
scene.add(new THREE.AmbientLight(0xffffff, 0.7));
const sun = new THREE.DirectionalLight(0xfff4e0, 1.4);
sun.position.set(120, 220, 100);
scene.add(sun);

// Green Grass Baseplate (520m x 520m)
const baseGeo = new THREE.BoxGeometry(520, 4, 520);
const baseMat = new THREE.MeshStandardMaterial({ color: 0x2e8b57, roughness: 0.9 });
const baseplate = new THREE.Mesh(baseGeo, baseMat);
baseplate.position.y = -2;
scene.add(baseplate);

const grid = new THREE.GridHelper(520, 52, 0x1e5e3a, 0x246d44);
grid.position.y = 0.05;
scene.add(grid);

// 410m Red Ring (Radius 205m, dynamically scaled)
const ringGeo = new THREE.RingGeometry(0.985, 1.0, 128);
ringGeo.rotateX(-Math.PI / 2);
const ringMat = new THREE.MeshBasicMaterial({ color: 0xff2222, side: THREE.DoubleSide });
const redRing = new THREE.Mesh(ringGeo, ringMat);
redRing.position.y = 0.12;
redRing.scale.setScalar(205);
scene.add(redRing);

// 250 Agents (InstancedMesh for 60 FPS performance)
const agentGeo = new THREE.CapsuleGeometry(0.65, 1.3, 4, 8);
const agentMat = new THREE.MeshStandardMaterial({ color: 0x60a5fa, roughness: 0.5 });
const agentMesh = new THREE.InstancedMesh(agentGeo, agentMat, NUM_AGENTS);
scene.add(agentMesh);

// Custom Agent #000 Golden Halo
const crownGeo = new THREE.TorusGeometry(1.1, 0.16, 8, 24);
crownGeo.rotateX(Math.PI / 2);
const crownMesh = new THREE.Mesh(crownGeo, new THREE.MeshBasicMaterial({ color: 0xf59e0b }));
scene.add(crownMesh);

// NPC Chaos Cars (up to 6)
const carMeshes = [];
for (let i = 0; i < 6; i++) {
  const car = new THREE.Mesh(
    new THREE.BoxGeometry(3.2, 1.8, 5.4),
    new THREE.MeshStandardMaterial({ color: 0xff4500, emissive: 0x551100 })
  );
  car.visible = false;
  scene.add(car);
  carMeshes.push(car);
}

// Disaster Marker Ring
const disMarker = new THREE.Mesh(
  new THREE.RingGeometry(8, 12, 48).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xf97316, side: THREE.DoubleSide, transparent: true, opacity: 0.7 })
);
disMarker.position.y = 0.2;
scene.add(disMarker);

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

  redRing.scale.setScalar(frame.ringRadius);

  if (frame.disaster) {
    document.getElementById("disaster-name").textContent = frame.disaster.name;
    document.getElementById("disaster-timer").textContent = `${frame.disaster.timer.toFixed(1)}s`;
    disMarker.position.set(frame.disaster.origin[0], 0.25, frame.disaster.origin[2]);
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

  // Update 250 agents
  const agents = frame.agents || [];
  for (let i = 0; i < agents.length && i < NUM_AGENTS; i++) {
    const [x, y, z, yaw, hp, alive] = agents[i];
    if (!alive) {
      dummy.position.set(0, -50, 0);
      dummy.scale.setScalar(0.01);
    } else {
      dummy.position.set(x, y, z);
      dummy.rotation.set(0, yaw, 0);
      dummy.scale.setScalar(1);
    }
    dummy.updateMatrix();
    agentMesh.setMatrixAt(i, dummy.matrix);

    if (i === 0) {
      color.setHex(0xf59e0b); // Custom Engine #000 Gold
      crownMesh.visible = !!alive;
      crownMesh.position.set(x, y + 1.8, z);
      if (followCustom && alive) {
        controls.target.set(x, y, z);
      }
    } else {
      color.setHSL(0.35 * (hp / 100), 0.8, 0.55);
    }
    agentMesh.setColorAt(i, color);
  }
  agentMesh.instanceMatrix.needsUpdate = true;
  if (agentMesh.instanceColor) agentMesh.instanceColor.needsUpdate = true;

  // Update NPC cars
  const cars = frame.cars || [];
  for (let c = 0; c < carMeshes.length; c++) {
    if (c < cars.length) {
      carMeshes[c].visible = true;
      carMeshes[c].position.set(cars[c][0], 0.9, cars[c][1]);
    } else {
      carMeshes[c].visible = false;
    }
  }

  // Leaderboard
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

  // Kill-Feed
  const kf = document.getElementById("kill-feed");
  kf.innerHTML = (frame.events || []).slice().reverse().map((ev) => `<li>${ev}</li>`).join("");
}

// Connect to Cloudflare Worker WebSocket (auto-detect when hosted on Workers)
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

// Local Demo Mode (preview 410m ring & 250 agents without Colab running)
document.getElementById("btn-demo").addEventListener("click", () => {
  demoActive = !demoActive;
});

let demoTick = 0;
function runDemoStep() {
  demoTick += 0.05;
  const ringR = Math.max(205 - Math.floor(demoTick / 20) * 2.5, 25);
  const agents = [];
  for (let i = 0; i < NUM_AGENTS; i++) {
    const a = (i / NUM_AGENTS) * Math.PI * 2 + demoTick * (0.05 + (i % 5) * 0.01);
    const r = (20 + (i % 170)) * (ringR / 205);
    agents.push([Math.cos(a) * r, 1.1, Math.sin(a) * r, -a, 100 - (i % 30), 1, -1, 0, 0]);
  }
  applyTelemetryFrame({
    round: 1,
    aliveCount: 250,
    ringRadius: ringR,
    shrinkTimer: 20 - (demoTick % 20),
    disaster: { name: "#036 3 NPC Drift Cars", origin: [0, 0, 0], timer: 12 - (demoTick % 12) },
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
  if (demoActive) runDemoStep();
  controls.update();
  renderer.render(scene, camera);
}
animate();
