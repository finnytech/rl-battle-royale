import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

const NUM_AGENTS = 250;
const container = document.getElementById("canvas-container");

// --- Scene, Camera, Renderer (Daylight Outdoor Stadium) ---
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x87ceeb);
scene.fog = new THREE.FogExp2(0x9bd0eb, 0.00075);

const camera = new THREE.PerspectiveCamera(50, container.clientWidth / container.clientHeight, 0.5, 2500);
camera.position.set(0, 95, 195);

const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
renderer.setSize(container.clientWidth, container.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.08;
container.appendChild(renderer.domElement);

const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.maxPolarAngle = Math.PI * 0.465;
controls.minDistance = 14;
controls.maxDistance = 420;
controls.target.set(0, 2, 0);

// --- Daylight Sky Dome + Sun + Clouds ---
function createSkyDome() {
  const c = document.createElement("canvas");
  c.width = 64;
  c.height = 512;
  const ctx = c.getContext("2d");
  const grad = ctx.createLinearGradient(0, 0, 0, 512);
  grad.addColorStop(0.0, "#1d4ed8");
  grad.addColorStop(0.35, "#38bdf8");
  grad.addColorStop(0.55, "#bae6fd");
  grad.addColorStop(0.7, "#e0f2fe");
  grad.addColorStop(1.0, "#cbd5e1");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 64, 512);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  const sky = new THREE.Mesh(
    new THREE.SphereGeometry(1400, 32, 20),
    new THREE.MeshBasicMaterial({ map: tex, side: THREE.BackSide, depthWrite: false, fog: false })
  );
  scene.add(sky);
}
createSkyDome();

// Lighting
const hemiLight = new THREE.HemisphereLight(0xe0f2fe, 0x3f6212, 0.95);
scene.add(hemiLight);

const sun = new THREE.DirectionalLight(0xfffbeb, 1.9);
sun.position.set(180, 260, 140);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.near = 40;
sun.shadow.camera.far = 750;
const shadowBound = 240;
sun.shadow.camera.left = -shadowBound;
sun.shadow.camera.right = shadowBound;
sun.shadow.camera.top = shadowBound;
sun.shadow.camera.bottom = -shadowBound;
sun.shadow.bias = -0.0005;
scene.add(sun);

// Stylized Drifting Clouds
const clouds = [];
function createClouds() {
  const cloudMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.95, flatShading: true });
  for (let i = 0; i < 18; i++) {
    const group = new THREE.Group();
    const puffs = 3 + (i % 3);
    for (let p = 0; p < puffs; p++) {
      const puff = new THREE.Mesh(new THREE.DodecahedronGeometry(12 + (p % 2) * 6, 1), cloudMat);
      puff.position.set((p - 1.5) * 12, (p % 2) * 3, ((i + p) % 3 - 1) * 6);
      puff.scale.set(1.4, 0.65, 1.0);
      group.add(puff);
    }
    const ang = (i / 18) * Math.PI * 2;
    const dist = 240 + (i % 4) * 140;
    group.position.set(Math.cos(ang) * dist, 155 + (i % 3) * 28, Math.sin(ang) * dist);
    scene.add(group);
    clouds.push(group);
  }
}
createClouds();

// Surrounding Ocean & Distant Mountain Ridge (No Black Void!)
const ocean = new THREE.Mesh(
  new THREE.PlaneGeometry(3600, 3600).rotateX(-Math.PI / 2),
  new THREE.MeshStandardMaterial({ color: 0x0284c7, roughness: 0.25, metalness: 0.15 })
);
ocean.position.y = -11;
scene.add(ocean);

function createDistantMountains() {
  const mtMat = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.95, flatShading: true });
  const snowMat = new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.9, flatShading: true });
  for (let i = 0; i < 32; i++) {
    const a = (i / 32) * Math.PI * 2;
    const r = 680 + (i % 3) * 110;
    const h = 90 + ((i * 37) % 130);
    const w = 85 + ((i * 23) % 60);
    const mt = new THREE.Mesh(new THREE.ConeGeometry(w, h, 6), mtMat);
    mt.position.set(Math.cos(a) * r, h * 0.5 - 12, Math.sin(a) * r);
    mt.rotation.y = i;
    scene.add(mt);

    if (h > 150) {
      const cap = new THREE.Mesh(new THREE.ConeGeometry(w * 0.34, h * 0.34, 6), snowMat);
      cap.position.set(Math.cos(a) * r, h * 0.83 - 12, Math.sin(a) * r);
      cap.rotation.y = i;
      scene.add(cap);
    }
  }
}
createDistantMountains();

// --- Detailed Procedural Grass & Terrain Baseplate ---
function createGrassTexture() {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#3f8f47";
  ctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 18000; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    const r = Math.random();
    ctx.fillStyle = r > 0.72 ? "#4ca653" : r > 0.4 ? "#367d3d" : "#2f6e35";
    ctx.fillRect(x, y, 2, 4 + Math.random() * 3);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(34, 34);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

const baseplate = new THREE.Mesh(
  new THREE.BoxGeometry(540, 12, 540),
  new THREE.MeshStandardMaterial({ map: createGrassTexture(), roughness: 0.9, metalness: 0.02 })
);
baseplate.position.y = -6;
baseplate.receiveShadow = true;
scene.add(baseplate);

// Concrete Island Retaining Wall
const islandWall = new THREE.Mesh(
  new THREE.BoxGeometry(550, 14, 550),
  new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.85 })
);
islandWall.position.y = -7.3;
scene.add(islandWall);

// --- Logical Arena Landmarks: Central Helipad Plaza + 4 Asphalt Roads + Stadium Floodlights ---
function buildArenaLandmarks() {
  // Central Concrete Plaza
  const plaza = new THREE.Mesh(
    new THREE.CylinderGeometry(24, 25, 0.28, 48),
    new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.82 })
  );
  plaza.position.y = 0.05;
  plaza.receiveShadow = true;
  scene.add(plaza);

  const plazaRing = new THREE.Mesh(
    new THREE.RingGeometry(18.5, 20.0, 48).rotateX(-Math.PI / 2),
    new THREE.MeshBasicMaterial({ color: 0xfacc15, side: THREE.DoubleSide })
  );
  plazaRing.position.y = 0.21;
  scene.add(plazaRing);

  // 4 Cardinal Asphalt Roads for NPC Drift Cars
  const roadMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.85 });
  const dashMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc });
  const roadNS = new THREE.Mesh(new THREE.BoxGeometry(11, 0.14, 536), roadMat);
  roadNS.position.y = 0.02;
  roadNS.receiveShadow = true;
  const roadEW = new THREE.Mesh(new THREE.BoxGeometry(536, 0.14, 11), roadMat);
  roadEW.position.y = 0.02;
  roadEW.receiveShadow = true;
  scene.add(roadNS, roadEW);

  for (let d = 32; d <= 250; d += 14) {
    [
      [0, d, 0.4, 5.5],
      [0, -d, 0.4, 5.5],
      [d, 0, 5.5, 0.4],
      [-d, 0, 5.5, 0.4],
    ].forEach(([x, z, w, l]) => {
      const dash = new THREE.Mesh(new THREE.BoxGeometry(w, 0.16, l), dashMat);
      dash.position.set(x, 0.03, z);
      scene.add(dash);
    });
  }

  // 8 Stadium Floodlight Towers around the 540m perimeter
  const poleMat = new THREE.MeshStandardMaterial({ color: 0x334155, metalness: 0.6, roughness: 0.4 });
  const lampMat = new THREE.MeshBasicMaterial({ color: 0xfef9c3 });
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2 + Math.PI / 8;
    const x = Math.cos(a) * 248;
    const z = Math.sin(a) * 248;
    const tower = new THREE.Group();
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 1.5, 38, 8), poleMat);
    pole.position.y = 19;
    pole.castShadow = true;
    const head = new THREE.Mesh(new THREE.BoxGeometry(9, 3.2, 2.2), poleMat);
    head.position.set(0, 38, 0);
    const bulbs = new THREE.Mesh(new THREE.BoxGeometry(8.2, 2.4, 0.4), lampMat);
    bulbs.position.set(0, 38, 1.15);
    tower.add(pole, head, bulbs);
    tower.position.set(x, 0, z);
    tower.lookAt(0, 0, 0);
    scene.add(tower);
  }
}
buildArenaLandmarks();

// --- Natural Tree Groves, Rock Outcrops, Concrete Barriers & Grab-Anchor Bollards ---
function buildEnvironmentProps() {
  const trunkMat = new THREE.MeshStandardMaterial({ color: 0x6b4423, roughness: 0.92 });
  const pineMat = new THREE.MeshStandardMaterial({ color: 0x166534, roughness: 0.82, flatShading: true });
  const oakMat = new THREE.MeshStandardMaterial({ color: 0x228b22, roughness: 0.8, flatShading: true });
  const rockMat = new THREE.MeshStandardMaterial({ color: 0x78716c, roughness: 0.88, flatShading: true });
  const barrierMat = new THREE.MeshStandardMaterial({ color: 0x94a3b8, roughness: 0.85 });
  const anchorMat = new THREE.MeshStandardMaterial({ color: 0xf59e0b, metalness: 0.65, roughness: 0.3 });

  let seed = 4242;
  const rand = () => {
    seed = (seed * 16807) % 2147483647;
    return (seed - 1) / 2147483646;
  };

  const isOnRoadOrPlaza = (x, z) => Math.hypot(x, z) < 32 || Math.abs(x) < 12 || Math.abs(z) < 12;

  // 80 Stylized Trees (Pine + Oak mix)
  for (let i = 0; i < 80; i++) {
    const a = rand() * Math.PI * 2;
    const r = 38 + rand() * 195;
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    if (isOnRoadOrPlaza(x, z)) continue;

    const tree = new THREE.Group();
    const scale = 0.85 + rand() * 0.75;
    if (i % 2 === 0) {
      const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.75, 3.8, 7), trunkMat);
      trunk.position.y = 1.9;
      trunk.castShadow = true;
      const c1 = new THREE.Mesh(new THREE.ConeGeometry(3.2, 5.2, 7), pineMat);
      c1.position.y = 5.2;
      c1.castShadow = true;
      const c2 = new THREE.Mesh(new THREE.ConeGeometry(2.4, 4.4, 7), pineMat);
      c2.position.y = 8.0;
      c2.castShadow = true;
      const c3 = new THREE.Mesh(new THREE.ConeGeometry(1.5, 3.2, 7), pineMat);
      c3.position.y = 10.3;
      c3.castShadow = true;
      tree.add(trunk, c1, c2, c3);
    } else {
      const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.8, 4.2, 7), trunkMat);
      trunk.position.y = 2.1;
      trunk.castShadow = true;
      const crown = new THREE.Mesh(new THREE.DodecahedronGeometry(3.2, 1), oakMat);
      crown.position.y = 6.0;
      crown.scale.set(1.1, 0.85, 1.1);
      crown.castShadow = true;
      tree.add(trunk, crown);
    }
    tree.position.set(x, 0, z);
    tree.scale.setScalar(scale);
    scene.add(tree);
  }

  // 36 Rock Outcrops & Concrete Cover Barriers
  for (let i = 0; i < 36; i++) {
    const a = rand() * Math.PI * 2;
    const r = 40 + rand() * 175;
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    if (isOnRoadOrPlaza(x, z)) continue;

    if (i < 22) {
      const rock = new THREE.Mesh(new THREE.DodecahedronGeometry(1.6 + rand() * 2.0, 0), rockMat);
      rock.position.set(x, 0.9, z);
      rock.scale.set(1.3, 0.75, 1.1);
      rock.rotation.set(rand(), rand() * 3, 0);
      rock.castShadow = true;
      rock.receiveShadow = true;
      scene.add(rock);
    } else {
      const barrier = new THREE.Mesh(new THREE.BoxGeometry(5.5, 1.4, 1.0), barrierMat);
      barrier.position.set(x, 0.7, z);
      barrier.rotation.y = a + Math.PI / 2;
      barrier.castShadow = true;
      barrier.receiveShadow = true;
      scene.add(barrier);
    }
  }

  // 12 Industrial Grab-Anchor Bollards (arranged symmetrically at 75m & 145m)
  [75, 145].forEach((rad) => {
    for (let k = 0; k < 6; k++) {
      const a = (k / 6) * Math.PI * 2 + 0.35;
      const pillar = new THREE.Group();
      const base = new THREE.Mesh(new THREE.CylinderGeometry(1.1, 1.3, 0.4, 12), barrierMat);
      base.position.y = 0.2;
      const post = new THREE.Mesh(new THREE.CylinderGeometry(0.55, 0.65, 3.6, 12), anchorMat);
      post.position.y = 2.0;
      post.castShadow = true;
      pillar.add(base, post);
      pillar.position.set(Math.cos(a) * rad, 0, Math.sin(a) * rad);
      scene.add(pillar);
    }
  });
}
buildEnvironmentProps();

// --- 410m Red Ring (Crisp Ground Border + Subtle Translucent Energy Barrier) ---
const ringGround = new THREE.Mesh(
  new THREE.RingGeometry(0.986, 1.0, 128).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xef4444, side: THREE.DoubleSide })
);
ringGround.position.y = 0.22;
ringGround.scale.setScalar(205);
scene.add(ringGround);

const ringWallMat = new THREE.MeshBasicMaterial({
  color: 0xef4444,
  transparent: true,
  opacity: 0.14,
  side: THREE.DoubleSide,
  depthWrite: false,
});
const ringWall = new THREE.Mesh(new THREE.CylinderGeometry(1, 1, 10, 128, 1, true), ringWallMat);
ringWall.position.y = 5;
ringWall.scale.set(205, 1, 205);
scene.add(ringWall);

// --- 250 Articulated Ragdoll Agents (5 InstancedMeshes = 60 FPS) ---
const torsoMesh = new THREE.InstancedMesh(
  new THREE.BoxGeometry(0.95, 1.2, 0.55),
  new THREE.MeshStandardMaterial({ roughness: 0.45, metalness: 0.08 }),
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

// Custom Agent #000 Golden Crown & Aura
const customGroup = new THREE.Group();
const crownMesh = new THREE.Mesh(
  new THREE.TorusGeometry(0.85, 0.13, 8, 24).rotateX(Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xf59e0b })
);
crownMesh.position.y = 2.25;
const auraMesh = new THREE.Mesh(
  new THREE.RingGeometry(1.5, 2.2, 32).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xf59e0b, transparent: true, opacity: 0.75, side: THREE.DoubleSide })
);
auraMesh.position.y = 0.22;
customGroup.add(crownMesh, auraMesh);
scene.add(customGroup);

// --- Detailed NPC Chaos Cars ---
function createDetailedCar(accentColor) {
  const car = new THREE.Group();
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(3.2, 1.1, 6.0),
    new THREE.MeshStandardMaterial({ color: accentColor, metalness: 0.45, roughness: 0.28 })
  );
  body.position.y = 0.88;
  body.castShadow = true;

  const cabin = new THREE.Mesh(
    new THREE.BoxGeometry(2.55, 0.85, 3.0),
    new THREE.MeshStandardMaterial({ color: 0x0f172a, metalness: 0.85, roughness: 0.12 })
  );
  cabin.position.set(0, 1.75, -0.35);
  cabin.castShadow = true;

  const spoiler = new THREE.Mesh(
    new THREE.BoxGeometry(3.1, 0.18, 0.65),
    new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.4 })
  );
  spoiler.position.set(0, 1.72, -2.75);

  const wheelGeo = new THREE.CylinderGeometry(0.58, 0.58, 0.48, 14);
  wheelGeo.rotateZ(Math.PI / 2);
  const wheelMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.8 });
  [
    [-1.65, 0.58, 1.85],
    [1.65, 0.58, 1.85],
    [-1.65, 0.58, -1.85],
    [1.65, 0.58, -1.85],
  ].forEach(([wx, wy, wz]) => {
    const w = new THREE.Mesh(wheelGeo, wheelMat);
    w.position.set(wx, wy, wz);
    car.add(w);
  });

  const hlMat = new THREE.MeshBasicMaterial({ color: 0xfef08a });
  const tlMat = new THREE.MeshBasicMaterial({ color: 0xef4444 });
  [-1.05, 1.05].forEach((lx) => {
    const hl = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.26, 0.12), hlMat);
    hl.position.set(lx, 0.9, 3.02);
    const tl = new THREE.Mesh(new THREE.BoxGeometry(0.65, 0.24, 0.12), tlMat);
    tl.position.set(lx, 0.95, -3.02);
    car.add(hl, tl);
  });

  car.add(body, cabin, spoiler);
  car.visible = false;
  return car;
}

const carColors = [0xe11d48, 0xf97316, 0x2563eb, 0x9333ea, 0x14b8a6, 0xeab308];
const carMeshes = carColors.map((col) => {
  const c = createDetailedCar(col);
  scene.add(c);
  return c;
});
const prevCarPos = Array.from({ length: 6 }, () => new THREE.Vector3());

// --- High-Craft 3D Disaster Visuals (ALL HIDDEN BY DEFAULT!) ---
const disGroup = new THREE.Group();
disGroup.visible = false;
scene.add(disGroup);

// 1. Tornado (Layered swirling translucent cloud rings — NO wireframe!)
const tornadoGroup = new THREE.Group();
const tornadoRings = [];
for (let i = 0; i < 12; i++) {
  const r = 4.5 + i * 2.1;
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(r, 1.4 + i * 0.15, 8, 24).rotateX(Math.PI / 2),
    new THREE.MeshStandardMaterial({
      color: 0xd1d5db,
      transparent: true,
      opacity: 0.42 - i * 0.02,
      roughness: 1.0,
    })
  );
  ring.position.y = 2 + i * 4.5;
  tornadoGroup.add(ring);
  tornadoRings.push(ring);
}
tornadoGroup.visible = false;
disGroup.add(tornadoGroup);

// 2. Tsunami Water Wall
const tsunamiGroup = new THREE.Group();
const waveBody = new THREE.Mesh(
  new THREE.BoxGeometry(220, 18, 16),
  new THREE.MeshStandardMaterial({ color: 0x0ea5e9, transparent: true, opacity: 0.72, roughness: 0.15 })
);
waveBody.position.y = 9;
const waveFoam = new THREE.Mesh(
  new THREE.BoxGeometry(222, 3.2, 17.5),
  new THREE.MeshStandardMaterial({ color: 0xe0f2fe, roughness: 0.6 })
);
waveFoam.position.y = 18.2;
tsunamiGroup.add(waveBody, waveFoam);
tsunamiGroup.visible = false;
disGroup.add(tsunamiGroup);

// 3. Black Hole + Orbital Laser
const blackHoleGroup = new THREE.Group();
const bhCore = new THREE.Mesh(new THREE.SphereGeometry(6.5, 24, 24), new THREE.MeshBasicMaterial({ color: 0x020617 }));
bhCore.position.y = 10;
const bhDisk1 = new THREE.Mesh(
  new THREE.RingGeometry(7.5, 16, 48).rotateX(-Math.PI / 2.3),
  new THREE.MeshBasicMaterial({ color: 0xf97316, side: THREE.DoubleSide, transparent: true, opacity: 0.82 })
);
bhDisk1.position.y = 10;
const orbitalLaser = new THREE.Mesh(
  new THREE.CylinderGeometry(2.2, 2.2, 220, 16),
  new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.45 })
);
orbitalLaser.position.y = 110;
blackHoleGroup.add(bhCore, bhDisk1, orbitalLaser);
blackHoleGroup.visible = false;
disGroup.add(blackHoleGroup);

// 4. Arena Sweeper Arm (hidden until Category 2!)
const sweepPivot = new THREE.Group();
const sweepHub = new THREE.Mesh(
  new THREE.CylinderGeometry(3.5, 4.2, 5, 16),
  new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.7, roughness: 0.3 })
);
sweepHub.position.y = 2.5;
const sweepArm = new THREE.Mesh(
  new THREE.BoxGeometry(195, 2.4, 3.0),
  new THREE.MeshStandardMaterial({ color: 0xdc2626, emissive: 0x7f1d1d, roughness: 0.35 })
);
sweepArm.position.set(97.5, 1.8, 0);
sweepPivot.add(sweepHub, sweepArm);
sweepPivot.visible = false;
scene.add(sweepPivot);

// 5. Shockwave Pulse Ring (Category 4 & 5)
const pulseRing = new THREE.Mesh(
  new THREE.RingGeometry(14, 18, 48).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xf97316, side: THREE.DoubleSide, transparent: true, opacity: 0.75 })
);
pulseRing.position.y = 0.35;
pulseRing.visible = false;
disGroup.add(pulseRing);

// --- State & Smooth 60 FPS Interpolation ---
let followCustom = false;
let demoActive = false;
let hasLiveTelemetry = false;
let ws = null;
const dummy = new THREE.Object3D();
const color = new THREE.Color();

function renderAgentsFromArray(agents) {
  for (let i = 0; i < agents.length && i < NUM_AGENTS; i++) {
    const [x, y, z, yaw, hp, alive, grabTarget, legL = 0, legR = 0] = agents[i];
    if (!alive) {
      dummy.position.set(0, -120, 0);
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

    dummy.position.set(x, y + 0.35, z);
    dummy.rotation.set(0, yaw, 0);
    dummy.scale.setScalar(1);
    dummy.updateMatrix();
    torsoMesh.setMatrixAt(i, dummy.matrix);

    dummy.position.set(x, y + 1.32, z);
    dummy.rotation.set(0, yaw, 0);
    dummy.updateMatrix();
    headMesh.setMatrixAt(i, dummy.matrix);

    dummy.position.set(x - cosY * 0.25, y - 0.5, z + sinY * 0.25);
    dummy.rotation.set(legL, yaw, 0);
    dummy.updateMatrix();
    legLMesh.setMatrixAt(i, dummy.matrix);

    dummy.position.set(x + cosY * 0.25, y - 0.5, z - sinY * 0.25);
    dummy.rotation.set(legR, yaw, 0);
    dummy.updateMatrix();
    legRMesh.setMatrixAt(i, dummy.matrix);

    dummy.position.set(x - cosY * 0.65, y + 0.42, z + sinY * 0.65);
    dummy.rotation.set(grabTarget >= 0 ? -1.35 : -legR * 0.7, yaw, 0);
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
      if (followCustom) controls.target.set(x, y + 1.2, z);
    } else {
      color.setHSL(0.36 * (hp / 100), 0.85, 0.5);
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
}

// Initial clean starting formation before live telemetry arrives
function renderStartingFormation() {
  const initAgents = [];
  for (let i = 0; i < NUM_AGENTS; i++) {
    const a = (i / NUM_AGENTS) * Math.PI * 2;
    const ringLayer = 38 + (i % 6) * 26;
    initAgents.push([Math.cos(a) * ringLayer, 1.1, Math.sin(a) * ringLayer, -a + Math.PI / 2, 100, 1, -1, 0, 0]);
  }
  renderAgentsFromArray(initAgents);
}
renderStartingFormation();

function applyTelemetryFrame(frame) {
  hasLiveTelemetry = true;
  document.getElementById("round-num").textContent = frame.round;
  document.getElementById("alive-count").textContent = `${frame.aliveCount} / 250`;
  document.getElementById("ring-diam").textContent = `${(frame.ringRadius * 2).toFixed(1)} m`;
  document.getElementById("shrink-timer").textContent = `${frame.shrinkTimer.toFixed(1)} s`;

  ringGround.scale.setScalar(frame.ringRadius);
  ringWall.scale.set(frame.ringRadius, 1, frame.ringRadius);
  ringWallMat.opacity = frame.shrinkTimer < 5.0 ? 0.28 : 0.14;

  if (frame.disaster) {
    document.getElementById("disaster-name").textContent = frame.disaster.name;
    document.getElementById("disaster-timer").textContent = `${frame.disaster.timer.toFixed(1)}s`;
    disGroup.visible = true;
    disGroup.position.set(frame.disaster.origin[0], 0, frame.disaster.origin[2]);

    const cat = frame.disaster.category ?? -1;
    const isEven = (frame.disaster.id ?? 0) % 2 === 0;
    tsunamiGroup.visible = cat === 0 && isEven;
    tornadoGroup.visible = cat === 0 && !isEven;
    sweepPivot.visible = cat === 2;
    blackHoleGroup.visible = cat === 3;
    pulseRing.visible = cat === 4 || cat === 5;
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

  if (frame.agents) renderAgentsFromArray(frame.agents);

  const cars = frame.cars || [];
  for (let c = 0; c < carMeshes.length; c++) {
    if (c < cars.length) {
      const cx = cars[c][0];
      const cz = cars[c][1];
      const dx = cx - prevCarPos[c].x;
      const dz = cz - prevCarPos[c].z;
      if (dx * dx + dz * dz > 0.01) carMeshes[c].rotation.y = Math.atan2(dx, dz);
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

document.getElementById("btn-connect").addEventListener("click", () => connectWs(wsInput.value.trim()));
if (wsInput.value) connectWs(wsInput.value);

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
    const r = (22 + (i % 170)) * (ringR / 205);
    const swing = Math.sin(demoTick * 7 + i) * 0.65;
    agents.push([Math.cos(a) * r, 1.1, Math.sin(a) * r, -a, 100 - (i % 30), 1, i % 19 === 0 ? 1 : -1, swing, -swing]);
  }
  applyTelemetryFrame({
    round: 1,
    aliveCount: 250,
    ringRadius: ringR,
    shrinkTimer: 20 - (demoTick % 20),
    disaster: { id: 35, name: "#036 3 NPC Drift Cars", category: 1, origin: [0, 0, 0], timer: 12 - (demoTick % 12) },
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

let clockT = 0;
function animate() {
  requestAnimationFrame(animate);
  clockT += 0.016;

  clouds.forEach((c, idx) => {
    c.position.x += 0.06 + (idx % 3) * 0.02;
    if (c.position.x > 650) c.position.x = -650;
  });

  if (tornadoGroup.visible) {
    tornadoRings.forEach((r, idx) => {
      r.position.x = Math.sin(clockT * 4 + idx * 0.5) * (0.4 + idx * 0.15);
      r.rotation.z += 0.06;
    });
  }
  if (blackHoleGroup.visible) bhDisk1.rotation.z += 0.05;
  if (sweepPivot.visible) sweepPivot.rotation.y += 0.035;
  if (pulseRing.visible) {
    const s = 1 + ((clockT * 1.4) % 4);
    pulseRing.scale.setScalar(s);
  }
  crownMesh.rotation.z += 0.03;

  if (demoActive && !hasLiveTelemetry) runDemoStep();
  else if (demoActive) runDemoStep();

  controls.update();
  renderer.render(scene, camera);
}
animate();
