import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const NUM_AGENTS = 250;
const container = document.getElementById("canvas-container");

// --- Scene, Camera, Renderer (Full-Scale Daylight Stadium, Close Zoom Enabled) ---
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x87ceeb);
scene.fog = new THREE.FogExp2(0x9bd0eb, 0.00065);

const camera = new THREE.PerspectiveCamera(50, container.clientWidth / container.clientHeight, 0.25, 2600);
camera.position.set(0, 48, 115);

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
controls.maxPolarAngle = Math.PI * 0.485;
controls.minDistance = 2.2;   // Zoom right up to any robot's visor & armor plates!
controls.maxDistance = 440;
controls.target.set(0, 2.5, 0);

// --- Helper: Bake flat vertex colors into a BufferGeometry for merged multi-material low-poly meshes ---
function colorizeGeo(geo, hex, tx = 0, ty = 0, tz = 0, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1) {
  const g = geo.index ? geo.toNonIndexed() : geo.clone();
  const mat = new THREE.Matrix4().compose(
    new THREE.Vector3(tx, ty, tz),
    new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz)),
    new THREE.Vector3(sx, sy, sz)
  );
  g.applyMatrix4(mat);
  g.computeVertexNormals();
  const count = g.attributes.position.count;
  const col = new THREE.Color(hex);
  const colors = new Float32Array(count * 3);
  for (let i = 0; i < count; i++) {
    colors[i * 3] = col.r;
    colors[i * 3 + 1] = col.g;
    colors[i * 3 + 2] = col.b;
  }
  g.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  // Strip UVs if inconsistent before merging
  if (g.attributes.uv) g.deleteAttribute("uv");
  return g;
}

// --- 64-PART SUPER-DETAILED LOW-POLY MECH BUILDER (6 Articulated Sub-Assemblies) ---
function buildDetailedMechGeometries() {
  const DARK = 0x1e293b;
  const STEEL = 0x475569;
  const ARMOR = 0xe2e8f0;  // Tinted per-instance by InstancedMesh color!
  const TRIM = 0x94a3b8;
  const GLOW = 0x38bdf8;
  const CORE = 0xfef08a;

  // 1. TORSO ASSEMBLY (18 distinct 3D parts)
  const torsoParts = [
    colorizeGeo(new THREE.BoxGeometry(0.92, 0.72, 0.56), ARMOR, 0, 0.22, 0),            // Main upper chest
    colorizeGeo(new THREE.BoxGeometry(0.76, 0.36, 0.64), ARMOR, 0, 0.32, 0.04, 0.15),   // Angled chest breastplate
    colorizeGeo(new THREE.BoxGeometry(0.62, 0.42, 0.44), STEEL, 0, -0.22, 0),           // Abdomen core
    colorizeGeo(new THREE.BoxGeometry(0.78, 0.24, 0.52), DARK, 0, -0.46, 0),            // Pelvis chassis
    colorizeGeo(new THREE.CylinderGeometry(0.16, 0.16, 0.1, 8), DARK, 0, 0.28, 0.34, Math.PI / 2), // Reactor housing
    colorizeGeo(new THREE.CylinderGeometry(0.11, 0.11, 0.12, 8), CORE, 0, 0.28, 0.35, Math.PI / 2), // Glowing reactor core
    colorizeGeo(new THREE.BoxGeometry(0.28, 0.16, 0.48), TRIM, -0.34, 0.62, 0, 0, 0, 0.18), // L clavicle guard
    colorizeGeo(new THREE.BoxGeometry(0.28, 0.16, 0.48), TRIM, 0.34, 0.62, 0, 0, 0, -0.18), // R clavicle guard
    colorizeGeo(new THREE.BoxGeometry(0.14, 0.38, 0.42), DARK, -0.46, 0.14, 0),         // L rib vent
    colorizeGeo(new THREE.BoxGeometry(0.14, 0.38, 0.42), DARK, 0.46, 0.14, 0),          // R rib vent
    colorizeGeo(new THREE.BoxGeometry(0.68, 0.64, 0.32), STEEL, 0, 0.22, -0.38),        // Jetpack main frame
    colorizeGeo(new THREE.CylinderGeometry(0.12, 0.17, 0.34, 8), DARK, -0.2, -0.08, -0.44, 0.12), // L thruster nozzle
    colorizeGeo(new THREE.CylinderGeometry(0.12, 0.17, 0.34, 8), DARK, 0.2, -0.08, -0.44, 0.12),  // R thruster nozzle
    colorizeGeo(new THREE.CylinderGeometry(0.08, 0.1, 0.08, 8), GLOW, -0.2, -0.24, -0.46, 0.12),  // L thruster glow
    colorizeGeo(new THREE.CylinderGeometry(0.08, 0.1, 0.08, 8), GLOW, 0.2, -0.24, -0.46, 0.12),   // R thruster glow
    colorizeGeo(new THREE.BoxGeometry(0.26, 0.14, 0.24), TRIM, 0, -0.2, -0.26),         // Lower spine plate
    colorizeGeo(new THREE.CylinderGeometry(0.14, 0.18, 0.22, 8), DARK, 0, 0.66, 0),     // Neck collar
    colorizeGeo(new THREE.CylinderGeometry(0.04, 0.04, 0.28, 6), TRIM, -0.14, 0.64, 0.06, 0, 0, -0.2), // Neck piston L
  ];

  // 2. HEAD ASSEMBLY (12 distinct 3D parts)
  const headParts = [
    colorizeGeo(new THREE.BoxGeometry(0.56, 0.48, 0.58), ARMOR, 0, 0.04, 0),            // Main helmet cranium
    colorizeGeo(new THREE.BoxGeometry(0.46, 0.22, 0.64), ARMOR, 0, 0.16, 0.02, 0.12),   // Brow brow-ridge
    colorizeGeo(new THREE.BoxGeometry(0.50, 0.16, 0.14), GLOW, 0, 0.04, 0.29),          // Glowing cyber visor
    colorizeGeo(new THREE.BoxGeometry(0.42, 0.16, 0.48), STEEL, 0, -0.18, 0.06),        // Jaw / chin guard
    colorizeGeo(new THREE.BoxGeometry(0.12, 0.26, 0.36), TRIM, -0.30, -0.02, 0.04),     // L cheek plate
    colorizeGeo(new THREE.BoxGeometry(0.12, 0.26, 0.36), TRIM, 0.30, -0.02, 0.04),      // R cheek plate
    colorizeGeo(new THREE.CylinderGeometry(0.11, 0.11, 0.10, 8), DARK, -0.32, 0.04, -0.02, 0, 0, Math.PI / 2), // L ear pod
    colorizeGeo(new THREE.CylinderGeometry(0.11, 0.11, 0.10, 8), DARK, 0.32, 0.04, -0.02, 0, 0, Math.PI / 2),  // R ear pod
    colorizeGeo(new THREE.BoxGeometry(0.10, 0.18, 0.54), ARMOR, 0, 0.32, -0.02),        // Top helmet crest fin
    colorizeGeo(new THREE.CylinderGeometry(0.02, 0.03, 0.42, 6), DARK, -0.28, 0.36, -0.12, -0.15), // L comms antenna
    colorizeGeo(new THREE.CylinderGeometry(0.02, 0.03, 0.34, 6), DARK, 0.28, 0.32, -0.12, -0.15),  // R comms antenna
    colorizeGeo(new THREE.SphereGeometry(0.045, 6, 6), GLOW, -0.28, 0.56, -0.15),       // Antenna sensor tip
  ];

  // 3. ARM ASSEMBLY Builder (8 distinct 3D parts per arm -> 16 total)
  function makeArm(side) {
    return [
      colorizeGeo(new THREE.BoxGeometry(0.38, 0.34, 0.44), ARMOR, side * 0.06, 0.28, 0, 0, 0, -side * 0.18), // Shoulder pauldron
      colorizeGeo(new THREE.SphereGeometry(0.15, 8, 8), DARK, 0, 0.18, 0),                                   // Shoulder ball joint
      colorizeGeo(new THREE.BoxGeometry(0.24, 0.36, 0.26), STEEL, 0, -0.04, 0),                              // Bicep armor
      colorizeGeo(new THREE.CylinderGeometry(0.11, 0.11, 0.26, 8), DARK, 0, -0.24, 0, 0, 0, Math.PI / 2),    // Elbow hinge
      colorizeGeo(new THREE.BoxGeometry(0.28, 0.38, 0.30), ARMOR, 0, -0.46, 0.04),                           // Forearm gauntlet
      colorizeGeo(new THREE.CylinderGeometry(0.10, 0.10, 0.10, 8), TRIM, 0, -0.66, 0.04),                    // Wrist cuff
      colorizeGeo(new THREE.BoxGeometry(0.20, 0.18, 0.22), DARK, 0, -0.78, 0.05),                            // Mech palm
      colorizeGeo(new THREE.BoxGeometry(0.08, 0.18, 0.14), TRIM, side * 0.07, -0.90, 0.10, 0.25),            // Articulated claw finger
    ];
  }

  // 4. LEG ASSEMBLY Builder (9 distinct 3D parts per leg -> 18 total)
  function makeLeg(side) {
    return [
      colorizeGeo(new THREE.SphereGeometry(0.16, 8, 8), DARK, 0, 0.42, 0),                                   // Hip actuator ball
      colorizeGeo(new THREE.BoxGeometry(0.34, 0.44, 0.38), ARMOR, 0, 0.18, 0),                               // Armored thigh
      colorizeGeo(new THREE.BoxGeometry(0.30, 0.22, 0.16), TRIM, 0, -0.04, 0.22, -0.18),                     // Knee shield guard
      colorizeGeo(new THREE.CylinderGeometry(0.12, 0.12, 0.32, 8), DARK, 0, -0.06, 0, 0, 0, Math.PI / 2),    // Knee hinge
      colorizeGeo(new THREE.BoxGeometry(0.30, 0.46, 0.34), STEEL, 0, -0.32, -0.02),                          // Shin greave
      colorizeGeo(new THREE.BoxGeometry(0.18, 0.24, 0.16), DARK, 0, -0.28, -0.22),                           // Calf thruster vent
      colorizeGeo(new THREE.CylinderGeometry(0.11, 0.11, 0.16, 8), DARK, 0, -0.56, 0),                       // Ankle piston
      colorizeGeo(new THREE.BoxGeometry(0.36, 0.18, 0.56), DARK, 0, -0.68, 0.08),                            // Heavy mech boot sole
      colorizeGeo(new THREE.BoxGeometry(0.32, 0.16, 0.24), ARMOR, 0, -0.60, 0.24, 0.2),                      // Armored toe cap
    ];
  }

  // Total: 18 + 12 + 8 + 8 + 9 + 9 = 64 distinct 3D parts per robot!
  return {
    torso: mergeGeometries(torsoParts, false),
    head: mergeGeometries(headParts, false),
    armL: mergeGeometries(makeArm(-1), false),
    armR: mergeGeometries(makeArm(1), false),
    legL: mergeGeometries(makeLeg(-1), false),
    legR: mergeGeometries(makeLeg(1), false),
  };
}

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
  scene.add(
    new THREE.Mesh(
      new THREE.SphereGeometry(1500, 32, 20),
      new THREE.MeshBasicMaterial({ map: tex, side: THREE.BackSide, depthWrite: false, fog: false })
    )
  );
}
createSkyDome();

scene.add(new THREE.HemisphereLight(0xe0f2fe, 0x3f6212, 0.95));

const sun = new THREE.DirectionalLight(0xfffbeb, 1.9);
sun.position.set(180, 260, 140);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.near = 30;
sun.shadow.camera.far = 760;
const sb = 240;
sun.shadow.camera.left = -sb;
sun.shadow.camera.right = sb;
sun.shadow.camera.top = sb;
sun.shadow.camera.bottom = -sb;
sun.shadow.bias = -0.0005;
scene.add(sun);

const clouds = [];
function createClouds() {
  const cloudMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.95, flatShading: true });
  for (let i = 0; i < 18; i++) {
    const group = new THREE.Group();
    for (let p = 0; p < 3 + (i % 3); p++) {
      const puff = new THREE.Mesh(new THREE.DodecahedronGeometry(14 + (p % 2) * 6, 1), cloudMat);
      puff.position.set((p - 1.5) * 14, (p % 2) * 3, ((i + p) % 3 - 1) * 7);
      puff.scale.set(1.4, 0.6, 1.0);
      group.add(puff);
    }
    const ang = (i / 18) * Math.PI * 2;
    const dist = 260 + (i % 4) * 140;
    group.position.set(Math.cos(ang) * dist, 170 + (i % 3) * 30, Math.sin(ang) * dist);
    scene.add(group);
    clouds.push(group);
  }
}
createClouds();

// Ocean & Distant Snow-Capped Mountains
const ocean = new THREE.Mesh(
  new THREE.PlaneGeometry(3800, 3800).rotateX(-Math.PI / 2),
  new THREE.MeshStandardMaterial({ color: 0x0284c7, roughness: 0.25, metalness: 0.15 })
);
ocean.position.y = -11;
scene.add(ocean);

function createDistantMountains() {
  const mtMat = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.95, flatShading: true });
  const snowMat = new THREE.MeshStandardMaterial({ color: 0xf1f5f9, roughness: 0.9, flatShading: true });
  for (let i = 0; i < 32; i++) {
    const a = (i / 32) * Math.PI * 2;
    const r = 700 + (i % 3) * 120;
    const h = 95 + ((i * 37) % 140);
    const w = 90 + ((i * 23) % 60);
    const mt = new THREE.Mesh(new THREE.ConeGeometry(w, h, 6), mtMat);
    mt.position.set(Math.cos(a) * r, h * 0.5 - 12, Math.sin(a) * r);
    mt.rotation.y = i;
    scene.add(mt);
    if (h > 155) {
      const cap = new THREE.Mesh(new THREE.ConeGeometry(w * 0.34, h * 0.34, 6), snowMat);
      cap.position.set(Math.cos(a) * r, h * 0.83 - 12, Math.sin(a) * r);
      cap.rotation.y = i;
      scene.add(cap);
    }
  }
}
createDistantMountains();

// --- High-Res Procedural Grass Baseplate (Full 540m x 540m Scale) ---
function createGrassTexture() {
  const c = document.createElement("canvas");
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#3f8f47";
  ctx.fillRect(0, 0, 512, 512);
  for (let i = 0; i < 24000; i++) {
    const x = Math.random() * 512;
    const y = Math.random() * 512;
    const r = Math.random();
    ctx.fillStyle = r > 0.72 ? "#4ca653" : r > 0.4 ? "#367d3d" : "#2f6e35";
    ctx.fillRect(x, y, 2, 3 + Math.random() * 3);
  }
  const tex = new THREE.CanvasTexture(c);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(60, 60);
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

const islandWall = new THREE.Mesh(
  new THREE.BoxGeometry(554, 14, 554),
  new THREE.MeshStandardMaterial({ color: 0x64748b, roughness: 0.85 })
);
islandWall.position.y = -7.3;
scene.add(islandWall);

// --- Full-Scale Arena Landmarks: Helipad + Painted H + Roads + Streetlamps + Grandstands + Containers ---
function buildFullScaleArena() {
  const concreteMat = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.85 });
  const darkMetal = new THREE.MeshStandardMaterial({ color: 0x1e293b, metalness: 0.6, roughness: 0.4 });
  const yellowMat = new THREE.MeshBasicMaterial({ color: 0xfacc15 });

  // Central Concrete Helipad Plaza with Painted "H"
  const plaza = new THREE.Mesh(new THREE.CylinderGeometry(24, 25, 0.3, 48), concreteMat);
  plaza.position.y = 0.05;
  plaza.receiveShadow = true;
  scene.add(plaza);

  const plazaRing = new THREE.Mesh(new THREE.RingGeometry(18.5, 20.0, 48).rotateX(-Math.PI / 2), yellowMat);
  plazaRing.position.y = 0.22;
  scene.add(plazaRing);

  // Painted "H" on Helipad
  const hLeft = new THREE.Mesh(new THREE.BoxGeometry(2.2, 0.05, 16), yellowMat);
  hLeft.position.set(-5.5, 0.22, 0);
  const hRight = new THREE.Mesh(new THREE.BoxGeometry(2.2, 0.05, 16), yellowMat);
  hRight.position.set(5.5, 0.22, 0);
  const hMid = new THREE.Mesh(new THREE.BoxGeometry(11, 0.05, 2.2), yellowMat);
  hMid.position.set(0, 0.22, 0);
  scene.add(hLeft, hRight, hMid);

  // 4 Cardinal Asphalt Roads + Curbs + Streetlamps
  const roadMat = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.85 });
  const dashMat = new THREE.MeshBasicMaterial({ color: 0xf8fafc });
  const lampGlow = new THREE.MeshBasicMaterial({ color: 0xfef9c3 });

  const roadNS = new THREE.Mesh(new THREE.BoxGeometry(12, 0.14, 536), roadMat);
  roadNS.position.y = 0.02;
  roadNS.receiveShadow = true;
  const roadEW = new THREE.Mesh(new THREE.BoxGeometry(536, 0.14, 12), roadMat);
  roadEW.position.y = 0.02;
  roadEW.receiveShadow = true;
  scene.add(roadNS, roadEW);

  for (let d = 34; d <= 246; d += 14) {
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

    // Streetlamps every 42m along the 4 roads (full human scale: 8.5m tall!)
    if (d % 42 === 34 % 42) {
      [
        [7.5, d, 0],
        [-7.5, -d, Math.PI],
        [d, -7.5, Math.PI / 2],
        [-d, 7.5, -Math.PI / 2],
      ].forEach(([lx, lz, rotY]) => {
        const lamp = new THREE.Group();
        const post = new THREE.Mesh(new THREE.CylinderGeometry(0.14, 0.22, 8.5, 6), darkMetal);
        post.position.y = 4.25;
        post.castShadow = true;
        const arm = new THREE.Mesh(new THREE.BoxGeometry(0.18, 0.18, 2.2), darkMetal);
        arm.position.set(0, 8.4, -0.9);
        const bulb = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.14, 0.9), lampGlow);
        bulb.position.set(0, 8.28, -1.7);
        lamp.add(post, arm, bulb);
        lamp.position.set(lx, 0, lz);
        lamp.rotation.y = rotY;
        scene.add(lamp);
      });
    }
  }

  // 4 Massive Stadium Bleacher Grandstands outside the 410m ring
  const seatMat = new THREE.MeshStandardMaterial({ color: 0x1e40af, roughness: 0.7 });
  [
    [0, -245, 0],
    [0, 245, Math.PI],
    [-245, 0, Math.PI / 2],
    [245, 0, -Math.PI / 2],
  ].forEach(([gx, gz, rot]) => {
    const stand = new THREE.Group();
    for (let tier = 0; tier < 5; tier++) {
      const step = new THREE.Mesh(new THREE.BoxGeometry(96, 2.2, 3.2), tier % 2 === 0 ? concreteMat : seatMat);
      step.position.set(0, 1.1 + tier * 2.2, -tier * 3.0);
      step.castShadow = true;
      step.receiveShadow = true;
      stand.add(step);
    }
    const roof = new THREE.Mesh(new THREE.BoxGeometry(100, 0.8, 18), darkMetal);
    roof.position.set(0, 17, -6);
    roof.rotation.x = 0.15;
    stand.add(roof);
    stand.position.set(gx, 0, gz);
    stand.rotation.y = rot;
    scene.add(stand);
  });

  // 8 Stadium Floodlight Towers
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2 + Math.PI / 8;
    const tower = new THREE.Group();
    const pole = new THREE.Mesh(new THREE.CylinderGeometry(0.9, 1.6, 42, 8), darkMetal);
    pole.position.y = 21;
    pole.castShadow = true;
    const head = new THREE.Mesh(new THREE.BoxGeometry(10, 3.5, 2.2), darkMetal);
    head.position.set(0, 42, 0);
    const bulbs = new THREE.Mesh(new THREE.BoxGeometry(9.2, 2.6, 0.4), lampGlow);
    bulbs.position.set(0, 42, 1.15);
    tower.add(pole, head, bulbs);
    tower.position.set(Math.cos(a) * 248, 0, Math.sin(a) * 248);
    tower.lookAt(0, 0, 0);
    scene.add(tower);
  }

  // Shipping Containers & Tactical Cover Props inside the 410m Arena
  const containerColors = [0xb91c1c, 0x1d4ed8, 0xd97706, 0x0f766e];
  [
    [55, 48, 0.3],
    [-68, 52, 1.1],
    [72, -64, -0.6],
    [-58, -74, 0.8],
    [125, 92, 0.2],
    [-118, 105, 1.4],
    [110, -122, -0.4],
    [-130, -88, 0.9],
  ].forEach(([cx, cz, ry], idx) => {
    const cGroup = new THREE.Group();
    const col = containerColors[idx % containerColors.length];
    const box = new THREE.Mesh(
      new THREE.BoxGeometry(3.2, 3.0, 9.0),
      new THREE.MeshStandardMaterial({ color: col, roughness: 0.65, metalness: 0.25 })
    );
    box.position.y = 1.5;
    box.castShadow = true;
    box.receiveShadow = true;
    cGroup.add(box);
    // Corrugated steel roof ribs
    for (let r = -3.8; r <= 3.8; r += 1.2) {
      const rib = new THREE.Mesh(new THREE.BoxGeometry(3.3, 0.14, 0.25), darkMetal);
      rib.position.set(0, 3.05, r);
      cGroup.add(rib);
    }
    cGroup.position.set(cx, 0, cz);
    cGroup.rotation.y = ry;
    scene.add(cGroup);
  });
}
buildFullScaleArena();

// --- Natural Trees, Bushes, Rocks & 12 Grab-Anchor Bollards ---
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
  const isBlocked = (x, z) => Math.hypot(x, z) < 34 || Math.abs(x) < 14 || Math.abs(z) < 14;

  for (let i = 0; i < 85; i++) {
    const a = rand() * Math.PI * 2;
    const r = 40 + rand() * 190;
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    if (isBlocked(x, z)) continue;

    const tree = new THREE.Group();
    const scale = 1.0 + rand() * 0.7; // Full-scale 8m-15m tall trees!
    if (i % 2 === 0) {
      const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.45, 0.75, 4.0, 7), trunkMat);
      trunk.position.y = 2.0;
      trunk.castShadow = true;
      const c1 = new THREE.Mesh(new THREE.ConeGeometry(3.4, 5.4, 7), pineMat);
      c1.position.y = 5.4;
      c1.castShadow = true;
      const c2 = new THREE.Mesh(new THREE.ConeGeometry(2.5, 4.6, 7), pineMat);
      c2.position.y = 8.4;
      c2.castShadow = true;
      const c3 = new THREE.Mesh(new THREE.ConeGeometry(1.5, 3.2, 7), pineMat);
      c3.position.y = 10.8;
      c3.castShadow = true;
      tree.add(trunk, c1, c2, c3);
    } else {
      const trunk = new THREE.Mesh(new THREE.CylinderGeometry(0.5, 0.85, 4.4, 7), trunkMat);
      trunk.position.y = 2.2;
      trunk.castShadow = true;
      const crown = new THREE.Mesh(new THREE.DodecahedronGeometry(3.4, 1), oakMat);
      crown.position.y = 6.4;
      crown.scale.set(1.15, 0.85, 1.15);
      crown.castShadow = true;
      tree.add(trunk, crown);
    }
    tree.position.set(x, 0, z);
    tree.scale.setScalar(scale);
    scene.add(tree);
  }

  for (let i = 0; i < 40; i++) {
    const a = rand() * Math.PI * 2;
    const r = 40 + rand() * 175;
    const x = Math.cos(a) * r;
    const z = Math.sin(a) * r;
    if (isBlocked(x, z)) continue;

    if (i < 26) {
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

// --- 410m Red Ring ---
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

// --- Instantiate 250 Super-Detailed 64-Part Low-Poly Mechs (6 InstancedMeshes = 60 FPS!) ---
const mechGeos = buildDetailedMechGeometries();
const mechMat = new THREE.MeshStandardMaterial({
  vertexColors: true,
  roughness: 0.42,
  metalness: 0.35,
  flatShading: true,
});

const torsoMesh = new THREE.InstancedMesh(mechGeos.torso, mechMat, NUM_AGENTS);
const headMesh = new THREE.InstancedMesh(mechGeos.head, mechMat, NUM_AGENTS);
const armLMesh = new THREE.InstancedMesh(mechGeos.armL, mechMat, NUM_AGENTS);
const armRMesh = new THREE.InstancedMesh(mechGeos.armR, mechMat, NUM_AGENTS);
const legLMesh = new THREE.InstancedMesh(mechGeos.legL, mechMat, NUM_AGENTS);
const legRMesh = new THREE.InstancedMesh(mechGeos.legR, mechMat, NUM_AGENTS);

[torsoMesh, headMesh, armLMesh, armRMesh, legLMesh, legRMesh].forEach((m) => {
  m.castShadow = true;
  m.receiveShadow = true;
  scene.add(m);
});

// Custom Agent #000 Golden Crown & Aura
const customGroup = new THREE.Group();
const crownMesh = new THREE.Mesh(
  new THREE.TorusGeometry(0.75, 0.1, 8, 24).rotateX(Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xf59e0b })
);
crownMesh.position.y = 2.75;
const auraMesh = new THREE.Mesh(
  new THREE.RingGeometry(1.4, 2.0, 32).rotateX(-Math.PI / 2),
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

const tornadoGroup = new THREE.Group();
const tornadoRings = [];
for (let i = 0; i < 12; i++) {
  const r = 4.5 + i * 2.1;
  const ring = new THREE.Mesh(
    new THREE.TorusGeometry(r, 1.4 + i * 0.15, 8, 24).rotateX(Math.PI / 2),
    new THREE.MeshStandardMaterial({ color: 0xd1d5db, transparent: true, opacity: 0.42 - i * 0.02, roughness: 1.0 })
  );
  ring.position.y = 2 + i * 4.5;
  tornadoGroup.add(ring);
  tornadoRings.push(ring);
}
tornadoGroup.visible = false;
disGroup.add(tornadoGroup);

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

const pulseRing = new THREE.Mesh(
  new THREE.RingGeometry(14, 18, 48).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: 0xf97316, side: THREE.DoubleSide, transparent: true, opacity: 0.75 })
);
pulseRing.position.y = 0.35;
pulseRing.visible = false;
disGroup.add(pulseRing);

// --- State & Mech Rendering ---
let followCustom = false;
let demoActive = false;
let ws = null;
const dummy = new THREE.Object3D();
const color = new THREE.Color();

function renderAgentsFromArray(agents) {
  for (let i = 0; i < agents.length && i < NUM_AGENTS; i++) {
    const [x, y, z, yaw, hp, alive, grabTarget, legL = 0, legR = 0] = agents[i];
    if (!alive) {
      dummy.position.set(0, -140, 0);
      dummy.scale.setScalar(0.001);
      dummy.updateMatrix();
      torsoMesh.setMatrixAt(i, dummy.matrix);
      headMesh.setMatrixAt(i, dummy.matrix);
      armLMesh.setMatrixAt(i, dummy.matrix);
      armRMesh.setMatrixAt(i, dummy.matrix);
      legLMesh.setMatrixAt(i, dummy.matrix);
      legRMesh.setMatrixAt(i, dummy.matrix);
      if (i === 0) customGroup.visible = false;
      continue;
    }

    const baseY = y + 0.35;
    const sinY = Math.sin(yaw);
    const cosY = Math.cos(yaw);

    // Torso
    dummy.position.set(x, baseY + 0.2, z);
    dummy.rotation.set(0, yaw, 0);
    dummy.scale.setScalar(1.0);
    dummy.updateMatrix();
    torsoMesh.setMatrixAt(i, dummy.matrix);

    // Head
    dummy.position.set(x, baseY + 1.05, z);
    dummy.rotation.set(0, yaw, 0);
    dummy.updateMatrix();
    headMesh.setMatrixAt(i, dummy.matrix);

    // Left & Right Articulated Legs
    dummy.position.set(x - cosY * 0.28, baseY - 0.58, z + sinY * 0.28);
    dummy.rotation.set(legL, yaw, 0);
    dummy.updateMatrix();
    legLMesh.setMatrixAt(i, dummy.matrix);

    dummy.position.set(x + cosY * 0.28, baseY - 0.58, z - sinY * 0.28);
    dummy.rotation.set(legR, yaw, 0);
    dummy.updateMatrix();
    legRMesh.setMatrixAt(i, dummy.matrix);

    // Left & Right Articulated Arms (raised forward when grabbing!)
    dummy.position.set(x - cosY * 0.62, baseY + 0.42, z + sinY * 0.62);
    dummy.rotation.set(grabTarget >= 0 ? -1.4 : -legR * 0.75, yaw, 0);
    dummy.updateMatrix();
    armLMesh.setMatrixAt(i, dummy.matrix);

    dummy.position.set(x + cosY * 0.62, baseY + 0.42, z - sinY * 0.62);
    dummy.rotation.set(grabTarget >= 0 ? -1.4 : -legL * 0.75, yaw, 0);
    dummy.updateMatrix();
    armRMesh.setMatrixAt(i, dummy.matrix);

    if (i === 0) {
      color.setHex(0xfbbf24); // Custom #000 Gold Mech
      customGroup.visible = true;
      customGroup.position.set(x, y, z);
      if (followCustom) controls.target.set(x, y + 1.5, z);
    } else {
      color.setHSL(0.36 * (hp / 100), 0.75, 0.78);
    }
    torsoMesh.setColorAt(i, color);
    headMesh.setColorAt(i, color);
    armLMesh.setColorAt(i, color);
    armRMesh.setColorAt(i, color);
    legLMesh.setColorAt(i, color);
    legRMesh.setColorAt(i, color);
  }

  [torsoMesh, headMesh, armLMesh, armRMesh, legLMesh, legRMesh].forEach((m) => {
    m.instanceMatrix.needsUpdate = true;
    if (m.instanceColor) m.instanceColor.needsUpdate = true;
  });
}

function renderStartingFormation() {
  const initAgents = [];
  for (let i = 0; i < NUM_AGENTS; i++) {
    const a = (i / NUM_AGENTS) * Math.PI * 2;
    const ringLayer = 32 + (i % 6) * 26;
    initAgents.push([Math.cos(a) * ringLayer, 1.1, Math.sin(a) * ringLayer, -a + Math.PI / 2, 100, 1, -1, 0, 0]);
  }
  renderAgentsFromArray(initAgents);
}
renderStartingFormation();

function applyTelemetryFrame(frame) {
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

  if (demoActive) runDemoStep();
  controls.update();
  renderer.render(scene, camera);
}
animate();
