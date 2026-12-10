"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import {
  Camera,
  Crosshair,
  Eye,
  Layers,
  RotateCcw,
  X,
} from "lucide-react";
import type {
  CameraPreset,
  GroundTruthActor,
  ObservedActor,
  RoadPreview,
  TelemetryMessageV6,
} from "@/types/api";
import { fmtNum } from "@/lib/api";

interface World3DViewportProps {
  roadPreview: RoadPreview | null;
  telemetry: TelemetryMessageV6 | null;
  compact?: boolean;
  onClientFps?: (fps: number) => void;
  className?: string;
}

interface SelectedEntity {
  source: "observed" | "ground_truth" | "ego";
  id: string;
  canonicalClass: string;
  x_m: number;
  y_m: number;
  yaw_rad: number;
  speed_mps: number | null;
  pos_uncertainty_m?: number | null;
  velocity_provenance?: string | null;
  observation_status?: string | null;
}

interface LayerVisibility {
  candidates: boolean;
  selectedPath: boolean;
  egoTrail: boolean;
  uncertainty: boolean;
  velocityVectors: boolean;
  unknownRegions: boolean;
  groundTruth: boolean;
}

const CAMERA_PRESETS: Array<{ id: CameraPreset; label: string }> = [
  { id: "chase", label: "Chase" },
  { id: "birds_eye", label: "Bird's-Eye" },
  { id: "top_down", label: "Top-Down" },
  { id: "ego", label: "Ego View" },
  { id: "orbit", label: "Orbit" },
];

/** Exact right-handed coordinate map: AURA (x_fwd, y_left, z_up) -> Three.js (x, z, -y) */
function toThree(x: number, y: number, z = 0): THREE.Vector3 {
  return new THREE.Vector3(x, z, -y);
}

function actorColor(cls: string): number {
  const c = cls.toLowerCase();
  if (c.includes("pedestrian") || c.includes("person")) return 0xf59e0b;
  if (c.includes("cyclist") || c.includes("bike") || c.includes("bicycle"))
    return 0xfb923c;
  if (c.includes("truck") || c.includes("bus")) return 0x38bdf8;
  if (c.includes("barrier") || c.includes("cone")) return 0xf43f5e;
  return 0x2dd4bf;
}

function buildVehicleMesh(
  length: number,
  width: number,
  height: number,
  colorHex: number,
  isEgo = false
): THREE.Group {
  const grp = new THREE.Group();
  const bodyH = height * 0.52;
  const cabinH = height * 0.42;

  const bodyMat = new THREE.MeshStandardMaterial({
    color: colorHex,
    roughness: isEgo ? 0.3 : 0.48,
    metalness: isEgo ? 0.45 : 0.25,
  });
  const body = new THREE.Mesh(
    new THREE.BoxGeometry(length, bodyH, width),
    bodyMat
  );
  body.position.y = bodyH * 0.5 + 0.16;
  grp.add(body);

  const cabinMat = new THREE.MeshStandardMaterial({
    color: isEgo ? 0x0f172a : 0x162231,
    roughness: 0.2,
    metalness: 0.6,
  });
  const cabin = new THREE.Mesh(
    new THREE.BoxGeometry(length * 0.52, cabinH, width * 0.84),
    cabinMat
  );
  cabin.position.set(-length * 0.06, bodyH + cabinH * 0.45 + 0.14, 0);
  grp.add(cabin);

  // Crisp edge outline for scientific readability
  const edges = new THREE.LineSegments(
    new THREE.EdgesGeometry(new THREE.BoxGeometry(length, bodyH, width)),
    new THREE.LineBasicMaterial({
      color: isEgo ? 0x5eead4 : 0x94a3b8,
      transparent: true,
      opacity: isEgo ? 0.9 : 0.45,
    })
  );
  edges.position.copy(body.position);
  grp.add(edges);

  if (isEgo) {
    // Front headlight bar
    const headBar = new THREE.Mesh(
      new THREE.BoxGeometry(0.08, 0.12, width * 0.78),
      new THREE.MeshBasicMaterial({ color: 0x99f6e4 })
    );
    headBar.position.set(length * 0.5 + 0.01, bodyH * 0.65 + 0.14, 0);
    grp.add(headBar);

    // Rear brake light bar (name tagged for dynamic brake state)
    const brakeBar = new THREE.Mesh(
      new THREE.BoxGeometry(0.08, 0.12, width * 0.78),
      new THREE.MeshBasicMaterial({ color: 0x7f1d1d })
    );
    brakeBar.name = "ego_brake_bar";
    brakeBar.position.set(-length * 0.5 - 0.01, bodyH * 0.65 + 0.14, 0);
    grp.add(brakeBar);
  }

  return grp;
}

function buildPedestrianMesh(height: number, colorHex: number): THREE.Group {
  const grp = new THREE.Group();
  const torso = new THREE.Mesh(
    new THREE.CylinderGeometry(0.24, 0.28, height * 0.68, 10),
    new THREE.MeshStandardMaterial({ color: colorHex, roughness: 0.5 })
  );
  torso.position.y = height * 0.34;
  grp.add(torso);

  const head = new THREE.Mesh(
    new THREE.SphereGeometry(0.2, 10, 10),
    new THREE.MeshStandardMaterial({ color: 0xfef3c7, roughness: 0.4 })
  );
  head.position.y = height * 0.82;
  grp.add(head);
  return grp;
}

function disposeGroup(group: THREE.Object3D) {
  while (group.children.length > 0) {
    const child = group.children[0];
    group.remove(child);
    child.traverse((obj) => {
      if ((obj as THREE.Mesh).geometry) {
        (obj as THREE.Mesh).geometry.dispose();
      }
      const mat = (obj as THREE.Mesh).material;
      if (Array.isArray(mat)) {
        mat.forEach((m) => m.dispose());
      } else if (mat) {
        mat.dispose();
      }
    });
  }
}

export function World3DViewport({
  roadPreview,
  telemetry,
  compact = false,
  onClientFps,
  className = "",
}: World3DViewportProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasFallbackRef = useRef<HTMLCanvasElement>(null);

  const [preset, setPreset] = useState<CameraPreset>("chase");
  const [webglFailed, setWebglFailed] = useState(false);
  const [fpsDisplay, setFpsDisplay] = useState<number>(0);
  const [selected, setSelected] = useState<SelectedEntity | null>(null);
  const [showLayerMenu, setShowLayerMenu] = useState(false);
  const [layers, setLayers] = useState<LayerVisibility>({
    candidates: true,
    selectedPath: true,
    egoTrail: true,
    uncertainty: true,
    velocityVectors: true,
    unknownRegions: true,
    groundTruth: false,
  });

  // Mutable refs for 60fps animation loop without recreating Three.js scene
  const telemetryRef = useRef<TelemetryMessageV6 | null>(telemetry);
  const roadRef = useRef<RoadPreview | null>(roadPreview);
  const presetRef = useRef<CameraPreset>(preset);
  const layersRef = useRef<LayerVisibility>(layers);
  const onFpsRef = useRef(onClientFps);
  telemetryRef.current = telemetry;
  roadRef.current = roadPreview;
  presetRef.current = preset;
  layersRef.current = layers;
  onFpsRef.current = onClientFps;

  const sceneRefs = useRef<{
    renderer: THREE.WebGLRenderer;
    scene: THREE.Scene;
    camera: THREE.PerspectiveCamera;
    controls: OrbitControls;
    roadGroup: THREE.Group;
    dynamicGroup: THREE.Group;
    egoGroup: THREE.Group;
    trafficLightLamp: THREE.Mesh | null;
    pickables: Array<{ mesh: THREE.Object3D; entity: SelectedEntity }>;
    roadSignature: string;
    lastDynamicStep: string;
    orbitResetRequested: boolean;
  } | null>(null);

  const resetCamera = useCallback(() => {
    if (sceneRefs.current) {
      sceneRefs.current.orbitResetRequested = true;
    }
    setPreset("chase");
  }, []);

  // Build static road geometry whenever roadPreview changes
  const rebuildRoadGeometry = useCallback((road: RoadPreview | null) => {
    const refs = sceneRefs.current;
    if (!refs) return;
    disposeGroup(refs.roadGroup);
    refs.trafficLightLamp = null;
    if (!road || !road.centerline_xy || road.centerline_xy.length < 2) return;

    const left = road.left_boundary_xy ?? [];
    const right = road.right_boundary_xy ?? [];
    const center = road.centerline_xy;

    // Road asphalt surface mesh from left & right ribbon boundaries
    const n = Math.min(left.length, right.length);
    if (n >= 2) {
      const positions: number[] = [];
      const indices: number[] = [];
      for (let i = 0; i < n; i++) {
        const l = toThree(left[i][0], left[i][1], 0.01);
        const r = toThree(right[i][0], right[i][1], 0.01);
        positions.push(l.x, l.y, l.z, r.x, r.y, r.z);
        if (i < n - 1) {
          const a = i * 2;
          const b = i * 2 + 1;
          const c = (i + 1) * 2;
          const d = (i + 1) * 2 + 1;
          indices.push(a, b, c, b, d, c);
        }
      }
      const roadGeo = new THREE.BufferGeometry();
      roadGeo.setAttribute(
        "position",
        new THREE.Float32BufferAttribute(positions, 3)
      );
      roadGeo.setIndex(indices);
      roadGeo.computeVertexNormals();
      const roadMat = new THREE.MeshStandardMaterial({
        color: 0x161f2c,
        roughness: 0.92,
        metalness: 0.05,
        side: THREE.DoubleSide,
      });
      refs.roadGroup.add(new THREE.Mesh(roadGeo, roadMat));

      // Crisp left & right boundary lines
      const makeLine = (pts: number[][], color: number, yOff = 0.03) => {
        const geo = new THREE.BufferGeometry().setFromPoints(
          pts.map((p) => toThree(p[0], p[1], yOff))
        );
        return new THREE.Line(
          geo,
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.85 })
        );
      };
      refs.roadGroup.add(makeLine(left, 0x3b526e, 0.035));
      refs.roadGroup.add(makeLine(right, 0x3b526e, 0.035));
    }

    // Centerline dashed marking
    const centerPts = center.map((p) => toThree(p[0], p[1], 0.04));
    const centerGeo = new THREE.BufferGeometry().setFromPoints(centerPts);
    const centerLine = new THREE.Line(
      centerGeo,
      new THREE.LineDashedMaterial({
        color: 0x476587,
        dashSize: 2.2,
        gapSize: 1.8,
      })
    );
    centerLine.computeLineDistances();
    refs.roadGroup.add(centerLine);

    // Stop line & traffic light pole if present
    const stopS = road.traffic_light?.stop_line_s_m ?? road.stop_line_s_m;
    if (typeof stopS === "number" && Number.isFinite(stopS)) {
      // Find closest centerline point by cumulative arc length
      let acc = 0;
      let idx = 0;
      for (let i = 1; i < center.length; i++) {
        const dx = center[i][0] - center[i - 1][0];
        const dy = center[i][1] - center[i - 1][1];
        acc += Math.hypot(dx, dy);
        if (acc >= stopS) {
          idx = i;
          break;
        }
      }
      const p0 = center[Math.max(0, idx - 1)];
      const p1 = center[idx];
      const yaw = Math.atan2(p1[1] - p0[1], p1[0] - p0[0]);
      const halfW = road.corridor_half_width_m ?? 3.5;

      const stopBar = new THREE.Mesh(
        new THREE.BoxGeometry(0.45, 0.05, halfW * 1.9),
        new THREE.MeshBasicMaterial({ color: 0xf8fafc })
      );
      stopBar.position.copy(toThree(p1[0], p1[1], 0.05));
      stopBar.rotation.y = yaw;
      refs.roadGroup.add(stopBar);

      // Traffic signal mast on right side
      const latOff = road.traffic_light?.pole_lateral_offset_m ?? -(halfW + 1.1);
      const poleX = p1[0] - Math.sin(yaw) * latOff;
      const poleY = p1[1] + Math.cos(yaw) * latOff;
      const pole = new THREE.Mesh(
        new THREE.CylinderGeometry(0.09, 0.12, 4.8, 8),
        new THREE.MeshStandardMaterial({ color: 0x475569, metalness: 0.5 })
      );
      pole.position.copy(toThree(poleX, poleY, 2.4));
      refs.roadGroup.add(pole);

      const lamp = new THREE.Mesh(
        new THREE.SphereGeometry(0.32, 12, 12),
        new THREE.MeshBasicMaterial({ color: 0x10b981 })
      );
      lamp.position.copy(toThree(poleX, poleY, 4.9));
      refs.roadGroup.add(lamp);
      refs.trafficLightLamp = lamp;
    }

    // Unknown spatial regions
    if (road.unknown_regions_xy && road.unknown_regions_xy.length > 0) {
      const unkGroup = new THREE.Group();
      unkGroup.name = "unknown_regions_group";
      for (const poly of road.unknown_regions_xy) {
        if (poly.length < 3) continue;
        const shape = new THREE.Shape(
          poly.map((p) => new THREE.Vector2(p[0], p[1]))
        );
        const geo = new THREE.ShapeGeometry(shape);
        geo.rotateX(-Math.PI / 2);
        const mesh = new THREE.Mesh(
          geo,
          new THREE.MeshBasicMaterial({
            color: 0xf59e0b,
            transparent: true,
            opacity: 0.18,
            side: THREE.DoubleSide,
          })
        );
        mesh.position.y = 0.045;
        unkGroup.add(mesh);

        const outlinePts = [...poly, poly[0]].map((p) =>
          toThree(p[0], p[1], 0.06)
        );
        unkGroup.add(
          new THREE.Line(
            new THREE.BufferGeometry().setFromPoints(outlinePts),
            new THREE.LineBasicMaterial({
              color: 0xf59e0b,
              transparent: true,
              opacity: 0.7,
            })
          )
        );
      }
      refs.roadGroup.add(unkGroup);
    }
  }, []);

  // Initialize Three.js WebGL scene once
  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        powerPreference: "high-performance",
        alpha: false,
      });
    } catch {
      setWebglFailed(true);
      return;
    }

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setClearColor(0x070b10, 1);
    const width = Math.max(container.clientWidth, 320);
    const height = Math.max(container.clientHeight, 240);
    renderer.setSize(width, height, false);
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    renderer.domElement.style.display = "block";
    container.innerHTML = "";
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0x070b10, 0.0042);

    const camera = new THREE.PerspectiveCamera(48, width / height, 0.2, 600);
    camera.position.set(-14, 11, 0);

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.09;
    controls.maxPolarAngle = Math.PI * 0.485;
    controls.minDistance = 4;
    controls.maxDistance = 160;

    // Scientific studio lighting
    scene.add(new THREE.AmbientLight(0xbcd2eb, 0.72));
    const dirLight = new THREE.DirectionalLight(0xe0f2fe, 1.05);
    dirLight.position.set(30, 55, 25);
    scene.add(dirLight);
    const rimLight = new THREE.DirectionalLight(0x14b8a6, 0.35);
    rimLight.position.set(-35, 20, -25);
    scene.add(rimLight);

    // Subtle scientific spatial grid
    const grid = new THREE.GridHelper(260, 52, 0x1e2c3e, 0x121b28);
    grid.position.y = -0.02;
    scene.add(grid);

    const roadGroup = new THREE.Group();
    const dynamicGroup = new THREE.Group();
    const egoGroup = buildVehicleMesh(4.5, 1.9, 1.48, 0x14b8a6, true);
    egoGroup.visible = false;
    scene.add(roadGroup);
    scene.add(dynamicGroup);
    scene.add(egoGroup);

    sceneRefs.current = {
      renderer,
      scene,
      camera,
      controls,
      roadGroup,
      dynamicGroup,
      egoGroup,
      trafficLightLamp: null,
      pickables: [],
      roadSignature: "",
      lastDynamicStep: "",
      orbitResetRequested: true,
    };

    // Raycaster for clicking actors/ego to inspect
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    const onPointerDown = (ev: PointerEvent) => {
      if (ev.button !== 0 || !sceneRefs.current) return;
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
      raycaster.setFromCamera(pointer, camera);

      const targets: THREE.Object3D[] = [];
      const lookup = new Map<THREE.Object3D, SelectedEntity>();
      for (const item of sceneRefs.current.pickables) {
        item.mesh.traverse((child) => {
          if ((child as THREE.Mesh).isMesh) {
            targets.push(child);
            lookup.set(child, item.entity);
          }
        });
      }
      const hits = raycaster.intersectObjects(targets, false);
      if (hits.length > 0) {
        const hitEntity = lookup.get(hits[0].object);
        if (hitEntity) setSelected(hitEntity);
      }
    };
    renderer.domElement.addEventListener("pointerdown", onPointerDown);

    // ResizeObserver for crisp panel resizing
    const ro = new ResizeObserver(() => {
      const w = Math.max(container.clientWidth, 100);
      const h = Math.max(container.clientHeight, 100);
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h, false);
    });
    ro.observe(container);

    // 60 FPS render loop
    let animId = 0;
    let frameCount = 0;
    let lastFpsSample = performance.now();

    const syncDynamic = () => {
      const refs = sceneRefs.current;
      const msg = telemetryRef.current;
      const road = roadRef.current;
      const vis = layersRef.current;
      if (!refs) return;

      // Update road geometry if road changed
      const roadSig = road
        ? `${road.road_id ?? ""}:${road.centerline_xy?.length ?? 0}:${
            road.unknown_regions_xy?.length ?? 0
          }:${msg?.payload.road_geometry_version ?? 0}`
        : "";
      if (roadSig !== refs.roadSignature) {
        refs.roadSignature = roadSig;
        rebuildRoadGeometry(road);
      }

      // Toggle unknown regions visibility
      const unkObj = refs.roadGroup.getObjectByName("unknown_regions_group");
      if (unkObj) unkObj.visible = vis.unknownRegions;

      if (!msg) {
        refs.egoGroup.visible = false;
        return;
      }
      const p = msg.payload;

      // Traffic light color update
      if (refs.trafficLightLamp) {
        const tl = (p.traffic_light_state ?? "").toLowerCase();
        const mat = refs.trafficLightLamp.material as THREE.MeshBasicMaterial;
        mat.color.setHex(
          tl === "red" ? 0xf43f5e : tl === "yellow" ? 0xf59e0b : 0x10b981
        );
      }

      // Ego vehicle pose (strictly tied to ego_observed; never silently substitutes ego_true)
      const ego = p.ego_observed;
      refs.egoGroup.visible = Boolean(ego);
      if (ego) {
        refs.egoGroup.position.copy(toThree(ego.x_m, ego.y_m, 0));
        refs.egoGroup.rotation.y = ego.yaw_rad;
        const brakeMesh = refs.egoGroup.getObjectByName(
          "ego_brake_bar"
        ) as THREE.Mesh | undefined;
        if (brakeMesh) {
          (brakeMesh.material as THREE.MeshBasicMaterial).color.setHex(
            (p.control?.brake ?? 0) > 0.05 ? 0xf43f5e : 0x521622
          );
        }
        // Recenter grid smoothly near ego
        grid.position.x = Math.round(ego.x_m / 20) * 20;
        grid.position.z = Math.round(-ego.y_m / 20) * 20;
      }

      // Rebuild dynamic scene entities when telemetry or layer visibility changes
      const dynSig = `${msg.session_id}:${msg.seq}:${msg.reset_generation}:${JSON.stringify(
        vis
      )}`;
      if (dynSig !== refs.lastDynamicStep) {
        refs.lastDynamicStep = dynSig;
        disposeGroup(refs.dynamicGroup);
        refs.pickables = [];

        if (ego) {
          refs.pickables.push({
            mesh: refs.egoGroup,
            entity: {
              source: "ego",
              id: "EGO_VEHICLE",
              canonicalClass: "ego_vehicle",
              x_m: ego.x_m,
              y_m: ego.y_m,
              yaw_rad: ego.yaw_rad,
              speed_mps: ego.v_mps,
            },
          });
        }

        // 1. Observed actors (AI / sensor estimates)
        for (const actor of p.observed_actors ?? []) {
          const isPed =
            actor.canonical_class.toLowerCase().includes("ped") ||
            actor.canonical_class.toLowerCase().includes("person");
          const len = actor.length_m ?? (isPed ? 0.6 : 4.4);
          const wid = actor.width_m ?? (isPed ? 0.6 : 1.85);
          const hgt = actor.height_m ?? (isPed ? 1.7 : 1.55);
          const color = actor.is_stale
            ? 0xf43f5e
            : actorColor(actor.canonical_class);

          const mesh = isPed
            ? buildPedestrianMesh(hgt, color)
            : buildVehicleMesh(len, wid, hgt, color, false);
          mesh.position.copy(toThree(actor.x_m, actor.y_m, 0));
          mesh.rotation.y = actor.yaw_rad ?? 0;
          refs.dynamicGroup.add(mesh);

          refs.pickables.push({
            mesh,
            entity: {
              source: "observed",
              id: actor.object_id,
              canonicalClass: actor.canonical_class,
              x_m: actor.x_m,
              y_m: actor.y_m,
              yaw_rad: actor.yaw_rad ?? 0,
              speed_mps:
                actor.vx_mps !== undefined &&
                actor.vx_mps !== null &&
                actor.vy_mps !== undefined &&
                actor.vy_mps !== null
                  ? Math.hypot(actor.vx_mps, actor.vy_mps)
                  : null,
              pos_uncertainty_m:
                actor.pos_uncertainty_m ?? actor.bound_x_m ?? null,
              velocity_provenance: actor.velocity_provenance ?? null,
              observation_status: actor.observation_status ?? null,
            },
          });

          // Spatial uncertainty ellipse
          const uncX = actor.bound_x_m ?? actor.pos_uncertainty_m ?? 0;
          const uncY = actor.bound_y_m ?? actor.pos_uncertainty_m ?? 0;
          if (vis.uncertainty && (uncX > 0.05 || uncY > 0.05)) {
            const rx = Math.max(0.25, len * 0.5 + uncX);
            const ry = Math.max(0.25, wid * 0.5 + uncY);
            const curve = new THREE.EllipseCurve(0, 0, rx, ry, 0, Math.PI * 2, false, 0);
            const pts = curve
              .getPoints(32)
              .map((pt) => new THREE.Vector3(pt.x, 0.07, -pt.y));
            const ring = new THREE.LineLoop(
              new THREE.BufferGeometry().setFromPoints(pts),
              new THREE.LineBasicMaterial({
                color: 0x38bdf8,
                transparent: true,
                opacity: 0.7,
              })
            );
            ring.position.copy(toThree(actor.x_m, actor.y_m, 0));
            ring.rotation.y = actor.yaw_rad ?? 0;
            refs.dynamicGroup.add(ring);
          }

          // Velocity vector
          if (
            vis.velocityVectors &&
            typeof actor.vx_mps === "number" &&
            typeof actor.vy_mps === "number"
          ) {
            const spd = Math.hypot(actor.vx_mps, actor.vy_mps);
            if (spd > 0.2) {
              const dir = toThree(actor.vx_mps, actor.vy_mps, 0).normalize();
              const arrow = new THREE.ArrowHelper(
                dir,
                toThree(actor.x_m, actor.y_m, hgt + 0.35),
                Math.min(8, spd * 0.65),
                0x38bdf8,
                0.75,
                0.4
              );
              refs.dynamicGroup.add(arrow);
            }
          }
        }

        // 2. Ground-Truth research layer (visually unmistakable violet wireframe)
        if (vis.groundTruth && p.ground_truth) {
          const gtEgo = p.ground_truth.ego_true;
          if (gtEgo) {
            const wire = new THREE.LineSegments(
              new THREE.EdgesGeometry(new THREE.BoxGeometry(4.55, 1.52, 1.95)),
              new THREE.LineBasicMaterial({ color: 0xa78bfa })
            );
            wire.position.copy(toThree(gtEgo.x_m, gtEgo.y_m, 0.85));
            wire.rotation.y = gtEgo.yaw_rad;
            refs.dynamicGroup.add(wire);
          }
          for (const gt of p.ground_truth.actors_true ?? []) {
            const box = new THREE.LineSegments(
              new THREE.EdgesGeometry(
                new THREE.BoxGeometry(
                  gt.length_m || 4.4,
                  gt.height_m || 1.5,
                  gt.width_m || 1.85
                )
              ),
              new THREE.LineBasicMaterial({ color: 0xa78bfa })
            );
            box.position.copy(
              toThree(gt.x_m, gt.y_m, (gt.height_m || 1.5) * 0.5 + 0.1)
            );
            box.rotation.y = gt.yaw_rad;
            refs.dynamicGroup.add(box);

            // Invisible hit box for inspecting GT actor
            const hit = new THREE.Mesh(
              new THREE.BoxGeometry(
                gt.length_m || 4.4,
                gt.height_m || 1.5,
                gt.width_m || 1.85
              ),
              new THREE.MeshBasicMaterial({
                color: 0xa78bfa,
                transparent: true,
                opacity: 0.1,
              })
            );
            hit.position.copy(box.position);
            hit.rotation.y = gt.yaw_rad;
            refs.dynamicGroup.add(hit);
            refs.pickables.push({
              mesh: hit,
              entity: {
                source: "ground_truth",
                id: `${gt.actor_id} [GT]`,
                canonicalClass: gt.canonical_class,
                x_m: gt.x_m,
                y_m: gt.y_m,
                yaw_rad: gt.yaw_rad,
                speed_mps: Math.hypot(gt.vx_mps, gt.vy_mps),
              },
            });
          }
        }

        // 3. Candidate trajectories
        if (vis.candidates && p.planning?.candidate_paths_xy) {
          for (const path of p.planning.candidate_paths_xy) {
            if (!path || path.length < 2) continue;
            const pts = path.map((pt) => toThree(pt[0], pt[1], 0.12));
            const line = new THREE.Line(
              new THREE.BufferGeometry().setFromPoints(pts),
              new THREE.LineBasicMaterial({
                color: 0x38bdf8,
                transparent: true,
                opacity: 0.24,
              })
            );
            refs.dynamicGroup.add(line);
          }
        }

        // 4. Selected trajectory ribbon
        if (
          vis.selectedPath &&
          p.planning?.selected_trajectory_xy &&
          p.planning.selected_trajectory_xy.length >= 2
        ) {
          const selPts = p.planning.selected_trajectory_xy;
          const pathColor = p.planning.is_no_valid_plan
            ? 0xf43f5e
            : p.planning.is_fallback
              ? 0xf59e0b
              : 0x2dd4bf;
          const positions: number[] = [];
          const indices: number[] = [];
          const halfW = 0.28;
          for (let i = 0; i < selPts.length; i++) {
            const curr = selPts[i];
            const next = selPts[Math.min(i + 1, selPts.length - 1)];
            const prev = selPts[Math.max(i - 1, 0)];
            const dx = next[0] - prev[0];
            const dy = next[1] - prev[1];
            const norm = Math.hypot(dx, dy) || 1;
            const nx = -dy / norm;
            const ny = dx / norm;
            const l = toThree(curr[0] + nx * halfW, curr[1] + ny * halfW, 0.16);
            const r = toThree(curr[0] - nx * halfW, curr[1] - ny * halfW, 0.16);
            positions.push(l.x, l.y, l.z, r.x, r.y, r.z);
            if (i < selPts.length - 1) {
              const a = i * 2;
              const b = i * 2 + 1;
              const c = (i + 1) * 2;
              const d = (i + 1) * 2 + 1;
              indices.push(a, b, c, b, d, c);
            }
          }
          const geo = new THREE.BufferGeometry();
          geo.setAttribute(
            "position",
            new THREE.Float32BufferAttribute(positions, 3)
          );
          geo.setIndex(indices);
          const ribbon = new THREE.Mesh(
            geo,
            new THREE.MeshBasicMaterial({
              color: pathColor,
              transparent: true,
              opacity: 0.72,
              side: THREE.DoubleSide,
            })
          );
          refs.dynamicGroup.add(ribbon);
        }

        // 5. Executed ego trail
        if (vis.egoTrail && p.ego_trail_xy && p.ego_trail_xy.length >= 2) {
          const pts = p.ego_trail_xy.map((pt) => toThree(pt[0], pt[1], 0.08));
          refs.dynamicGroup.add(
            new THREE.Line(
              new THREE.BufferGeometry().setFromPoints(pts),
              new THREE.LineBasicMaterial({
                color: 0x0d9488,
                transparent: true,
                opacity: 0.65,
              })
            )
          );
        }
      }

      // Camera presets smoothly track ego (except free orbit)
      if (ego) {
        const egoPos = toThree(ego.x_m, ego.y_m, 0);
        const fwd = toThree(Math.cos(ego.yaw_rad), Math.sin(ego.yaw_rad), 0);
        const mode = presetRef.current;

        if (mode === "chase") {
          const desiredCam = egoPos
            .clone()
            .addScaledVector(fwd, -13.5)
            .add(new THREE.Vector3(0, 7.5, 0));
          const desiredTarget = egoPos
            .clone()
            .addScaledVector(fwd, 10.0)
            .add(new THREE.Vector3(0, 0.8, 0));
          camera.position.lerp(desiredCam, 0.14);
          controls.target.lerp(desiredTarget, 0.18);
        } else if (mode === "birds_eye") {
          const desiredCam = egoPos
            .clone()
            .addScaledVector(fwd, -16)
            .add(new THREE.Vector3(0, 28, 16));
          const desiredTarget = egoPos.clone().addScaledVector(fwd, 12);
          camera.position.lerp(desiredCam, 0.14);
          controls.target.lerp(desiredTarget, 0.18);
        } else if (mode === "top_down") {
          const desiredCam = egoPos
            .clone()
            .addScaledVector(fwd, 12)
            .add(new THREE.Vector3(0, 48, 0.01));
          const desiredTarget = egoPos.clone().addScaledVector(fwd, 12);
          camera.position.lerp(desiredCam, 0.18);
          controls.target.lerp(desiredTarget, 0.22);
        } else if (mode === "ego") {
          const desiredCam = egoPos
            .clone()
            .addScaledVector(fwd, 1.3)
            .add(new THREE.Vector3(0, 1.55, 0));
          const desiredTarget = egoPos
            .clone()
            .addScaledVector(fwd, 28)
            .add(new THREE.Vector3(0, 1.1, 0));
          camera.position.lerp(desiredCam, 0.35);
          controls.target.lerp(desiredTarget, 0.35);
        } else if (refs.orbitResetRequested) {
          camera.position.copy(
            egoPos
              .clone()
              .addScaledVector(fwd, -14)
              .add(new THREE.Vector3(0, 14, 14))
          );
          controls.target.copy(egoPos.clone().addScaledVector(fwd, 10));
        }
        refs.orbitResetRequested = false;
      }
    };

    const animate = () => {
      animId = requestAnimationFrame(animate);
      syncDynamic();
      controls.update();
      renderer.render(scene, camera);

      frameCount += 1;
      const now = performance.now();
      if (now - lastFpsSample >= 1000) {
        const fps = Math.round((frameCount * 1000) / (now - lastFpsSample));
        setFpsDisplay(fps);
        onFpsRef.current?.(fps);
        frameCount = 0;
        lastFpsSample = now;
      }
    };
    animId = requestAnimationFrame(animate);

    return () => {
      cancelAnimationFrame(animId);
      ro.disconnect();
      renderer.domElement.removeEventListener("pointerdown", onPointerDown);
      controls.dispose();
      disposeGroup(roadGroup);
      disposeGroup(dynamicGroup);
      disposeGroup(egoGroup);
      renderer.dispose();
      sceneRefs.current = null;
    };
  }, [rebuildRoadGeometry]);

  // 2D Scientific Fallback Renderer if WebGL is unavailable
  useEffect(() => {
    if (!webglFailed || !canvasFallbackRef.current) return;
    const canvas = canvasFallbackRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = (canvas.width = canvas.clientWidth || 640);
    const h = (canvas.height = canvas.clientHeight || 360);
    ctx.fillStyle = "#070B10";
    ctx.fillRect(0, 0, w, h);

    const p = telemetry?.payload;
    const ego = p?.ego_observed;
    const scale = 6.5;
    const mapPt = (x: number, y: number): [number, number] => {
      const dx = x - (ego?.x_m ?? 0);
      const dy = y - (ego?.y_m ?? 0);
      return [w * 0.25 + dx * scale, h * 0.5 - dy * scale];
    };

    if (roadPreview?.centerline_xy) {
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = 2;
      ctx.beginPath();
      roadPreview.centerline_xy.forEach((pt, idx) => {
        const [cx, cy] = mapPt(pt[0], pt[1]);
        if (idx === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      ctx.stroke();
    }

    if (layers.selectedPath && p?.planning?.selected_trajectory_xy) {
      ctx.strokeStyle = "#2DD4BF";
      ctx.lineWidth = 3;
      ctx.beginPath();
      p.planning.selected_trajectory_xy.forEach((pt, idx) => {
        const [cx, cy] = mapPt(pt[0], pt[1]);
        if (idx === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      ctx.stroke();
    }

    for (const actor of p?.observed_actors ?? []) {
      const [cx, cy] = mapPt(actor.x_m, actor.y_m);
      ctx.fillStyle = "#38BDF8";
      ctx.fillRect(cx - 12, cy - 6, 24, 12);
    }

    if (ego) {
      const [cx, cy] = mapPt(ego.x_m, ego.y_m);
      ctx.fillStyle = "#14B8A6";
      ctx.fillRect(cx - 14, cy - 7, 28, 14);
    }

    // Separate violet Ground-Truth wireframe boxes in 2D fallback when toggled on
    if (layers.groundTruth && p?.ground_truth) {
      ctx.strokeStyle = "#A78BFA";
      ctx.lineWidth = 2;
      if (p.ground_truth.ego_true) {
        const [cx, cy] = mapPt(p.ground_truth.ego_true.x_m, p.ground_truth.ego_true.y_m);
        ctx.strokeRect(cx - 16, cy - 9, 32, 18);
      }
      for (const gt of p.ground_truth.actors_true ?? []) {
        const [cx, cy] = mapPt(gt.x_m, gt.y_m);
        ctx.strokeRect(cx - 14, cy - 8, 28, 16);
      }
    }
  }, [webglFailed, telemetry, roadPreview, layers]);

  const toggleLayer = (key: keyof LayerVisibility) =>
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));

  const gtMatchInfo = useMemo(() => {
    if (!selected || !telemetry?.payload.ground_truth) return null;
    if (selected.source !== "observed") return null;
    let best: { actor: GroundTruthActor; dist: number } | null = null;
    for (const gt of telemetry.payload.ground_truth.actors_true) {
      const d = Math.hypot(gt.x_m - selected.x_m, gt.y_m - selected.y_m);
      if (!best || d < best.dist) best = { actor: gt, dist: d };
    }
    return best;
  }, [selected, telemetry]);

  return (
    <div
      data-testid="world-3d-viewport"
      className={`studio-panel relative flex flex-col overflow-hidden ${className}`}
    >
      {/* Top 3D Instrument Bar */}
      <div className="studio-panel-header flex-wrap gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <Crosshair className="w-3.5 h-3.5 text-aurora shrink-0" />
          <span className="studio-label">
            3D Spatial World Model{" "}
            {webglFailed ? "(2D Scientific Fallback)" : "(WebGL / Three.js)"}
          </span>
          <span
            data-testid="world-3d-fps"
            className="px-1.5 py-0.5 text-[10px] font-mono-num bg-studio-graphite border border-studio-border rounded-xs text-aurora-bright"
          >
            {webglFailed ? "2D" : `${fpsDisplay} FPS`}
          </span>
        </div>

        <div className="flex items-center gap-1 flex-wrap">
          {CAMERA_PRESETS.map((cp) => (
            <button
              key={cp.id}
              type="button"
              data-testid={`cam-preset-${cp.id}`}
              onClick={() => setPreset(cp.id)}
              className={`px-2 py-0.5 text-[11px] font-medium rounded-xs border transition-colors ${
                preset === cp.id
                  ? "bg-aurora-deep/80 border-aurora text-arctic"
                  : "bg-studio-graphite border-studio-hairline text-arctic-muted hover:text-arctic"
              }`}
            >
              {cp.label}
            </button>
          ))}

          <button
            type="button"
            data-testid="toggle-gt-layer-btn"
            onClick={() => toggleLayer("groundTruth")}
            className={`px-2 py-0.5 text-[11px] font-medium rounded-xs border inline-flex items-center gap-1 transition-colors ${
              layers.groundTruth
                ? "bg-violet-950/90 border-violet-500 text-violet-200"
                : "bg-studio-graphite border-studio-hairline text-arctic-muted hover:text-arctic"
            }`}
            title="Separate Ground-Truth Research Layer (visually distinct violet wireframes)"
          >
            <Eye className="w-3 h-3" />
            GT Layer
          </button>

          <button
            type="button"
            data-testid="layers-menu-btn"
            onClick={() => setShowLayerMenu((v) => !v)}
            className="px-2 py-0.5 text-[11px] rounded-xs border bg-studio-graphite border-studio-hairline text-arctic-muted hover:text-arctic inline-flex items-center gap-1"
          >
            <Layers className="w-3 h-3" />
            Layers
          </button>

          <button
            type="button"
            data-testid="reset-camera-btn"
            onClick={resetCamera}
            className="px-1.5 py-0.5 text-[11px] rounded-xs border bg-studio-graphite border-studio-hairline text-arctic-muted hover:text-arctic"
            title="Reset camera view"
          >
            <RotateCcw className="w-3 h-3" />
          </button>
        </div>
      </div>

      {/* Main 3D Canvas Area */}
      <div
        className={`relative w-full flex-1 ${
          compact ? "min-h-[300px]" : "min-h-[440px]"
        } bg-studio-obsidian overflow-hidden`}
      >
        {webglFailed ? (
          <canvas
            ref={canvasFallbackRef}
            className="w-full h-full block"
          />
        ) : (
          <div ref={containerRef} className="w-full h-full" />
        )}

        {/* Layer Popover */}
        {showLayerMenu && (
          <div
            data-testid="world-3d-layer-menu"
            className="absolute top-2 right-2 z-20 w-56 bg-studio-navy/95 border border-studio-border rounded-xs p-2.5 shadow-xl space-y-1.5"
          >
            <div className="flex items-center justify-between pb-1 border-b border-studio-hairline">
              <span className="studio-label">Scene Layers</span>
              <button
                type="button"
                onClick={() => setShowLayerMenu(false)}
                className="text-arctic-dim hover:text-arctic"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
            {(
              [
                ["selectedPath", "Selected Trajectory"],
                ["candidates", "Candidate Lattice Paths"],
                ["egoTrail", "Executed Ego Trail"],
                ["uncertainty", "Spatial Uncertainty Ellipses"],
                ["velocityVectors", "Velocity Vectors"],
                ["unknownRegions", "Unknown / Occluded Regions"],
                ["groundTruth", "Ground Truth Layer (Violet)"],
              ] as Array<[keyof LayerVisibility, string]>
            ).map(([k, lbl]) => (
              <label
                key={k}
                className="flex items-center justify-between text-xs text-arctic-muted hover:text-arctic cursor-pointer"
              >
                <span>{lbl}</span>
                <input
                  type="checkbox"
                  checked={layers[k]}
                  onChange={() => toggleLayer(k)}
                  className="accent-teal-500"
                />
              </label>
            ))}
          </div>
        )}

        {/* Epistemic Legend Strip (bottom-left) */}
        <div className="absolute bottom-2 left-2 z-10 flex flex-wrap items-center gap-2 px-2.5 py-1 bg-studio-obsidian/85 border border-studio-hairline rounded-xs text-[10px] font-mono-num text-arctic-muted pointer-events-none">
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 bg-aurora rounded-xs" />
            Ego / Selected Plan
          </span>
          <span className="inline-flex items-center gap-1">
            <span className="w-2.5 h-2.5 bg-sky-400 rounded-xs" />
            Observed Actors + Bounds
          </span>
          {layers.groundTruth && (
            <span
              data-testid="gt-layer-active-legend"
              className="inline-flex items-center gap-1 text-violet-300 font-semibold"
            >
              <span className="w-2.5 h-2.5 border border-violet-400 rounded-xs" />
              GT Research Overlay (Eval Only)
            </span>
          )}
          <span className="inline-flex items-center gap-1 text-amber-300/90">
            <span className="w-2.5 h-2.5 bg-amber-500/40 border border-amber-500 rounded-xs" />
            Unknown Region
          </span>
        </div>

        {/* Selected Object Inspector (top-left) */}
        {selected && (
          <div
            data-testid="world-3d-selected-inspector"
            className="absolute top-2 left-2 z-20 w-64 bg-studio-navy/95 border border-aurora/60 rounded-xs p-2.5 text-xs shadow-xl"
          >
            <div className="flex items-center justify-between border-b border-studio-hairline pb-1 mb-1.5">
              <div className="flex items-center gap-1.5 min-w-0">
                <Camera className="w-3.5 h-3.5 text-aurora shrink-0" />
                <span className="font-mono-num font-semibold text-arctic truncate">
                  {selected.id}
                </span>
              </div>
              <button
                type="button"
                onClick={() => setSelected(null)}
                className="text-arctic-dim hover:text-arctic"
              >
                <X className="w-3.5 h-3.5" />
              </button>
            </div>
            <div className="grid grid-cols-2 gap-1 font-mono-num text-[11px]">
              <span className="text-arctic-dim">Source:</span>
              <span className="text-arctic uppercase">{selected.source}</span>
              <span className="text-arctic-dim">Class:</span>
              <span className="text-arctic">{selected.canonicalClass}</span>
              <span className="text-arctic-dim">Position:</span>
              <span className="text-arctic">
                ({fmtNum(selected.x_m, 2)}, {fmtNum(selected.y_m, 2)}) m
              </span>
              <span className="text-arctic-dim">Speed:</span>
              <span className="text-arctic">
                {fmtNum(selected.speed_mps, 2, "m/s")}
              </span>
              {selected.pos_uncertainty_m != null && (
                <>
                  <span className="text-arctic-dim">Pos Bound:</span>
                  <span className="text-sky-300">
                    ±{fmtNum(selected.pos_uncertainty_m, 2, "m")}
                  </span>
                </>
              )}
              {selected.velocity_provenance && (
                <>
                  <span className="text-arctic-dim">Vel Prov:</span>
                  <span className="text-amber-300 truncate">
                    {selected.velocity_provenance}
                  </span>
                </>
              )}
              {gtMatchInfo && (
                <>
                  <span className="text-violet-300">Nearest GT Δ:</span>
                  <span className="text-violet-200">
                    {fmtNum(gtMatchInfo.dist, 2, "m")} ({gtMatchInfo.actor.actor_id})
                  </span>
                </>
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
