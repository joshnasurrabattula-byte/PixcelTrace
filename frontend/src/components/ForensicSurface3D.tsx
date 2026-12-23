import { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { Box, RotateCcw } from "lucide-react";

export interface ForensicLayerOption {
  key: string;
  label: string;
  url: string;
}

interface ForensicSurface3DProps {
  layers: ForensicLayerOption[];
}

function intensityToColor(t: number): THREE.Color {
  // Navy -> Cyan -> Amber -> Crimson forensic elevation ramp
  const c = new THREE.Color();
  if (t < 0.35) {
    c.lerpColors(new THREE.Color("#0f172a"), new THREE.Color("#0284c7"), t / 0.35);
  } else if (t < 0.7) {
    c.lerpColors(new THREE.Color("#0284c7"), new THREE.Color("#f59e0b"), (t - 0.35) / 0.35);
  } else {
    c.lerpColors(new THREE.Color("#f59e0b"), new THREE.Color("#e11d48"), (t - 0.7) / 0.3);
  }
  return c;
}

const DEFAULT_CAM_POS: [number, number, number] = [0, -5.5, 5.2];

export function ForensicSurface3D({ layers }: ForensicSurface3DProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const geometryRef = useRef<THREE.PlaneGeometry | null>(null);
  const materialRef = useRef<THREE.MeshStandardMaterial | null>(null);
  const luminanceRef = useRef<Float32Array | null>(null);
  const elevationRef = useRef<number>(1.8);
  const wireframeRef = useRef<boolean>(false);

  const [selectedKey, setSelectedKey] = useState<string>(layers[0]?.key ?? "");
  const [elevation, setElevation] = useState<number>(1.8);
  const [wireframe, setWireframe] = useState<boolean>(false);
  const [loadError, setLoadError] = useState<string | null>(null);

  elevationRef.current = elevation;
  wireframeRef.current = wireframe;

  const activeLayer = layers.find((l) => l.key === selectedKey) ?? layers[0];

  // Build renderer, scene, camera, controls, and mesh once per selected layer URL.
  // Slider/wireframe updates mutate geometry/material in place (no WebGL teardown).
  useEffect(() => {
    if (!activeLayer || !containerRef.current) return;
    const container = containerRef.current;
    const height = 380;
    let cancelled = false;
    let animId = 0;

    let renderer: THREE.WebGLRenderer | null = null;
    let controls: OrbitControls | null = null;
    let geometry: THREE.PlaneGeometry | null = null;
    let material: THREE.MeshStandardMaterial | null = null;
    let camera: THREE.PerspectiveCamera | null = null;

    const onResize = () => {
      if (!renderer || !camera || !containerRef.current) return;
      const w = containerRef.current.clientWidth || 640;
      camera.aspect = w / height;
      camera.updateProjectionMatrix();
      renderer.setSize(w, height);
    };

    window.addEventListener("resize", onResize);
    setLoadError(null);

    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      if (cancelled || !containerRef.current) return;
      try {
        const width = container.clientWidth || 640;
        const grid = 96;
        const canvas = document.createElement("canvas");
        canvas.width = grid;
        canvas.height = grid;
        const ctx = canvas.getContext("2d");
        if (!ctx) throw new Error("2D canvas context unavailable.");
        ctx.drawImage(img, 0, 0, grid, grid);
        const pixels = ctx.getImageData(0, 0, grid, grid).data;

        const scene = new THREE.Scene();
        scene.background = new THREE.Color("#0b1220");

        camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 100);
        camera.position.set(...DEFAULT_CAM_POS);
        camera.lookAt(0, 0, 0);
        cameraRef.current = camera;

        renderer = new THREE.WebGLRenderer({ antialias: true });
        renderer.setSize(width, height);
        renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        container.innerHTML = "";
        container.appendChild(renderer.domElement);

        controls = new OrbitControls(camera, renderer.domElement);
        controls.enableDamping = true;
        controls.dampingFactor = 0.08;
        controlsRef.current = controls;

        scene.add(new THREE.AmbientLight(0xffffff, 0.85));
        const dirLight = new THREE.DirectionalLight(0xffffff, 0.9);
        dirLight.position.set(4, -4, 8);
        scene.add(dirLight);

        geometry = new THREE.PlaneGeometry(6, 6, grid - 1, grid - 1);
        const pos = geometry.attributes.position;
        const colors = new Float32Array(pos.count * 3);
        const lumArr = new Float32Array(pos.count);

        for (let i = 0; i < pos.count; i++) {
          const ix = i % grid;
          const iy = Math.floor(i / grid);
          const pIdx = (iy * grid + ix) * 4;
          const lum =
            (0.299 * pixels[pIdx] + 0.587 * pixels[pIdx + 1] + 0.114 * pixels[pIdx + 2]) / 255;

          lumArr[i] = lum;
          pos.setZ(i, lum * elevationRef.current);
          const col = intensityToColor(lum);
          colors[i * 3] = col.r;
          colors[i * 3 + 1] = col.g;
          colors[i * 3 + 2] = col.b;
        }
        luminanceRef.current = lumArr;
        geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
        geometry.computeVertexNormals();
        geometryRef.current = geometry;

        material = new THREE.MeshStandardMaterial({
          vertexColors: true,
          wireframe: wireframeRef.current,
          roughness: 0.45,
          metalness: 0.1,
          side: THREE.DoubleSide,
        });
        materialRef.current = material;

        scene.add(new THREE.Mesh(geometry, material));

        const gridHelper = new THREE.GridHelper(6.5, 12, 0x1e3a8a, 0x1e293b);
        gridHelper.rotation.x = Math.PI / 2;
        gridHelper.position.z = -0.02;
        scene.add(gridHelper);

        const animate = () => {
          if (cancelled) return;
          animId = requestAnimationFrame(animate);
          controls?.update();
          renderer?.render(scene, camera!);
        };
        animate();
      } catch (err) {
        setLoadError(err instanceof Error ? err.message : "Failed to initialize 3D WebGL viewer.");
      }
    };
    img.onerror = () => {
      if (!cancelled) setLoadError("Unable to load forensic artifact image for 3D surface mapping.");
    };
    img.src = activeLayer.url;

    return () => {
      cancelled = true;
      window.removeEventListener("resize", onResize);
      if (animId) cancelAnimationFrame(animId);
      controls?.dispose();
      geometry?.dispose();
      material?.dispose();
      renderer?.dispose();
      cameraRef.current = null;
      controlsRef.current = null;
      geometryRef.current = null;
      materialRef.current = null;
      luminanceRef.current = null;
    };
  }, [activeLayer?.url]);

  // Update vertex Z-elevation in place without recreating WebGLRenderer.
  useEffect(() => {
    const geom = geometryRef.current;
    const lumArr = luminanceRef.current;
    if (!geom || !lumArr) return;
    const pos = geom.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      pos.setZ(i, lumArr[i] * elevation);
    }
    pos.needsUpdate = true;
    geom.computeVertexNormals();
  }, [elevation]);

  // Toggle wireframe in place without recreating WebGLRenderer.
  useEffect(() => {
    if (materialRef.current) {
      materialRef.current.wireframe = wireframe;
      materialRef.current.needsUpdate = true;
    }
  }, [wireframe]);

  function handleResetCamera() {
    const cam = cameraRef.current;
    const ctrl = controlsRef.current;
    if (cam && ctrl) {
      cam.position.set(...DEFAULT_CAM_POS);
      cam.lookAt(0, 0, 0);
      ctrl.target.set(0, 0, 0);
      ctrl.update();
    }
  }

  if (layers.length === 0) return null;

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h4 className="text-sm font-bold text-slate-900 flex items-center gap-2">
            <Box className="h-4 w-4 text-blue-800" /> Live 3D Forensic Intensity Surface (Three.js)
          </h4>
          <p className="text-xs text-slate-500">
            Interactive 3D elevation map sampled from the selected forensic residual. Drag to orbit, scroll to zoom.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select
            aria-label="Select 3D forensic layer"
            value={activeLayer?.key ?? ""}
            onChange={(e) => setSelectedKey(e.target.value)}
            className="rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-800"
          >
            {layers.map((layer) => (
              <option key={layer.key} value={layer.key}>
                {layer.label}
              </option>
            ))}
          </select>

          <label className="flex items-center gap-1.5 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 text-slate-700">
            <span>Scale</span>
            <input
              type="range"
              min={0.5}
              max={4}
              step={0.1}
              value={elevation}
              onChange={(e) => setElevation(Number(e.target.value))}
              className="w-20 accent-blue-800"
            />
          </label>

          <button
            type="button"
            onClick={() => setWireframe((w) => !w)}
            className={`rounded-md border px-2.5 py-1.5 font-medium ${
              wireframe
                ? "border-blue-800 bg-blue-900 text-white"
                : "border-slate-300 bg-white text-slate-700 hover:bg-slate-50"
            }`}
          >
            Wireframe
          </button>

          <button
            type="button"
            onClick={handleResetCamera}
            className="inline-flex items-center gap-1 rounded-md border border-slate-300 bg-white px-2.5 py-1.5 font-medium text-slate-700 hover:bg-slate-50"
          >
            <RotateCcw className="h-3.5 w-3.5" /> Reset
          </button>
        </div>
      </div>

      {loadError ? (
        <div className="rounded-lg border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">{loadError}</div>
      ) : (
        <div
          ref={containerRef}
          className="h-[380px] w-full overflow-hidden rounded-lg border border-slate-800 bg-[#0b1220]"
        />
      )}

      <div className="flex items-center justify-between text-[11px] text-slate-500">
        <span>Elevation ramp: Navy (low residual) → Cyan → Amber → Crimson (peak residual)</span>
        <span>96 × 96 sampled mesh</span>
      </div>
    </div>
  );
}
