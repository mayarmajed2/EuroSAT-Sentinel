import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';

interface OrbitalGlobeProps {
  intensity?: 'hero' | 'subtle';
}

export const OrbitalGlobe: React.FC<OrbitalGlobeProps> = ({ intensity = 'hero' }) => {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const width = container.clientWidth || window.innerWidth;
    const height = container.clientHeight || window.innerHeight;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 100);
    camera.position.set(0, 0.4, intensity === 'hero' ? 6.2 : 7.4);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    container.appendChild(renderer.domElement);

    const globeGroup = new THREE.Group();
    if (intensity === 'hero') {
      globeGroup.position.set(1.55, -0.1, 0);
    } else {
      globeGroup.position.set(2.1, -0.25, -0.5);
    }
    scene.add(globeGroup);

    // 1. Deep planetary core
    const coreGeo = new THREE.SphereGeometry(1.92, 48, 48);
    const coreMat = new THREE.MeshPhongMaterial({
      color: 0x051024,
      emissive: 0x030c1c,
      specular: 0x1e3a5f,
      shininess: 18,
      transparent: true,
      opacity: 0.94,
    });
    const coreMesh = new THREE.Mesh(coreGeo, coreMat);
    globeGroup.add(coreMesh);

    // 2. Wireframe geospatial lat/lon graticule
    const wireGeo = new THREE.SphereGeometry(1.945, 28, 20);
    const wireMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      wireframe: true,
      transparent: true,
      opacity: intensity === 'hero' ? 0.14 : 0.08,
    });
    const wireMesh = new THREE.Mesh(wireGeo, wireMat);
    globeGroup.add(wireMesh);

    // 3. Procedural Fibonacci Earth land-cover point cloud (Sentinel-2 LULC palette)
    const numPoints = 2800;
    const positions = new Float32Array(numPoints * 3);
    const colors = new Float32Array(numPoints * 3);

    const emerald = new THREE.Color('#10b981');
    const cyan = new THREE.Color('#38bdf8');
    const amber = new THREE.Color('#f59e0b');
    const deepBlue = new THREE.Color('#1d4ed8');

    const goldenAngle = Math.PI * (3 - Math.sqrt(5));
    for (let i = 0; i < numPoints; i++) {
      const y = 1 - (i / (numPoints - 1)) * 2;
      const radiusAtY = Math.sqrt(1 - y * y);
      const theta = goldenAngle * i;

      const x = Math.cos(theta) * radiusAtY;
      const z = Math.sin(theta) * radiusAtY;

      // Pseudo-continental harmonic noise for realistic landmass clusters
      const continentSignal =
        Math.sin(x * 3.1 + 0.5) * Math.cos(y * 2.7 - 0.3) +
        0.55 * Math.sin(z * 4.2 - y * 2.1) +
        0.3 * Math.cos(x * 6.5 + z * 5.0);

      const r = continentSignal > 0.12 ? 1.98 : 1.95;
      positions[i * 3] = x * r;
      positions[i * 3 + 1] = y * r;
      positions[i * 3 + 2] = z * r;

      let c = deepBlue;
      if (continentSignal > 0.65) c = emerald;
      else if (continentSignal > 0.32) c = Math.abs(y) < 0.35 ? amber : emerald;
      else if (continentSignal > 0.12) c = cyan;

      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;
    }

    const pointsGeo = new THREE.BufferGeometry();
    pointsGeo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    pointsGeo.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const pointsMat = new THREE.PointsMaterial({
      size: intensity === 'hero' ? 0.036 : 0.026,
      vertexColors: true,
      transparent: true,
      opacity: intensity === 'hero' ? 0.9 : 0.55,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const pointsCloud = new THREE.Points(pointsGeo, pointsMat);
    globeGroup.add(pointsCloud);

    // 4. Atmospheric outer halo ring
    const haloGeo = new THREE.SphereGeometry(2.12, 40, 40);
    const haloMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      transparent: true,
      opacity: intensity === 'hero' ? 0.07 : 0.04,
      side: THREE.BackSide,
    });
    globeGroup.add(new THREE.Mesh(haloGeo, haloMat));

    // 5. Sentinel-2 Sun-Synchronous Polar Orbit Ring + Satellite + Nadir Scan Cone
    const orbitGroup = new THREE.Group();
    orbitGroup.rotation.z = 0.35;
    orbitGroup.rotation.x = 0.22;
    globeGroup.add(orbitGroup);

    const orbitRadius = 2.68;
    const orbitCurve = new THREE.EllipseCurve(0, 0, orbitRadius, orbitRadius, 0, Math.PI * 2, false, 0);
    const orbitPts = orbitCurve.getPoints(128).map((p) => new THREE.Vector3(p.x, p.y, 0));
    const orbitGeo = new THREE.BufferGeometry().setFromPoints(orbitPts);
    const orbitMat = new THREE.LineBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: intensity === 'hero' ? 0.45 : 0.22,
    });
    const orbitLine = new THREE.LineLoop(orbitGeo, orbitMat);
    orbitGroup.add(orbitLine);

    // Secondary equatorial telemetry ring
    const eqRingGeo = new THREE.RingGeometry(2.38, 2.4, 96);
    const eqRingMat = new THREE.MeshBasicMaterial({
      color: 0x38bdf8,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.16,
    });
    const eqRing = new THREE.Mesh(eqRingGeo, eqRingMat);
    eqRing.rotation.x = Math.PI / 2.2;
    globeGroup.add(eqRing);

    // Satellite assembly
    const satGroup = new THREE.Group();
    const satBody = new THREE.Mesh(
      new THREE.BoxGeometry(0.11, 0.11, 0.18),
      new THREE.MeshStandardMaterial({ color: 0xf8fafc, metalness: 0.7, roughness: 0.25 })
    );
    const solarPanel = new THREE.Mesh(
      new THREE.BoxGeometry(0.46, 0.012, 0.13),
      new THREE.MeshStandardMaterial({ color: 0x0284c7, emissive: 0x0369a1, metalness: 0.8, roughness: 0.2 })
    );
    satGroup.add(satBody, solarPanel);

    // Nadir scanning swath cone pointing inward toward Earth center
    const coneHeight = 0.72;
    const coneGeo = new THREE.ConeGeometry(0.32, coneHeight, 24, 1, true);
    const coneMat = new THREE.MeshBasicMaterial({
      color: 0x10b981,
      transparent: true,
      opacity: 0.22,
      side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    });
    const scanCone = new THREE.Mesh(coneGeo, coneMat);
    scanCone.position.set(0, -coneHeight / 2, 0);
    scanCone.rotation.x = Math.PI;
    satGroup.add(scanCone);
    orbitGroup.add(satGroup);

    // 6. Subtle deep-space starfield
    const starCount = 700;
    const starPos = new Float32Array(starCount * 3);
    for (let i = 0; i < starCount; i++) {
      starPos[i * 3] = (Math.random() - 0.5) * 32;
      starPos[i * 3 + 1] = (Math.random() - 0.5) * 20;
      starPos[i * 3 + 2] = -6 - Math.random() * 14;
    }
    const starGeo = new THREE.BufferGeometry();
    starGeo.setAttribute('position', new THREE.BufferAttribute(starPos, 3));
    const starMat = new THREE.PointsMaterial({
      color: 0xcbd5e1,
      size: 0.04,
      transparent: true,
      opacity: 0.55,
    });
    scene.add(new THREE.Points(starGeo, starMat));

    // Lighting
    scene.add(new THREE.AmbientLight(0x94a3b8, 0.75));
    const dirLight = new THREE.DirectionalLight(0x38bdf8, 1.5);
    dirLight.position.set(5, 4, 6);
    scene.add(dirLight);
    const rimLight = new THREE.DirectionalLight(0x10b981, 1.1);
    rimLight.position.set(-6, -3, 2);
    scene.add(rimLight);

    // Mouse parallax
    let targetMouseX = 0;
    let targetMouseY = 0;
    const onMouseMove = (e: MouseEvent) => {
      targetMouseX = (e.clientX / window.innerWidth - 0.5) * 0.45;
      targetMouseY = (e.clientY / window.innerHeight - 0.5) * 0.35;
    };
    window.addEventListener('mousemove', onMouseMove);

    const onResize = () => {
      if (!container) return;
      const w = container.clientWidth || window.innerWidth;
      const h = container.clientHeight || window.innerHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', onResize);

    let animId = 0;
    const clock = new THREE.Clock();

    const animate = () => {
      animId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();

      globeGroup.rotation.y = t * 0.14 + targetMouseX;
      globeGroup.rotation.x += (targetMouseY * 0.55 - globeGroup.rotation.x) * 0.05;

      // Move Sentinel-2 satellite along its polar orbit
      const angle = t * 0.62;
      satGroup.position.set(Math.cos(angle) * orbitRadius, Math.sin(angle) * orbitRadius, 0);
      satGroup.lookAt(globeGroup.position);
      satGroup.rotateX(Math.PI / 2);

      // Subtle breathing pulse on scan cone
      coneMat.opacity = 0.16 + 0.1 * Math.sin(t * 4.0);

      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(animId);
      window.removeEventListener('mousemove', onMouseMove);
      window.removeEventListener('resize', onResize);
      renderer.dispose();
      coreGeo.dispose();
      coreMat.dispose();
      wireGeo.dispose();
      wireMat.dispose();
      pointsGeo.dispose();
      pointsMat.dispose();
      haloGeo.dispose();
      haloMat.dispose();
      orbitGeo.dispose();
      orbitMat.dispose();
      coneGeo.dispose();
      coneMat.dispose();
      starGeo.dispose();
      starMat.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, [intensity]);

  return (
    <div
      ref={containerRef}
      style={{
        position: 'absolute',
        inset: 0,
        pointerEvents: 'none',
        zIndex: 0,
      }}
    />
  );
};
