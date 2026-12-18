import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { ArrowRight, Pause, Play, RotateCcw, ZoomIn } from 'lucide-react';
import { OrbitalGlobe } from '../components/OrbitalGlobe';
import { AnimatedCounter } from '../components/AnimatedCounter';
import { TRAINING_HISTORY, VERIFIED_HEADLINE_METRICS } from '../data/projectData';

export interface SlideProps {
  onNext?: () => void;
  onOpenLightbox?: (src: string, title: string) => void;
}

/* ============================================================================
 * SCENE 01 — ORBITAL REVEAL
 * ========================================================================== */
export const Slide01Hero: React.FC<SlideProps> = ({ onNext }) => {
  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', overflow: 'hidden' }}>
      <OrbitalGlobe intensity="hero" />
      <div
        style={{
          position: 'absolute',
          inset: 0,
          background:
            'radial-gradient(circle at 22% 50%, rgba(3,7,18,0.88) 0%, rgba(3,7,18,0.48) 54%, rgba(3,7,18,0.14) 100%)',
          pointerEvents: 'none',
          zIndex: 1,
        }}
      />

      <div
        style={{
          position: 'relative',
          zIndex: 2,
          height: '100%',
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'center',
          padding: '0 clamp(28px, 6vw, 96px)',
          maxWidth: 780,
        }}
      >
        <motion.div
          initial={{ opacity: 0, y: 14 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
          className="font-mono"
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 9,
            padding: '6px 14px',
            borderRadius: 999,
            background: 'rgba(16, 185, 129, 0.12)',
            border: '1px solid rgba(16, 185, 129, 0.35)',
            width: 'fit-content',
            marginBottom: 22,
            fontSize: 11.5,
            letterSpacing: '0.14em',
            color: '#6ee7b7',
          }}
        >
          <span style={{ width: 7, height: 7, borderRadius: '50%', background: '#10b981', boxShadow: '0 0 10px #10b981' }} />
          SENTINEL-2 • EARTH OBSERVATION AI
        </motion.div>

        <motion.h1
          className="font-display"
          initial={{ opacity: 0, y: 24 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, delay: 0.1 }}
          style={{
            fontSize: 'clamp(52px, 7.2vw, 98px)',
            lineHeight: 0.96,
            fontWeight: 700,
            letterSpacing: '-0.03em',
            marginBottom: 16,
          }}
        >
          EuroSAT<span style={{ color: '#38bdf8' }}>-</span>
          <span
            style={{
              background: 'linear-gradient(120deg, #f8fafc 20%, #38bdf8 65%, #10b981 100%)',
              WebkitBackgroundClip: 'text',
              WebkitTextFillColor: 'transparent',
            }}
          >
            Sentinel
          </span>
        </motion.h1>

        <motion.p
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, delay: 0.22 }}
          style={{ fontSize: 'clamp(18px, 1.9vw, 24px)', color: '#cbd5e1', marginBottom: 34 }}
        >
          Explainable Deep Learning for Satellite Land-Use Monitoring.
        </motion.p>

        <motion.div
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, delay: 0.34 }}
          style={{ display: 'grid', gridTemplateColumns: 'repeat(4, minmax(110px, 1fr))', gap: 12, maxWidth: 620, marginBottom: 36 }}
        >
          {[
            { label: 'TOP-1', val: 96.22, suffix: '%', dec: 2, accent: '#10b981' },
            { label: 'TOP-3', val: 100.0, suffix: '%', dec: 0, accent: '#38bdf8' },
            { label: 'VS ML', val: 19.55, prefix: '+', suffix: '%', dec: 2, accent: '#f59e0b' },
            { label: 'TILE', val: 40.96, suffix: ' ha', dec: 2, accent: '#a855f7' },
          ].map((k) => (
            <div key={k.label} className="telemetry-panel" style={{ padding: '12px 14px', borderRadius: 12, borderTop: `2px solid ${k.accent}` }}>
              <div className="font-mono" style={{ fontSize: 10, color: '#94a3b8', letterSpacing: '0.1em' }}>{k.label}</div>
              <div className="font-display" style={{ fontSize: 25, fontWeight: 700, marginTop: 3 }}>
                <AnimatedCounter value={k.val} decimals={k.dec} prefix={k.prefix} suffix={k.suffix} />
              </div>
            </div>
          ))}
        </motion.div>

        <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} transition={{ delay: 0.48 }}>
          <button
            onClick={onNext}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 10,
              padding: '13px 26px',
              borderRadius: 12,
              background: 'linear-gradient(135deg, #0ea5e9 0%, #10b981 100%)',
              color: '#030712',
              fontWeight: 700,
              fontSize: 15,
              border: 'none',
              boxShadow: '0 10px 30px -6px rgba(16, 185, 129, 0.55)',
            }}
          >
            Start <ArrowRight size={18} />
          </button>
        </motion.div>
      </div>
    </div>
  );
};

/* ============================================================================
 * SCENE 02 — THE SPECTRAL ILLUSION
 * ========================================================================== */
const AMBIGUITY_GROUPS = [
  {
    id: 'water',
    label: 'Water',
    tiles: [
      { name: 'River', img: './assets/tiles/River.jpg' },
      { name: 'SeaLake', img: './assets/tiles/SeaLake.jpg' },
    ],
  },
  {
    id: 'urban',
    label: 'Built-Up',
    tiles: [
      { name: 'Highway', img: './assets/tiles/Highway.jpg' },
      { name: 'Industrial', img: './assets/tiles/Industrial.jpg' },
      { name: 'Residential', img: './assets/tiles/Residential.jpg' },
    ],
  },
  {
    id: 'veg',
    label: 'Vegetation',
    tiles: [
      { name: 'Forest', img: './assets/tiles/Forest.jpg' },
      { name: 'AnnualCrop', img: './assets/tiles/AnnualCrop.jpg' },
      { name: 'Pasture', img: './assets/tiles/Pasture.jpg' },
    ],
  },
];

export const Slide02Problem: React.FC<SlideProps> = () => {
  const [visionMode, setVisionMode] = useState<'spectral' | 'spatial'>('spatial');
  const [activeGroup, setActiveGroup] = useState(0);
  const group = AMBIGUITY_GROUPS[activeGroup];

  return (
    <div
      className="orbital-grid-bg"
      style={{
        minHeight: '100%',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'center',
        padding: '62px clamp(28px, 5vw, 76px) 84px',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: 24, flexWrap: 'wrap', gap: 14 }}>
        <div>
          <div className="font-mono" style={{ fontSize: 11.5, color: '#f59e0b', letterSpacing: '0.14em', marginBottom: 6 }}>
            02 / THE PROBLEM
          </div>
          <h2 className="font-display" style={{ fontSize: 'clamp(32px, 4.2vw, 54px)', fontWeight: 700, lineHeight: 1.04 }}>
            Color Lies. <span style={{ color: '#38bdf8' }}>Geometry</span> Speaks.
          </h2>
        </div>

        <div style={{ display: 'flex', gap: 10, alignItems: 'center', flexWrap: 'wrap' }}>
          <div className="telemetry-panel" style={{ display: 'inline-flex', padding: 4, borderRadius: 10, gap: 4 }}>
            {AMBIGUITY_GROUPS.map((g, idx) => (
              <button
                key={g.id}
                onClick={() => setActiveGroup(idx)}
                style={{
                  padding: '7px 14px',
                  borderRadius: 7,
                  border: 'none',
                  fontSize: 13,
                  fontWeight: 600,
                  background: idx === activeGroup ? 'rgba(56,189,248,0.22)' : 'transparent',
                  color: idx === activeGroup ? '#f8fafc' : '#94a3b8',
                }}
              >
                {g.label}
              </button>
            ))}
          </div>

          <div className="telemetry-panel" style={{ display: 'inline-flex', padding: 4, borderRadius: 10, gap: 4 }}>
            <button
              onClick={() => setVisionMode('spectral')}
              style={{
                padding: '7px 14px',
                borderRadius: 7,
                border: 'none',
                fontSize: 13,
                fontWeight: 600,
                background: visionMode === 'spectral' ? 'rgba(239, 68, 68, 0.24)' : 'transparent',
                color: visionMode === 'spectral' ? '#fca5a5' : '#94a3b8',
              }}
            >
              RGB Only
            </button>
            <button
              onClick={() => setVisionMode('spatial')}
              style={{
                padding: '7px 14px',
                borderRadius: 7,
                border: 'none',
                fontSize: 13,
                fontWeight: 600,
                background: visionMode === 'spatial' ? 'rgba(16, 185, 129, 0.24)' : 'transparent',
                color: visionMode === 'spatial' ? '#6ee7b7' : '#94a3b8',
              }}
            >
              CNN Vision
            </button>
          </div>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: `repeat(${group.tiles.length}, minmax(0, 1fr))`, gap: 22 }}>
        {group.tiles.map((tile, i) => (
          <motion.div
            key={`${group.id}-${tile.name}`}
            initial={{ opacity: 0, y: 18 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.4, delay: i * 0.08 }}
            className="telemetry-panel"
            style={{ borderRadius: 18, overflow: 'hidden' }}
          >
            <div style={{ position: 'relative', height: 290, overflow: 'hidden', background: '#020617' }}>
              <img
                src={tile.img}
                alt={tile.name}
                style={{
                  width: '100%',
                  height: '100%',
                  objectFit: 'cover',
                  filter: visionMode === 'spectral' ? 'blur(16px) saturate(1.25)' : 'contrast(1.08)',
                  transform: visionMode === 'spectral' ? 'scale(1.12)' : 'scale(1)',
                  transition: 'all 0.5s cubic-bezier(0.22, 1, 0.36, 1)',
                }}
              />
              {visionMode === 'spatial' && <div className="scanline-bar" />}
              {visionMode === 'spectral' && (
                <div
                  className="font-mono"
                  style={{
                    position: 'absolute',
                    inset: 0,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    background: 'rgba(15, 23, 42, 0.38)',
                    fontSize: 14,
                    color: '#fca5a5',
                    fontWeight: 700,
                  }}
                >
                  RGB OVERLAP
                </div>
              )}
            </div>

            <div style={{ padding: '14px 18px', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <span className="font-display" style={{ fontSize: 22, fontWeight: 700 }}>{tile.name}</span>
              <span className="font-mono" style={{ fontSize: 11.5, color: visionMode === 'spatial' ? '#10b981' : '#f87171' }}>
                {visionMode === 'spatial' ? '● SEPARABLE' : '● AMBIGUOUS'}
              </span>
            </div>
          </motion.div>
        ))}
      </div>
    </div>
  );
};

/* ============================================================================
 * SCENE 03 — SCIENTIFIC PROOF: CLASSICAL ML VS. DEEP LEARNING
 * ========================================================================== */
export const Slide03Proof: React.FC<SlideProps> = ({ onOpenLightbox }) => {
  return (
    <div
      className="orbital-grid-bg"
      style={{
        minHeight: '100%',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'center',
        padding: '62px clamp(28px, 5vw, 76px) 84px',
      }}
    >
      <div className="font-mono" style={{ fontSize: 11.5, color: '#10b981', letterSpacing: '0.14em', marginBottom: 6 }}>
        03 / EMPIRICAL PROOF (N = 450 TEST)
      </div>
      <h2 className="font-display" style={{ fontSize: 'clamp(32px, 4.2vw, 54px)', fontWeight: 700, marginBottom: 28 }}>
        Error Rate Cut by{' '}
        <span style={{ color: '#10b981' }}>
          <AnimatedCounter value={83.8} decimals={1} suffix="%" />
        </span>
      </h2>

      <div style={{ display: 'grid', gridTemplateColumns: '1.1fr 0.9fr', gap: 26, alignItems: 'stretch' }}>
        <div className="telemetry-panel" style={{ borderRadius: 18, padding: 28, display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
          <div>
            {/* Classical */}
            <div style={{ marginBottom: 30 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 10 }}>
                <span className="font-display" style={{ fontSize: 20, fontWeight: 700, color: '#94a3b8' }}>
                  Random Forest <span className="font-mono" style={{ fontSize: 12 }}>(60D)</span>
                </span>
                <span className="font-mono" style={{ fontSize: 28, fontWeight: 700, color: '#94a3b8' }}>
                  <AnimatedCounter value={VERIFIED_HEADLINE_METRICS.classicalTestTop1} suffix="%" />
                </span>
              </div>
              <div style={{ height: 22, borderRadius: 999, background: 'rgba(148,163,184,0.12)', overflow: 'hidden' }}>
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${VERIFIED_HEADLINE_METRICS.classicalTestTop1}%` }}
                  transition={{ duration: 0.95 }}
                  style={{ height: '100%', borderRadius: 999, background: 'linear-gradient(90deg, #475569, #94a3b8)' }}
                />
              </div>
            </div>

            {/* Deep Learning */}
            <div style={{ marginBottom: 24 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', marginBottom: 10 }}>
                <span className="font-display" style={{ fontSize: 22, fontWeight: 700, color: '#f8fafc' }}>
                  ResNet-18 CNN
                </span>
                <span className="font-mono" style={{ fontSize: 34, fontWeight: 700, color: '#10b981' }}>
                  <AnimatedCounter value={VERIFIED_HEADLINE_METRICS.dlTestTop1} suffix="%" />
                </span>
              </div>
              <div style={{ height: 26, borderRadius: 999, background: 'rgba(16,185,129,0.12)', overflow: 'hidden' }}>
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${VERIFIED_HEADLINE_METRICS.dlTestTop1}%` }}
                  transition={{ duration: 1.2, delay: 0.15 }}
                  style={{
                    height: '100%',
                    borderRadius: 999,
                    background: 'linear-gradient(90deg, #0ea5e9, #10b981)',
                    boxShadow: '0 0 24px rgba(16, 185, 129, 0.5)',
                  }}
                />
              </div>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 }}>
            {[
              { label: 'GAIN', value: '+19.55%', color: '#10b981' },
              { label: 'MACRO F1', value: '0.9622', color: '#38bdf8' },
              { label: 'TOP-3', value: '100%', color: '#f59e0b' },
            ].map((s) => (
              <div key={s.label} style={{ background: 'rgba(3,7,18,0.55)', borderRadius: 12, padding: '14px 10px', textAlign: 'center' }}>
                <div className="font-mono" style={{ fontSize: 10.5, color: '#94a3b8' }}>{s.label}</div>
                <div className="font-display" style={{ fontSize: 26, fontWeight: 700, color: s.color, marginTop: 4 }}>{s.value}</div>
              </div>
            ))}
          </div>
        </div>

        <div className="telemetry-panel" style={{ borderRadius: 18, padding: 16, display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
          <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 8 }}>
            <button
              onClick={() => onOpenLightbox?.('./assets/figures/per_class_f1_and_baseline.png', 'Classical ML vs. Deep Learning')}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                background: 'rgba(56,189,248,0.15)',
                border: '1px solid rgba(56,189,248,0.35)',
                color: '#7dd3fc',
                padding: '5px 10px',
                borderRadius: 8,
                fontSize: 11.5,
              }}
            >
              <ZoomIn size={13} /> Zoom
            </button>
          </div>
          <img
            src="./assets/figures/per_class_f1_and_baseline.png"
            alt="Classical ML vs Deep Learning"
            onClick={() => onOpenLightbox?.('./assets/figures/per_class_f1_and_baseline.png', 'Classical ML vs. Deep Learning')}
            style={{ width: '100%', borderRadius: 10, cursor: 'zoom-in', background: '#fff' }}
          />
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * SCENE 04 — ANIMATED SYSTEM & RESNET-18 XAI ARCHITECTURE
 * ========================================================================== */
const ARCH_STAGES = [
  { id: 'ingest', title: 'Upsample', tensor: '64² → 128²', accent: '#38bdf8', note: 'Preserves 4×4 Layer-4 grid + Dihedral D4 flips.' },
  { id: 'backbone', title: 'ResNet-18', tensor: '11.18M Params', accent: '#10b981', note: 'Residual skip connections extract 2D landforms.' },
  { id: 'gradcam', title: 'Layer-4 XAI', tensor: '512 × 4 × 4', accent: '#a855f7', note: 'Forward/backward hooks compute Grad-CAM & counterfactuals.' },
  { id: 'head', title: 'Softmax + TTA', tensor: '10 Classes', accent: '#f59e0b', note: '4× Rotation TTA + Shannon Entropy H(p).' },
];

export const Slide04Architecture: React.FC<SlideProps> = () => {
  const [selected, setSelected] = useState(2);
  const stage = ARCH_STAGES[selected];

  return (
    <div
      className="orbital-grid-bg"
      style={{
        minHeight: '100%',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'center',
        padding: '62px clamp(28px, 5vw, 76px) 84px',
      }}
    >
      <div className="font-mono" style={{ fontSize: 11.5, color: '#38bdf8', letterSpacing: '0.14em', marginBottom: 6 }}>
        04 / ARCHITECTURE
      </div>
      <h2 className="font-display" style={{ fontSize: 'clamp(30px, 4vw, 50px)', fontWeight: 700, marginBottom: 24 }}>
        <span style={{ color: '#38bdf8' }}>Classify.</span>{' '}
        <span style={{ color: '#a855f7' }}>Explain.</span>{' '}
        <span style={{ color: '#10b981' }}>Quantify.</span>
      </h2>

      <div className="telemetry-panel" style={{ borderRadius: 18, padding: '22px 24px', marginBottom: 18 }}>
        <svg viewBox="0 0 1120 245" style={{ width: '100%', height: 'auto', display: 'block' }}>
          <defs>
            <linearGradient id="flowGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#38bdf8" />
              <stop offset="50%" stopColor="#10b981" />
              <stop offset="100%" stopColor="#f59e0b" />
            </linearGradient>
            <linearGradient id="xaiGrad" x1="0%" y1="0%" x2="100%" y2="0%">
              <stop offset="0%" stopColor="#10b981" />
              <stop offset="100%" stopColor="#a855f7" />
            </linearGradient>
          </defs>

          <path d="M 190 95 L 285 95" stroke="url(#flowGrad)" strokeWidth="3.2" fill="none" strokeDasharray="8 6">
            <animate attributeName="stroke-dashoffset" from="28" to="0" dur="1.1s" repeatCount="indefinite" />
          </path>
          <path d="M 485 95 L 575 95" stroke="url(#flowGrad)" strokeWidth="3.2" fill="none" strokeDasharray="8 6">
            <animate attributeName="stroke-dashoffset" from="28" to="0" dur="1.1s" repeatCount="indefinite" />
          </path>
          <path d="M 795 95 L 885 95" stroke="url(#flowGrad)" strokeWidth="3.2" fill="none" strokeDasharray="8 6">
            <animate attributeName="stroke-dashoffset" from="28" to="0" dur="1.1s" repeatCount="indefinite" />
          </path>

          <path d="M 960 144 C 960 218, 685 222, 685 150" stroke="url(#xaiGrad)" strokeWidth="3" fill="none" strokeDasharray="6 6">
            <animate attributeName="stroke-dashoffset" from="0" to="24" dur="1.3s" repeatCount="indefinite" />
          </path>
          <text x="822" y="218" fill="#c084fc" fontSize="12" fontFamily="JetBrains Mono" textAnchor="middle">
            Grad-CAM ∂yᶜ / ∂Aᵏ
          </text>

          {[
            { idx: 0, x: 16, w: 174, title: 'Sentinel-2', sub: '64² → 128²', color: '#38bdf8' },
            { idx: 1, x: 285, w: 200, title: 'ResNet-18', sub: '11.18M Params', color: '#10b981' },
            { idx: 2, x: 575, w: 220, title: 'Layer 4 Hook', sub: '512 × 4 × 4', color: '#a855f7' },
            { idx: 3, x: 885, w: 218, title: 'Softmax + TTA', sub: '10 Classes + H(p)', color: '#f59e0b' },
          ].map((n) => (
            <g key={n.title} onClick={() => setSelected(n.idx)} style={{ cursor: 'pointer' }}>
              <rect
                x={n.x}
                y="42"
                width={n.w}
                height="106"
                rx="16"
                fill={selected === n.idx ? `${n.color}28` : 'rgba(15,23,42,0.88)'}
                stroke={selected === n.idx ? n.color : 'rgba(148,163,184,0.28)'}
                strokeWidth={selected === n.idx ? 2.6 : 1.2}
              />
              <text x={n.x + n.w / 2} y="92" fill="#f8fafc" fontSize="17" fontWeight="700" fontFamily="Space Grotesk" textAnchor="middle">
                {n.title}
              </text>
              <text x={n.x + n.w / 2} y="120" fill={n.color} fontSize="12" fontFamily="JetBrains Mono" textAnchor="middle">
                {n.sub}
              </text>
            </g>
          ))}
        </svg>
      </div>

      <motion.div
        key={stage.id}
        initial={{ opacity: 0, y: 6 }}
        animate={{ opacity: 1, y: 0 }}
        className="telemetry-panel"
        style={{
          padding: '16px 22px',
          borderRadius: 14,
          borderLeft: `4px solid ${stage.accent}`,
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          gap: 16,
          flexWrap: 'wrap',
        }}
      >
        <div style={{ fontSize: 16, color: '#f8fafc' }}>
          <strong style={{ color: stage.accent }}>{stage.title}:</strong> {stage.note}
        </div>
        <span className="font-mono" style={{ fontSize: 12, color: '#94a3b8' }}>
          {stage.tensor}
        </span>
      </motion.div>
    </div>
  );
};

/* ============================================================================
 * SCENE 05 — TWO-STAGE LEARNING DYNAMICS
 * ========================================================================== */
export const Slide05Training: React.FC<SlideProps> = () => {
  const [currentEpoch, setCurrentEpoch] = useState(8);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      setCurrentEpoch((prev) => {
        if (prev >= 8) {
          setPlaying(false);
          return 8;
        }
        return prev + 1;
      });
    }, 800);
    return () => clearInterval(timer);
  }, [playing]);

  const active = TRAINING_HISTORY[currentEpoch - 1];
  const visible = TRAINING_HISTORY.slice(0, currentEpoch);

  const chartW = 660;
  const chartH = 260;
  const padL = 48;
  const padR = 24;
  const padT = 22;
  const padB = 34;

  const xFor = (ep: number) => padL + ((ep - 1) / 7) * (chartW - padL - padR);
  const yForAcc = (acc: number) => chartH - padB - ((acc - 15) / 90) * (chartH - padT - padB);

  const valPoints = visible.map((d) => `${xFor(d.epoch)},${yForAcc(d.valAcc)}`).join(' ');
  const trainPoints = visible.map((d) => `${xFor(d.epoch)},${yForAcc(d.trainAcc)}`).join(' ');

  return (
    <div
      className="orbital-grid-bg"
      style={{
        minHeight: '100%',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'center',
        padding: '62px clamp(28px, 5vw, 76px) 84px',
      }}
    >
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: 22, flexWrap: 'wrap', gap: 14 }}>
        <div>
          <div className="font-mono" style={{ fontSize: 11.5, color: '#f59e0b', letterSpacing: '0.14em', marginBottom: 6 }}>
            05 / TWO-STAGE TRAINING
          </div>
          <h2 className="font-display" style={{ fontSize: 'clamp(30px, 4vw, 50px)', fontWeight: 700 }}>
            Freeze. <span style={{ color: '#10b981' }}>Unfreeze. Surge.</span>
          </h2>
        </div>

        <div className="telemetry-panel" style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '8px 14px', borderRadius: 12 }}>
          <button
            onClick={() => {
              if (currentEpoch >= 8) setCurrentEpoch(1);
              setPlaying((p) => !p);
            }}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              padding: '7px 14px',
              borderRadius: 8,
              background: '#10b981',
              color: '#030712',
              fontWeight: 700,
              fontSize: 13,
              border: 'none',
            }}
          >
            {playing ? <Pause size={14} /> : <Play size={14} />}
            {playing ? 'Pause' : 'Play'}
          </button>
          <button
            onClick={() => {
              setPlaying(false);
              setCurrentEpoch(1);
            }}
            style={{ padding: '7px 10px', borderRadius: 8, background: 'rgba(148,163,184,0.14)', color: '#cbd5e1', border: 'none' }}
          >
            <RotateCcw size={14} />
          </button>
          <input
            type="range"
            min={1}
            max={8}
            value={currentEpoch}
            onChange={(e) => {
              setPlaying(false);
              setCurrentEpoch(Number(e.target.value));
            }}
            className="orbital-slider"
            style={{ width: 140 }}
          />
          <span className="font-mono" style={{ fontSize: 12, color: '#38bdf8' }}>
            E0{currentEpoch}/08
          </span>
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1.4fr 0.6fr', gap: 22, alignItems: 'stretch' }}>
        <div className="telemetry-panel" style={{ borderRadius: 18, padding: '18px 22px' }}>
          <svg viewBox={`0 0 ${chartW} ${chartH}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
            <rect x={xFor(1)} y={padT} width={xFor(2.5) - xFor(1)} height={chartH - padT - padB} fill="rgba(245,158,11,0.08)" />
            <line x1={xFor(2.5)} y1={padT} x2={xFor(2.5)} y2={chartH - padB} stroke="#f59e0b" strokeDasharray="5 5" strokeWidth="1.5" />
            <text x={xFor(1.75)} y={padT + 15} fill="#fbbf24" fontSize="10.5" fontFamily="JetBrains Mono" textAnchor="middle">
              FROZEN
            </text>
            <text x={xFor(5.2)} y={padT + 15} fill="#6ee7b7" fontSize="10.5" fontFamily="JetBrains Mono" textAnchor="middle">
              UNFROZEN FINE-TUNE
            </text>

            {[25, 50, 75, 95].map((tick) => (
              <g key={tick}>
                <line x1={padL} y1={yForAcc(tick)} x2={chartW - padR} y2={yForAcc(tick)} stroke="rgba(148,163,184,0.12)" />
                <text x={padL - 8} y={yForAcc(tick) + 4} fill="#64748b" fontSize="10" fontFamily="JetBrains Mono" textAnchor="end">
                  {tick}%
                </text>
              </g>
            ))}

            {TRAINING_HISTORY.map((d) => (
              <text
                key={d.epoch}
                x={xFor(d.epoch)}
                y={chartH - 10}
                fill={d.epoch === currentEpoch ? '#38bdf8' : '#64748b'}
                fontSize="11"
                fontFamily="JetBrains Mono"
                fontWeight={d.epoch === currentEpoch ? '700' : '400'}
                textAnchor="middle"
              >
                E{d.epoch}
              </text>
            ))}

            {visible.length > 1 && (
              <>
                <polyline fill="none" stroke="#38bdf8" strokeWidth="2.4" strokeDasharray="6 4" points={trainPoints} />
                <polyline fill="none" stroke="#10b981" strokeWidth="3.6" points={valPoints} />
              </>
            )}

            {visible.map((d) => (
              <g key={d.epoch}>
                <circle cx={xFor(d.epoch)} cy={yForAcc(d.trainAcc)} r={4} fill="#38bdf8" />
                <circle
                  cx={xFor(d.epoch)}
                  cy={yForAcc(d.valAcc)}
                  r={d.epoch === 6 ? 7 : 5}
                  fill={d.epoch === 6 ? '#f59e0b' : '#10b981'}
                  stroke="#030712"
                  strokeWidth="2"
                />
              </g>
            ))}
          </svg>
        </div>

        <div className="telemetry-panel" style={{ borderRadius: 18, padding: 22, display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
          <div
            className="font-mono"
            style={{
              padding: '5px 10px',
              borderRadius: 6,
              fontSize: 11,
              width: 'fit-content',
              background: active.stage === 'head_warmup' ? 'rgba(245,158,11,0.18)' : 'rgba(16,185,129,0.18)',
              color: active.stage === 'head_warmup' ? '#fbbf24' : '#6ee7b7',
            }}
          >
            {active.stage === 'head_warmup' ? 'STAGE 1 • FROZEN' : 'STAGE 2 • FINE-TUNE'}
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
            <div style={{ background: 'rgba(3,7,18,0.55)', padding: 14, borderRadius: 10 }}>
              <div className="font-mono" style={{ fontSize: 10, color: '#94a3b8' }}>VAL ACC</div>
              <div className="font-display" style={{ fontSize: 28, fontWeight: 700, color: '#10b981' }}>{active.valAcc.toFixed(2)}%</div>
            </div>
            <div style={{ background: 'rgba(3,7,18,0.55)', padding: 14, borderRadius: 10 }}>
              <div className="font-mono" style={{ fontSize: 10, color: '#94a3b8' }}>TRAIN ACC</div>
              <div className="font-display" style={{ fontSize: 28, fontWeight: 700, color: '#38bdf8' }}>{active.trainAcc.toFixed(2)}%</div>
            </div>
            <div style={{ background: 'rgba(3,7,18,0.55)', padding: 14, borderRadius: 10 }}>
              <div className="font-mono" style={{ fontSize: 10, color: '#94a3b8' }}>VAL LOSS</div>
              <div className="font-mono" style={{ fontSize: 20, fontWeight: 700 }}>{active.valLoss.toFixed(4)}</div>
            </div>
            <div style={{ background: 'rgba(3,7,18,0.55)', padding: 14, borderRadius: 10 }}>
              <div className="font-mono" style={{ fontSize: 10, color: '#94a3b8' }}>LR</div>
              <div className="font-mono" style={{ fontSize: 16, fontWeight: 700, color: '#fbbf24' }}>{active.lr.toExponential(1)}</div>
            </div>
          </div>

          <div className="font-mono" style={{ fontSize: 12, color: active.epoch === 6 ? '#fbbf24' : '#94a3b8' }}>
            {active.epoch === 6 ? '★ BEST CHECKPOINT (95.56%)' : 'AdamW • CosineLR • ε = 0.05'}
          </div>
        </div>
      </div>
    </div>
  );
};
