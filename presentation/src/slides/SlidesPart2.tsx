import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { ArrowRight, ExternalLink, GitBranch, Rocket, ShieldCheck, ZoomIn } from 'lucide-react';
import { OrbitalGlobe } from '../components/OrbitalGlobe';
import { PER_CLASS_METRICS } from '../data/projectData';
import type { SlideProps } from './SlidesPart1';

/* ============================================================================
 * SCENE 06 — EXPLAINABLE AI & UNCERTAINTY
 * ========================================================================== */
const XAI_VIEWS = [
  { id: 'tripanel', label: 'Spectral + Entropy', img: './assets/figures/patch_xai_spectral_diagnostics.png' },
  { id: 'gallery', label: '6-Class Grad-CAM', img: './assets/figures/gradcam_explainability_gallery.png' },
  { id: 'single', label: 'River Patch', img: './assets/figures/single_inference_gradcam.png' },
];

export const Slide06Explainability: React.FC<SlideProps> = ({ onOpenLightbox }) => {
  const [viewIdx, setViewIdx] = useState(0);
  const view = XAI_VIEWS[viewIdx];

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
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: 18, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <div className="font-mono" style={{ fontSize: 11.5, color: '#a855f7', letterSpacing: '0.14em', marginBottom: 6 }}>
            06 / EXPLAINABLE AI
          </div>
          <h2 className="font-display" style={{ fontSize: 'clamp(30px, 4vw, 50px)', fontWeight: 700 }}>
            Visual Proof on <span style={{ color: '#c084fc' }}>Every Tile</span>.
          </h2>
        </div>

        <div style={{ display: 'flex', gap: 8 }}>
          {XAI_VIEWS.map((v, i) => (
            <button
              key={v.id}
              onClick={() => setViewIdx(i)}
              className={i === viewIdx ? 'telemetry-panel telemetry-panel-active' : 'telemetry-panel'}
              style={{ padding: '8px 14px', borderRadius: 10, fontSize: 13, fontWeight: 600, color: i === viewIdx ? '#f8fafc' : '#94a3b8' }}
            >
              {v.label}
            </button>
          ))}
        </div>
      </div>

      <motion.div
        key={view.id}
        initial={{ opacity: 0, scale: 0.985 }}
        animate={{ opacity: 1, scale: 1 }}
        className="telemetry-panel"
        style={{ borderRadius: 18, padding: 14, marginBottom: 16 }}
      >
        <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 8 }}>
          <button
            onClick={() => onOpenLightbox?.(view.img, view.label)}
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              background: 'rgba(168,85,247,0.18)',
              border: '1px solid rgba(168,85,247,0.4)',
              color: '#e9d5ff',
              padding: '4px 10px',
              borderRadius: 8,
              fontSize: 11.5,
            }}
          >
            <ZoomIn size={13} /> Zoom
          </button>
        </div>
        <div style={{ background: '#fff', borderRadius: 12, padding: 6 }}>
          <img
            src={view.img}
            alt={view.label}
            onClick={() => onOpenLightbox?.(view.img, view.label)}
            style={{ width: '100%', maxHeight: 340, objectFit: 'contain', display: 'block', cursor: 'zoom-in' }}
          />
        </div>
      </motion.div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: 12 }}>
        {[
          { k: 'GRAD-CAM', v: 'Counterfactuals', c: '#c084fc' },
          { k: 'DIHEDRAL TTA', v: '0° / 90° / 180° / 270°', c: '#38bdf8' },
          { k: 'UNCERTAINTY', v: 'Shannon H(p)', c: '#10b981' },
          { k: 'SPECTRAL', v: 'NGRDI • ExG', c: '#f59e0b' },
        ].map((item) => (
          <div key={item.k} className="telemetry-panel" style={{ borderRadius: 12, padding: '12px 14px', borderLeft: `3px solid ${item.c}` }}>
            <div className="font-mono" style={{ fontSize: 10, color: item.c }}>{item.k}</div>
            <div className="font-display" style={{ fontSize: 15, fontWeight: 700, marginTop: 3 }}>{item.v}</div>
          </div>
        ))}
      </div>
    </div>
  );
};

/* ============================================================================
 * SCENE 07 — BI-TEMPORAL CHANGE DETECTION (t1 -> t2)
 * ========================================================================== */
const BITEMPORAL_PRESETS = [
  {
    id: 'deforestation',
    title: 'Deforestation',
    badge: 'CRITICAL ALERT',
    badgeColor: '#ef4444',
    t1Name: 'Forest',
    t2Name: 'AnnualCrop',
    t1Img: './assets/tiles/Forest.jpg',
    t2Img: './assets/tiles/AnnualCrop.jpg',
    carbonDelta: '-5,447.7 t C',
    imperviousDelta: '+1.23 ha',
  },
  {
    id: 'sprawl',
    title: 'Urban Sprawl',
    badge: 'SOIL SEALING',
    badgeColor: '#f59e0b',
    t1Name: 'Pasture',
    t2Name: 'Residential',
    t1Img: './assets/tiles/Pasture.jpg',
    t2Img: './assets/tiles/Residential.jpg',
    carbonDelta: '-614.4 t C',
    imperviousDelta: '+26.62 ha',
  },
];

export const Slide07BiTemporal: React.FC<SlideProps> = ({ onOpenLightbox }) => {
  const [idx, setIdx] = useState(0);
  const sc = BITEMPORAL_PRESETS[idx];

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
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: 22, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <div className="font-mono" style={{ fontSize: 11.5, color: '#ef4444', letterSpacing: '0.14em', marginBottom: 6 }}>
            07 / BI-TEMPORAL CHANGE (t₁ → t₂)
          </div>
          <h2 className="font-display" style={{ fontSize: 'clamp(30px, 4vw, 50px)', fontWeight: 700 }}>
            Automated <span style={{ color: '#ef4444' }}>Change Alerts</span>.
          </h2>
        </div>

        <div style={{ display: 'flex', gap: 8 }}>
          {BITEMPORAL_PRESETS.map((p, i) => (
            <button
              key={p.id}
              onClick={() => setIdx(i)}
              className={i === idx ? 'telemetry-panel telemetry-panel-active' : 'telemetry-panel'}
              style={{ padding: '8px 16px', borderRadius: 10, fontSize: 13, fontWeight: 600, color: i === idx ? '#f8fafc' : '#94a3b8' }}
            >
              {p.title}
            </button>
          ))}
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.15fr', gap: 22, alignItems: 'stretch' }}>
        <motion.div
          key={sc.id}
          initial={{ opacity: 0, x: -14 }}
          animate={{ opacity: 1, x: 0 }}
          className="telemetry-panel"
          style={{ borderRadius: 18, padding: 22, display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}
        >
          <span
            className="font-mono"
            style={{
              padding: '5px 12px',
              borderRadius: 999,
              fontSize: 11,
              fontWeight: 700,
              width: 'fit-content',
              background: `${sc.badgeColor}24`,
              border: `1px solid ${sc.badgeColor}66`,
              color: sc.badgeColor,
              marginBottom: 14,
            }}
          >
            ● {sc.badge}
          </span>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr auto 1fr', gap: 14, alignItems: 'center', marginBottom: 18 }}>
            <div style={{ textAlign: 'center' }}>
              <img src={sc.t1Img} alt={sc.t1Name} style={{ width: '100%', height: 170, objectFit: 'cover', borderRadius: 12, display: 'block' }} />
              <div className="font-display" style={{ fontSize: 18, fontWeight: 700, color: '#10b981', marginTop: 8 }}>{sc.t1Name} (t₁)</div>
            </div>

            <ArrowRight size={28} color={sc.badgeColor} />

            <div style={{ textAlign: 'center' }}>
              <div style={{ position: 'relative', borderRadius: 12, overflow: 'hidden', border: `2px solid ${sc.badgeColor}` }}>
                <img src={sc.t2Img} alt={sc.t2Name} style={{ width: '100%', height: 170, objectFit: 'cover', display: 'block' }} />
                <div className="scanline-bar" />
              </div>
              <div className="font-display" style={{ fontSize: 18, fontWeight: 700, color: sc.badgeColor, marginTop: 8 }}>{sc.t2Name} (t₂)</div>
            </div>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12 }}>
            <div style={{ background: 'rgba(3,7,18,0.6)', padding: 14, borderRadius: 10, textAlign: 'center' }}>
              <div className="font-mono" style={{ fontSize: 10, color: '#94a3b8' }}>CARBON DELTA</div>
              <div className="font-display" style={{ fontSize: 24, fontWeight: 700, color: '#ef4444' }}>{sc.carbonDelta}</div>
            </div>
            <div style={{ background: 'rgba(3,7,18,0.6)', padding: 14, borderRadius: 10, textAlign: 'center' }}>
              <div className="font-mono" style={{ fontSize: 10, color: '#94a3b8' }}>SEALED AREA</div>
              <div className="font-display" style={{ fontSize: 24, fontWeight: 700, color: '#f59e0b' }}>{sc.imperviousDelta}</div>
            </div>
          </div>
        </motion.div>

        <div className="telemetry-panel" style={{ borderRadius: 18, padding: 16, display: 'flex', flexDirection: 'column', justifyContent: 'center' }}>
          <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 8 }}>
            <button
              onClick={() => onOpenLightbox?.('./assets/figures/bitemporal_change_detection_showcase.png', 'Bi-Temporal Change Map & ΔP')}
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 6,
                background: 'rgba(56,189,248,0.15)',
                border: '1px solid rgba(56,189,248,0.35)',
                color: '#7dd3fc',
                padding: '4px 10px',
                borderRadius: 8,
                fontSize: 11.5,
              }}
            >
              <ZoomIn size={13} /> Zoom
            </button>
          </div>
          <div style={{ background: '#fff', borderRadius: 12, padding: 6 }}>
            <img
              src="./assets/figures/bitemporal_change_detection_showcase.png"
              alt="Bi-Temporal Change Detection"
              onClick={() => onOpenLightbox?.('./assets/figures/bitemporal_change_detection_showcase.png', 'Bi-Temporal Change Map & ΔP')}
              style={{ width: '100%', maxHeight: 330, objectFit: 'contain', display: 'block', cursor: 'zoom-in' }}
            />
          </div>
        </div>
      </div>
    </div>
  );
};

/* ============================================================================
 * SCENE 08 — REGIONAL MOSAIC CARTOGRAPHY & LIVE PLATFORM
 * ========================================================================== */
export const Slide08RegionalLive: React.FC<SlideProps> = ({ onOpenLightbox }) => {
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
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: 18, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <div className="font-mono" style={{ fontSize: 11.5, color: '#10b981', letterSpacing: '0.14em', marginBottom: 6 }}>
            08 / REGIONAL CARTOGRAPHY (368.64 HA)
          </div>
          <h2 className="font-display" style={{ fontSize: 'clamp(30px, 4vw, 50px)', fontWeight: 700 }}>
            Multi-Tile <span style={{ color: '#10b981' }}>Semantic Maps</span>.
          </h2>
        </div>

        <a
          href="http://127.0.0.1:7860"
          target="_blank"
          rel="noreferrer"
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 8,
            padding: '10px 18px',
            borderRadius: 10,
            background: 'linear-gradient(135deg, #10b981 0%, #0ea5e9 100%)',
            color: '#030712',
            fontWeight: 700,
            fontSize: 13.5,
            textDecoration: 'none',
          }}
        >
          Open Live App <ExternalLink size={15} />
        </a>
      </div>

      <div className="telemetry-panel" style={{ borderRadius: 18, padding: 14, marginBottom: 16 }}>
        <div style={{ position: 'relative', background: '#fff', borderRadius: 12, padding: 6, overflow: 'hidden' }}>
          <img
            src="./assets/figures/regional_mosaic_cartography_showcase.png"
            alt="Regional Mosaic Cartography"
            onClick={() => onOpenLightbox?.('./assets/figures/regional_mosaic_cartography_showcase.png', 'Regional Semantic Land-Use Map')}
            style={{ width: '100%', maxHeight: 320, objectFit: 'contain', display: 'block', cursor: 'zoom-in' }}
          />
          <div className="scanline-bar" />
        </div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, 1fr)', gap: 10 }}>
        {['01 • Patch XAI', '02 • Bi-Temporal', '03 • Mosaic Map', '04 • Failure Lab', '05 • Demo Mode'].map((label) => (
          <div
            key={label}
            className="telemetry-panel font-mono"
            style={{ padding: '10px 12px', borderRadius: 10, borderTop: '2px solid #38bdf8', fontSize: 12, textAlign: 'center', color: '#e2e8f0' }}
          >
            {label}
          </div>
        ))}
      </div>
    </div>
  );
};

/* ============================================================================
 * SCENE 09 — PER-CLASS MASTERY & FAILURE TRANSPARENCY
 * ========================================================================== */
export const Slide09Evaluation: React.FC<SlideProps> = ({ onOpenLightbox }) => {
  const [tab, setTab] = useState<'f1' | 'cm' | 'failures'>('f1');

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
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', marginBottom: 20, flexWrap: 'wrap', gap: 12 }}>
        <div>
          <div className="font-mono" style={{ fontSize: 11.5, color: '#38bdf8', letterSpacing: '0.14em', marginBottom: 6 }}>
            09 / EVALUATION & QA
          </div>
          <h2 className="font-display" style={{ fontSize: 'clamp(30px, 4vw, 50px)', fontWeight: 700 }}>
            <span style={{ color: '#10b981' }}>433 / 450</span> Correct. <span style={{ color: '#38bdf8' }}>19/19</span> Tests.
          </h2>
        </div>

        <div className="telemetry-panel" style={{ display: 'inline-flex', padding: 4, borderRadius: 10, gap: 4 }}>
          {[
            { id: 'f1', label: 'F1-Scores' },
            { id: 'cm', label: 'Confusion Matrix' },
            { id: 'failures', label: 'Error Cases' },
          ].map((b) => (
            <button
              key={b.id}
              onClick={() => setTab(b.id as 'f1' | 'cm' | 'failures')}
              style={{
                padding: '7px 14px',
                borderRadius: 8,
                border: 'none',
                fontSize: 13,
                fontWeight: 600,
                background: tab === b.id ? 'rgba(56,189,248,0.22)' : 'transparent',
                color: tab === b.id ? '#f8fafc' : '#94a3b8',
              }}
            >
              {b.label}
            </button>
          ))}
        </div>
      </div>

      {tab === 'f1' && (
        <div className="telemetry-panel" style={{ borderRadius: 18, padding: '22px 26px' }}>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: '14px 32px' }}>
            {PER_CLASS_METRICS.map((c, i) => (
              <div key={c.name} style={{ display: 'grid', gridTemplateColumns: '165px 1fr 62px', gap: 12, alignItems: 'center' }}>
                <span className="font-mono" style={{ fontSize: 13, color: '#e2e8f0' }}>{c.name}</span>
                <div style={{ height: 13, borderRadius: 999, background: 'rgba(148,163,184,0.12)', overflow: 'hidden' }}>
                  <motion.div
                    initial={{ width: 0 }}
                    animate={{ width: `${c.f1 * 100}%` }}
                    transition={{ duration: 0.65, delay: i * 0.04 }}
                    style={{ height: '100%', borderRadius: 999, background: c.color }}
                  />
                </div>
                <span className="font-mono" style={{ fontSize: 13, fontWeight: 700, color: c.color, textAlign: 'right' }}>
                  {(c.f1 * 100).toFixed(1)}%
                </span>
              </div>
            ))}
          </div>
          <div
            style={{
              marginTop: 22,
              paddingTop: 16,
              borderTop: '1px solid rgba(148,163,184,0.14)',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 12,
            }}
          >
            <span className="font-mono" style={{ fontSize: 12.5, color: '#6ee7b7', display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              <ShieldCheck size={17} /> 100.00% Top-3 Accuracy • 0 Data Leakage • 19 / 19 Pytest Passing
            </span>
            <span className="font-mono" style={{ fontSize: 12, color: '#94a3b8' }}>
              17 Errors = Mixed Boundary Tiles
            </span>
          </div>
        </div>
      )}

      {tab === 'cm' && (
        <div className="telemetry-panel" style={{ borderRadius: 18, padding: 16, textAlign: 'center' }}>
          <div style={{ background: '#fff', borderRadius: 12, padding: 8, display: 'inline-block' }}>
            <img
              src="./assets/figures/confusion_matrix.png"
              alt="Confusion Matrix"
              onClick={() => onOpenLightbox?.('./assets/figures/confusion_matrix.png', 'Confusion Matrix')}
              style={{ maxHeight: 400, maxWidth: '100%', objectFit: 'contain', cursor: 'zoom-in', display: 'block' }}
            />
          </div>
        </div>
      )}

      {tab === 'failures' && (
        <div className="telemetry-panel" style={{ borderRadius: 18, padding: 16, textAlign: 'center' }}>
          <div style={{ background: '#fff', borderRadius: 12, padding: 8, display: 'inline-block' }}>
            <img
              src="./assets/figures/sample_predictions_correct_vs_failure.png"
              alt="Error Cases"
              onClick={() => onOpenLightbox?.('./assets/figures/sample_predictions_correct_vs_failure.png', 'Correct vs. Failure Cases')}
              style={{ maxHeight: 400, maxWidth: '100%', objectFit: 'contain', cursor: 'zoom-in', display: 'block' }}
            />
          </div>
        </div>
      )}
    </div>
  );
};

/* ============================================================================
 * SCENE 10 — THE HORIZON
 * ========================================================================== */
const ROADMAP = [
  { code: '01', title: '13-Band NIR / SWIR Fusion', tag: 'PHASE 2' },
  { code: '02', title: 'Swin Transformer & ConvNeXt', tag: 'PHASE 2' },
  { code: '03', title: 'Pixel-Level Segmentation', tag: 'PHASE 3' },
  { code: '04', title: 'Copernicus STAC + ONNX INT8', tag: 'PHASE 3' },
];

export const Slide10Horizon: React.FC<SlideProps> = () => {
  return (
    <div style={{ position: 'relative', width: '100%', height: '100%', overflow: 'hidden' }}>
      <OrbitalGlobe intensity="subtle" />
      <div
        style={{
          position: 'absolute',
          inset: 0,
          background:
            'radial-gradient(circle at 28% 50%, rgba(3,7,18,0.92) 0%, rgba(3,7,18,0.65) 55%, rgba(3,7,18,0.32) 100%)',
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
          padding: '62px clamp(28px, 6vw, 92px) 84px',
          maxWidth: 860,
        }}
      >
        <div className="font-mono" style={{ fontSize: 11.5, color: '#10b981', letterSpacing: '0.14em', marginBottom: 10 }}>
          10 / NEXT HORIZON
        </div>
        <h2 className="font-display" style={{ fontSize: 'clamp(36px, 4.8vw, 66px)', fontWeight: 700, lineHeight: 1.02, marginBottom: 28 }}>
          Engineered for <span style={{ color: '#38bdf8' }}>Planet Scale</span>.
        </h2>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, 1fr)', gap: 14, marginBottom: 32 }}>
          {ROADMAP.map((item) => (
            <div key={item.code} className="telemetry-panel" style={{ padding: '16px 18px', borderRadius: 14 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                <span className="font-mono" style={{ fontSize: 11, color: '#38bdf8' }}>{item.code} • {item.tag}</span>
                <Rocket size={14} color="#10b981" />
              </div>
              <div className="font-display" style={{ fontSize: 18, fontWeight: 700 }}>{item.title}</div>
            </div>
          ))}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 14, flexWrap: 'wrap' }}>
          <a
            href="https://github.com/mayarmajed2/EuroSAT-Sentinel"
            target="_blank"
            rel="noreferrer"
            className="telemetry-panel"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 9,
              padding: '12px 20px',
              borderRadius: 12,
              color: '#f8fafc',
              textDecoration: 'none',
              fontSize: 14,
              fontWeight: 600,
              borderColor: 'rgba(56,189,248,0.45)',
            }}
          >
            <GitBranch size={16} color="#38bdf8" />
            GitHub Repository
          </a>
          <a
            href="http://127.0.0.1:7860"
            target="_blank"
            rel="noreferrer"
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 9,
              padding: '12px 22px',
              borderRadius: 12,
              background: 'linear-gradient(135deg, #10b981 0%, #0ea5e9 100%)',
              color: '#030712',
              textDecoration: 'none',
              fontSize: 14,
              fontWeight: 700,
            }}
          >
            Launch Live Demo <ExternalLink size={16} />
          </a>
        </div>
      </div>
    </div>
  );
};
