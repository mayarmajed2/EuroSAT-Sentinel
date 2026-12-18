import React, { useCallback, useEffect, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  ChevronLeft,
  ChevronRight,
  FileText,
  LayoutGrid,
  Maximize2,
  Minimize2,
  Satellite,
  X,
} from 'lucide-react';
import { SLIDES } from './data/projectData';
import {
  Slide01Hero,
  Slide02Problem,
  Slide03Proof,
  Slide04Architecture,
  Slide05Training,
} from './slides/SlidesPart1';
import {
  Slide06Explainability,
  Slide07BiTemporal,
  Slide08RegionalLive,
  Slide09Evaluation,
  Slide10Horizon,
} from './slides/SlidesPart2';

export const App: React.FC = () => {
  const [slideIdx, setSlideIdx] = useState(0);
  const [direction, setDirection] = useState(1);
  const [showNotes, setShowNotes] = useState(false);
  const [showGrid, setShowGrid] = useState(false);
  const [isFullscreen, setIsFullscreen] = useState(false);
  const [lightbox, setLightbox] = useState<{ src: string; title: string } | null>(null);

  const total = SLIDES.length;
  const currentMeta = SLIDES[slideIdx];

  const goTo = useCallback(
    (nextIndex: number) => {
      const clamped = Math.max(0, Math.min(total - 1, nextIndex));
      if (clamped === slideIdx) return;
      setDirection(clamped > slideIdx ? 1 : -1);
      setSlideIdx(clamped);
    },
    [slideIdx, total]
  );

  const goNext = useCallback(() => goTo(slideIdx + 1), [goTo, slideIdx]);
  const goPrev = useCallback(() => goTo(slideIdx - 1), [goTo, slideIdx]);

  const toggleFullscreen = useCallback(() => {
    if (!document.fullscreenElement) {
      document.documentElement.requestFullscreen?.().catch(() => {});
    } else {
      document.exitFullscreen?.().catch(() => {});
    }
  }, []);

  useEffect(() => {
    const onFsChange = () => setIsFullscreen(Boolean(document.fullscreenElement));
    document.addEventListener('fullscreenchange', onFsChange);
    return () => document.removeEventListener('fullscreenchange', onFsChange);
  }, []);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.target instanceof HTMLInputElement || e.target instanceof HTMLTextAreaElement) return;

      if (e.key === 'Escape') {
        setLightbox(null);
        setShowGrid(false);
        return;
      }
      if (lightbox) return;

      if (e.key === 'ArrowRight' || e.key === ' ' || e.key === 'PageDown') {
        e.preventDefault();
        goNext();
      } else if (e.key === 'ArrowLeft' || e.key === 'PageUp') {
        e.preventDefault();
        goPrev();
      } else if (e.key === 'Home') {
        e.preventDefault();
        goTo(0);
      } else if (e.key === 'End') {
        e.preventDefault();
        goTo(total - 1);
      } else if (e.key.toLowerCase() === 'f') {
        toggleFullscreen();
      } else if (e.key.toLowerCase() === 'n') {
        setShowNotes((v) => !v);
      } else if (e.key.toLowerCase() === 'g') {
        setShowGrid((v) => !v);
      } else if (e.key >= '1' && e.key <= '9') {
        goTo(Number(e.key) - 1);
      } else if (e.key === '0') {
        goTo(9);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [goNext, goPrev, goTo, lightbox, toggleFullscreen, total]);

  const openLightbox = useCallback((src: string, title: string) => {
    setLightbox({ src, title });
  }, []);

  const renderSlide = () => {
    const props = { onNext: goNext, onOpenLightbox: openLightbox };
    switch (slideIdx) {
      case 0:
        return <Slide01Hero {...props} />;
      case 1:
        return <Slide02Problem {...props} />;
      case 2:
        return <Slide03Proof {...props} />;
      case 3:
        return <Slide04Architecture {...props} />;
      case 4:
        return <Slide05Training {...props} />;
      case 5:
        return <Slide06Explainability {...props} />;
      case 6:
        return <Slide07BiTemporal {...props} />;
      case 7:
        return <Slide08RegionalLive {...props} />;
      case 8:
        return <Slide09Evaluation {...props} />;
      case 9:
        return <Slide10Horizon {...props} />;
      default:
        return <Slide01Hero {...props} />;
    }
  };

  return (
    <div style={{ position: 'relative', width: '100vw', height: '100vh', overflow: 'hidden', background: '#030712' }}>
      {/* Top Minimal Brand Telemetry Bar */}
      <header
        style={{
          position: 'fixed',
          top: 0,
          left: 0,
          right: 0,
          height: 50,
          zIndex: 30,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          padding: '0 24px',
          pointerEvents: 'none',
        }}
      >
        <div
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 8,
            pointerEvents: 'auto',
            cursor: 'pointer',
          }}
          onClick={() => goTo(0)}
        >
          <Satellite size={16} color="#10b981" />
          <span className="font-mono" style={{ fontSize: 12, fontWeight: 700, letterSpacing: '0.08em', color: '#e2e8f0' }}>
            EUROSAT-SENTINEL
          </span>
        </div>

        <div className="font-mono" style={{ fontSize: 11.5, color: '#64748b', letterSpacing: '0.08em' }}>
          {currentMeta.code}
        </div>
      </header>

      {/* Main Animated Slide Viewport */}
      <main style={{ width: '100%', height: '100%', position: 'relative', overflow: 'hidden' }}>
        <AnimatePresence mode="wait" custom={direction}>
          <motion.div
            key={slideIdx}
            custom={direction}
            initial={{ opacity: 0, x: direction * 48, scale: 0.985 }}
            animate={{ opacity: 1, x: 0, scale: 1 }}
            exit={{ opacity: 0, x: direction * -48, scale: 0.985 }}
            transition={{ duration: 0.42, ease: [0.22, 1, 0.36, 1] }}
            style={{ width: '100%', height: '100%', overflowY: 'auto', overflowX: 'hidden' }}
          >
            {renderSlide()}
          </motion.div>
        </AnimatePresence>
      </main>

      {/* Bottom Floating Keynote Navigation Dock */}
      <footer
        style={{
          position: 'fixed',
          bottom: 16,
          left: '50%',
          transform: 'translateX(-50%)',
          zIndex: 40,
          display: 'flex',
          alignItems: 'center',
          gap: 12,
          padding: '8px 16px',
          borderRadius: 999,
        }}
        className="telemetry-panel"
      >
        <button
          onClick={goPrev}
          disabled={slideIdx === 0}
          style={{
            background: 'transparent',
            border: 'none',
            color: slideIdx === 0 ? '#334155' : '#e2e8f0',
            display: 'flex',
            alignItems: 'center',
            padding: 4,
          }}
          title="Previous Slide (←)"
        >
          <ChevronLeft size={18} />
        </button>

        {/* Interactive Progress Dots */}
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          {SLIDES.map((s, idx) => (
            <button
              key={s.id}
              onClick={() => goTo(idx)}
              title={`${idx + 1}. ${s.title}`}
              style={{
                width: idx === slideIdx ? 28 : 8,
                height: 8,
                borderRadius: 999,
                border: 'none',
                background: idx === slideIdx ? '#10b981' : idx < slideIdx ? 'rgba(56,189,248,0.55)' : 'rgba(148,163,184,0.25)',
                transition: 'all 0.25s cubic-bezier(0.22, 1, 0.36, 1)',
              }}
            />
          ))}
        </div>

        <button
          onClick={goNext}
          disabled={slideIdx === total - 1}
          style={{
            background: 'transparent',
            border: 'none',
            color: slideIdx === total - 1 ? '#334155' : '#e2e8f0',
            display: 'flex',
            alignItems: 'center',
            padding: 4,
          }}
          title="Next Slide (→ / Space)"
        >
          <ChevronRight size={18} />
        </button>

        <div style={{ width: 1, height: 18, background: 'rgba(148,163,184,0.2)' }} />

        <span className="font-mono" style={{ fontSize: 12, color: '#94a3b8', minWidth: 44, textAlign: 'center' }}>
          {String(slideIdx + 1).padStart(2, '0')}/{total}
        </span>

        <div style={{ width: 1, height: 18, background: 'rgba(148,163,184,0.2)' }} />

        <button
          onClick={() => setShowNotes((v) => !v)}
          style={{
            background: showNotes ? 'rgba(16,185,129,0.2)' : 'transparent',
            border: 'none',
            borderRadius: 8,
            color: showNotes ? '#6ee7b7' : '#94a3b8',
            padding: '5px 8px',
            display: 'flex',
            alignItems: 'center',
            gap: 5,
            fontSize: 12,
          }}
          title="Toggle Speaker Notes (N)"
        >
          <FileText size={15} />
          <span className="font-mono" style={{ fontSize: 11 }}>Notes</span>
        </button>

        <button
          onClick={() => setShowGrid((v) => !v)}
          style={{
            background: showGrid ? 'rgba(56,189,248,0.2)' : 'transparent',
            border: 'none',
            borderRadius: 8,
            color: showGrid ? '#7dd3fc' : '#94a3b8',
            padding: '5px 8px',
            display: 'flex',
            alignItems: 'center',
          }}
          title="Slide Overview Grid (G)"
        >
          <LayoutGrid size={15} />
        </button>

        <button
          onClick={toggleFullscreen}
          style={{
            background: 'transparent',
            border: 'none',
            borderRadius: 8,
            color: '#94a3b8',
            padding: '5px 8px',
            display: 'flex',
            alignItems: 'center',
          }}
          title="Toggle Fullscreen (F)"
        >
          {isFullscreen ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
        </button>
      </footer>

      {/* Presenter Speaker Notes Drawer */}
      <AnimatePresence>
        {showNotes && (
          <motion.aside
            initial={{ opacity: 0, y: 24 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 24 }}
            className="telemetry-panel"
            style={{
              position: 'fixed',
              bottom: 72,
              right: 24,
              width: 390,
              maxWidth: 'calc(100vw - 48px)',
              borderRadius: 16,
              padding: '16px 18px',
              zIndex: 45,
              borderColor: 'rgba(16,185,129,0.4)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <span className="font-mono" style={{ fontSize: 11, color: '#6ee7b7', fontWeight: 700 }}>
                SPEAKER NOTES • ~{currentMeta.durationSec}s PACING
              </span>
              <button
                onClick={() => setShowNotes(false)}
                style={{ background: 'transparent', border: 'none', color: '#94a3b8' }}
              >
                <X size={15} />
              </button>
            </div>
            <ul style={{ paddingLeft: 18, display: 'flex', flexDirection: 'column', gap: 8, fontSize: 13, color: '#e2e8f0', lineHeight: 1.5 }}>
              {currentMeta.speakerNotes.map((note, idx) => (
                <li key={idx}>{note}</li>
              ))}
            </ul>
          </motion.aside>
        )}
      </AnimatePresence>

      {/* Slide Overview Grid Overlay */}
      <AnimatePresence>
        {showGrid && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            style={{
              position: 'fixed',
              inset: 0,
              zIndex: 55,
              background: 'rgba(3, 7, 18, 0.9)',
              backdropFilter: 'blur(12px)',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'center',
              padding: '32px clamp(24px, 6vw, 80px)',
            }}
          >
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 22 }}>
              <h3 className="font-display" style={{ fontSize: 24, fontWeight: 700 }}>
                Mission Briefing Overview (10 Scenes)
              </h3>
              <button
                onClick={() => setShowGrid(false)}
                className="telemetry-panel"
                style={{ padding: '8px 12px', borderRadius: 10, color: '#f8fafc', display: 'inline-flex', alignItems: 'center', gap: 6 }}
              >
                <X size={16} /> Close
              </button>
            </div>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(230px, 1fr))', gap: 14 }}>
              {SLIDES.map((s, idx) => (
                <button
                  key={s.id}
                  onClick={() => {
                    goTo(idx);
                    setShowGrid(false);
                  }}
                  className={idx === slideIdx ? 'telemetry-panel telemetry-panel-active' : 'telemetry-panel'}
                  style={{ padding: '16px 18px', borderRadius: 14, textAlign: 'left' }}
                >
                  <div className="font-mono" style={{ fontSize: 10.5, color: '#38bdf8', marginBottom: 6 }}>
                    {s.code}
                  </div>
                  <div className="font-display" style={{ fontSize: 16, fontWeight: 700, color: '#f8fafc', marginBottom: 4 }}>
                    {s.title}
                  </div>
                  <div style={{ fontSize: 12, color: '#94a3b8', lineHeight: 1.4 }}>{s.subtitle}</div>
                </button>
              ))}
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* High-Res Figure Lightbox */}
      <AnimatePresence>
        {lightbox && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={() => setLightbox(null)}
            style={{
              position: 'fixed',
              inset: 0,
              zIndex: 60,
              background: 'rgba(3, 7, 18, 0.92)',
              backdropFilter: 'blur(10px)',
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              padding: 32,
            }}
          >
            <div
              onClick={(e) => e.stopPropagation()}
              style={{ maxWidth: '92vw', maxHeight: '88vh', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 12 }}
            >
              <div style={{ width: '100%', display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <span className="font-display" style={{ fontSize: 16, fontWeight: 700, color: '#f8fafc' }}>
                  {lightbox.title}
                </span>
                <button
                  onClick={() => setLightbox(null)}
                  className="telemetry-panel"
                  style={{ padding: '6px 12px', borderRadius: 8, color: '#f8fafc', display: 'inline-flex', alignItems: 'center', gap: 6 }}
                >
                  <X size={15} /> Close (Esc)
                </button>
              </div>
              <img
                src={lightbox.src}
                alt={lightbox.title}
                style={{ maxWidth: '90vw', maxHeight: '80vh', borderRadius: 12, background: '#fff', padding: 8 }}
              />
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

export default App;
