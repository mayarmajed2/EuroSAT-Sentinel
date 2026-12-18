export interface EpochMetric {
  epoch: number;
  stage: 'head_warmup' | 'full_finetune';
  trainLoss: number;
  trainAcc: number;
  valLoss: number;
  valAcc: number;
  lr: number;
  timeSec: number;
}

export interface ClassMetric {
  name: string;
  precision: number;
  recall: number;
  f1: number;
  support: number;
  color: string;
  category: string;
  carbonTonnesPerTile: number;
  imperviousHa: number;
}

export interface SlideMeta {
  id: number;
  code: string;
  title: string;
  subtitle: string;
  durationSec: number;
  speakerNotes: string[];
}

export const VERIFIED_HEADLINE_METRICS = {
  dlTestTop1: 96.22,
  dlTestTop3: 100.0,
  dlMacroF1: 0.9622,
  dlMacroPrecision: 0.9629,
  dlMacroRecall: 0.9622,
  dlValBest: 95.56,
  dlBestEpoch: 6,
  dlTotalParams: 11_181_642,
  classicalTestTop1: 76.67,
  classicalValAcc: 76.44,
  classicalMacroF1: 0.7633,
  classicalFeatures: 60,
  classicalTrees: 200,
  accuracyGain: 19.55,
  errorReductionPct: 83.8,
  totalImages: 3000,
  trainCount: 2100,
  valCount: 450,
  testCount: 450,
  testCorrect: 433,
  testErrors: 17,
  testsPassed: 19,
  testsTotal: 19,
  tileAreaHectares: 40.96,
  gsdMeters: 10,
};

export const TRAINING_HISTORY: EpochMetric[] = [
  { epoch: 1, stage: 'head_warmup', trainLoss: 2.1531, trainAcc: 25.24, valLoss: 1.8789, valAcc: 45.56, lr: 0.0005, timeSec: 32.2 },
  { epoch: 2, stage: 'head_warmup', trainLoss: 1.6045, trainAcc: 50.67, valLoss: 1.6397, valAcc: 52.44, lr: 0.000481, timeSec: 30.7 },
  { epoch: 3, stage: 'full_finetune', trainLoss: 0.9877, trainAcc: 74.57, valLoss: 0.8664, valAcc: 80.22, lr: 0.000428, timeSec: 72.1 },
  { epoch: 4, stage: 'full_finetune', trainLoss: 0.7375, trainAcc: 84.29, valLoss: 0.6136, valAcc: 91.11, lr: 0.000347, timeSec: 68.5 },
  { epoch: 5, stage: 'full_finetune', trainLoss: 0.6183, trainAcc: 88.90, valLoss: 0.6131, valAcc: 88.22, lr: 0.000253, timeSec: 70.7 },
  { epoch: 6, stage: 'full_finetune', trainLoss: 0.5750, trainAcc: 89.33, valLoss: 0.4295, valAcc: 95.56, lr: 0.000158, timeSec: 66.1 },
  { epoch: 7, stage: 'full_finetune', trainLoss: 0.4832, trainAcc: 93.67, valLoss: 0.4390, valAcc: 94.67, lr: 0.0000775, timeSec: 68.4 },
  { epoch: 8, stage: 'full_finetune', trainLoss: 0.4435, trainAcc: 95.00, valLoss: 0.4122, valAcc: 95.11, lr: 0.0000238, timeSec: 68.5 },
];

export const PER_CLASS_METRICS: ClassMetric[] = [
  { name: 'Forest', precision: 1.0, recall: 1.0, f1: 1.0, support: 45, color: '#10b981', category: 'High Carbon-Sink Ecosystem', carbonTonnesPerTile: 5939.2, imperviousHa: 0.41 },
  { name: 'Pasture', precision: 0.9574, recall: 1.0, f1: 0.9783, support: 45, color: '#22c55e', category: 'Managed Grazing Land', carbonTonnesPerTile: 983.0, imperviousHa: 1.23 },
  { name: 'AnnualCrop', precision: 0.9778, recall: 0.9778, f1: 0.9778, support: 45, color: '#eab308', category: 'Seasonal Cropland', carbonTonnesPerTile: 491.5, imperviousHa: 1.64 },
  { name: 'HerbaceousVegetation', precision: 0.9565, recall: 0.9778, f1: 0.967, support: 45, color: '#84cc16', category: 'Natural Shrubland & Meadow', carbonTonnesPerTile: 1392.6, imperviousHa: 0.82 },
  { name: 'SeaLake', precision: 1.0, recall: 0.9333, f1: 0.9655, support: 45, color: '#2563eb', category: 'Open Water Body', carbonTonnesPerTile: 409.6, imperviousHa: 0.0 },
  { name: 'Highway', precision: 0.9362, recall: 0.9778, f1: 0.9565, support: 45, color: '#94a3b8', category: 'Transportation Corridor', carbonTonnesPerTile: 122.9, imperviousHa: 31.95 },
  { name: 'Residential', precision: 0.9556, recall: 0.9556, f1: 0.9556, support: 45, color: '#ef4444', category: 'Urban Settlement', carbonTonnesPerTile: 368.6, imperviousHa: 27.85 },
  { name: 'Industrial', precision: 0.9545, recall: 0.9333, f1: 0.9438, support: 45, color: '#a855f7', category: 'High-Intensity Built Zone', carbonTonnesPerTile: 81.9, imperviousHa: 36.04 },
  { name: 'PermanentCrop', precision: 0.9762, recall: 0.9111, f1: 0.9425, support: 45, color: '#f97316', category: 'Perennial Orchards/Vineyards', carbonTonnesPerTile: 1966.1, imperviousHa: 2.05 },
  { name: 'River', precision: 0.9149, recall: 0.9556, f1: 0.9348, support: 45, color: '#38bdf8', category: 'Freshwater Riparian Corridor', carbonTonnesPerTile: 737.3, imperviousHa: 0.0 },
];

export const TOP_CONFUSED_PAIRS = [
  { from: 'Industrial', to: 'Residential', count: 2, reason: 'Mixed commercial/apartment periphery within a single 640m tile' },
  { from: 'Residential', to: 'Industrial', count: 2, reason: 'Large apartment complexes resembling commercial roof footprints' },
  { from: 'PermanentCrop', to: 'HerbaceousVegetation', count: 2, reason: 'Sparse winter orchard rows sharing optical RGB canopy spectra' },
  { from: 'River', to: 'Highway', count: 2, reason: 'Linear turbid channels & concrete bridges mimicking asphalt corridors' },
  { from: 'SeaLake', to: 'River', count: 2, reason: 'Narrow lake inlets & estuaries bordered by visible shoreline' },
];

export const SLIDES: SlideMeta[] = [
  {
    id: 0,
    code: '01 / ORBITAL REVEAL',
    title: 'EuroSAT-Sentinel',
    subtitle: 'Explainable Deep Learning for Satellite Land-Use & Environmental Monitoring',
    durationSec: 40,
    speakerNotes: [
      'Welcome the audience: Copernicus Sentinel-2 orbits at 786 km altitude, capturing Earth at 10 meters per pixel.',
      'Each 64×64 patch covers 40.96 hectares — manually labeling millions of tiles is impossible, while black-box AI is untrustworthy for environmental policy.',
      'EuroSAT-Sentinel unites ResNet-18 transfer learning (96.22% Top-1, 100% Top-3) with Grad-CAM explainability, uncertainty quantification, and bi-temporal change intelligence.',
    ],
  },
  {
    id: 1,
    code: '02 / THE PROBLEM',
    title: 'The Spectral Illusion From Orbit',
    subtitle: 'Why Color Alone Fails — and Why 2D Spatial Vision Is Essential',
    durationSec: 55,
    speakerNotes: [
      'Click between Spectral Histograms vs. Spatial Morphology to show the audience why classical pixel statistics fail.',
      'River and SeaLake share dark water RGB reflectance; Highway, Industrial, and Residential share grey asphalt/concrete spectra.',
      'Only hierarchical convolutional filters can read 2D landform topology: meandering riparian channels, linear highway corridors, and residential roof lattices.',
    ],
  },
  {
    id: 2,
    code: '03 / EMPIRICAL PROOF',
    title: 'Classical ML vs. Deep Learning',
    subtitle: '+19.55% Absolute Accuracy Gain — Cutting Error Rate by 83.8%',
    durationSec: 50,
    speakerNotes: [
      'Both models were evaluated on identical zero-leakage stratified splits (2,100 Train / 450 Val / 450 Test, seed = 42).',
      'Our 60-feature Random Forest (48D RGB histograms + 12D directional gradient moments, 200 trees) plateaus at 76.67% test accuracy.',
      'Two-stage fine-tuned ResNet-18 reaches 96.22% Top-1 and 100.00% Top-3 — cutting classification errors from 23.33% down to 3.78%.',
    ],
  },
  {
    id: 3,
    code: '04 / ARCHITECTURE',
    title: 'Inside the Neural & XAI Engine',
    subtitle: '128×128 Spatial Upsampling, ResNet-18 Layer 4 & Dual-Branch Grad-CAM',
    durationSec: 60,
    speakerNotes: [
      'Click each stage in the animated pipeline to explain how data flows through the system.',
      'Key architectural insight: upsampling 64×64 tiles to 128×128 preserves a 4×4 spatial grid at Layer 4 (512 channels) instead of collapsing to 2×2 — making Grad-CAM localization razor sharp.',
      'All three architectures (ResNet-18, MobileNetV3-Small, CustomCNN) are modularly supported via default_config.yaml.',
    ],
  },
  {
    id: 4,
    code: '05 / TRAINING DYNAMICS',
    title: 'Two-Stage Transfer Learning',
    subtitle: 'Interactive Epoch Playback: Frozen Head Warmup → Full Fine-Tuning',
    durationSec: 55,
    speakerNotes: [
      'Press Play on the epoch scrubber to watch the real logged training progression from outputs/metrics/training_history.csv.',
      'Epochs 1–2 freeze the convolutional backbone so the random linear head warms up safely to 52.44% without corrupting ImageNet filters.',
      'At Epoch 3, unfreezing triggers an immediate +27.78% surge to 80.22%, peaking at 95.56% validation accuracy at Epoch 6 with zero overfitting.',
    ],
  },
  {
    id: 5,
    code: '06 / EXPLAINABLE AI',
    title: 'Grad-CAM, Counterfactuals & Uncertainty',
    subtitle: 'Verifying Physical Landforms with 4× Dihedral TTA & Shannon Entropy',
    durationSec: 65,
    speakerNotes: [
      'Demonstrate that we never treat the CNN as a black box: Grad-CAM hooks capture activations and gradients at layer4[-1].conv2.',
      'Use the interactive opacity slider and class selector to show how spatial attention isolates rivers, highways, and rooftops.',
      'Highlight our 4× Dihedral TTA (0°, 90°, 180°, 270° rotational invariance) and Shannon Predictive Entropy H(p) reliability tiers.',
    ],
  },
  {
    id: 6,
    code: '07 / TEMPORAL INTELLIGENCE',
    title: 'Bi-Temporal Change Detection (t₁ → t₂)',
    subtitle: 'Automated Deforestation Carbon Loss & Urban Sprawl Sealing Alerts',
    durationSec: 60,
    speakerNotes: [
      'Toggle between the Deforestation Alert and Urban Sprawl Warning scenarios implemented in Tab 2 of our Gradio platform.',
      'Comparing Forest (t1) → AnnualCrop (t2) triggers a CRITICAL DEFORESTATION ALERT, quantifying -5,447.7 t C carbon loss across 40.96 ha alongside Jensen-Shannon Divergence.',
      'Comparing Pasture (t1) → Residential (t2) flags +26.62 ha of impervious soil sealing for municipal planning.',
    ],
  },
  {
    id: 7,
    code: '08 / LIVE PLATFORM',
    title: 'Regional Mosaic Cartography & 5-Tab UI',
    subtitle: 'From Single 40.96 ha Tiles to 368.64 ha Semantic Land-Use Census',
    durationSec: 65,
    speakerNotes: [
      'Tab 3 partitions multi-tile regional mosaics (3×3 = 368.64 ha) into sectors, renders a color-coded Semantic Land-Use Thematic Map, and exports CSV carbon & hectare census reports.',
      'Point out the live Gradio platform running locally at http://127.0.0.1:7860 — ready for live hands-on professor interaction right after this presentation.',
    ],
  },
  {
    id: 8,
    code: '09 / RIGOR & EVALUATION',
    title: 'Per-Class Mastery & Failure Transparency',
    subtitle: '433 / 450 Correct • 100.00% Top-3 • 19 / 19 Automated Pytest Suite',
    durationSec: 55,
    speakerNotes: [
      'Forest achieves a perfect 1.0000 F1-Score; Pasture reaches 0.9783 and AnnualCrop 0.9778; Macro F1 across all 10 classes is 0.9622.',
      'Be transparent about the 17 top-1 errors: click Confusion Matrix or Failure Gallery to show they are mixed-boundary tiles (e.g., Industrial bordering Residential, or Highway bridges crossing Rivers).',
      'All 19 automated unit and integration tests pass — verifying zero leakage, all 3 CNNs, Grad-CAM, TTA, bi-temporal analytics, and mosaic scanning.',
    ],
  },
  {
    id: 9,
    code: '10 / THE HORIZON',
    title: 'Roadmap to Orbital-Scale Intelligence',
    subtitle: '13-Band Multispectral Fusion • Swin Transformers • Pixel Segmentation • ONNX Edge',
    durationSec: 45,
    speakerNotes: [
      'Conclude with the clear scientific roadmap documented in docs/FUTURE_IMPROVEMENTS.md.',
      '13-Band Sentinel-2 NIR/SWIR fusion resolves PermanentCrop vs. HerbaceousVegetation ambiguity using true NDVI.',
      'Vision Transformers, U-Net pixel segmentation, live Copernicus STAC API ingestion, and INT8 ONNX edge quantization complete the path to operational deployment.',
    ],
  },
];
