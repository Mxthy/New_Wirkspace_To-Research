import type {
  SelectorAblationResult,
} from '../learning/intrinsicSelector.ts';
import type {
  RecurrentWorldModelWeights,
  WorldModelEvaluationMetrics,
} from '../learning/recurrentWorldModel.ts';
import type {
  CurriculumGateStatus,
  RecurrentS0Weights,
  S0EvaluationReport,
} from '../learning/s0GoalBabblingLearner.ts';
import type {DomainRandomizationConfig} from '../physics/environmentInterface.ts';
import {
  VIVI_ANTHROPOMETRY,
  VIVI_JOINTS,
  VIVI_SENSOR_CHANNELS,
} from '../sim/viviContract.ts';

export interface CounterfactualInterventionTrial {
  jointIndex: number;
  jointId: string;
  seed: number;
  physicalDeltaL2: number;
  predictedDeltaL2: number;
  cosineSimilarity: number;
  predictionMse: number;
  persistenceMse: number;
}

export interface CounterfactualInterventionSummary {
  trials: number;
  meanPhysicalDeltaL2: number;
  meanPredictedDeltaL2: number;
  meanCosineSimilarity: number;
  meanInterventionPredMse: number;
  meanPersistenceMse: number;
  modelVsPersistenceReductionPct: number;
  details: CounterfactualInterventionTrial[];
}

export interface RunBundleArtifact {
  schemaVersion: 'vivi_run_bundle_v1';
  runId: string;
  timestampIso: string;
  physicsBackend: 'rapier3d_coupled_revolute_v2';
  contract: {
    anthropometry: typeof VIVI_ANTHROPOMETRY;
    joints: typeof VIVI_JOINTS;
    sensorChannels: typeof VIVI_SENSOR_CHANNELS;
  };
  seeds: {
    policyInitSeed: number;
    trainSeedBase: number;
    valSeedBase: number;
    sealedHoldoutSeedBase: number;
    worldModelSeedBase: number;
  };
  domainConfigs: {
    nominal: DomainRandomizationConfig;
    ood: DomainRandomizationConfig;
  };
  baselines: {
    homeHold: S0EvaluationReport;
    maskedRandom: S0EvaluationReport;
    untrainedInitial: S0EvaluationReport;
  };
  trainedS0: {
    trainingBatches: number;
    finalTrainSuccessRate: number;
    rewardHistory: number[];
    validationReport: S0EvaluationReport;
    holdoutReportId: S0EvaluationReport;
    holdoutReportOod: S0EvaluationReport;
    curriculumGate: CurriculumGateStatus;
  };
  worldModel: {
    epochs: number;
    trainLossHistory: number[];
    holdoutMetrics: WorldModelEvaluationMetrics;
    serializationParityMaxDiff: number;
    counterfactualInterventions: CounterfactualInterventionSummary;
  };
  intrinsicSelectorAblation: SelectorAblationResult;
  checkpoints: {
    s0Policy: RecurrentS0Weights;
    worldModel: RecurrentWorldModelWeights;
  };
}

export interface BrowserRuntimeBundle {
  runId: string;
  timestampIso: string;
  bundleSha256: string;
  curriculumGate: CurriculumGateStatus;
  holdoutSuccessRate: number;
  minPerJointSuccessRate: number;
  worldModelHoldoutMse: number;
  worldModelGainVsPersistencePct: number;
  counterfactualCosine: number;
  s0Policy: RecurrentS0Weights;
  worldModel: RecurrentWorldModelWeights;
}

/**
 * Computes SHA-256 hex digest in the browser using WebCrypto subtle digest.
 */
export async function sha256HexBrowser(text: string): Promise<string> {
  const bytes = new TextEncoder().encode(text);
  const digest = await crypto.subtle.digest('SHA-256', bytes);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, '0'))
    .join('');
}
