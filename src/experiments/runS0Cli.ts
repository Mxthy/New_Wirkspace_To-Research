import crypto from 'node:crypto';
import fs from 'node:fs/promises';
import path from 'node:path';

import {evaluateSelectorAblation} from '../learning/intrinsicSelector.ts';
import {
  RecurrentWorldModel,
  type WorldModelTransition,
} from '../learning/recurrentWorldModel.ts';
import {
  RecurrentS0Policy,
  evaluateS0CurriculumGate,
  evaluateS0PolicyOnSpecs,
  sampleS0EpisodeSpecs,
} from '../learning/s0GoalBabblingLearner.ts';
import {
  NOMINAL_DOMAIN_CONFIG,
  OOD_DOMAIN_CONFIG,
} from '../physics/environmentInterface.ts';
import {RapierUpperBodyEnv} from '../physics/rapierEnvironment.ts';
import {SeededRng, packSensorPacket39D} from '../sim/sensorPipeline.ts';
import {
  DOF_COUNT,
  VIVI_ANTHROPOMETRY,
  VIVI_JOINTS,
  VIVI_SENSOR_CHANNELS,
} from '../sim/viviContract.ts';
import type {
  BrowserRuntimeBundle,
  CounterfactualInterventionSummary,
  CounterfactualInterventionTrial,
  RunBundleArtifact,
} from './runBundle.ts';

function sha256(content: string | Buffer): string {
  return crypto.createHash('sha256').update(content).digest('hex');
}

function collectWorldModelRollouts(
  env: RapierUpperBodyEnv,
  seedStart: number,
  episodesCount: number,
  horizonSteps = 24,
): WorldModelTransition[][] {
  const out: WorldModelTransition[][] = [];
  for (let e = 0; e < episodesCount; e++) {
    const rng = new SeededRng(seedStart + e * 97);
    let stepRes = env.reset(seedStart + e, {disableVisionRaycasts: true, fastReset: true});
    let prev39 = packSensorPacket39D(stepRes.policySensor);
    const transitions: WorldModelTransition[] = [];
    const isSingle = e % 3 !== 2;
    const singleIdx = Math.floor(e / 3) * 2 + (e % 3);
    const primaryJoint = isSingle ? singleIdx % DOF_COUNT : e % DOF_COUNT;
    const secondaryJoint = (primaryJoint * 5 + 3) % DOF_COUNT;
    const singleSign = Math.floor(singleIdx / DOF_COUNT) % 2 === 0 ? 1 : -1;

    for (let t = 0; t < horizonSteps; t++) {
      const cmd = new Array<number>(DOF_COUNT).fill(0);
      const blk = Math.floor(t / 6);
      if (isSingle) {
        // 2/3 balanced single-joint causal excitation across ALL 12 joints (no gcd skip!)
        const phaseSign = blk % 2 === 0 ? singleSign : -singleSign;
        cmd[primaryJoint] = phaseSign * rng.uniform(0.35, 0.92);
      } else {
        // 1/3 multi-joint coupled dynamics excitation
        const activeA = (primaryJoint + blk) % DOF_COUNT;
        cmd[activeA] = rng.uniform(-0.88, 0.88);
        cmd[secondaryJoint] = rng.uniform(-0.65, 0.65);
      }
      stepRes = env.step({commandMode: 'torque_norm', values: cmd});
      const next39 = packSensorPacket39D(stepRes.policySensor);
      transitions.push({
        sensor39: new Float32Array(prev39),
        appliedAction12: new Float32Array(stepRes.actionRecord.appliedActionNorm),
        nextSensor39: new Float32Array(next39),
      });
      prev39 = next39;
    }
    out.push(transitions);
  }
  return out;
}

async function runPairedCounterfactualInterventions(
  envA: RapierUpperBodyEnv,
  envB: RapierUpperBodyEnv,
  wm: RecurrentWorldModel,
): Promise<CounterfactualInterventionSummary> {
  const details: CounterfactualInterventionTrial[] = [];

  for (let j = 0; j < DOF_COUNT; j++) {
    const seed = 88000 + j;
    let resA = envA.reset(seed, {disableVisionRaycasts: true});
    let hA = new Float64Array(wm.hiddenDim);
    const homeTargets = VIVI_JOINTS.map((v) => v.homeRad);

    // Warm up physics AND WorldModel latent state hA identically over 3 settle steps
    for (let k = 0; k < 3; k++) {
      const preSensor = packSensorPacket39D(resA.policySensor);
      resA = envA.step({commandMode: 'position_rad', values: homeTargets});
      const wFwd = wm.forwardStep(preSensor, resA.actionRecord.appliedActionNorm, hA);
      hA = wFwd.hNext;
    }

    const clonedState = envA.exportStateSnapshot();
    envB.restoreStateSnapshot(clonedState);
    const hB = new Float64Array(hA);

    const rolloutSteps = 6; // 120 ms horizon so physical displacement cleanly exceeds sensor noise floor
    let sPredA = new Float32Array(packSensorPacket39D(resA.policySensor));
    let sPredB = new Float32Array(sPredA);
    let resB = resA;
    let predA36 = new Float64Array(36);
    let predB36 = new Float64Array(36);

    for (let t = 0; t < rolloutSteps; t++) {
      const cmdA = new Array<number>(DOF_COUNT).fill(0);
      const cmdB = new Array<number>(DOF_COUNT).fill(0);
      cmdA[j] = 0.78;
      cmdB[j] = -0.78;

      resA = envA.step({commandMode: 'torque_norm', values: cmdA});
      resB = envB.step({commandMode: 'torque_norm', values: cmdB});

      const fA = wm.forwardStep(sPredA, resA.actionRecord.appliedActionNorm, hA);
      const fB = wm.forwardStep(sPredB, resB.actionRecord.appliedActionNorm, hB);
      hA = fA.hNext;
      hB.set(fB.hNext);
      predA36 = fA.predNext36;
      predB36 = fB.predNext36;

      const nextA = new Float32Array(sPredA);
      const nextB = new Float32Array(sPredB);
      for (let i = 0; i < 36; i++) {
        nextA[i] = predA36[i];
        nextB[i] = predB36[i];
      }
      sPredA = nextA;
      sPredB = nextB;
    }

    const sRealA = packSensorPacket39D(resA.policySensor);
    const sRealB = packSensorPacket39D(resB.policySensor);

    let physSq = 0;
    let predSq = 0;
    let dot = 0;
    let errSq = 0;
    let persistSq = 0;
    for (let i = 0; i < 30; i++) {
      const dPhys = sRealA[i] - sRealB[i];
      const dPred = predA36[i] - predB36[i];
      physSq += dPhys * dPhys;
      predSq += dPred * dPred;
      dot += dPhys * dPred;
      const err = dPred - dPhys;
      errSq += err * err;
      persistSq += dPhys * dPhys; // persistence predicts 0 intervention difference!
    }

    const physL2 = Math.sqrt(physSq);
    const predL2 = Math.sqrt(predSq);
    const cos = physL2 > 1e-8 && predL2 > 1e-8 ? dot / (physL2 * predL2) : 0;

    details.push({
      jointIndex: j,
      jointId: VIVI_JOINTS[j].id,
      seed,
      physicalDeltaL2: physL2,
      predictedDeltaL2: predL2,
      cosineSimilarity: cos,
      predictionMse: errSq / 30,
      persistenceMse: persistSq / 30,
    });
  }

  const n = details.length;
  const meanPredMse = details.reduce((a, d) => a + d.predictionMse, 0) / n;
  const meanPersMse = details.reduce((a, d) => a + d.persistenceMse, 0) / n;

  return {
    trials: n,
    meanPhysicalDeltaL2: details.reduce((a, d) => a + d.physicalDeltaL2, 0) / n,
    meanPredictedDeltaL2: details.reduce((a, d) => a + d.predictedDeltaL2, 0) / n,
    meanCosineSimilarity: details.reduce((a, d) => a + d.cosineSimilarity, 0) / n,
    meanInterventionPredMse: meanPredMse,
    meanPersistenceMse: meanPersMse,
    modelVsPersistenceReductionPct:
      meanPersMse > 1e-9 ? ((meanPersMse - meanPredMse) / meanPersMse) * 100 : 0,
    details,
  };
}

async function main(): Promise<void> {
  const t0 = performance.now();
  const runId = `vivi_s0_${new Date().toISOString().replace(/[:.]/g, '-')}`;
  console.log(`[VIVI-EXP] Starting ${runId} on real coupled Rapier3D...`);

  const env = new RapierUpperBodyEnv();
  const envB = new RapierUpperBodyEnv();
  await env.init();
  await envB.init();

  // 1. Reserve sealed Holdout & Validation sets BEFORE any training
  const sealedHoldoutSpecs = sampleS0EpisodeSpecs(970000, 5, 44); // 60 episodes (5/joint)
  const validationSpecs = sampleS0EpisodeSpecs(850000, 3, 44); // 36 episodes (3/joint)

  // 2. Baselines on the sealed Holdout set
  const homeHold = evaluateS0PolicyOnSpecs(env, 'Home-Hold Baseline', sealedHoldoutSpecs, {
    kind: 'home_hold',
  });
  const maskedRandom = evaluateS0PolicyOnSpecs(env, 'Masked-Random Baseline', sealedHoldoutSpecs, {
    kind: 'masked_random',
    seed: 555,
  });

  const policy = new RecurrentS0Policy(1337);
  const untrainedInitial = evaluateS0PolicyOnSpecs(
    env,
    'Untrained Initial S0 Policy',
    sealedHoldoutSpecs,
    {kind: 'recurrent_s0', policy},
  );

  // 3. Train RecurrentS0Policy from random weights in coupled Rapier
  let bestWeights = policy.toJSON();
  let bestValScore = -1;
  let bestValErr = Infinity;

  const totalBatches = 72;
  const trainRes = policy.trainOnEnvironment(env, {
    batches: totalBatches,
    episodesPerJoint: 5,
    seedBase: 10000,
    horizonSteps: 42,
    learningRate: 0.036,
    onProgress: (batch, meanReward, trainSucc) => {
      if (batch % 18 === 0 || batch === totalBatches) {
        const val = evaluateS0PolicyOnSpecs(env, 'S0-Val', validationSpecs, {
          kind: 'recurrent_s0',
          policy,
        });
        const valScore = 0.65 * val.aggregateSuccessRate + 0.35 * val.minPerJointSuccessRate;
        if (
          valScore > bestValScore ||
          (valScore === bestValScore && val.meanErrorNorm < bestValErr)
        ) {
          bestValScore = valScore;
          bestValErr = val.meanErrorNorm;
          bestWeights = policy.toJSON();
        }
        console.log(
          `[S0 Train] batch=${batch}/${totalBatches} reward=${meanReward.toFixed(2)} trainSucc=${(trainSucc * 100).toFixed(0)}% valSucc=${(val.aggregateSuccessRate * 100).toFixed(1)}% minJ=${(val.minPerJointSuccessRate * 100).toFixed(0)}% valErr=${val.meanErrorNorm.toFixed(3)}`,
        );
      }
    },
  });

  const trainedPolicy = RecurrentS0Policy.fromJSON(bestWeights);
  const valFinal = evaluateS0PolicyOnSpecs(env, 'S0 Validation (Best Val)', validationSpecs, {
    kind: 'recurrent_s0',
    policy: trainedPolicy,
  });
  const holdoutId = evaluateS0PolicyOnSpecs(
    env,
    'Trained S0 Policy (Sealed Holdout ID)',
    sealedHoldoutSpecs,
    {kind: 'recurrent_s0', policy: trainedPolicy},
    NOMINAL_DOMAIN_CONFIG,
  );
  const holdoutOod = evaluateS0PolicyOnSpecs(
    env,
    'Trained S0 Policy (Sealed Holdout OOD)',
    sealedHoldoutSpecs,
    {kind: 'recurrent_s0', policy: trainedPolicy},
    OOD_DOMAIN_CONFIG,
  );

  const curriculumGate = evaluateS0CurriculumGate(holdoutId, [
    homeHold,
    maskedRandom,
    untrainedInitial,
  ]);

  // 4. Train & evaluate RecurrentWorldModel on separate Train/Val/Holdout coupled rollouts
  console.log('[VIVI-EXP] Collecting coupled rollouts for RecurrentWorldModel...');
  const wmTrain = collectWorldModelRollouts(env, 40000, 288, 24);
  const wmVal = collectWorldModelRollouts(env, 45000, 24, 24);
  const wmHoldout = collectWorldModelRollouts(env, 49000, 24, 24);

  const wm = new RecurrentWorldModel(2026);
  const wmTrainOut = wm.trainOnEpisodes(wmTrain, wmVal, {epochs: 42, learningRate: 0.016});
  const wmHoldoutMetrics = wm.evaluate(wmHoldout);

  // Verify JSON reload bit-parity
  const wmJson = wm.toJSON();
  const wmReloaded = RecurrentWorldModel.fromJSON(JSON.parse(JSON.stringify(wmJson)));
  const hZero = new Float64Array(wm.hiddenDim);
  const f1 = wm.forwardStep(wmHoldout[0][2].sensor39, wmHoldout[0][2].appliedAction12, hZero);
  const f2 = wmReloaded.forwardStep(wmHoldout[0][2].sensor39, wmHoldout[0][2].appliedAction12, hZero);
  let wmParityDiff = 0;
  for (let i = 0; i < f1.predNext36.length; i++) {
    wmParityDiff = Math.max(wmParityDiff, Math.abs(f1.predNext36[i] - f2.predNext36[i]));
  }

  // 5. Paired Physical Counterfactual Interventions
  const counterfactuals = await runPairedCounterfactualInterventions(env, envB, wm);

  // 6. Intrinsic Goal Selector Ablation
  const selectorAblation = evaluateSelectorAblation(505, 240);

  const bundle: RunBundleArtifact = {
    schemaVersion: 'vivi_run_bundle_v1',
    runId,
    timestampIso: new Date().toISOString(),
    physicsBackend: 'rapier3d_coupled_revolute_v2',
    contract: {
      anthropometry: VIVI_ANTHROPOMETRY,
      joints: VIVI_JOINTS,
      sensorChannels: VIVI_SENSOR_CHANNELS,
    },
    seeds: {
      policyInitSeed: 1337,
      trainSeedBase: 10000,
      valSeedBase: 850000,
      sealedHoldoutSeedBase: 970000,
      worldModelSeedBase: 40000,
    },
    domainConfigs: {
      nominal: NOMINAL_DOMAIN_CONFIG,
      ood: OOD_DOMAIN_CONFIG,
    },
    baselines: {
      homeHold,
      maskedRandom,
      untrainedInitial,
    },
    trainedS0: {
      trainingBatches: trainRes.batches,
      finalTrainSuccessRate: trainRes.finalTrainSuccessRate,
      rewardHistory: trainRes.rewardHistory,
      validationReport: valFinal,
      holdoutReportId: holdoutId,
      holdoutReportOod: holdoutOod,
      curriculumGate,
    },
    worldModel: {
      epochs: wmTrainOut.epochs,
      trainLossHistory: wmTrainOut.trainLossHistory,
      holdoutMetrics: wmHoldoutMetrics,
      serializationParityMaxDiff: wmParityDiff,
      counterfactualInterventions: counterfactuals,
    },
    intrinsicSelectorAblation: selectorAblation,
    checkpoints: {
      s0Policy: bestWeights,
      worldModel: wmJson,
    },
  };

  // Write RunBundle + Checkpoints + SHA256SUMS.json
  const outDir = path.resolve('artifacts/runs/s0_latest');
  await fs.mkdir(outDir, {recursive: true});

  const reportJson = JSON.stringify(bundle, null, 2);
  const s0Json = JSON.stringify(bestWeights, null, 2);
  const wmCheckJson = JSON.stringify(wmJson, null, 2);

  await fs.writeFile(path.join(outDir, 'run_report.json'), reportJson, 'utf8');
  await fs.writeFile(path.join(outDir, 's0_policy_checkpoint.json'), s0Json, 'utf8');
  await fs.writeFile(path.join(outDir, 'world_model_checkpoint.json'), wmCheckJson, 'utf8');

  const sourceFiles = [
    'src/sim/viviContract.ts',
    'src/sim/sensorPipeline.ts',
    'src/physics/coupledRapierBody.ts',
    'src/physics/rapierEnvironment.ts',
    'src/learning/s0GoalBabblingLearner.ts',
    'src/learning/recurrentWorldModel.ts',
    'src/learning/intrinsicSelector.ts',
  ];
  const fileHashes: Record<string, string> = {};
  for (const rel of sourceFiles) {
    const buf = await fs.readFile(path.resolve(rel));
    fileHashes[rel] = sha256(buf);
  }
  fileHashes['run_report.json'] = sha256(reportJson);
  fileHashes['s0_policy_checkpoint.json'] = sha256(s0Json);
  fileHashes['world_model_checkpoint.json'] = sha256(wmCheckJson);

  await fs.writeFile(
    path.join(outDir, 'SHA256SUMS.json'),
    JSON.stringify({runId, sha256: fileHashes}, null, 2),
    'utf8',
  );

  // Also emit verified browser runtime bundle under /public/assets/vivi_s0_bundle.json
  const browserBundle: BrowserRuntimeBundle = {
    runId,
    timestampIso: bundle.timestampIso,
    bundleSha256: fileHashes['run_report.json'],
    curriculumGate,
    holdoutSuccessRate: holdoutId.aggregateSuccessRate,
    minPerJointSuccessRate: holdoutId.minPerJointSuccessRate,
    worldModelHoldoutMse: wmHoldoutMetrics.modelMse,
    worldModelGainVsPersistencePct: wmHoldoutMetrics.gainVsPersistencePct,
    counterfactualCosine: counterfactuals.meanCosineSimilarity,
    s0Policy: bestWeights,
    worldModel: wmJson,
  };
  await fs.mkdir(path.resolve('public/assets'), {recursive: true});
  await fs.writeFile(
    path.resolve('public/assets/vivi_s0_bundle.json'),
    JSON.stringify(browserBundle),
    'utf8',
  );

  const elapsedSec = ((performance.now() - t0) / 1000).toFixed(2);
  console.log('\n=== VIVI S0 & WORLD MODEL EXPERIMENT SUMMARY ===');
  console.log(`Elapsed: ${elapsedSec} s | RunID: ${runId}`);
  console.log(
    `Baselines (60 holdouts) -> HomeHold: ${(homeHold.aggregateSuccessRate * 100).toFixed(1)}% (MAE ${homeHold.meanErrorNorm.toFixed(3)}) | Random: ${(maskedRandom.aggregateSuccessRate * 100).toFixed(1)}% (MAE ${maskedRandom.meanErrorNorm.toFixed(3)}) | Untrained: ${(untrainedInitial.aggregateSuccessRate * 100).toFixed(1)}% (MAE ${untrainedInitial.meanErrorNorm.toFixed(3)})`,
  );
  console.log(
    `Trained S0 Holdout (ID): ${(holdoutId.aggregateSuccessRate * 100).toFixed(1)}% | Min-Joint: ${(holdoutId.minPerJointSuccessRate * 100).toFixed(1)}% | MAE: ${holdoutId.meanErrorNorm.toFixed(3)}`,
  );
  console.log(
    `  Per-Joint (ID): ${holdoutId.perJoint.map((p) => `${p.jointId}:${(p.successRate * 100).toFixed(0)}%(${p.meanErrorNorm.toFixed(2)})`).join(' ')}`,
  );
  console.log(
    `Trained S0 Holdout (OOD): ${(holdoutOod.aggregateSuccessRate * 100).toFixed(1)}% | Min-Joint: ${(holdoutOod.minPerJointSuccessRate * 100).toFixed(1)}% | MAE: ${holdoutOod.meanErrorNorm.toFixed(3)}`,
  );
  console.log(`Curriculum Gate S0: ${curriculumGate.stages.S0} | Failures: ${curriculumGate.failures.join('; ') || 'NONE'}`);
  console.log(
    `WorldModel Holdout MSE: ${wmHoldoutMetrics.modelMse.toFixed(5)} | Persistence: ${wmHoldoutMetrics.persistenceMse.toFixed(5)} (+${wmHoldoutMetrics.gainVsPersistencePct.toFixed(1)}%) | ConstVel: ${wmHoldoutMetrics.constantVelocityMse.toFixed(5)} (+${wmHoldoutMetrics.gainVsConstVelPct.toFixed(1)}%) | Action-Ablated: ${wmHoldoutMetrics.actionAblatedMse.toFixed(5)} (+${wmHoldoutMetrics.actionAblationDegradationPct.toFixed(1)}%)`,
  );
  console.log(
    `Paired Counterfactuals (12 joints): CosSim=${counterfactuals.meanCosineSimilarity.toFixed(3)}, PredMSE=${counterfactuals.meanInterventionPredMse.toFixed(5)} vs Persist=${counterfactuals.meanPersistenceMse.toFixed(5)}`,
  );
  console.log(
    `Selector Ablation: Intrinsic weak-joint share=${(selectorAblation.intrinsicWeakJointShare * 100).toFixed(1)}% vs Uniform=${(selectorAblation.uniformWeakJointShare * 100).toFixed(1)}% (+${selectorAblation.competenceGainPp.toFixed(1)} pp competence)`,
  );
  console.log(`RunBundle written to artifacts/runs/s0_latest (SHA256: ${fileHashes['run_report.json'].slice(0, 16)}...)`);

  env.dispose();
  envB.dispose();
}

void main();
