import type {PolicyMode} from '../sim/viviContract';
import type {ViviSpatialTestbed, TestbedTelemetryView} from '../xr/ViviSpatialTestbed';

const MODE_LABELS: Array<{mode: PolicyMode; label: string}> = [
  {mode: 'babbling', label: 'Babbling S0'},
  {mode: 'reach', label: 'Orient & Reach'},
  {mode: 'home', label: 'Home Hold'},
  {mode: 'rest', label: 'Rest'},
];

/**
 * Accessible, collapsible bottom control dock for desktop & automated verification.
 * Keeps the central 3D viewport unobstructed and avoids backdrop-filter over WebGL.
 */
export class TestbedOverlay {
  private readonly root = document.createElement('div');
  private readonly badge = document.createElement('header');
  private readonly badgeTitle = document.createElement('span');
  private readonly badgeState = document.createElement('span');

  private readonly dockWrapper = document.createElement('section');
  private readonly collapseBtn = document.createElement('button');
  private readonly dockPanel = document.createElement('div');

  private readonly modeBtns = new Map<PolicyMode, HTMLButtonElement>();
  private readonly ghostBtn: HTMLButtonElement;
  private readonly avatarLabel = document.createElement('span');

  private readonly workerReadout = document.createElement('span');
  private readonly esmReadout = document.createElement('span');
  private readonly causalReadout = document.createElement('span');
  private readonly needsReadout = document.createElement('span');
  private readonly touchReadout = document.createElement('span');
  private readonly activeJointReadout = document.createElement('span');

  private collapsed = false;
  private avatarStatusOverride: string | null = null;

  constructor(private readonly testbed: ViviSpatialTestbed) {
    this.root.className = 'vivi-hud-root';
    this.root.setAttribute('aria-label', 'Vivi Embodied Testbed Controls');

    // Top-left minimal spec badge (static indicators only)
    this.badge.className = 'vivi-top-badge';
    this.badgeTitle.className = 'vivi-badge-title';
    this.badgeTitle.textContent = 'Vivi Embodied XR Testbed';
    this.badgeState.className = 'vivi-badge-state';
    this.badgeState.textContent = 'Worker: Initializing';
    this.badge.append(this.badgeTitle, this.badgeState);

    // Bottom-center collapsible dock
    this.dockWrapper.className = 'vivi-dock-wrapper';

    this.collapseBtn.type = 'button';
    this.collapseBtn.className = 'vivi-collapse-btn';
    this.collapseBtn.textContent = 'Hide Controls';
    this.collapseBtn.setAttribute('aria-expanded', 'true');
    this.collapseBtn.addEventListener('click', () => this.toggleCollapsed());

    this.dockPanel.className = 'vivi-dock-panel';

    // Telemetry strip
    const telemetryRow = document.createElement('div');
    telemetryRow.className = 'vivi-telemetry-row';
    telemetryRow.setAttribute('data-testid', 'telemetry-strip');

    this.workerReadout.textContent = '50Hz Rapier: --';
    this.esmReadout.textContent = 'ESM MSE: --';
    this.causalReadout.textContent = 'Causal ∂ŝ/∂a: --';
    this.needsReadout.textContent = 'Needs O/R/A: --';
    this.touchReadout.textContent = 'Touch Max: 0.00';
    this.activeJointReadout.textContent = 'Joint: --';

    telemetryRow.append(
      this.workerReadout,
      this.esmReadout,
      this.causalReadout,
      this.needsReadout,
      this.touchReadout,
      this.activeJointReadout,
    );

    // Controls row 1: Policy modes + stimulus buttons
    const controlsRow = document.createElement('div');
    controlsRow.className = 'vivi-controls-row';

    for (const item of MODE_LABELS) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'vivi-btn';
      btn.textContent = item.label;
      btn.setAttribute('aria-pressed', item.mode === 'babbling' ? 'true' : 'false');
      btn.addEventListener('click', () => this.testbed.setMode(item.mode));
      this.modeBtns.set(item.mode, btn);
      controlsRow.appendChild(btn);
    }

    const audioBtn = this.makeActionButton('Audio Ping', () =>
      this.testbed.triggerAudioCue(),
    );
    const perturbBtn = this.makeActionButton('Perturb Arm', () =>
      this.testbed.perturbArm('left'),
    );
    const touchBtn = this.makeActionButton('Pulse Touch', () =>
      this.testbed.pulseContact(2),
    );
    this.ghostBtn = this.makeActionButton('Collider Ghosts', () => {
      const next = this.ghostBtn.getAttribute('aria-pressed') !== 'true';
      this.testbed.setColliderGhostsVisible(next);
    });
    this.ghostBtn.setAttribute('aria-pressed', 'false');

    const resetBtn = this.makeActionButton('Reset ESM', () =>
      this.testbed.resetAll(),
    );

    controlsRow.append(audioBtn, perturbBtn, touchBtn, this.ghostBtn, resetBtn);

    // Controls row 2: Sliders + Local VRM/GLB loader
    const tuningRow = document.createElement('div');
    tuningRow.className = 'vivi-tuning-row';

    const gainLabel = document.createElement('label');
    gainLabel.className = 'vivi-slider-label';
    const gainText = document.createElement('span');
    gainText.textContent = 'PD Gain: 1.00x';
    const gainInput = document.createElement('input');
    gainInput.type = 'range';
    gainInput.min = '0.3';
    gainInput.max = '2.0';
    gainInput.step = '0.05';
    gainInput.value = '1.0';
    gainInput.setAttribute('aria-label', 'PD Stiffness Gain');
    gainInput.addEventListener('input', () => {
      const val = Number(gainInput.value);
      gainText.textContent = `PD Gain: ${val.toFixed(2)}x`;
      this.testbed.setGainScale(val);
    });
    gainLabel.append(gainText, gainInput);

    const lrLabel = document.createElement('label');
    lrLabel.className = 'vivi-slider-label';
    const lrText = document.createElement('span');
    lrText.textContent = 'ESM LR: 0.08';
    const lrInput = document.createElement('input');
    lrInput.type = 'range';
    lrInput.min = '0.01';
    lrInput.max = '0.24';
    lrInput.step = '0.01';
    lrInput.value = '0.08';
    lrInput.setAttribute('aria-label', 'ESM Learning Rate');
    lrInput.addEventListener('input', () => {
      const val = Number(lrInput.value);
      lrText.textContent = `ESM LR: ${val.toFixed(2)}`;
      this.testbed.setEsmLearningRate(val);
    });
    lrLabel.append(lrText, lrInput);

    const vrmWrapper = document.createElement('label');
    vrmWrapper.className = 'vivi-file-label';
    vrmWrapper.textContent = 'Load .VRM / .GLB';
    const fileInput = document.createElement('input');
    fileInput.type = 'file';
    fileInput.accept = '.vrm,.glb,.gltf,.bin,.png,.jpg,.jpeg,.webp';
    fileInput.multiple = true;
    fileInput.className = 'vivi-sr-input';
    fileInput.addEventListener('change', async () => {
      const files = fileInput.files ? Array.from(fileInput.files) : [];
      fileInput.value = '';
      if (files.length === 0) return;
      this.avatarStatusOverride = `Loading ${files[0].name}...`;
      this.avatarLabel.textContent = this.avatarStatusOverride;
      try {
        await this.testbed.loadAvatarFile(files);
        this.avatarStatusOverride = null;
        this.avatarLabel.title = '';
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        this.avatarStatusOverride = `Load error: ${message}`;
        this.avatarLabel.textContent = this.avatarStatusOverride;
        this.avatarLabel.title = message;
        console.warn('Could not load local VRM/GLB:', err);
      }
    });
    vrmWrapper.appendChild(fileInput);

    this.avatarLabel.className = 'vivi-avatar-name';
    this.avatarLabel.textContent = 'Rig: Procedural DCs_Vivi_n_v01';

    tuningRow.append(gainLabel, lrLabel, vrmWrapper, this.avatarLabel);

    this.dockPanel.append(telemetryRow, controlsRow, tuningRow);
    this.dockWrapper.append(this.collapseBtn, this.dockPanel);
    this.root.append(this.badge, this.dockWrapper);
    document.body.appendChild(this.root);

    window.addEventListener('keydown', this.onKeyDown);
  }

  private onKeyDown = (event: KeyboardEvent): void => {
    if (event.key.toLowerCase() === 'h' && !event.metaKey && !event.ctrlKey) {
      this.toggleCollapsed();
    }
  };

  private makeActionButton(label: string, onClick: () => void): HTMLButtonElement {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'vivi-btn vivi-btn-secondary';
    btn.textContent = label;
    btn.addEventListener('click', onClick);
    return btn;
  }

  private toggleCollapsed(): void {
    this.collapsed = !this.collapsed;
    this.dockPanel.hidden = this.collapsed;
    this.collapseBtn.textContent = this.collapsed ? 'Show Controls' : 'Hide Controls';
    this.collapseBtn.setAttribute('aria-expanded', String(!this.collapsed));
  }

  update(view: TestbedTelemetryView): void {
    document.body.dataset.state = 'running';
    document.body.dataset.worker = view.workerStatus;
    document.body.dataset.mode = view.mode;
    if (view.diagnostics) {
      document.body.dataset.workspace = view.diagnostics.workspace;
      document.body.dataset.steps = String(view.diagnostics.stepCount);
    }

    const workspace = view.diagnostics?.workspace ?? 'Initializing';
    this.badgeState.textContent =
      view.workerStatus === 'ready'
        ? `50 Hz Rapier Ready · ${workspace}`
        : `Worker: ${view.workerStatus}`;

    for (const [m, btn] of this.modeBtns.entries()) {
      const active = m === view.mode;
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', String(active));
    }

    this.ghostBtn.classList.toggle('is-active', view.showColliders);
    this.ghostBtn.setAttribute('aria-pressed', String(view.showColliders));
    this.avatarLabel.textContent = this.avatarStatusOverride ?? `Rig: ${view.avatarName}`;

    if (view.snapshot) {
      this.workerReadout.textContent = `50Hz Rapier: ${view.snapshot.workerStepMs.toFixed(2)} ms`;
      this.activeJointReadout.textContent =
        view.snapshot.activeJointIndex >= 0
          ? `Joint #${view.snapshot.activeJointIndex + 1}/12`
          : 'Joint: Coordinated';
    }

    if (view.diagnostics) {
      const d = view.diagnostics;
      this.esmReadout.textContent = `ESM MSE: ${d.esmMse.toFixed(5)} (${d.esmGainPct.toFixed(1)}% vs persist, ${d.stepCount} steps)`;
      this.causalReadout.textContent = `Causal ∂ŝ/∂a: ${d.causalActionSensitivity.toFixed(4)} (${d.causalRatioPct.toFixed(1)}%)`;
      this.needsReadout.textContent = `Needs O/R/A: ${d.needs[0].toFixed(2)} / ${d.needs[1].toFixed(2)} / ${d.needs[2].toFixed(2)}`;
      this.touchReadout.textContent = `Touch Max: ${d.maxTouch.toFixed(2)}`;
    }
  }

  dispose(): void {
    window.removeEventListener('keydown', this.onKeyDown);
    this.root.remove();
  }
}
