import { createHash } from "node:crypto";
import { mkdir, writeFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { chromium, expect } from "@playwright/test";

const out = new URL("../../reports/assets/phase07/demos/", import.meta.url);
const studio = process.env.AURA_STUDIO_URL ?? "http://127.0.0.1:3000";
const api = process.env.AURA_API_URL ?? "http://127.0.0.1:8000";
const browser = await chromium.launch({
  channel: process.env.PW_CHANNEL ?? "msedge",
  args: ["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
});
const page = await browser.newPage({ viewport: { width: 1440, height: 900 } });
const demos = [];
const id = (value) => page.getByTestId(value);
const open = (tab) => id(`nav-${tab}`).click();
const visible = (testId) => expect(id(testId)).toBeVisible({ timeout: 20_000 });
const contains = (testId, value) => expect(id(testId)).toContainText(value, { timeout: 20_000 });

async function capture(name, state, anchor) {
  if (anchor) await id(anchor).scrollIntoViewIfNeeded();
  const filename = `${String(demos.length + 1).padStart(2, "0")}_${name}.png`;
  const buffer = await page.screenshot({ path: fileURLToPath(new URL(filename, out)), animations: "disabled" });
  demos.push({ filename, asserted_state: state, viewport: page.viewportSize(),
               sha256: createHash("sha256").update(buffer).digest("hex") });
  console.log(filename, state);
}

await mkdir(out, { recursive: true });
try {
  await page.goto(studio);
  await contains("ws-connection-badge", /CONNECTED/i);
  await contains("safety-scope-banner", "SIMULATION ONLY");
  await capture("command_center", "Connected and simulation-only");
  await id("view-mode-automotive").click();
  await visible("command-center-view");
  await capture("automotive_view", "Automotive Command Center visible");
  await id("view-mode-research").click();
  await id("toggle-gt-layer-btn").click();
  await visible("gt-layer-active-legend");
  await capture("separate_ground_truth", "Ground truth labelled as a separate layer");
  await id("toggle-gt-layer-btn").click();

  await open("simulation");
  await contains("simulation-studio-view", "Frozen Scenario Catalog (47)");
  await capture("scenario_catalog", "47 frozen scenarios available");
  const active = page.getByLabel("Active inspection profile");
  await active.selectOption("full_research");
  await expect(active).toHaveValue("full_research");
  await capture("full_research", "Full research inspection selected");
  await active.selectOption("lightweight");
  await expect(active).toHaveValue("lightweight");
  await capture("lightweight", "Lightweight inspection selected");
  await id("sim-reset-btn").click();
  await contains("simulation-studio-view", "step #0");
  await id("sim-step-btn").click();
  await expect(active).toHaveValue("lightweight");
  await contains("simulation-studio-view", "step #1");
  await capture("lightweight_step", "Step 1 with lightweight inspection");

  await id("suite-filter-heldout").click();
  await id("scenario-item-p5_ho_03_left_shoulder_bypass").click();
  await id("launch-mode-select").selectOption("sim_perception_synthetic");
  await page.locator("label").filter({ has: page.getByText("Inspection Profile", { exact: true }) })
    .locator("select").selectOption("lightweight");
  await id("launch-scenario-btn").click();
  await contains("sim-studio-status-banner", "p5_ho_03_left_shoulder_bypass");
  await expect(active).toHaveValue("lightweight");
  await capture("heldout_synthetic", "Held-out bypass launched in lightweight mode");
  await id("fault-type-select").selectOption("planner_no_valid_plan");
  await id("inject-fault-btn").click();
  await contains("sim-studio-status-banner", /fault/i);
  await capture("fault_injected", "Planner fault injection acknowledged", "sim-studio-status-banner");
  for (let i = 0; i < 12; i++) await id("sim-step-btn").click();
  await open("planning");
  await visible("planning-no-valid-plan-banner");
  await capture("fail_closed", "Planning Lab shows NO_VALID_PLAN", "planning-no-valid-plan-banner");

  await open("perception");
  await contains("non-metric-depth-banner", "NON-METRIC");
  await capture("relative_depth", "Depth visibly labeled non-metric", "non-metric-depth-banner");
  await visible("detection-metric-definitions");
  await capture("detection_denominators", "Detection metric definitions visible", "detection-metric-definitions");

  await open("simulation");
  const saving = page.waitForResponse((response) => response.url().endsWith("/api/v1/replays/save") && response.ok());
  await id("sim-save-replay-btn").click();
  const saved = await (await saving).json();
  await contains("sim-studio-status-banner", "Saved SHA-256 verified replay");
  await capture("replay_saved", "Replay digest acknowledged", "sim-studio-status-banner");
  await open("replay");
  await id(`load-replay-btn-${saved.replay_id.split("/").at(-1)}`).click();
  await contains("replay-readonly-banner", "Inspection at export: lightweight");
  await capture("replay_provenance", "Read-only replay shows lightweight export metadata");
  await id("replay-step-fwd-btn").click();
  await visible("replay-unavailable-overlays-notice");
  await capture("replay_overlay_limits", "Unstored overlays explicitly unavailable", "replay-unavailable-overlays-notice");
  await open("planning");
  await visible("planning-candidates-unavailable");
  await capture("replay_plan_limits", "Replay planning candidates labeled unrecorded", "planning-candidates-unavailable");

  await open("experiments");
  await page.locator("select").filter({ has: page.locator('option[value="phase07_archived_eval"]') })
    .selectOption("phase07_archived_eval");
  const response = await page.request.get(`${api}/api/v1/experiments?source=phase07_archived_eval`);
  if (!response.ok()) throw new Error(`Phase 07 experiment query failed with HTTP ${response.status()}`);
  const { experiments } = await response.json();
  const current = experiments.find((run) => run.metrics_json.profile_provenance);
  const [first, second] = experiments.filter((run) => run.scenario_id === current?.scenario_id &&
    run.metrics_json.artifact_sha256 === current?.metrics_json.artifact_sha256);
  if (!first || !second) throw new Error("A matching pair of Phase 07 experiment rows is required");
  await visible(`exp-row-${first.experiment_id}`);
  await capture("ablation_archive", "Measured Phase 07 ablation rows shown");
  for (const run of [first, second]) await id(`exp-row-${run.experiment_id}`).getByRole("checkbox").check();
  await id("exp-compare-btn").click();
  await contains("exp-compatibility-badge", "DIRECTLY COMPARABLE");
  await contains("experiment-comparison-panel", first.metrics_json.profile);
  await capture("ablation_comparison", "Same-scenario profiles compared with compatibility status", "experiment-comparison-panel");

  await open("diagnostics");
  await visible("memory-stability-v6-panel");
  await capture("memory_diagnostics", "Memory stability methodology visible", "memory-stability-v6-panel");
  await page.setViewportSize({ width: 1280, height: 720 });
  await open("simulation");
  await visible("simulation-studio-view");
  await expect.poll(() => page.evaluate(() => document.documentElement.scrollWidth)).toBe(1280);
  await capture("compact_viewport", "1280 px viewport has no horizontal overflow");

  if (demos.length !== 20) throw new Error(`Expected 20 demos, got ${demos.length}`);
  await writeFile(new URL("../phase07_demos_manifest.json", out), JSON.stringify({
    provenance: "SIMULATION_ONLY_EXPERIMENTAL_RESEARCH", recorded_utc: new Date().toISOString(), demos,
  }, null, 2) + "\n");
} finally {
  await browser.close();
}
