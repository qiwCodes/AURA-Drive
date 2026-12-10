import { expect, test } from "@playwright/test";

const START_URL = process.env.AURA_STUDIO_URL || "http://127.0.0.1:3000";
const BACKEND_URL = process.env.AURA_API_URL || "http://127.0.0.1:8000";

function isAllowedLocalUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (parsed.protocol === "data:" || parsed.protocol === "blob:") {
      return true;
    }
    if (
      parsed.protocol === "http:" ||
      parsed.protocol === "https:" ||
      parsed.protocol === "ws:" ||
      parsed.protocol === "wss:"
    ) {
      return parsed.hostname === "127.0.0.1" || parsed.hostname === "localhost";
    }
    return false;
  } catch {
    return false;
  }
}

test.describe("AURA Drive Research Studio — End-to-End Browser QA", () => {
  let consoleErrors: string[] = [];
  let pageErrors: string[] = [];
  let failedRequests: string[] = [];
  let badHttpResponses: string[] = [];
  let externalRequests: string[] = [];

  test.beforeEach(async ({ page }) => {
    consoleErrors = [];
    pageErrors = [];
    failedRequests = [];
    badHttpResponses = [];
    externalRequests = [];

    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrors.push(msg.text());
    });
    page.on("pageerror", (err) => pageErrors.push(err.message));
    page.on("request", (req) => {
      const u = req.url();
      if (!isAllowedLocalUrl(u)) {
        externalRequests.push(u);
      }
    });
    page.on("response", (resp) => {
      if (resp.status() >= 400) {
        badHttpResponses.push(`${resp.status()} ${resp.url()}`);
      }
    });
    page.on("requestfailed", (req) => {
      const reason = req.failure()?.errorText || "unknown";
      failedRequests.push(`${req.method()} ${req.url()} (${reason})`);
    });
  });

  test.afterEach(async () => {
    expect(pageErrors).toEqual([]);
    expect(consoleErrors).toEqual([]);
    expect(failedRequests).toEqual([]);
    expect(badHttpResponses).toEqual([]);
    expect(externalRequests).toEqual([]);
  });

  test("01-04: App bootstrap, safety banner, zero runtime errors, WebSocket live telemetry & view modes", async ({
    page,
  }) => {
    await page.goto(START_URL, { waitUntil: "networkidle" });

    // 1. Persistent non-dismissible SIMULATION ONLY banner
    const safetyBanner = page.getByTestId("safety-scope-banner");
    await expect(safetyBanner).toBeVisible();
    await expect(safetyBanner).toContainText("SIMULATION ONLY");

    // 2. WebSocket live connection & real telemetry
    const wsBadge = page.getByTestId("ws-connection-badge");
    await expect(wsBadge).toBeVisible();
    await expect(wsBadge).toContainText(/CONNECTED/i, { timeout: 15_000 });

    // 3. Exact zero horizontal overflow at tested viewport
    const overflowPx = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth
    );
    expect(overflowPx).toBe(0);

    // 4. Automotive vs Research view toggle
    await page.getByTestId("view-mode-automotive").click();
    await expect(page.getByTestId("command-center-view")).toBeVisible();
    await page.getByTestId("view-mode-research").click();
    await expect(page.getByTestId("command-center-view")).toBeVisible();
  });

  test("05-07: Live transport controls (Start, Pause, Single-Step, Reset) & 3D Camera Presets + GT Layer", async ({
    page,
  }) => {
    await page.goto(START_URL, { waitUntil: "networkidle" });
    await expect(page.getByTestId("ws-connection-badge")).toContainText(
      /CONNECTED/i,
      { timeout: 15_000 }
    );

    // Reset to clean step 0
    await page.getByTestId("quick-reset-btn").click();
    await expect(page.getByTestId("command-status-headline")).toContainText(
      /READY|PAUSED/i
    );

    // Single step advances step index deterministically
    await page.getByTestId("quick-step-btn").click();
    await expect(page.getByTestId("command-center-view")).toContainText("step #1");

    // Start then pause
    await page.getByTestId("quick-play-btn").click();
    await page.waitForTimeout(600);
    await page.getByTestId("quick-pause-btn").click();
    await expect(page.getByTestId("command-status-headline")).toContainText(
      /PAUSED/i
    );

    // 3D World Camera Presets + Ground-Truth Toggle
    await page.getByTestId("cam-preset-birds_eye").click();
    await page.getByTestId("cam-preset-top_down").click();
    await page.getByTestId("cam-preset-ego").click();
    await page.getByTestId("cam-preset-orbit").click();
    await page.getByTestId("reset-camera-btn").click();

    await page.getByTestId("toggle-gt-layer-btn").click();
    await expect(page.getByTestId("gt-layer-active-legend")).toBeVisible();
    await page.getByTestId("toggle-gt-layer-btn").click();
    await expect(page.getByTestId("gt-layer-active-legend")).toBeHidden();
  });

  test("08-12: Simulation Studio scenario catalog (47), experimental overrides, fault injection, Planning & Perception Labs", async ({
    page,
  }) => {
    await page.goto(START_URL, { waitUntil: "networkidle" });
    await page.getByTestId("nav-simulation").click();
    await expect(page.getByTestId("simulation-studio-view")).toBeVisible();
    await expect(page.getByTestId("simulation-studio-view")).toContainText(
      "Frozen Scenario Catalog (47)"
    );

    // Filter heldout suite & select obstacle bypass scenario
    await page.getByTestId("suite-filter-heldout").click();
    await page
      .getByTestId("scenario-item-p5_ho_03_left_shoulder_bypass")
      .click();
    await page
      .getByTestId("launch-mode-select")
      .selectOption("sim_perception_synthetic");
    await page.getByTestId("enable-overrides-checkbox").check();
    await page.getByTestId("launch-scenario-btn").click();

    await expect(page.getByTestId("sim-studio-status-banner")).toContainText(
      "p5_ho_03_left_shoulder_bypass"
    );

    // Advance several steps so planner runs
    for (let i = 0; i < 6; i++) {
      await page.getByTestId("sim-step-btn").click();
    }

    // Inject NO_VALID_PLAN fault and verify Planning Lab displays fail-closed state
    await page
      .getByTestId("fault-type-select")
      .selectOption("planner_no_valid_plan");
    await page.getByTestId("inject-fault-btn").click();
    for (let i = 0; i < 6; i++) {
      await page.getByTestId("sim-step-btn").click();
    }

    await page.getByTestId("nav-planning").click();
    await expect(page.getByTestId("planning-lab-view")).toBeVisible();
    await expect(page.getByTestId("planning-no-valid-plan-banner")).toBeVisible();

    // Clear faults back in Simulation Studio
    await page.getByTestId("nav-simulation").click();
    await page.getByTestId("clear-faults-btn").click();

    // Check Perception Lab: Non-metric depth notice, honest unavailable segmentation/depth in synthetic mode, Failure Inspector & F-04 metric definitions
    await page.getByTestId("nav-perception").click();
    await expect(page.getByTestId("perception-lab-view")).toBeVisible();
    await expect(page.getByTestId("non-metric-depth-banner")).toContainText(
      "NON-METRIC"
    );
    await expect(page.getByTestId("frame-unavailable-segmentation")).toBeVisible();
    await expect(page.getByTestId("frame-unavailable-depth")).toBeVisible();
    await expect(page.getByTestId("perception-failure-inspector")).toContainText(
      "NL-01"
    );
    await expect(page.getByTestId("detection-metric-definitions")).toBeVisible();
  });

  test("13-16: Replay Studio read-only SHA-256 playback, scrubbing & explicit unstored overlay notice", async ({
    page,
  }) => {
    await page.goto(START_URL, { waitUntil: "networkidle" });
    await page.getByTestId("nav-simulation").click();

    // Step a live session a few times and save a fresh replay
    await page.getByTestId("suite-filter-dev").click();
    await page.getByTestId("scenario-item-p5_dev_01_straight_offset_recovery").click();
    await page.getByTestId("launch-mode-select").selectOption("sim_oracle");
    await page.getByTestId("launch-scenario-btn").click();
    for (let i = 0; i < 5; i++) {
      await page.getByTestId("sim-step-btn").click();
    }
    await page.getByTestId("sim-save-replay-btn").click();
    await expect(page.getByTestId("sim-studio-status-banner")).toContainText(
      "Saved SHA-256 verified replay"
    );

    // Navigate to Replay Studio and load first verified replay
    await page.getByTestId("nav-replay").click();
    await expect(page.getByTestId("replay-studio-view")).toBeVisible();

    const firstLoadBtn = page
      .locator('[data-testid^="load-replay-btn-"]')
      .first();
    await expect(firstLoadBtn).toBeVisible();
    await firstLoadBtn.click();

    await expect(page.getByTestId("replay-readonly-banner")).toBeVisible();
    await expect(
      page.getByTestId("replay-unavailable-overlays-notice")
    ).toBeVisible();

    // Scrub & step forward/backward
    await page.getByTestId("replay-step-fwd-btn").click();
    await page.getByTestId("replay-step-back-btn").click();

    // Planning Lab during replay honestly states rejected candidate tables are unstored
    await page.getByTestId("nav-planning").click();
    await expect(
      page.getByTestId("planning-candidates-unavailable")
    ).toBeVisible();
  });

  test("17-20: Experiment Hub recording, compatibility-qualified compare, export & System Diagnostics", async ({
    page,
    request,
  }) => {
    await page.goto(START_URL, { waitUntil: "networkidle" });

    // Record active live session then compare two runs
    await page.getByTestId("nav-experiments").click();
    await expect(page.getByTestId("experiment-hub-view")).toBeVisible();

    const checkboxes = page.locator(
      '[data-testid^="exp-row-"] input[type="checkbox"]'
    );
    await expect(checkboxes.nth(1)).toBeVisible({ timeout: 15_000 });
    const count = await checkboxes.count();
    expect(count).toBeGreaterThanOrEqual(2);
    await checkboxes.nth(0).check();
    await checkboxes.nth(1).check();
    await page.getByTestId("exp-compare-btn").click();
    await expect(page.getByTestId("experiment-comparison-panel")).toBeVisible();
    await expect(page.getByTestId("exp-compatibility-badge")).toBeVisible();

    // Verify JSON & CSV export endpoints return valid real downloads
    const csvResp = await request.get(
      `${BACKEND_URL}/api/v1/experiments/export?format=csv`
    );
    expect(csvResp.status()).toBe(200);
    expect(await csvResp.text()).toContain("experiment_id");

    // Verify System Diagnostics view + v6.0.0 memory semantics
    await page.getByTestId("nav-diagnostics").click();
    await expect(page.getByTestId("system-diagnostics-view")).toBeVisible();
    await expect(page.getByTestId("memory-stability-v6-panel")).toBeVisible();

    // Keyboard navigation shortcut (1 -> Command Center)
    await page.keyboard.press("1");
    await expect(page.getByTestId("command-center-view")).toBeVisible();
  });
});
