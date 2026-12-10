import { expect, test } from "@playwright/test";

const backend = process.env.AURA_API_URL ?? "http://127.0.0.1:8000";

test("shows measured and indeterminate footprint evidence and the publication policy", async ({ page }, info) => {
  await page.goto("/");
  await expect(page.getByTestId("ws-connection-badge")).toContainText(/CONNECTED/i);
  await page.getByTestId("nav-simulation").click();
  await page.getByLabel("Evaluation diagnostics").check();
  await page.getByTestId("launch-scenario-btn").click();
  const occupancy = page.getByTestId("executed-occupancy-evidence");
  await expect(occupancy).toContainText("Interval initial");
  await expect(occupancy).toContainText("New unknown entry · Indeterminate");
  await occupancy.screenshot({ path: info.outputPath("occupancy-indeterminate.png") });
  await page.getByTestId("nav-planning").click();
  const deadline = page.getByTestId("publication-deadline-evidence");
  await expect(deadline).toContainText("40 ms · Timing observation");
  await deadline.screenshot({ path: info.outputPath("publication-policy.png") });
});

test("separates the historical progress criterion from the corrected evaluator outcome", async ({ page, request }, info) => {
  const response = await request.get(`${backend}/api/v1/experiments?source=phase07r_archived_eval`);
  expect(response.ok()).toBeTruthy();
  const { experiments } = await response.json();
  const moving = experiments.filter((row: { scenario_id: string }) => row.scenario_id === "p5_nom_06_moving_lead_follow__neural_daylight");
  expect(moving).toHaveLength(4);
  await page.goto("/");
  await page.getByTestId("nav-experiments").click();
  await page.locator("select").filter({ has: page.locator("option[value=phase07r_archived_eval]") })
    .selectOption("phase07r_archived_eval");
  for (const row of moving.slice(0, 2)) {
    await page.getByTestId(`exp-row-${row.experiment_id}`).getByRole("checkbox").check();
  }
  await page.getByTestId("exp-compare-btn").click();
  const comparison = page.getByTestId("experiment-comparison-panel");
  const route = comparison.getByTestId("route-evaluation-evidence").first();
  await expect(route).toContainText("Progress ratio");
  await expect(route).toContainText("91.8%");
  await expect(route).toContainText(/Phase 07 progress criterion\s*Met/);
  await expect(route).toContainText(/Frozen evaluator\s*Failed/);
  await expect(comparison.getByTestId("semantic-evaluation-evidence").first()).toContainText("Class-aware precision");
  await route.screenshot({ path: info.outputPath("progress-versus-evaluator.png") });
});
