import { expect, test } from "@playwright/test";

test("select and change a live inspection profile", async ({ page }) => {
  await page.goto("/");
  await expect(page.getByTestId("ws-connection-badge")).toContainText(/CONNECTED/i);
  await page.getByTestId("nav-simulation").click();

  const activeProfile = page.getByLabel("Active inspection profile");
  await activeProfile.selectOption("full_research");
  await expect(activeProfile).toHaveValue("full_research");
  await activeProfile.selectOption("lightweight");
  await expect(activeProfile).toHaveValue("lightweight");
  await page.getByTestId("sim-step-btn").click();
  await expect(activeProfile).toBeEnabled();
  await expect(activeProfile).toHaveValue("lightweight");
  await activeProfile.selectOption("full_research");
  await expect(activeProfile).toHaveValue("full_research");
});
