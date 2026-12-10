import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  timeout: 120_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [
    ["list"],
    ["json", { outputFile: "test-results/playwright-e2e.json" }],
  ],
  use: {
    baseURL: process.env.AURA_STUDIO_URL || "http://127.0.0.1:3000",
    channel: process.env.PW_CHANNEL || "msedge",
    headless: true,
    launchOptions: {
      args: [
        "--use-gl=angle",
        "--use-angle=swiftshader",
        "--enable-webgl",
        "--ignore-gpu-blocklist",
      ],
    },
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [
    {
      name: "desktop-1920x1080",
      use: { viewport: { width: 1920, height: 1080 } },
    },
    {
      name: "laptop-1366x768",
      use: { viewport: { width: 1366, height: 768 } },
    },
  ],
});
