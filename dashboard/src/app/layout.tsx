import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AURA Drive Research Studio — Simulation Only",
  description:
    "Interactive 3D Autonomous Driving Visualization, Perception/Planning Labs & Full-Stack Research Studio (SIMULATION ONLY — EXPERIMENTAL RESEARCH)",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="antialiased">{children}</body>
    </html>
  );
}
