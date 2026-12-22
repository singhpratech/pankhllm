#!/usr/bin/env node
// Resolves the prebuilt binary for this platform (installed as an optional dependency,
// the same way esbuild and biome ship) and runs it with the given arguments.
"use strict";
const { spawnSync } = require("node:child_process");
const path = require("node:path");
const fs = require("node:fs");

const exe = process.platform === "win32" ? "pankhllm.exe" : "pankhllm";
const pkg = `@pankhllm/${process.platform}-${process.arch}`;

function locate() {
  if (process.env.PANKHLLM_BINARY) return process.env.PANKHLLM_BINARY;
  try {
    return require.resolve(`${pkg}/bin/${exe}`);
  } catch {}
  // Local builds: packaging/npm/dist/@pankhllm/<platform>/bin/<exe>
  const local = path.join(__dirname, "..", "..", "dist", pkg, "bin", exe);
  if (fs.existsSync(local)) return local;
  console.error(`pankhllm: no prebuilt binary for ${process.platform}-${process.arch}. Install ${pkg}, set PANKHLLM_BINARY, or 'cargo install pankhllm'.`);
  process.exit(1);
}

const r = spawnSync(locate(), process.argv.slice(2), { stdio: "inherit" });
if (r.error) {
  console.error(`pankhllm: ${r.error.message}`);
  process.exit(1);
}
process.exit(r.status === null ? 1 : r.status);
