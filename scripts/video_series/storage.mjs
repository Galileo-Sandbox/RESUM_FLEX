// Resolve machine-local storage roots from RESUM_FLEX's ignored storage.local.toml.
// Lookup: $RESUM_STORAGE_CONFIG (optional override) -> ~/RESUM_FLEX/storage.local.toml.
import { readFileSync, existsSync, mkdirSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

export function storageRoots() {
  const cfg = process.env.RESUM_STORAGE_CONFIG || join(homedir(), "RESUM_FLEX", "storage.local.toml");
  if (!existsSync(cfg)) throw new Error(`storage config not found: ${cfg}`);
  const roots = {};
  for (const line of readFileSync(cfg, "utf8").split("\n")) {
    const m = line.match(/^\s*([a-z_]+)\s*=\s*"([^"]*)"/);
    if (m) roots[m[1]] = m[2];
  }
  for (const k of ["cache_root", "proofs_root", "media_root"]) if (!roots[k]) throw new Error(`${k} missing in ${cfg}`);
  return roots;
}

export function projectDir(rootKey, name = "visual-redesign") {
  const d = join(storageRoots()[rootKey], name);
  mkdirSync(d, { recursive: true });
  return d;
}
