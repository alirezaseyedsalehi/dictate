/**
 * What the last runs learned about each model, kept between runs.
 *
 * Every run is a fresh process, so without this each transcription rediscovers
 * the same two facts the hard way, one round-trip at a time:
 *
 *   - a model whose free-tier quota is spent (a 429 that says "retry in 21h")
 *     keeps refusing until the reset — asking again costs seconds and, on some
 *     tiers, quota on the next model's behalf;
 *   - a model that rejects thinkingLevel 'minimal' rejects it every time.
 *
 * Losing this file is harmless: the next run simply relearns it.
 */

import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { dirname, join } from 'node:path';

const FILE = process.env.DICTATE_MODEL_MEMORY || join(homedir(), '.cache', 'dictate', 'models.json');

interface ModelFacts {
  /** Epoch ms before which this model is not worth asking (spent quota). */
  skipUntil?: number;
  /** The model rejected thinkingLevel 'minimal'; start at 'low'. */
  noMinimal?: boolean;
}

type Memory = Record<string, ModelFacts>;

function load(): Memory {
  try {
    return JSON.parse(readFileSync(FILE, 'utf8')) as Memory;
  } catch {
    return {};
  }
}

function save(memory: Memory): void {
  try {
    mkdirSync(dirname(FILE), { recursive: true });
    writeFileSync(FILE, JSON.stringify(memory, null, 2));
  } catch {
    // A cache, not state: failing to write it only costs speed next time.
  }
}

function update(model: string, facts: ModelFacts): void {
  const memory = load();
  memory[model] = { ...memory[model], ...facts };
  save(memory);
}

export function isResting(model: string, now = Date.now()): boolean {
  return (load()[model]?.skipUntil ?? 0) > now;
}

export function rejectsMinimal(model: string): boolean {
  return load()[model]?.noMinimal === true;
}

export function rememberNoMinimal(model: string): void {
  update(model, { noMinimal: true });
}

/**
 * Park a model until its quota resets. Google says when ("Please retry in
 * 21h47m13.7s" for the daily cap, "retry in 34s" for the per-minute one); with
 * no such hint, a minute is a safe guess that never hides a model for long.
 */
export function rememberQuotaSpent(model: string, message: string, now = Date.now()): void {
  update(model, { skipUntil: now + retryDelayMs(message) });
}

export function retryDelayMs(message: string): number {
  const m = /retry in\s+(?:(\d+)h)?\s*(?:(\d+)m(?!s))?\s*(?:([\d.]+)s)?/i.exec(message);
  if (!m || (!m[1] && !m[2] && !m[3])) return 60_000;
  const [h, min, s] = [Number(m[1] ?? 0), Number(m[2] ?? 0), Number(m[3] ?? 0)];
  return Math.ceil(((h * 60 + min) * 60 + s) * 1000);
}
