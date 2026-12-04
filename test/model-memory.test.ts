/**
 * The wait time comes from Google's free-form error text, so it is tested
 * against the exact shapes it has been seen in.
 */

import { strict as assert } from 'node:assert';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';

process.env.DICTATE_MODEL_MEMORY = join(mkdtempSync(join(tmpdir(), 'dictate-')), 'models.json');
const mem = await import('../src/model-memory.js');

test('reads the daily-quota wait', () => {
  assert.ok(Math.abs(mem.retryDelayMs('Please retry in 21h47m13.776867308s.') - 78_433_777) <= 1);
});

test('reads a per-minute wait', () => {
  assert.equal(mem.retryDelayMs('Please retry in 34.5s.'), 34_500);
  assert.equal(mem.retryDelayMs('retry in 2m'), 120_000);
});

test('falls back to a minute when there is no hint', () => {
  assert.equal(mem.retryDelayMs('You exceeded your current quota'), 60_000);
});

test('a parked model is skipped until its wait is over', () => {
  const now = 1_000_000;
  mem.rememberQuotaSpent('m', 'retry in 10s', now);
  assert.equal(mem.isResting('m', now + 9_000), true);
  assert.equal(mem.isResting('m', now + 11_000), false);
});

test('remembers a model that rejects minimal thinking', () => {
  assert.equal(mem.rejectsMinimal('x'), false);
  mem.rememberNoMinimal('x');
  assert.equal(mem.rejectsMinimal('x'), true);
});
