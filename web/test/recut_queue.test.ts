import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Verdicts } from '../src/lib/verdicts.svelte';
import type { Bundle } from '../src/lib/types';

const PENDING_PREFIX = 'jwst-peculiar:pending:r:';

function makeBundle(opts: { rev?: string; ra?: number } = {}): Bundle {
  return {
    writable: true,
    run: { name: 'r', ...(opts.rev ? { rev: opts.rev } : {}) },
    mosaics: {},
    tiles: [
      {
        key: 'a.png',
        rank: 1,
        mosaic: 'm',
        ra: opts.ra ?? 1,
        dec: 2,
        score: 0.5,
      },
    ],
  } as unknown as Bundle;
}

const ok = () => new Response(JSON.stringify({ saved: '2026-11-13T00:00:00Z' }));

let stored: Map<string, string>;
let failNextSet = false;

beforeEach(() => {
  stored = new Map();
  failNextSet = false;
  vi.stubGlobal('localStorage', {
    get length() {
      return stored.size;
    },
    key: (i: number) => [...stored.keys()][i] ?? null,
    getItem: (k: string) => stored.get(k) ?? null,
    setItem: (k: string, v: string) => {
      if (failNextSet) {
        failNextSet = false;
        throw new Error('QuotaExceededError');
      }
      stored.set(k, v);
    },
    removeItem: (k: string) => stored.delete(k),
  });
  vi.stubGlobal('addEventListener', () => undefined);
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const pendingKeys = () =>
  [...stored.entries()]
    .filter(([k]) => k.startsWith(PENDING_PREFIX))
    .map(([, v]) => (JSON.parse(v) as { key: string }).key);

describe('recut orphan isolation and quota recovery', () => {
  it('orphans a moved recut key and keeps later edits isolated from it', async () => {
    const sent: Record<string, unknown>[] = [];
    vi.stubGlobal('fetch', (url: string, init?: { body?: string }) => {
      if (url.includes('verdicts.json')) {
        return Promise.resolve(new Response('{}', { status: 200 }));
      }
      sent.push(JSON.parse(init?.body ?? '{}') as Record<string, unknown>);
      return Promise.resolve(ok());
    });
    // Stored edit was for a.png at (1.01, 2.0), but reloaded bundle has a.png at (1.0, 2.0).
    const slotKey = `${PENDING_PREFIX}${encodeURIComponent('a.png')}`;
    stored.set(
      slotKey,
      JSON.stringify({ key: 'a.png', verdict: 'artifact', ra: 1.01, dec: 2.0 }),
    );
    const v = new Verdicts(makeBundle(), '');
    await v.load();
    expect(v.state).toMatchObject({ kind: 'orphaned', count: 1, summary: 'a.png' });
    expect(sent).toEqual([]);
    expect(pendingKeys()).toEqual(['a.png']);

    // Editing the new object at the reused key must not inherit or delete the orphan.
    v.update('a.png', { star: true });
    await vi.waitFor(() => {
      expect(sent).toHaveLength(1);
    });
    expect(sent[0]).toEqual({ key: 'a.png', star: true });
    expect(JSON.parse(stored.get(slotKey) ?? '{}')).toMatchObject({
      key: 'a.png',
      verdict: 'artifact',
      ra: 1.01,
    });
  });

  it('prevents a new-rev tab from clearing an old-rev tab retrying a moved key', async () => {
    vi.useFakeTimers();
    const bodies: Record<string, unknown>[] = [];
    vi.stubGlobal('fetch', (url: string, init?: { body?: string }) => {
      if (url.includes('verdicts.json')) {
        return Promise.resolve(new Response('{}', { status: 200 }));
      }
      const body = JSON.parse(init?.body ?? '{}') as Record<string, unknown>;
      bodies.push(body);
      if (body['rev'] === 'old') {
        return Promise.resolve(
          new Response(JSON.stringify({ error: 'stale rev' }), { status: 409 }),
        );
      }
      return Promise.resolve(ok());
    });
    const tabA = new Verdicts(makeBundle({ rev: 'old', ra: 1.01 }), '');
    const tabB = new Verdicts(makeBundle({ rev: 'new', ra: 1.0 }), '');
    await tabA.load();
    await tabB.load();
    tabA.update('a.png', { verdict: 'artifact' });
    await vi.waitFor(() => {
      expect(tabA.state.kind).toBe('retrying');
    });

    tabB.update('a.png', { star: true });
    await vi.waitFor(() => {
      expect(bodies.some((b) => b['rev'] === 'new')).toBe(true);
    });
    expect(bodies.find((b) => b['rev'] === 'new')).toEqual({
      key: 'a.png',
      star: true,
      rev: 'new',
    });

    await vi.advanceTimersByTimeAsync(1100);
    expect(tabA.state.kind).toBe('retrying');
    expect(pendingKeys()).toEqual(['a.png']);
  });

  it('removes a stale persisted slot after a quota failure when a newer edit saves', async () => {
    vi.useFakeTimers();
    let online = false;
    const bodies: Record<string, unknown>[] = [];
    vi.stubGlobal('fetch', (url: string, init?: { body?: string }) => {
      if (url.includes('verdicts.json')) {
        return Promise.resolve(new Response('{}', { status: 200 }));
      }
      if (!online) {
        return Promise.reject(new Error('offline'));
      }
      bodies.push(JSON.parse(init?.body ?? '{}') as Record<string, unknown>);
      return Promise.resolve(ok());
    });
    const v = new Verdicts(makeBundle(), '');
    await v.load();
    v.update('a.png', { verdict: 'interesting' });
    await vi.waitFor(() => {
      expect(v.state.kind).toBe('retrying');
    });
    expect(pendingKeys()).toEqual(['a.png']);

    failNextSet = true;
    v.update('a.png', { verdict: 'known' });
    await vi.waitFor(() => {
      expect(v.state).toMatchObject({ kind: 'retrying', inSeconds: 2 });
    });

    online = true;
    await vi.advanceTimersByTimeAsync(2100);
    await vi.waitFor(() => {
      expect(v.state.kind).toBe('saved');
    });
    expect(bodies).toEqual([{ key: 'a.png', verdict: 'known' }]);
    expect(pendingKeys()).toEqual([]);
  });

  it('persists edits on an orphaned tile in a secondary slot across reload', async () => {
    let online = false;
    const sent: Record<string, unknown>[] = [];
    vi.stubGlobal('fetch', (url: string, init?: { body?: string }) => {
      if (url.includes('verdicts.json')) {
        return Promise.resolve(new Response('{}', { status: 200 }));
      }
      if (!online) {
        return Promise.reject(new Error('offline'));
      }
      sent.push(JSON.parse(init?.body ?? '{}') as Record<string, unknown>);
      return Promise.resolve(ok());
    });
    const orphanKey = `${PENDING_PREFIX}${encodeURIComponent('a.png')}`;
    stored.set(
      orphanKey,
      JSON.stringify({ key: 'a.png', verdict: 'artifact', ra: 1.01, dec: 2.0 }),
    );
    const tab1 = new Verdicts(makeBundle(), '');
    await tab1.load();
    tab1.update('a.png', { star: true });
    await vi.waitFor(() => {
      expect(tab1.state.kind).toBe('retrying');
    });
    expect(stored.size).toBe(2);

    online = true;
    const tab2 = new Verdicts(makeBundle(), '');
    await tab2.load();
    await vi.waitFor(() => {
      expect(tab2.hasUnsaved()).toBe(false);
    });
    expect(sent).toEqual([{ key: 'a.png', star: true }]);
    expect([...stored.keys()]).toEqual([orphanKey]);
  });
});

describe('quota and multi-tab recovery', () => {
  it('preserves another tab note after merge + quota failure and on first-write quota failure', async () => {
    vi.useFakeTimers();
    let online = false;
    const bodies: Record<string, unknown>[] = [];
    vi.stubGlobal('fetch', (url: string, init?: { body?: string }) => {
      if (url.includes('verdicts.json')) {
        return Promise.resolve(new Response('{}', { status: 200 }));
      }
      if (!online) {
        return Promise.reject(new Error('offline'));
      }
      bodies.push(JSON.parse(init?.body ?? '{}') as Record<string, unknown>);
      return Promise.resolve(ok());
    });
    const tabA = new Verdicts(makeBundle(), '');
    const tabB = new Verdicts(makeBundle(), '');
    await tabA.load();
    await tabB.load();

    // Case M-2: Tab B writes note, Tab A merges verdict, then Tab A hits quota on update.
    tabB.update('a.png', { note: 'keep-me' });
    tabA.update('a.png', { verdict: 'interesting' });
    await vi.waitFor(() => {
      expect(tabA.state.kind).toBe('retrying');
    });
    failNextSet = true;
    tabA.update('a.png', { verdict: 'known' });
    await vi.waitFor(() => {
      expect(tabA.state).toMatchObject({ kind: 'retrying', inSeconds: 2 });
    });

    online = true;
    await vi.advanceTimersByTimeAsync(2100);
    await vi.waitFor(() => {
      expect(tabA.state.kind).toBe('saved');
    });
    expect(bodies[bodies.length - 1]).toEqual({
      key: 'a.png',
      note: 'keep-me',
      verdict: 'known',
    });
    expect(pendingKeys()).toEqual([]);

    // Case M-3: First-write quota failure over another tab's slot sends local edit.
    online = false;
    bodies.length = 0;
    const tabC = new Verdicts(makeBundle(), '');
    const tabD = new Verdicts(makeBundle(), '');
    await tabC.load();
    await tabD.load();
    tabC.update('a.png', { verdict: 'artifact' });
    await vi.waitFor(() => {
      expect(tabC.state.kind).toBe('retrying');
    });
    failNextSet = true;
    tabD.update('a.png', { verdict: 'known' });
    await vi.waitFor(() => {
      expect(tabD.state.kind).toBe('retrying');
    });
    online = true;
    await vi.advanceTimersByTimeAsync(1100);
    await vi.waitFor(() => {
      expect(tabD.state.kind).toBe('saved');
    });
    expect(bodies).toContainEqual({ key: 'a.png', verdict: 'known' });
  });

  it('does not let a note-only edit revert another tab newer verdict during outage or backoff', async () => {
    vi.useFakeTimers();
    let online = false;
    const bodies: Record<string, unknown>[] = [];
    vi.stubGlobal('fetch', (url: string, init?: { body?: string }) => {
      if (url.includes('verdicts.json')) {
        return Promise.resolve(new Response('{}', { status: 200 }));
      }
      if (!online) {
        return Promise.reject(new Error('offline'));
      }
      bodies.push(JSON.parse(init?.body ?? '{}') as Record<string, unknown>);
      return Promise.resolve(ok());
    });
    const tabA = new Verdicts(makeBundle(), '');
    const tabB = new Verdicts(makeBundle(), '');
    await tabA.load();
    await tabB.load();

    // Outage case: A sets interesting, B sets artifact, A adds note -> artifact + note.
    tabA.update('a.png', { verdict: 'interesting' });
    await vi.waitFor(() => {
      expect(tabA.state.kind).toBe('retrying');
    });
    tabB.update('a.png', { verdict: 'artifact' });
    await vi.waitFor(() => {
      expect(tabB.state.kind).toBe('retrying');
    });
    tabA.update('a.png', { note: 'arc' });
    await vi.waitFor(() => {
      expect(tabA.state).toMatchObject({ kind: 'retrying', inSeconds: 2 });
    });
    online = true;
    await vi.advanceTimersByTimeAsync(2100);
    await vi.waitFor(() => {
      expect(tabA.state.kind).toBe('saved');
    });
    expect(bodies[bodies.length - 1]).toEqual({
      key: 'a.png',
      verdict: 'artifact',
      note: 'arc',
    });

    // Backoff case: A sets artifact offline; B comes online, saves known (clears slot);
    // A adds note during backoff -> must send note only, not stale artifact.
    online = false;
    bodies.length = 0;
    tabA.update('a.png', { verdict: 'artifact' });
    await vi.waitFor(() => {
      expect(tabA.state.kind).toBe('retrying');
    });
    online = true;
    tabB.update('a.png', { verdict: 'known' });
    await vi.waitFor(() => {
      expect(tabB.state.kind).toBe('saved');
    });
    expect(pendingKeys()).toEqual([]);

    tabA.update('a.png', { note: 'late-note' });
    await vi.waitFor(() => {
      expect(tabA.state.kind).toBe('saved');
    });
    expect(bodies[bodies.length - 1]).toEqual({ key: 'a.png', note: 'late-note' });
  });

  it('does not resurrect a replaced verdict when a slot is cleared and recreated', async () => {
    vi.useFakeTimers();
    let online = false;
    const bodies: Record<string, unknown>[] = [];
    vi.stubGlobal('fetch', (url: string, init?: { body?: string }) => {
      if (url.includes('verdicts.json')) {
        return Promise.resolve(new Response('{}', { status: 200 }));
      }
      if (!online) {
        return Promise.reject(new Error('offline'));
      }
      bodies.push(JSON.parse(init?.body ?? '{}') as Record<string, unknown>);
      return Promise.resolve(ok());
    });
    const tabA = new Verdicts(makeBundle(), '');
    const tabB = new Verdicts(makeBundle(), '');
    await tabA.load();
    await tabB.load();

    // 1. Offline, A sets artifact and backs off.
    tabA.update('a.png', { verdict: 'artifact' });
    await vi.waitFor(() => {
      expect(tabA.state.kind).toBe('retrying');
    });
    // 2. Online, B saves known and clears the slot.
    online = true;
    tabB.update('a.png', { verdict: 'known' });
    await vi.waitFor(() => {
      expect(tabB.state.kind).toBe('saved');
    });
    // 3. Offline, B recreates the slot with note only.
    online = false;
    tabB.update('a.png', { note: 'recreated' });
    await vi.waitFor(() => {
      expect(tabB.state.kind).toBe('retrying');
    });
    // 4. Online, advance 1s so A's timer fires first; no body may contain artifact.
    online = true;
    await vi.advanceTimersByTimeAsync(1100);
    await vi.waitFor(() => {
      expect(tabA.state.kind).toBe('saved');
      expect(tabB.state.kind).toBe('saved');
    });
    expect(bodies.some((b) => b['verdict'] === 'artifact')).toBe(false);
    expect(bodies).toContainEqual({ key: 'a.png', note: 'recreated' });
  });
});
