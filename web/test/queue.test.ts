import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { readImport, Verdicts } from '../src/lib/verdicts.svelte';
import type { Bundle, VerdictRecord } from '../src/lib/types';

const PENDING = 'jwst-peculiar:pending:r';
const PENDING_PREFIX = 'jwst-peculiar:pending:r:';
const LOCAL = 'jwst-peculiar:verdicts:r';

function bundle(writable: boolean): Bundle {
  return {
    writable,
    run: { name: 'r' },
    mosaics: {},
    tiles: [
      { key: 'a.png', rank: 1, mosaic: 'm', ra: 1, dec: 2, score: 0.5 },
      { key: 'b.png', rank: 2, mosaic: 'm', ra: 3, dec: 4, score: 0.25 },
    ],
  } as unknown as Bundle;
}

let stored: Map<string, string>;
let posted: string[];
let answer: (key: string) => Response;

beforeEach(() => {
  stored = new Map();
  posted = [];
  vi.stubGlobal('localStorage', {
    get length() {
      return stored.size;
    },
    key: (i: number) => [...stored.keys()][i] ?? null,
    getItem: (k: string) => stored.get(k) ?? null,
    setItem: (k: string, v: string) => stored.set(k, v),
    removeItem: (k: string) => stored.delete(k),
  });
  vi.stubGlobal('addEventListener', () => undefined);
  vi.stubGlobal('fetch', (url: string, init?: { body: string }) => {
    if (url.endsWith('verdicts.json')) {
      return Promise.resolve(new Response('{}', { status: 200 }));
    }
    const { key } = JSON.parse(init?.body ?? '{}') as { key: string };
    posted.push(key);
    return Promise.resolve(answer(key));
  });
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

const ok = () => new Response(JSON.stringify({ saved: '2026-11-13T00:00:00Z' }));
const pendingKeys = () => {
  const keys: string[] = [];
  for (const [k, v] of stored) {
    if (k.startsWith(PENDING_PREFIX)) {
      keys.push((JSON.parse(v) as { key: string }).key);
    } else if (k === PENDING) {
      keys.push(...(JSON.parse(v) as { key: string }[]).map((p) => p.key));
    }
  }
  return keys;
};

describe('the save queue', () => {
  it('drops a refused save and sends the ones behind it', async () => {
    answer = (key) =>
      key === 'a.png'
        ? new Response(JSON.stringify({ error: 'a.png is not a tile here' }), {
            status: 400,
          })
        : ok();
    const v = new Verdicts(bundle(true), '');
    v.update('a.png', { verdict: 'artifact' });
    v.update('b.png', { verdict: 'known' });
    await vi.waitFor(() => {
      expect(posted).toEqual(['a.png', 'b.png']);
    });
    await vi.waitFor(() => {
      expect(v.state).toEqual({
        kind: 'rejected',
        key: 'a.png',
        error: 'a.png is not a tile here',
      });
    });
    expect(pendingKeys()).toEqual([]);
  });

  it('keeps a save the server cannot take yet and sends it again', async () => {
    vi.useFakeTimers();
    let first = true;
    answer = () => {
      const r = first
        ? new Response("Couldn't save it: locked", { status: 500 })
        : ok();
      first = false;
      return r;
    };
    const v = new Verdicts(bundle(true), '');
    v.update('a.png', { verdict: 'artifact' });
    await vi.waitFor(() => {
      expect(v.state).toEqual({
        kind: 'retrying',
        pending: 1,
        inSeconds: 1,
        error: "Couldn't save it: locked",
      });
    });
    expect(pendingKeys()).toEqual(['a.png']);
    await vi.advanceTimersByTimeAsync(1000);
    await vi.waitFor(() => {
      expect(v.state).toEqual({ kind: 'saved', at: '2026-11-13T00:00:00Z' });
    });
    expect(posted).toEqual(['a.png', 'a.png']);
    expect(pendingKeys()).toEqual([]);
  });

  it("replays only this run's saves and keeps the others stored", async () => {
    answer = ok;
    const item = (key: string) => ({ key, verdict: 'known', star: false, note: '' });
    stored.set(PENDING, JSON.stringify([item('x.png'), item('a.png')]));
    const v = new Verdicts(bundle(true), '');
    await v.load();
    await vi.waitFor(() => {
      expect(v.state.kind).toBe('saved');
    });
    expect(posted).toEqual(['a.png']);
    expect(pendingKeys()).toEqual(['x.png']);
    expect(v.get('x.png')).toBeUndefined();
  });

  it('reverts a rejected follow-up edit to the first confirmed save', async () => {
    let releaseFirst: (r: Response) => void = () => undefined;
    let calls = 0;
    vi.stubGlobal('fetch', (url: string) => {
      if (url.endsWith('verdicts.json')) {
        return Promise.resolve(new Response('{}', { status: 200 }));
      }
      calls += 1;
      if (calls === 1) {
        return new Promise<Response>((resolve) => {
          releaseFirst = resolve;
        });
      }
      return Promise.resolve(
        new Response(JSON.stringify({ error: 'bad note' }), { status: 400 }),
      );
    });
    const v = new Verdicts(bundle(true), '');
    v.update('a.png', { verdict: 'interesting' });
    v.update('a.png', { note: 'too long' });
    releaseFirst(ok());
    await vi.waitFor(() => {
      expect(v.state).toEqual({ kind: 'rejected', key: 'a.png', error: 'bad note' });
    });
    expect(v.get('a.png')).toMatchObject({ verdict: 'interesting', note: '' });
  });

  it('keeps an edit queued when the server returns 409 for a stale list rev', async () => {
    vi.useFakeTimers();
    answer = () =>
      new Response(JSON.stringify({ error: 'stale list' }), { status: 409 });
    const b = bundle(true);
    b.run.rev = 'abc123';
    const v = new Verdicts(b, '');
    v.update('a.png', { verdict: 'interesting' });
    await vi.waitFor(() => {
      expect(v.state).toMatchObject({
        kind: 'retrying',
        pending: 1,
        error: 'stale list',
      });
    });
    expect(pendingKeys()).toEqual(['a.png']);
  });

  it('merges cross-tab edits to the same tile without losing notes', async () => {
    vi.useFakeTimers();
    const bodies: Record<string, unknown>[] = [];
    let fail = true;
    vi.stubGlobal('fetch', (url: string, init?: { body: string }) => {
      if (url.includes('verdicts.json')) {
        return Promise.resolve(new Response('{}', { status: 200 }));
      }
      const parsed = JSON.parse(init?.body ?? '{}') as Record<string, unknown>;
      bodies.push(parsed);
      return Promise.resolve(fail ? new Response('locked', { status: 500 }) : ok());
    });
    const tabA = new Verdicts(bundle(true), '');
    const tabB = new Verdicts(bundle(true), '');
    tabA.update('a.png', { verdict: 'interesting' });
    tabB.update('a.png', { note: 'merger?' });
    await vi.waitFor(() => {
      expect(tabA.state.kind).toBe('retrying');
      expect(tabB.state.kind).toBe('retrying');
    });
    fail = false;
    await vi.advanceTimersByTimeAsync(1000);
    await vi.waitFor(() => {
      expect(tabA.state.kind).toBe('saved');
      expect(tabB.state.kind).toBe('saved');
    });
    const lastSaved = bodies[bodies.length - 1];
    expect(lastSaved).toMatchObject({
      key: 'a.png',
      verdict: 'interesting',
      note: 'merger?',
    });
    expect(pendingKeys()).toEqual([]);
  });

  it('drops cleared verdicts on focus refresh and reports orphaned pending keys', async () => {
    let serverRows: Record<string, unknown> = {
      'a.png': {
        verdict: 'interesting',
        star: false,
        note: '',
        updated: '2026-01-01T00:00:00Z',
      },
    };
    vi.stubGlobal('fetch', (url: string) => {
      if (url.includes('verdicts.json')) {
        return Promise.resolve(
          new Response(JSON.stringify(serverRows), { status: 200 }),
        );
      }
      return Promise.resolve(ok());
    });
    stored.set(
      `${PENDING_PREFIX}${encodeURIComponent('gone.png')}`,
      JSON.stringify({ key: 'gone.png', verdict: 'known' }),
    );
    const v = new Verdicts(bundle(true), '');
    await v.load();
    expect(v.state).toMatchObject({ kind: 'orphaned', count: 1, summary: 'gone.png' });
    // Orphaned edit must stay preserved in localStorage (never silently deleted).
    expect(pendingKeys()).toEqual(['gone.png']);
    expect(v.get('a.png')?.verdict).toBe('interesting');
    serverRows = {};
    await v.refreshFromServer();
    expect(v.get('a.png')).toBeUndefined();
  });
});

describe('verdicts kept in the browser', () => {
  const record = (updated: string) => ({
    verdict: 'interesting',
    star: false,
    note: '',
    updated,
  });

  it("counts and exports only this run's tiles", async () => {
    stored.set(
      LOCAL,
      JSON.stringify({ 'a.png': record('2026-01-01T00:00:00Z'), 'z.png': record('x') }),
    );
    const v = new Verdicts(bundle(false), '');
    await v.load();
    expect(v.reviewedCount()).toBe(1);
    expect(v.state).toEqual({ kind: 'local', count: 1 });
    expect(v.toCsv(bundle(false))).toBe(
      'key,rank,mosaic,ra,dec,score,verdict,star,note,updated\n' +
        'a.png,1,m,1,2,0.5,interesting,false,,2026-01-01T00:00:00Z\n',
    );
    v.update('b.png', { star: true });
    // Legacy non-millisecond localStorage verdicts stay counted across later edits.
    expect(v.state).toEqual({ kind: 'local', count: 1 });
    expect(Object.keys(JSON.parse(stored.get(LOCAL) ?? '{}') as object)).toEqual([
      'a.png',
      'z.png',
      'b.png',
    ]);
  });

  it('exports a lone carriage return so Import reads it back', async () => {
    const v = new Verdicts(bundle(false), '');
    await v.load();
    const note = 'one\rtwo';
    v.update('a.png', { verdict: 'known', note });
    const { changes } = readImport(v.toCsv(bundle(false)), new Set(['a.png']));
    expect(changes).toEqual([['a.png', { verdict: 'known', star: false, note }]]);
  });

  it('loads a verdict it does not know as none', async () => {
    vi.stubGlobal('fetch', () =>
      Promise.resolve(
        new Response(JSON.stringify({ 'a.png': { verdict: 'odd', star: true } })),
      ),
    );
    const v = new Verdicts(bundle(true), '');
    await v.load();
    expect(v.get('a.png')).toMatchObject({ verdict: null, star: true });
  });

  it('keeps what another tab saved before its event arrived', async () => {
    const v = new Verdicts(bundle(false), '');
    await v.load();
    stored.set(LOCAL, JSON.stringify({ 'a.png': record('2026-01-01T00:00:00Z') }));
    v.update('b.png', { verdict: 'artifact' });
    const saved = JSON.parse(stored.get(LOCAL) ?? '{}') as Record<
      string,
      { verdict: string }
    >;
    expect(saved['a.png']?.verdict).toBe('interesting');
    expect(saved['b.png']?.verdict).toBe('artifact');
  });

  it('rejects load in writable mode when verdicts.json fails', async () => {
    const sent = vi.fn();
    stored.set(
      PENDING,
      JSON.stringify([{ key: 'a.png', verdict: null, star: true, note: '' }]),
    );
    vi.stubGlobal('fetch', (url: string) => {
      if (url.endsWith('verdicts.json')) {
        return Promise.resolve(
          new Response(JSON.stringify({ error: 'corrupt' }), { status: 500 }),
        );
      }
      sent();
      return Promise.resolve(ok());
    });
    await expect(new Verdicts(bundle(true), '').load()).rejects.toThrow('corrupt');
    expect(sent).not.toHaveBeenCalled();
  });

  it('keeps visitor localStorage verdicts over newer republished copies', async () => {
    stored.set(
      LOCAL,
      JSON.stringify({
        'a.png': record('2026-01-01T00:00:00.000Z'),
        'b.png': record('2026-01-01T00:00:00Z'),
      }),
    );
    const pub = {
      'a.png': {
        verdict: 'known',
        star: false,
        note: '',
        updated: '2026-06-01T00:00:00Z',
      },
      'b.png': {
        verdict: 'artifact',
        star: false,
        note: '',
        updated: '2026-06-01T00:00:00Z',
      },
    };
    vi.stubGlobal('fetch', () => Promise.resolve(new Response(JSON.stringify(pub))));
    const v = new Verdicts(bundle(false), '');
    await v.load();
    expect(v.get('a.png')?.verdict).toBe('interesting');
    // Legacy non-millisecond local copy yields to a newer republished verdict.
    expect(v.get('b.png')?.verdict).toBe('artifact');
    expect(v.state).toEqual({ kind: 'local', count: 1 });
    v.update('b.png', { star: true });
    expect(v.state).toEqual({ kind: 'local', count: 2 });
    const raw = JSON.parse(stored.get(LOCAL) ?? '{}') as Record<
      string,
      { verdict: string }
    >;
    expect(raw['a.png']?.verdict).toBe('interesting');
  });

  it('keeps failed browser edits across later writes and storage events', async () => {
    stored.set(LOCAL, JSON.stringify({ 'a.png': record('2026-01-01T00:00:00.000Z') }));
    let onStorage: ((e: { key: string | null }) => void) | undefined;
    vi.stubGlobal(
      'addEventListener',
      (ev: string, fn: (e: { key: string | null }) => void) => {
        if (ev === 'storage') {
          onStorage = fn;
        }
      },
    );
    const v = new Verdicts(bundle(false), '');
    await v.load();
    let failWrites = true;
    vi.spyOn(localStorage, 'setItem').mockImplementation((k: string, val: string) => {
      if (failWrites) {
        throw new Error('QuotaExceededError');
      }
      stored.set(k, val);
    });
    v.update('a.png', { note: 'long note' });
    expect([v.storageOk, v.hasUnsaved()]).toEqual([false, true]);
    onStorage?.({ key: LOCAL });
    expect(v.get('a.png')?.note).toBe('long note');
    failWrites = false;
    v.update('b.png', { star: true });
    expect([v.storageOk, v.hasUnsaved()]).toEqual([true, false]);
    const saved = JSON.parse(stored.get(LOCAL) ?? '{}') as Record<
      string,
      VerdictRecord
    >;
    expect([saved['a.png']?.note, saved['b.png']?.star]).toEqual(['long note', true]);
  });

  it('retries HTML, 404, and non-JSON 400 from another app', async () => {
    vi.useFakeTimers();
    const v = new Verdicts(bundle(true), '');
    const check = async (n: number, reply: () => Response) => {
      answer = reply;
      if (n === 1) {
        v.update('a.png', { verdict: 'interesting' });
      } else {
        v.retryNow();
      }
      await vi.waitFor(() => {
        expect(posted).toHaveLength(n);
        expect(v.state.kind).toBe('retrying');
      });
      expect(pendingKeys()).toEqual(['a.png']);
    };
    await check(1, () => new Response('<html>wrong app</html>', { status: 200 }));
    await check(2, () => new Response('Not Found', { status: 404 }));
    await check(3, () => new Response('Bad Request', { status: 400 }));
  });
});
