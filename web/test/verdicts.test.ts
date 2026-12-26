import { afterEach, describe, expect, it, vi } from 'vitest';
import { Verdicts, readImport } from '../src/lib/verdicts.svelte';
import { okResponse, stubLocalStorage, testBundle } from './helpers';

const known = new Set(['a.png', 'b.png']);

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('readImport', () => {
  it('only changes the columns a CSV has', () => {
    const text = 'key,star\na.png,TRUE\nb.png,false\nc.png,true\n';
    expect(readImport(text, known)).toEqual({
      changes: [
        ['a.png', { star: true }],
        ['b.png', { star: false }],
      ],
      skipped: 1,
    });
  });

  it('accepts 1 as a truthy star in CSV and JSON', () => {
    expect(readImport('key,star\na.png,1\nb.png,0\n', known).changes).toEqual([
      ['a.png', { star: true }],
      ['b.png', { star: false }],
    ]);
    expect(
      readImport(JSON.stringify({ 'a.png': { star: 1 }, 'b.png': { star: 0 } }), known)
        .changes,
    ).toEqual([
      ['a.png', { star: true }],
      ['b.png', { star: false }],
    ]);
  });

  it('clears an empty verdict and leaves one it does not know', () => {
    const text = 'key,verdict,note\na.png,,"one, two"\nb.png,Maybe,\n';
    expect(readImport(text, known).changes).toEqual([
      ['a.png', { verdict: null, note: 'one, two' }],
      ['b.png', { note: '' }],
    ]);
  });

  it('reads a verdicts.json and drops a note that is not text', () => {
    const text = JSON.stringify({
      'a.png': { verdict: 'known', star: true, note: 5 },
      'b.png': null,
    });
    expect(readImport(text, known)).toEqual({
      changes: [['a.png', { verdict: 'known', star: true }]],
      skipped: 1,
    });
  });

  it('refuses a file with nothing to take', () => {
    expect(() => readImport('key,rank\na.png,1\n', known)).toThrow(
      /needs a key column/u,
    );
  });
});

const makeBundle = (writable: boolean) =>
  testBundle({ writable, id: 'run-1', name: 'Run 1', ra: 0 });

describe('Verdicts', () => {
  it('batches importText into one localStorage write and skips empty no-ops', () => {
    const store = new Map<string, string>();
    const setItem = vi.fn((k: string, v: string) => {
      store.set(k, v);
    });
    stubLocalStorage(store, setItem);
    const v = new Verdicts(makeBundle(false), './run/');
    const res = v.importText('key,verdict,star\na.png,known,1\nb.png,artifact,0\n');
    expect(res).toEqual({ taken: 2, skipped: 0 });
    expect(setItem).toHaveBeenCalledTimes(1);
    expect(v.get('a.png')?.star).toBe(true);
    expect(v.get('b.png')?.verdict).toBe('artifact');
    // Re-importing identical values or empty changes writes nothing.
    setItem.mockClear();
    expect(v.importText('key,verdict\na.png,not_a_verdict\n')).toEqual({
      taken: 0,
      skipped: 1,
    });
    expect(setItem).not.toHaveBeenCalled();
  });

  it('posts only changed fields so concurrent tab edits are not overwritten', async () => {
    stubLocalStorage(new Map());
    const sent: unknown[] = [];
    vi.stubGlobal('fetch', (_url: string, init?: RequestInit) => {
      if (init?.method === 'POST' && typeof init.body === 'string') {
        sent.push(JSON.parse(init.body));
        return Promise.resolve(okResponse());
      }
      return Promise.resolve(new Response('{}'));
    });
    const v = new Verdicts(makeBundle(true), './run/');
    v.update('a.png', { star: true });
    await vi.waitFor(() => {
      expect(sent).toHaveLength(1);
    });
    expect(sent[0]).toEqual({ key: 'a.png', star: true });
  });

  it('neutralises spreadsheet formulas on CSV export and unescapes on import', () => {
    const bundle = makeBundle(false);
    const first = bundle.tiles[0];
    if (!first) {
      throw new Error('missing tile');
    }
    first.dec = -27.5;
    stubLocalStorage(new Map());
    const v = new Verdicts(bundle, './run/');
    v.update('a.png', { note: '=HYPERLINK("http://x")' });
    v.update('b.png', { note: "'=quoted" });
    const csv = v.toCsv(bundle);
    expect(csv).toContain("'=HYPERLINK");
    expect(csv).toContain("''=quoted");
    expect(csv).toContain(',-27.5,');
    const parsed = readImport(csv, known);
    expect(parsed.changes).toEqual([
      ['a.png', { verdict: null, star: false, note: '=HYPERLINK("http://x")' }],
      ['b.png', { verdict: null, star: false, note: "'=quoted" }],
    ]);
  });
});

describe('Verdicts recut and conflict guards', () => {
  it('guards browser-only localStorage verdicts and CSV imports against recut sky shifts', async () => {
    const store = new Map<string, string>();
    stubLocalStorage(store);
    vi.stubGlobal('fetch', () => Promise.resolve(new Response('{}')));
    vi.stubGlobal('addEventListener', () => undefined);

    // Save a local verdict at RA=0, Dec=2, then reopen with a.png shifted by 3.6 arcsec.
    const orig = makeBundle(false);
    const v1 = new Verdicts(orig, './run/');
    v1.update('a.png', { verdict: 'interesting', note: 'first object' });
    const csv = v1.toCsv(orig);

    const recut = makeBundle(false);
    const shifted = recut.tiles[0];
    if (!shifted) {
      throw new Error('missing tile');
    }
    shifted.ra = 0.001;
    const v2 = new Verdicts(recut, './run/');
    await v2.load();
    expect(v2.get('a.png')).toBeUndefined();

    // Importing the old CSV must skip a.png because its sky position moved over 0.3".
    const imp = v2.importText(csv);
    expect(imp).toEqual({ taken: 0, skipped: 1 });
    expect(v2.get('a.png')).toBeUndefined();

    // New tab judges shifted a.png later, then old tab saves b.png without clobbering a.png.
    const t0 = Date.now();
    vi.useFakeTimers();
    try {
      vi.setSystemTime(t0 + 60_000);
      v2.update('a.png', { verdict: 'known', note: 'new object' });
      vi.setSystemTime(t0 + 120_000);
      v1.update('b.png', { star: true });
    } finally {
      vi.useRealTimers();
    }
    const v3 = new Verdicts(recut, './run/');
    await v3.load();
    expect(v3.get('a.png')?.note).toBe('new object');

    // Unlisted tile keeps its stored ra/dec when another list saves.
    const subset = makeBundle(false);
    subset.tiles = subset.tiles.slice(1);
    const vSub = new Verdicts(subset, './run/');
    await vSub.load();
    vSub.update('b.png', { verdict: 'artifact' });
    const raw = JSON.parse(store.get('jwst-peculiar:verdicts:run-1') ?? '{}') as Record<
      string,
      { ra?: number; dec?: number }
    >;
    expect(raw['a.png']?.ra).toBe(0.001);
  });

  it('continues saving healthy fields when one field returns HTTP 409 conflict', async () => {
    stubLocalStorage(new Map());
    const saved: string[] = [];
    vi.stubGlobal('fetch', (_url: string, init?: RequestInit) => {
      if (init?.method === 'POST' && typeof init.body === 'string') {
        const body = JSON.parse(init.body) as { key: string };
        if (body.key === 'a.png') {
          return Promise.resolve(
            new Response(JSON.stringify({ error: 'Field changed. Restart view.' }), {
              status: 409,
            }),
          );
        }
        saved.push(body.key);
        return Promise.resolve(okResponse());
      }
      return Promise.resolve(new Response('{}'));
    });
    const v = new Verdicts(makeBundle(true), './run/');
    v.update('a.png', { verdict: 'interesting' });
    v.update('b.png', { verdict: 'known' });
    await vi.waitFor(() => {
      expect(saved).toEqual(['b.png']);
      expect(v.state.kind).toBe('retrying');
    });
  });
});
