import { vi } from 'vitest';
import type { Bundle } from '../src/lib/types';

export const okResponse = (): Response =>
  new Response(JSON.stringify({ saved: '2026-11-13T00:00:00Z' }));

export function stubLocalStorage(
  stored: Map<string, string>,
  onSet?: (key: string, val: string) => void,
): void {
  vi.stubGlobal('localStorage', {
    get length() {
      return stored.size;
    },
    key: (i: number) => [...stored.keys()][i] ?? null,
    getItem: (k: string) => stored.get(k) ?? null,
    setItem: (k: string, v: string) => {
      if (onSet) {
        onSet(k, v);
        return;
      }
      stored.set(k, v);
    },
    removeItem: (k: string) => stored.delete(k),
  });
}

export function pendingKeysIn(
  stored: ReadonlyMap<string, string>,
  prefix: string,
  legacyKey?: string,
): string[] {
  const keys: string[] = [];
  for (const [k, v] of stored) {
    if (k.startsWith(prefix)) {
      keys.push((JSON.parse(v) as { key: string }).key);
    } else if (legacyKey && k === legacyKey) {
      keys.push(...(JSON.parse(v) as { key: string }[]).map((p) => p.key));
    }
  }
  return keys;
}

export function testBundle(
  opts: {
    writable?: boolean;
    id?: string;
    name?: string;
    rev?: string;
    single?: boolean;
    ra?: number;
  } = {},
): Bundle {
  const tiles = [
    {
      key: 'a.png',
      rank: 1,
      score: 0.5,
      mosaic: 'm',
      x0: 0,
      y0: 0,
      size: 10,
      ra: opts.ra ?? 1,
      dec: 2,
    },
  ];
  if (!opts.single) {
    tiles.push({
      key: 'b.png',
      rank: 2,
      score: 0.25,
      mosaic: 'm',
      x0: 0,
      y0: 0,
      size: 10,
      ra: 3,
      dec: 4,
    });
  }
  return {
    version: 1,
    writable: opts.writable ?? true,
    run: {
      name: opts.name ?? 'r',
      created: '2026-01-01T00:00:00Z',
      ...(opts.id ? { id: opts.id } : {}),
      ...(opts.rev ? { rev: opts.rev } : {}),
    },
    mosaics: {},
    tiles,
  };
}
