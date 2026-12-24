import { VERDICTS, type Bundle, type Verdict, type VerdictRecord } from './types';

export type Change = Partial<Pick<VerdictRecord, 'verdict' | 'star' | 'note'>>;
export type Pending = Change & { key: string; ra?: number; dec?: number };

export function movedOver(
  ra1: number,
  dec1: number,
  ra2: number,
  dec2: number,
  maxArcsec = 0.3,
): boolean {
  const cos = Math.cos((((dec1 + dec2) / 2) * Math.PI) / 180);
  let dra = Math.abs(ra1 - ra2) % 360;
  if (dra > 180) {
    dra = 360 - dra;
  }
  return Math.hypot(dra * cos, dec1 - dec2) * 3600 > maxArcsec;
}

function finiteCoord(v: unknown): number | undefined {
  if (typeof v === 'number') {
    return Number.isFinite(v) ? v : undefined;
  }
  if (typeof v === 'string' && v.trim() !== '') {
    const n = Number(v);
    return Number.isFinite(n) ? n : undefined;
  }
  return undefined;
}

export function recordMoved(
  rec: Record<string, unknown>,
  pos: [number, number] | undefined,
): boolean {
  if (!pos) {
    return false;
  }
  const ra = finiteCoord(rec['ra']);
  const dec = finiteCoord(rec['dec']);
  return ra !== undefined && dec !== undefined && movedOver(ra, dec, pos[0], pos[1]);
}

const FORMULA_SAFE = /^'*[=+\-@\t\r]/u;
const FORMULA_QUOTED = /^'+[=+\-@\t\r]/u;
export const csvSafe = (s: string): string => (FORMULA_SAFE.test(s) ? `'${s}` : s);
const csvUnescape = (s: string) => (FORMULA_QUOTED.test(s) ? s.slice(1) : s);

export const isVerdict = (x: unknown): x is Verdict => VERDICTS.some((d) => d.id === x);

export function readJson(key: string): unknown {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

export function readPendingSlot(
  key: string,
): { status: 'missing' } | { status: 'error' } | { status: 'ok'; item: Pending } {
  try {
    const raw = localStorage.getItem(key);
    if (raw === null) {
      return { status: 'missing' };
    }
    const parsed = JSON.parse(raw) as Pending | null;
    if (!parsed || typeof parsed !== 'object' || typeof parsed.key !== 'string') {
      return { status: 'error' };
    }
    return { status: 'ok', item: parsed };
  } catch {
    return { status: 'error' };
  }
}

export function writeJson(key: string, value: unknown): boolean {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}

export function removeKey(key: string): void {
  try {
    if (typeof localStorage.removeItem === 'function') {
      localStorage.removeItem(key);
    }
  } catch {
    // Storage may be unavailable in restricted contexts.
  }
}

export function storageKeys(): string[] {
  try {
    if (
      typeof localStorage.length !== 'number' ||
      typeof localStorage.key !== 'function'
    ) {
      return [];
    }
    const keys: string[] = [];
    for (let i = 0; i < localStorage.length; i++) {
      const k = localStorage.key(i);
      if (k !== null) {
        keys.push(k);
      }
    }
    return keys;
  } catch {
    return [];
  }
}

function parseCsv(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = '';
  let quoted = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text.charAt(i);
    if (quoted) {
      if (ch === '"' && text[i + 1] === '"') {
        cell += '"';
        i++;
      } else if (ch === '"') {
        quoted = false;
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      quoted = true;
    } else if (ch === ',') {
      row.push(cell);
      cell = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') {
        i++;
      }
      rows.push([...row, cell]);
      row = [];
      cell = '';
    } else {
      cell += ch;
    }
  }
  return [...rows, [...row, cell]];
}

/**
 * This returns only the fields that a record really has, so a file without a column
 * leaves it alone.
 */
function changeOf(r: Record<string, unknown>): Change {
  const out: Change = {};
  if (r['verdict'] === null || r['verdict'] === '') {
    out.verdict = null;
  } else if (isVerdict(r['verdict'])) {
    out.verdict = r['verdict'];
  }
  const star = r['star'];
  if (star !== undefined) {
    // verdicts.csv writes 1/0, Export writes true/false, and a spreadsheet may
    // save TRUE.
    out.star =
      star === true ||
      star === 1 ||
      (typeof star === 'string' && /^(?:true|1)$/iu.test(star.trim()));
  }
  if (typeof r['note'] === 'string') {
    out.note = r['note'];
  }
  return out;
}

/** This returns the rows of a CSV from Export by key. */
function csvRecords(text: string): [string, Record<string, string>][] {
  const rows = parseCsv(text);
  const head = rows.shift() ?? [];
  const k = head.indexOf('key');
  const fields = ['verdict', 'star', 'note'].filter((f) => head.includes(f));
  if (k < 0 || !fields.length) {
    throw new Error(
      `The file needs a key column and one of verdict, star, and note. Its header is ${head.join(', ').slice(0, 80)}`,
    );
  }
  const cols = [...fields, ...['ra', 'dec'].filter((f) => head.includes(f))];
  return rows.flatMap((r): [string, Record<string, string>][] => {
    const rawKey = r[k];
    if (!rawKey) {
      return [];
    }
    const vals = cols.map((f): [string, string] => {
      const raw = r[head.indexOf(f)] ?? '';
      return [f, f === 'note' ? csvUnescape(raw) : raw];
    });
    return [[csvUnescape(rawKey), Object.fromEntries(vals)]];
  });
}

/**
 * This reads what a CSV from Export or a verdicts.json changes for the tiles that
 * `known` holds. Records for any other tile, or for a tile whose sky position moved
 * past the tolerance, are counted and left out.
 */
export function readImport(
  text: string,
  known: ReadonlySet<string>,
  coords?: ReadonlyMap<string, [number, number]>,
): { changes: [string, Change][]; skipped: number } {
  const trimmed = text.trim();
  const records: [string, unknown][] = trimmed.startsWith('{')
    ? Object.entries(JSON.parse(trimmed) as Record<string, unknown>)
    : csvRecords(trimmed);
  const changes = records.flatMap(([key, r]): [string, Change][] => {
    if (!known.has(key) || typeof r !== 'object' || r === null) {
      return [];
    }
    const rec = r as Record<string, unknown>;
    if (coords && recordMoved(rec, coords.get(key))) {
      return [];
    }
    return [[key, changeOf(rec)]];
  });
  return { changes, skipped: records.length - changes.length };
}

/** This reads what the server said went wrong from its JSON error or plain text. */
export async function responseReason(res: Response): Promise<string> {
  const text = await res.text().catch(() => '');
  try {
    const { error } = JSON.parse(text) as { error?: unknown };
    if (typeof error === 'string') {
      return error;
    }
  } catch {
    // The body is not JSON, so the text is the reason.
  }
  return text.trim().slice(0, 200) || `the server answered ${String(res.status)}`;
}

export function verdictsToCsv(
  bundle: Bundle,
  entries: Iterable<[string, VerdictRecord]>,
): string {
  const esc = (s: string) => (/[",\n\r]/u.test(s) ? `"${s.replace(/"/gu, '""')}"` : s);
  const byKey = new Map(bundle.tiles.map((t) => [t.key, t]));
  const rows = ['key,rank,mosaic,ra,dec,score,verdict,star,note,updated'];
  for (const [key, v] of entries) {
    const t = byKey.get(key);
    if (!t) {
      continue;
    }
    const cols = [
      csvSafe(key),
      t.rank,
      csvSafe(t.mosaic),
      t.ra,
      t.dec,
      t.score ?? '',
      v.verdict ?? '',
      v.star ? 'true' : 'false',
      csvSafe(v.note),
      v.updated,
    ];
    rows.push(cols.map((x) => esc(String(x))).join(','));
  }
  return `${rows.join('\n')}\n`;
}
