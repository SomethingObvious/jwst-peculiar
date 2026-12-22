import { SvelteMap } from 'svelte/reactivity';
import { VERDICTS, type Bundle, type Verdict, type VerdictRecord } from './types';

export type SaveState =
  | { kind: 'idle' }
  | { kind: 'saving'; pending: number }
  | { kind: 'saved'; at: string }
  | { kind: 'retrying'; pending: number; inSeconds: number; error: string }
  | { kind: 'rejected'; key: string; error: string }
  | { kind: 'local'; count: number };

/** This reads what the server said went wrong from its JSON error or plain text. */
async function reason(res: Response): Promise<string> {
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

type Pending = Change & { key: string };

const FORMULA_SAFE = /^'*[=+\-@\t\r]/u;
const FORMULA_QUOTED = /^'+[=+\-@\t\r]/u;
const csvSafe = (s: string) => (FORMULA_SAFE.test(s) ? `'${s}` : s);
const csvUnescape = (s: string) => (FORMULA_QUOTED.test(s) ? s.slice(1) : s);

function readJson(key: string): unknown {
  try {
    const raw = localStorage.getItem(key);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function writeJson(key: string, value: unknown): boolean {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch {
    return false;
  }
}

const now = () => new Date().toISOString();
const EMPTY: VerdictRecord = { verdict: null, star: false, note: '', updated: '' };
const isVerdict = (x: unknown): x is Verdict => VERDICTS.some((d) => d.id === x);

/** This is a record as it arrives from a file or the server, before it is checked. */
type Incoming = Partial<Omit<VerdictRecord, 'verdict'>> & { verdict?: string | null };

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

type Change = Partial<Pick<VerdictRecord, 'verdict' | 'star' | 'note'>>;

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
  return rows.flatMap((r): [string, Record<string, string>][] => {
    const rawKey = r[k];
    if (!rawKey) {
      return [];
    }
    const vals = fields.map((f): [string, string] => {
      const raw = r[head.indexOf(f)] ?? '';
      return [f, f === 'note' ? csvUnescape(raw) : raw];
    });
    return [[csvUnescape(rawKey), Object.fromEntries(vals)]];
  });
}

/**
 * This reads what a CSV from Export or a verdicts.json changes for the tiles that
 * `known` holds. Records for any other tile are counted and left out.
 */
export function readImport(
  text: string,
  known: ReadonlySet<string>,
): { changes: [string, Change][]; skipped: number } {
  const trimmed = text.trim();
  const records: [string, unknown][] = trimmed.startsWith('{')
    ? Object.entries(JSON.parse(trimmed) as Record<string, unknown>)
    : csvRecords(trimmed);
  const changes = records.flatMap(([key, r]): [string, Change][] =>
    known.has(key) && typeof r === 'object' && r !== null
      ? [[key, changeOf(r as Record<string, unknown>)]]
      : [],
  );
  return { changes, skipped: records.length - changes.length };
}

/**
 * Verdicts holds every verdict. With a writable run each change is posted to the
 * server, and anything not yet acknowledged is also kept in localStorage so a reload
 * or a crash resends it. Without one, localStorage is the store.
 */
export class Verdicts {
  readonly map = new SvelteMap<string, VerdictRecord>();
  state = $state<SaveState>({ kind: 'idle' });
  storageOk = $state(true);

  private readonly writable: boolean;
  private readonly base: string;
  private readonly localKey: string;
  private readonly pendingKey: string;
  private readonly known: Set<string>;
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- This map is only read on unload, never by the UI.
  private queue = new Map<string, Pending>();
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- This holds snapshots before optimistic edits for rollback on server refusal.
  private confirmed = new Map<string, VerdictRecord | undefined>();
  // These are saves that another run of the same name left under the same key, kept
  // so they survive.
  private foreign: Pending[] = [];
  private flushing = false;
  private backoff = 1;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private tick: ReturnType<typeof setInterval> | null = null;

  constructor(bundle: Bundle, base: string) {
    this.writable = bundle.writable;
    this.base = base;
    const id = bundle.run.id ?? bundle.run.name;
    this.localKey = `jwst-peculiar:verdicts:${id}`;
    this.pendingKey = `jwst-peculiar:pending:${id}`;
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- A run's tiles never change.
    this.known = new Set(bundle.tiles.map((t) => t.key));
  }

  async load(): Promise<void> {
    try {
      const res = await fetch(`${this.base}verdicts.json`, { cache: 'no-store' });
      if (res.ok) {
        const all = (await res.json()) as Record<string, Incoming>;
        for (const [k, v] of Object.entries(all)) {
          this.map.set(k, {
            verdict: isVerdict(v.verdict) ? v.verdict : null,
            star: Boolean(v.star),
            note: v.note ?? '',
            updated: v.updated ?? '',
          });
        }
      } else if (this.writable) {
        throw new Error(await reason(res));
      }
    } catch (err) {
      if (this.writable) {
        throw err;
      }
    }
    if (this.writable) {
      const pending = (readJson(this.pendingKey) as Pending[] | null) ?? [];
      this.foreign = pending.filter((p) => !this.known.has(p.key));
      for (const p of pending.filter((x) => this.known.has(x.key))) {
        if (!this.confirmed.has(p.key)) {
          this.confirmed.set(p.key, this.map.get(p.key));
        }
        const base = this.map.get(p.key) ?? EMPTY;
        this.map.set(p.key, { ...base, ...p, updated: now() });
        this.queue.set(p.key, p);
      }
      if (this.queue.size) {
        void this.flush();
      }
    } else {
      this.mergeLocal();
      addEventListener('storage', (e) => {
        if (e.key === this.localKey) {
          this.mergeLocal();
        }
      });
    }
  }

  // Each save writes every verdict this tab holds, so without taking in what another
  // tab of the same run saved, the next save here would drop it.
  private mergeLocal() {
    const theirs =
      (readJson(this.localKey) as Record<string, VerdictRecord> | null) ?? {};
    for (const [k, v] of Object.entries(theirs)) {
      if ((this.map.get(k)?.updated ?? '') < v.updated) {
        this.map.set(k, v);
      }
    }
    this.state = { kind: 'local', count: this.reviewedCount() };
  }

  get(key: string): VerdictRecord | undefined {
    return this.map.get(key);
  }

  /**
   * This counts verdicts on this run's tiles. Another run of the same name can share
   * the store.
   */
  reviewedCount(): number {
    let n = 0;
    for (const [k, v] of this.map) {
      if (v.verdict && this.known.has(k)) {
        n++;
      }
    }
    return n;
  }

  private applyChange(key: string, change: Change, stamp: string): boolean {
    const prev = this.map.get(key) ?? EMPTY;
    const next: VerdictRecord = { ...prev, ...change, updated: stamp };
    const same =
      next.verdict === prev.verdict &&
      next.star === prev.star &&
      next.note === prev.note;
    if (!Object.keys(change).length || same) {
      return false;
    }
    if (this.writable && !this.confirmed.has(key)) {
      this.confirmed.set(key, this.map.get(key));
    }
    this.map.set(key, next);
    if (this.writable) {
      // ponytail: edits made mid-flight re-send in-flight fields; split in-flight
      // vs queued maps if multi-tab edits on the same tile ever race sub-second.
      this.queue.set(key, { ...this.queue.get(key), key, ...change });
    }
    return true;
  }

  private commit() {
    if (this.writable) {
      this.persistPending();
      void this.flush();
    } else {
      // Another tab's save may not have reached this one as an event yet.
      this.mergeLocal();
      this.storageOk = writeJson(this.localKey, Object.fromEntries(this.map));
    }
  }

  private settle(key: string, item: Pending, refused: boolean) {
    // Only drop it if nothing newer for this key arrived while the request was out.
    if (this.queue.get(key) !== item) {
      if (!refused) {
        const prior = this.confirmed.get(key) ?? EMPTY;
        this.confirmed.set(key, { ...prior, ...item, updated: now() });
      }
      return;
    }
    this.queue.delete(key);
    if (refused) {
      const prior = this.confirmed.get(key);
      if (prior) {
        this.map.set(key, prior);
      } else {
        this.map.delete(key);
      }
    }
    this.confirmed.delete(key);
  }

  update(key: string, change: Change) {
    if (this.applyChange(key, change, now())) {
      this.commit();
    }
  }

  hasUnsaved(): boolean {
    return this.queue.size > 0 || (!this.writable && !this.storageOk);
  }

  private persistPending() {
    this.storageOk = writeJson(this.pendingKey, [
      ...this.foreign,
      ...this.queue.values(),
    ]);
  }

  private async flush(): Promise<void> {
    if (this.flushing) {
      return;
    }
    this.flushing = true;
    clearTimeout(this.timer ?? undefined);
    clearInterval(this.tick ?? undefined);
    let rejected: { key: string; error: string } | null = null;
    try {
      let next = this.queue.entries().next();
      while (!next.done) {
        const [key, item] = next.value;
        this.state = { kind: 'saving', pending: this.queue.size };
        // eslint-disable-next-line no-await-in-loop -- Saves go one at a time, in order.
        const answer = await this.send(item);
        if (answer.refused !== undefined) {
          rejected = { key, error: answer.refused };
        }
        this.settle(key, item, answer.refused !== undefined);
        this.persistPending();
        this.backoff = 1;
        this.state = rejected
          ? { kind: 'rejected', ...rejected }
          : { kind: 'saved', at: answer.saved ?? now() };
        next = this.queue.entries().next();
      }
    } catch (err) {
      const wait = this.backoff;
      this.backoff = Math.min(30, this.backoff * 2);
      const error = err instanceof Error ? err.message : String(err);
      let left = wait;
      const retrying = (): SaveState => ({
        kind: 'retrying',
        pending: this.queue.size,
        inSeconds: left,
        error,
      });
      this.state = retrying();
      this.tick = setInterval(() => {
        left = Math.max(0, left - 1);
        this.state = retrying();
      }, 1000);
      this.timer = setTimeout(() => {
        clearInterval(this.tick ?? undefined);
        void this.flush();
      }, wait * 1000);
    } finally {
      this.flushing = false;
    }
  }

  /**
   * This throws for a failure worth retrying, and returns the reason for one that is
   * not.
   */
  private async send(item: Pending): Promise<{ saved?: string; refused?: string }> {
    const res = await fetch(`${this.base}api/verdict`, {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify(item),
    });
    if (!res.ok) {
      const why = await reason(res);
      // Any other 4xx means the server will never take it, and retrying it would
      // hold up every save behind it.
      if (res.status >= 500 || res.status === 408 || res.status === 429) {
        throw new Error(why);
      }
      return { refused: why };
    }
    return (await res.json().catch(() => ({}))) as { saved?: string };
  }

  retryNow() {
    this.backoff = 1;
    void this.flush();
  }

  toCsv(bundle: Bundle): string {
    const esc = (s: string) =>
      /[",\n\r]/u.test(s) ? `"${s.replace(/"/gu, '""')}"` : s;
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- This map is a throwaway lookup for one export.
    const byKey = new Map(bundle.tiles.map((t) => [t.key, t]));
    const rows = ['key,rank,mosaic,ra,dec,score,verdict,star,note,updated'];
    for (const [key, v] of this.map) {
      const t = byKey.get(key);
      // Another run of the same name can share the store, and its tiles are not
      // this run's.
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

  /**
   * This reads a CSV from Export or a verdicts.json, and counts what it took and left
   * out.
   */
  importText(text: string): { taken: number; skipped: number } {
    const { changes, skipped } = readImport(text, this.known);
    const stamp = now();
    let taken = 0;
    let changed = false;
    for (const [key, change] of changes) {
      if (Object.keys(change).length) {
        taken++;
        changed = this.applyChange(key, change, stamp) || changed;
      }
    }
    if (changed) {
      this.commit();
    }
    return { taken, skipped: skipped + (changes.length - taken) };
  }
}
