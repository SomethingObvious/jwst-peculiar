import { SvelteMap } from 'svelte/reactivity';
import type { Bundle, VerdictRecord } from './types';
import {
  readImport,
  removeKey,
  responseReason,
  verdictsToCsv,
  writeJson,
  type Change,
  type Pending,
} from './verdicts_io';
import {
  EMPTY,
  formatOrphanNotice,
  loadStoredPending,
  mergeSlotForWrite,
  postVerdict,
  readLocalVerdicts,
  readOwnSlot,
  resolveDoneState,
  resolvePendingStorageKey,
  resolveSlotForSend,
  shouldClearSlot,
  toVerdictRecord,
  writeLocalVerdicts,
  type Incoming,
  type OwnSlot,
  type SaveState,
  type WrittenSlot,
} from './verdicts_sync';

export { readImport, type SaveState };

const now = () => new Date().toISOString();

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
  private readonly rev: string | undefined;
  private readonly localKey: string;
  private readonly legacyPendingKey: string;
  private readonly pendingPrefix: string;
  private readonly known: Set<string>;
  private readonly coords: Map<string, [number, number]>;
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- This map is only read on unload, never by the UI.
  private queue = new Map<string, Pending>();
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- Tracks the last value written by this tab for each slot.
  private writtenSlots = new Map<string, WrittenSlot>();
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- Maps each tile key to its active localStorage key (secondary when orphaned).
  private slotKeys = new Map<string, string>();
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- This holds snapshots before optimistic edits for rollback on server refusal.
  private confirmed = new Map<string, VerdictRecord | undefined>();
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- Tracks local edit epochs so in-flight refreshes never clobber fresh edits.
  private touchedAt = new Map<string, number>();
  private editEpoch = 0;
  private orphanNotice: { count: number; summary: string } | null = null;
  private flushing = false;
  private backoff = 1;
  private timer: ReturnType<typeof setTimeout> | null = null;
  private tick: ReturnType<typeof setInterval> | null = null;

  constructor(bundle: Bundle, base: string) {
    this.writable = bundle.writable;
    this.base = base;
    this.rev = bundle.run.rev;
    const id = bundle.run.id ?? bundle.run.name;
    const scopeId = bundle.run.scope ? `${id}:${bundle.run.scope}` : id;
    this.localKey = `jwst-peculiar:verdicts:${id}`;
    this.legacyPendingKey = `jwst-peculiar:pending:${id}`;
    this.pendingPrefix = `jwst-peculiar:pending:${scopeId}:`;
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- A run's tiles never change.
    this.known = new Set(bundle.tiles.map((t) => t.key));
    // eslint-disable-next-line svelte/prefer-svelte-reactivity -- A run's tile positions never change.
    this.coords = new Map(bundle.tiles.map((t) => [t.key, [t.ra, t.dec]]));
  }

  private resolveStorageKey(key: string): string {
    return resolvePendingStorageKey(
      this.pendingPrefix,
      key,
      this.slotKeys,
      this.coords,
    );
  }

  private verdictsUrl(): string {
    return `${this.base}verdicts.json${this.rev ? `?v=${encodeURIComponent(this.rev)}` : ''}`;
  }

  private applyServerSnapshot(
    all: Record<string, Incoming>,
    sinceEpoch?: number,
  ): void {
    const keep = (k: string) =>
      this.queue.has(k) ||
      (sinceEpoch !== undefined && (this.touchedAt.get(k) ?? 0) > sinceEpoch);
    for (const [k, v] of Object.entries(all)) {
      if (!keep(k)) {
        this.map.set(k, toVerdictRecord(v));
      }
    }
    if (sinceEpoch !== undefined) {
      for (const k of [...this.map.keys()]) {
        if (!(k in all) && !keep(k)) {
          this.map.delete(k);
        }
      }
    }
  }

  async refreshFromServer(): Promise<void> {
    if (!this.writable) {
      return;
    }
    const startEpoch = this.editEpoch;
    try {
      const res = await fetch(this.verdictsUrl(), { cache: 'no-store' });
      if (res.ok) {
        this.applyServerSnapshot(
          (await res.json()) as Record<string, Incoming>,
          startEpoch,
        );
      }
    } catch {
      // Transient refresh failures are harmless; the next focus retries.
    }
  }

  private recoverPending(): string[] {
    const { recovered, persisted, orphaned } = loadStoredPending(
      this.pendingPrefix,
      this.legacyPendingKey,
      this.coords,
      (k, p) => {
        const sk = this.resolveStorageKey(k);
        return this.persistItem(k, sk, readOwnSlot(sk, this.coords), p, p).ok;
      },
    );
    for (const entry of persisted) {
      if (!this.slotKeys.has(entry.item.key)) {
        this.slotKeys.set(entry.item.key, entry.storageKey);
      }
      if (!this.writtenSlots.has(entry.item.key)) {
        this.writtenSlots.set(entry.item.key, { value: entry.item, stale: false });
      }
    }
    for (const p of recovered) {
      if (!this.confirmed.has(p.key)) {
        this.confirmed.set(p.key, this.map.get(p.key));
      }
      this.map.set(p.key, { ...(this.map.get(p.key) ?? EMPTY), ...p, updated: now() });
      this.queue.set(p.key, p);
    }
    return orphaned;
  }

  async load(): Promise<void> {
    try {
      const res = await fetch(this.verdictsUrl(), { cache: 'no-store' });
      if (res.ok) {
        this.applyServerSnapshot((await res.json()) as Record<string, Incoming>);
      } else if (this.writable) {
        throw new Error(await responseReason(res));
      }
    } catch (err) {
      if (this.writable) {
        throw err;
      }
    }
    if (this.writable) {
      const orphaned = this.recoverPending();
      if (typeof document !== 'undefined') {
        document.addEventListener('visibilitychange', () => {
          if (document.visibilityState === 'visible') {
            void this.refreshFromServer();
          }
        });
      }
      const notice = formatOrphanNotice(orphaned);
      if (notice) {
        this.orphanNotice = notice;
        this.state = { kind: 'orphaned', ...notice };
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

  private mergeLocal() {
    for (const [k, v] of readLocalVerdicts(this.localKey, this.coords)) {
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
    this.editEpoch += 1;
    this.touchedAt.set(key, this.editEpoch);
    this.map.set(key, next);
    if (this.writable) {
      // ponytail: edits made mid-flight re-send in-flight fields; split in-flight
      // vs queued maps if multi-tab edits on the same tile ever race sub-second.
      const pos = this.coords.get(key);
      const posFields = pos ? { ra: pos[0], dec: pos[1] } : {};
      const sk = this.resolveStorageKey(key);
      const written = this.writtenSlots.get(key);
      const slot = readOwnSlot(sk, this.coords);
      const prior =
        written !== undefined &&
        !written.stale &&
        (slot.status === 'missing' || slot.status === 'ok')
          ? undefined
          : this.queue.get(key);
      const delta: Pending = { key, ...posFields, ...change };
      const item: Pending = { ...prior, ...delta };
      const { merged } = this.persistItem(key, sk, slot, item, delta);
      this.queue.set(key, merged);
    }
    return true;
  }

  private persistItem(
    key: string,
    sk: string,
    slot: OwnSlot,
    item: Pending,
    delta: Pending,
  ): { ok: boolean; merged: Pending } {
    const prev = this.writtenSlots.get(key);
    const merged = mergeSlotForWrite(slot, prev, item, delta);
    const ok = writeJson(sk, merged);
    this.storageOk = ok;
    this.slotKeys.set(key, sk);
    if (ok) {
      this.writtenSlots.set(key, { value: merged, stale: false });
    } else {
      const base = slot.status === 'ok' ? slot.item : prev?.value;
      if (base) {
        this.writtenSlots.set(key, { value: base, stale: true });
      }
    }
    return { ok, merged };
  }

  private commit() {
    if (this.writable) {
      void this.flush();
    } else {
      this.mergeLocal();
      this.storageOk = writeLocalVerdicts(this.localKey, this.map, this.coords);
    }
  }

  private settle(key: string, item: Pending, sent: Pending, refused: boolean) {
    this.editEpoch += 1;
    this.touchedAt.set(key, this.editEpoch);
    // Only drop it if nothing newer for this key arrived while the request was out.
    if (this.queue.get(key) !== item) {
      if (!refused) {
        const prior = this.confirmed.get(key) ?? EMPTY;
        this.confirmed.set(key, { ...prior, ...sent, updated: now() });
      }
      return;
    }
    const written = this.writtenSlots.get(key);
    const sk = this.resolveStorageKey(key);
    this.queue.delete(key);
    this.writtenSlots.delete(key);
    this.slotKeys.delete(key);
    if (shouldClearSlot(readOwnSlot(sk, this.coords), sent, written)) {
      removeKey(sk);
    }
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

  private async flush(
    initialRejected: { key: string; error: string } | null = null,
  ): Promise<void> {
    if (this.flushing) {
      return;
    }
    this.flushing = true;
    clearTimeout(this.timer ?? undefined);
    clearInterval(this.tick ?? undefined);
    let rejected: { key: string; error: string } | null = initialRejected;
    const conflicted: string[] = [];
    let conflictError: string | null = null;
    const pickNext = () =>
      [...this.queue.entries()].find(([k]) => !conflicted.includes(k));
    try {
      for (let cur = pickNext(); cur; cur = pickNext()) {
        const [key, item] = cur;
        const written = this.writtenSlots.get(key);
        const slot = readOwnSlot(this.resolveStorageKey(key), this.coords);
        if (written !== undefined && !written.stale && slot.status === 'missing') {
          this.settle(key, item, item, false);
          this.backoff = 1;
          this.state = resolveDoneState(rejected, this.orphanNotice, now());
          continue;
        }
        const toSend = resolveSlotForSend(slot, written, item);
        this.state = { kind: 'saving', pending: this.queue.size };
        // eslint-disable-next-line no-await-in-loop -- Saves go one at a time, in order.
        const answer = await postVerdict(this.base, this.rev, toSend);
        if (answer.conflict !== undefined) {
          conflicted.push(key);
          conflictError = answer.conflict;
          continue;
        }
        if (answer.refused !== undefined) {
          rejected = { key, error: answer.refused };
        }
        this.settle(key, item, toSend, answer.refused !== undefined);
        this.backoff = 1;
        this.state = resolveDoneState(
          rejected,
          this.orphanNotice,
          answer.saved ?? now(),
        );
      }
      if (conflictError !== null) {
        throw new Error(conflictError);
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
        void this.flush(rejected);
      }, wait * 1000);
    } finally {
      this.flushing = false;
    }
  }

  retryNow() {
    this.backoff = 1;
    void this.flush();
  }

  toCsv(bundle: Bundle): string {
    return verdictsToCsv(bundle, this.map);
  }

  /**
   * This reads a CSV from Export or a verdicts.json, and counts what it took and left
   * out.
   */
  importText(text: string): { taken: number; skipped: number } {
    const { changes, skipped } = readImport(text, this.known, this.coords);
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
