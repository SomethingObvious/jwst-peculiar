import { SvelteMap } from 'svelte/reactivity';
import type { Bundle, VerdictRecord } from './types';
import * as io from './verdicts_io';
import * as sync from './verdicts_sync';

export { readImport } from './verdicts_io';
export type { SaveState } from './verdicts_sync';

const now = () => new Date().toISOString();

/**
 * Verdicts holds every verdict. With a writable run each change is posted to the
 * server, and anything not yet acknowledged is also kept in localStorage so a reload
 * or a crash resends it. Without one, localStorage is the store.
 */
export class Verdicts {
  readonly map = new SvelteMap<string, VerdictRecord>();
  state = $state<sync.SaveState>({ kind: 'idle' });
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
  private queue = new Map<string, io.Pending>();
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- Tracks the last value written by this tab for each slot.
  private writtenSlots = new Map<string, sync.WrittenSlot>();
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- Maps each tile key to its active localStorage key (secondary when orphaned).
  private slotKeys = new Map<string, string>();
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- This holds snapshots before optimistic edits for rollback on server refusal.
  private confirmed = new Map<string, VerdictRecord | undefined>();
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- Tracks local edit epochs so in-flight refreshes never clobber fresh edits.
  private touchedAt = new Map<string, number>();
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- Tracks read-only edits not yet saved to localStorage.
  private unsaved = new Set<string>();
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- Published verdicts.json stamps for legacy localStorage comparisons.
  private published = new Map<string, string>();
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
    return sync.resolvePendingStorageKey(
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
    all: Record<string, sync.Incoming>,
    sinceEpoch?: number,
  ): void {
    sync.applySnapshotToMap(
      this.map,
      all,
      (k) =>
        this.queue.has(k) ||
        (sinceEpoch !== undefined && (this.touchedAt.get(k) ?? 0) > sinceEpoch),
      sinceEpoch !== undefined,
    );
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
          (await res.json()) as Record<string, sync.Incoming>,
          startEpoch,
        );
      }
    } catch {
      // Transient refresh failures are harmless; the next focus retries.
    }
  }

  private recoverPending(): string[] {
    const { recovered, persisted, orphaned } = sync.loadStoredPending(
      this.pendingPrefix,
      this.legacyPendingKey,
      this.coords,
      (k, p) => {
        const sk = this.resolveStorageKey(k);
        return this.persistItem(k, sk, sync.readOwnSlot(sk, this.coords), p, p).ok;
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
      this.map.set(p.key, {
        ...(this.map.get(p.key) ?? sync.EMPTY),
        ...p,
        updated: now(),
      });
      this.queue.set(p.key, p);
    }
    return orphaned;
  }

  async load(): Promise<void> {
    try {
      const res = await fetch(this.verdictsUrl(), { cache: 'no-store' });
      if (res.ok) {
        this.applyServerSnapshot((await res.json()) as Record<string, sync.Incoming>);
      } else if (this.writable) {
        throw new Error(await io.responseReason(res));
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
      const notice = sync.formatOrphanNotice(orphaned);
      if (notice) {
        this.orphanNotice = notice;
        this.state = { kind: 'orphaned', ...notice };
      }
      if (this.queue.size) {
        void this.flush();
      }
    } else {
      for (const [k, v] of this.map) {
        this.published.set(k, v.updated);
      }
      this.mergeLocal();
      addEventListener('storage', (e) => {
        if (e.key === this.localKey) {
          this.mergeLocal();
        }
      });
    }
  }

  private mergeLocal() {
    this.state = sync.mergeLocalIntoMap(
      this.localKey,
      this.map,
      this.known,
      this.coords,
      this.published,
      this.unsaved,
    );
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

  private applyChange(key: string, change: io.Change, stamp: string): boolean {
    const prev = this.map.get(key) ?? sync.EMPTY;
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
      const slot = sync.readOwnSlot(sk, this.coords);
      const prior =
        written !== undefined &&
        !written.stale &&
        (slot.status === 'missing' || slot.status === 'ok')
          ? undefined
          : this.queue.get(key);
      const delta: io.Pending = { key, ...posFields, ...change };
      const item: io.Pending = { ...prior, ...delta };
      const { merged } = this.persistItem(key, sk, slot, item, delta);
      this.queue.set(key, merged);
    }
    return true;
  }

  private persistItem(
    key: string,
    sk: string,
    slot: sync.OwnSlot,
    item: io.Pending,
    delta: io.Pending,
  ): { ok: boolean; merged: io.Pending } {
    const prev = this.writtenSlots.get(key);
    const merged = sync.mergeSlotForWrite(slot, prev, item, delta);
    const ok = io.writeJson(sk, merged);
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

  private commit(changedKeys: Iterable<string>) {
    if (this.writable) {
      void this.flush();
      return;
    }
    for (const k of changedKeys) {
      this.unsaved.add(k);
    }
    this.storageOk = sync.writeChangedLocal(
      this.localKey,
      this.unsaved,
      this.map,
      this.coords,
    );
    if (this.storageOk) {
      this.unsaved.clear();
      this.mergeLocal();
    } else {
      this.state = { kind: 'local', count: this.reviewedCount() };
    }
  }

  private settle(key: string, item: io.Pending, sent: io.Pending, refused: boolean) {
    this.editEpoch += 1;
    this.touchedAt.set(key, this.editEpoch);
    // Only drop it if nothing newer for this key arrived while the request was out.
    if (this.queue.get(key) !== item) {
      if (!refused) {
        const prior = this.confirmed.get(key) ?? sync.EMPTY;
        this.confirmed.set(key, { ...prior, ...sent, updated: now() });
      }
      return;
    }
    const written = this.writtenSlots.get(key);
    const sk = this.resolveStorageKey(key);
    this.queue.delete(key);
    this.writtenSlots.delete(key);
    this.slotKeys.delete(key);
    if (sync.shouldClearSlot(sync.readOwnSlot(sk, this.coords), sent, written)) {
      io.removeKey(sk);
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

  update(key: string, change: io.Change) {
    if (this.applyChange(key, change, now())) {
      this.commit([key]);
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
    let refreshed = false;
    const pickNext = () =>
      [...this.queue.entries()].find(([k]) => !conflicted.includes(k));
    try {
      for (let cur = pickNext(); cur; cur = pickNext()) {
        const [key, item] = cur;
        const written = this.writtenSlots.get(key);
        const slot = sync.readOwnSlot(this.resolveStorageKey(key), this.coords);
        if (written !== undefined && !written.stale && slot.status === 'missing') {
          this.settle(key, item, item, false);
          this.backoff = 1;
          this.state = sync.resolveDoneState(rejected, this.orphanNotice, now());
          refreshed = true;
          continue;
        }
        const toSend = sync.resolveSlotForSend(slot, written, item);
        this.state = { kind: 'saving', pending: this.queue.size };
        // eslint-disable-next-line no-await-in-loop -- Saves go one at a time, in order.
        const answer = await sync.postVerdict(this.base, this.rev, toSend);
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
        this.state = sync.resolveDoneState(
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
      const retrying = (): sync.SaveState => ({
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
      if (refreshed) {
        void this.refreshFromServer();
      }
      this.flushing = false;
    }
  }

  retryNow() {
    this.backoff = 1;
    void this.flush();
  }

  toCsv(bundle: Bundle): string {
    return io.verdictsToCsv(bundle, this.map);
  }

  /**
   * This reads a CSV from Export or a verdicts.json, and counts what it took and left
   * out.
   */
  importText(text: string): { taken: number; skipped: number } {
    const { changes, skipped } = io.readImport(text, this.known, this.coords);
    const stamp = now();
    let taken = 0;
    const changedKeys: string[] = [];
    for (const [key, change] of changes) {
      if (Object.keys(change).length) {
        taken++;
        if (this.applyChange(key, change, stamp)) {
          changedKeys.push(key);
        }
      }
    }
    if (changedKeys.length) {
      this.commit(changedKeys);
    }
    return { taken, skipped: skipped + (changes.length - taken) };
  }
}
