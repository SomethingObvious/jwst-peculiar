import type { VerdictRecord } from './types';
import {
  isVerdict,
  movedOver,
  readJson,
  readPendingSlot,
  recordMoved,
  removeKey,
  responseReason,
  storageKeys,
  writeJson,
  type Pending,
} from './verdicts_io';

export type SaveState =
  | { kind: 'idle' }
  | { kind: 'saving'; pending: number }
  | { kind: 'saved'; at: string }
  | { kind: 'retrying'; pending: number; inSeconds: number; error: string }
  | { kind: 'rejected'; key: string; error: string }
  | { kind: 'orphaned'; count: number; summary: string }
  | { kind: 'local'; count: number };

export const EMPTY: VerdictRecord = {
  verdict: null,
  star: false,
  note: '',
  updated: '',
};

/** This is a record as it arrives from a file or the server, before it is checked. */
export type Incoming = Partial<Omit<VerdictRecord, 'verdict'>> & {
  verdict?: string | null;
};

export function toVerdictRecord(v: Incoming): VerdictRecord {
  return {
    verdict: isVerdict(v.verdict) ? v.verdict : null,
    star: Boolean(v.star),
    note: v.note ?? '',
    updated: v.updated ?? '',
  };
}

export type LocalRecord = VerdictRecord & { ra?: number; dec?: number };

export function readLocalVerdicts(
  localKey: string,
  coords: ReadonlyMap<string, [number, number]>,
): [string, VerdictRecord][] {
  const theirs = (readJson(localKey) as Record<string, unknown> | null) ?? {};
  const out: [string, VerdictRecord][] = [];
  for (const [k, v] of Object.entries(theirs)) {
    if (!v || typeof v !== 'object' || Array.isArray(v)) {
      continue;
    }
    const rec = v as Record<string, unknown>;
    if (recordMoved(rec, coords.get(k))) {
      continue;
    }
    out.push([k, toVerdictRecord(rec)]);
  }
  return out;
}

export function writeLocalVerdicts(
  localKey: string,
  entries: Iterable<[string, VerdictRecord]>,
  coords: ReadonlyMap<string, [number, number]>,
): boolean {
  const existing = (readJson(localKey) as Record<string, LocalRecord> | null) ?? {};
  const out: Record<string, LocalRecord> = { ...existing };
  for (const [k, v] of entries) {
    const pos = coords.get(k);
    const prev = existing[k];
    if (!pos) {
      out[k] = prev ? { ...prev, ...v } : v;
      continue;
    }
    if (
      prev &&
      recordMoved(prev as unknown as Record<string, unknown>, pos) &&
      (prev.updated || '') > v.updated
    ) {
      continue;
    }
    out[k] = { ...v, ra: pos[0], dec: pos[1] };
  }
  return writeJson(localKey, out);
}

export function formatOrphanNotice(
  orphaned: string[],
): { count: number; summary: string } | null {
  if (!orphaned.length) {
    return null;
  }
  const shown = orphaned.slice(0, 3).join(', ');
  const extra = orphaned.length > 3 ? ` (+${String(orphaned.length - 3)} more)` : '';
  return { count: orphaned.length, summary: `${shown}${extra}` };
}

export function resolveDoneState(
  rejected: { key: string; error: string } | null,
  orphanNotice: { count: number; summary: string } | null,
  savedAt: string,
): SaveState {
  if (rejected) {
    return { kind: 'rejected', ...rejected };
  }
  if (orphanNotice) {
    return { kind: 'orphaned', ...orphanNotice };
  }
  return { kind: 'saved', at: savedAt };
}

export type OwnSlot =
  | { status: 'missing' }
  | { status: 'error' }
  | { status: 'foreign' }
  | { status: 'ok'; item: Pending };

export interface WrittenSlot {
  value: Pending;
  stale: boolean;
}

export interface RecoveredSlot {
  storageKey: string;
  item: Pending;
}

export function samePending(a: Pending, b: Pending): boolean {
  return (
    a.key === b.key && a.verdict === b.verdict && a.star === b.star && a.note === b.note
  );
}

export function matchesTile(
  p: Pending,
  coords: ReadonlyMap<string, [number, number]>,
): boolean {
  const pos = coords.get(p.key);
  if (!pos) {
    return false;
  }
  if (typeof p.ra === 'number' && typeof p.dec === 'number') {
    return !movedOver(p.ra, p.dec, pos[0], pos[1]);
  }
  return true;
}

export function readOwnSlot(
  storageKey: string,
  coords: ReadonlyMap<string, [number, number]>,
): OwnSlot {
  const slot = readPendingSlot(storageKey);
  if (slot.status !== 'ok') {
    return slot;
  }
  return matchesTile(slot.item, coords) ? slot : { status: 'foreign' };
}

export function resolvePendingStorageKey(
  prefix: string,
  key: string,
  slotKeys: ReadonlyMap<string, string>,
  coords: ReadonlyMap<string, [number, number]>,
): string {
  const tracked = slotKeys.get(key);
  if (tracked && readOwnSlot(tracked, coords).status !== 'foreign') {
    return tracked;
  }
  const primary = `${prefix}${encodeURIComponent(key)}`;
  if (readOwnSlot(primary, coords).status !== 'foreign') {
    return primary;
  }
  const pos = coords.get(key);
  const suffix = pos ? `${pos[0].toFixed(6)},${pos[1].toFixed(6)}` : 'unplaced';
  return `${primary}@${suffix}`;
}

export function mergeSlotForWrite(
  slot: OwnSlot,
  written: WrittenSlot | undefined,
  item: Pending,
  delta: Pending,
): Pending {
  if (slot.status !== 'ok') {
    return { ...item, ...delta };
  }
  if (!written) {
    return { ...item, ...slot.item, ...delta };
  }
  return written.stale
    ? { ...slot.item, ...item, ...delta }
    : { ...slot.item, ...delta };
}

export function resolveSlotForSend(
  slot: OwnSlot,
  written: WrittenSlot | undefined,
  item: Pending,
): Pending {
  if (slot.status !== 'ok') {
    return item;
  }
  if (!written) {
    return { ...item, ...slot.item };
  }
  return written.stale ? { ...slot.item, ...item } : slot.item;
}

export function loadStoredPending(
  prefix: string,
  legacyKey: string,
  coords: ReadonlyMap<string, [number, number]>,
  persist: (key: string, item: Pending) => boolean,
): { recovered: Pending[]; persisted: RecoveredSlot[]; orphaned: string[] } {
  const recovered: Pending[] = [];
  const persisted: RecoveredSlot[] = [];
  const orphaned: string[] = [];
  for (const sk of storageKeys()) {
    if (!sk.startsWith(prefix)) {
      continue;
    }
    const slot = readPendingSlot(sk);
    if (slot.status !== 'ok') {
      continue;
    }
    if (matchesTile(slot.item, coords)) {
      recovered.push(slot.item);
      persisted.push({ storageKey: sk, item: slot.item });
    } else {
      // Keep orphaned keys intact in localStorage so an older tab never mistakes
      // deletion for a server save and the user's edit is never destroyed.
      orphaned.push(slot.item.key);
    }
  }
  const legacy = readJson(legacyKey) as Pending[] | null;
  if (Array.isArray(legacy) && legacy.length) {
    const foreign: Pending[] = [];
    let allMigrated = true;
    for (const p of legacy) {
      if (matchesTile(p, coords)) {
        recovered.push(p);
        allMigrated = persist(p.key, p) && allMigrated;
      } else {
        foreign.push(p);
      }
    }
    if (allMigrated) {
      if (foreign.length) {
        writeJson(legacyKey, foreign);
      } else {
        removeKey(legacyKey);
      }
    }
  }
  return { recovered, persisted, orphaned };
}

export function shouldClearSlot(
  slot: OwnSlot,
  sent: Pending,
  written: WrittenSlot | undefined,
): boolean {
  return (
    slot.status === 'ok' &&
    (samePending(slot.item, sent) ||
      (written !== undefined && written.stale && samePending(slot.item, written.value)))
  );
}

export async function postVerdict(
  base: string,
  rev: string | undefined,
  item: Pending,
): Promise<{ saved?: string; refused?: string; conflict?: string }> {
  const payload: Record<string, unknown> = { key: item.key };
  if (item.verdict !== undefined) {
    payload['verdict'] = item.verdict;
  }
  if (item.star !== undefined) {
    payload['star'] = item.star;
  }
  if (item.note !== undefined) {
    payload['note'] = item.note;
  }
  if (rev) {
    payload['rev'] = rev;
  }
  const res = await fetch(`${base}api/verdict`, {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const why = await responseReason(res);
    if (res.status === 409) {
      return { conflict: why };
    }
    if (res.status >= 500 || res.status === 408 || res.status === 429) {
      throw new Error(why);
    }
    return { refused: why };
  }
  return (await res.json().catch(() => ({}))) as { saved?: string };
}
