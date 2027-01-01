import type { Filters, VerdictRecord } from './types';

/**
 * This returns a rank typed into Go to Rank, or null when it is not a whole number.
 */
export function parseRank(text: string): number | null {
  const t = text.trim();
  return /^\d+$/u.test(t) ? Number(t) : null;
}

/**
 * This returns the run folder that ?run= names, with a trailing slash, or null when
 * it is invalid or on another site. Runs come only from this site because a page on
 * another site could hand the viewer files made to mislead.
 */
export function runBase(raw: string | null, here: string): string | null {
  const b = raw ?? './run/';
  let u: URL;
  try {
    u = new URL(b, here);
  } catch {
    return null;
  }
  if (u.origin !== new URL(here).origin || /[?#]/u.test(b)) {
    return null;
  }
  return b.endsWith('/') ? b : `${b}/`;
}

/**
 * This returns the place in `order` just past tile `index`, which a filter may have left
 * out. `order` lists tiles in ascending order.
 */
export function placeAfter(order: Int32Array, index: number): number {
  const k = order.findIndex((i) => i > index);
  return k < 0 ? order.length : k;
}

/**
 * This checks whether a tile passes the verdict filter and matches `q` in its key,
 * mosaic, or note.
 */
export function passesReview(
  f: Filters,
  q: string,
  text: string,
  v: VerdictRecord | undefined,
): boolean {
  const kept =
    f.verdict === 'all' ||
    (f.verdict === 'unreviewed' && !v?.verdict) ||
    (f.verdict === 'starred' && Boolean(v?.star)) ||
    v?.verdict === f.verdict;
  return kept && (!q || text.includes(q) || (v?.note ?? '').toLowerCase().includes(q));
}

/** Only text inputs and selects steal keyboard shortcuts. */
export function focusKind(el: HTMLElement): boolean {
  const type = el instanceof HTMLInputElement ? el.type : '';
  const nonTyping = type === 'checkbox' || type === 'file' || type === 'button';
  return (
    el.isContentEditable ||
    el instanceof HTMLTextAreaElement ||
    el instanceof HTMLSelectElement ||
    (el instanceof HTMLInputElement && !nonTyping)
  );
}
