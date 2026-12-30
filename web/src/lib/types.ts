import type { WcsCards } from './wcs';

interface RunInfo {
  name: string;
  /**
   * This is what verdicts are filed under when `--name` gave the list a name for show.
   */
  id?: string;
  /** Short revision digest that changes whenever the listing changes. */
  rev?: string;
  /** Local run-folder digest that keeps pending saves separate across same-name runs. */
  scope?: string;
  created: string;
}

export interface MosaicInfo {
  shape: [number, number];
  preview: string;
  filters: string[];
  pixel_scale_arcsec: number;
  /** This is left out when the mosaic's header has no celestial WCS. */
  wcs?: WcsCards;
}

export interface TileInfo {
  key: string;
  rank: number;
  /** This is null when the object had nothing left to compare against. */
  score: number | null;
  mosaic: string;
  x0: number;
  y0: number;
  size: number;
  ra: number;
  dec: number;
  /** This comes from the list's description column, when it has one. */
  description?: string;
  /** This is true for a multi-panel compact tile or band sheet, where each panel spans `size`. */
  compact?: boolean;
  /** Each value is -log10 of the object's tail probability on a test or group of tests. */
  axes?: Record<string, number>;
  /** This runs from 0 to 1, where 1 is most like an artefact. */
  artefact?: number;
  /** This is true when the artefact gate took the object out of the ranking. */
  flagged?: boolean;
  z_phot?: number;
  /** Each point is a wavelength in µm, a flux, and its error. */
  sed?: [number, number, number][];
  /** This is how many panels a band sheet has along each side. */
  panels?: number;
  /** Optional Tier B sub-queue lane (e.g. Q1_lens_arc..Q6_unimagined_ood). */
  lane?: string;
  /** Optional compact triage match status string. */
  triage?: string;
}

export interface Bundle {
  version: number;
  writable: boolean;
  run: RunInfo;
  mosaics: Record<string, MosaicInfo>;
  tiles: TileInfo[];
}

export type Verdict = 'interesting' | 'artifact' | 'known' | 'not_anomalous';

export interface VerdictRecord {
  verdict: Verdict | null;
  star: boolean;
  note: string;
  updated: string;
}

export const VERDICTS: { id: Verdict; label: string; key: string }[] = [
  { id: 'interesting', label: 'Interesting', key: '1' },
  { id: 'artifact', label: 'Artefact', key: '2' },
  { id: 'known', label: 'Known Object', key: '3' },
  { id: 'not_anomalous', label: 'Not Anomalous', key: '4' },
];

export const THEMES = ['Atlas', 'Plate', 'Classic'] as const;
export type Theme = Lowercase<(typeof THEMES)[number]>;

type VerdictFilter = 'all' | 'unreviewed' | 'starred' | Verdict;
export interface Filters {
  text: string;
  verdict: VerdictFilter;
  mosaic: string;
  lane: string;
}

export function tileId(index: number): string {
  return String(index).padStart(6, '0');
}

/**
 * This drops the program and visit tokens and puts the observation last, so the
 * instrument and filter read first.
 */
export function shortMosaic(name: string): string {
  const parts = name.split(/[-_]/u).filter((t) => !/^(?:jw\d+|t\d+|clear)$/iu.test(t));
  const obs = parts.filter((t) => /^o\d+$/iu.test(t));
  return [...parts.filter((t) => !obs.includes(t)), ...obs].join(' ');
}
