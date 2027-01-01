import { Tan, separation, signOf } from './wcs';
import type { MosaicInfo, TileInfo } from './types';

/**
 * TileFrame maps between the pixels of the stamp on screen (origin at the top-left
 * corner of the first pixel), mosaic pixels, and the sky. The image's top row is the
 * mosaic's highest row in the tile because FITS counts rows from the bottom.
 */
export class TileFrame {
  readonly tile: TileInfo;
  readonly mosaic: MosaicInfo;
  /**
   * This is null for a mosaic without a WCS that the viewer reads, which leaves it
   * with no sky positions.
   */
  readonly wcs: Tan | null;
  readonly width: number;
  readonly height: number;
  /** This is how many panels the image has across, which is 1 for a plain stamp. */
  readonly panels: number;
  readonly panelW: number;
  readonly panelH: number;
  readonly scaleX: number;
  readonly scaleY: number;
  constructor(
    tile: TileInfo,
    mosaic: MosaicInfo,
    wcs: Tan | null,
    width: number,
    height: number,
  ) {
    this.tile = tile;
    this.mosaic = mosaic;
    this.wcs = wcs;
    this.width = width;
    this.height = height;
    this.panels = Math.max(1, tile.panels ?? (tile.compact ? 2 : 1));
    this.panelW = width / this.panels;
    // Panels are square, and a sheet can have fewer rows than columns.
    this.panelH = this.panels > 1 ? this.panelW : height;
    this.scaleX = tile.size / this.panelW;
    this.scaleY = tile.size / this.panelH;
  }

  /**
   * This converts a continuous image position (0 to width or height) to a 0-based
   * mosaic pixel, folding multi-panel tiles into their panel frame.
   */
  toMosaic(ix: number, iy: number): [number, number] {
    const { panelW, panelH } = this;
    const px = this.panels > 1 ? ((ix % panelW) + panelW) % panelW : ix;
    const py = this.panels > 1 ? ((iy % panelH) + panelH) % panelH : iy;
    return [
      this.tile.x0 + px * this.scaleX,
      this.tile.y0 + (panelH - py) * this.scaleY,
    ];
  }

  fromMosaic(x: number, y: number): [number, number] {
    return [
      (x - this.tile.x0) / this.scaleX,
      this.panelH - (y - this.tile.y0) / this.scaleY,
    ];
  }

  toSky(ix: number, iy: number): [number, number] | null {
    const [x, y] = this.toMosaic(ix, iy);
    return this.wcs?.pix2world(x + 1, y + 1) ?? null;
  }

  fromSky(ra: number, dec: number): [number, number] | null {
    const p = this.wcs?.world2pix(ra, dec);
    if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) {
      return null;
    }
    return this.fromMosaic(p[0] - 1, p[1] - 1);
  }

  get arcsecPerPx(): number {
    return this.mosaic.pixel_scale_arcsec * this.scaleX;
  }

  /** This returns unit vectors on screen toward north and east at the image centre. */
  compass(): { n: [number, number]; e: [number, number] } | null {
    const c = this.toSky(this.width / 2, this.height / 2);
    if (!c) {
      return null;
    }
    const [ra, dec] = c;
    const d = 5 / 3600;
    const at = (r: number, de: number) => this.fromSky(r, de) ?? [NaN, NaN];
    const [x0, y0] = at(ra, dec);
    const [xn, yn] = at(ra, dec + d);
    const cosDec = Math.max(Math.abs(Math.cos((dec * Math.PI) / 180)), 1e-6);
    const [xe, ye] = at(ra + d / cosDec, dec);
    const unit = (x: number, y: number): [number, number] => {
      const l = Math.hypot(x, y) || 1;
      return [x / l, y / l];
    };
    return { n: unit(xn - x0, yn - y0), e: unit(xe - x0, ye - y0) };
  }
}

export interface Part {
  v: string;
  u: string;
}

export interface Tick {
  edge: 'top' | 'bottom' | 'left' | 'right';
  /** This is the distance along the edge in CSS px from its start (left or top). */
  at: number;
  parts: Part[];
}

const DEC_STEPS = [0.5, 1, 2, 5, 10, 15, 20, 30, 60, 120, 300, 600, 900, 1800, 3600];
const RA_STEPS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 60, 120, 300, 600];

function raParts(sec: number, step: number): Part[] {
  let places = 0;
  if (step < 0.1) {
    places = 2;
  } else if (step < 1) {
    places = 1;
  }
  const scale = 10 ** places;
  let total = Math.round(sec * scale);
  const day = 86400 * scale;
  total = ((total % day) + day) % day;
  const h = Math.floor(total / (3600 * scale));
  const m = Math.floor((total % (3600 * scale)) / (60 * scale));
  const s = (total % (60 * scale)) / scale;
  const parts = [
    { v: String(h).padStart(2, '0'), u: 'h' },
    { v: String(m).padStart(2, '0'), u: 'm' },
  ];
  if (step < 60) {
    parts.push({ v: s.toFixed(places).padStart(places ? places + 3 : 2, '0'), u: 's' });
  }
  return parts;
}

function decParts(arcsec: number, step: number): Part[] {
  const places = step < 1 ? 1 : 0;
  const scale = 10 ** places;
  const total = Math.round(Math.abs(arcsec) * scale);
  const d = Math.floor(total / (3600 * scale));
  const m = Math.floor((total % (3600 * scale)) / (60 * scale));
  const s = (total % (60 * scale)) / scale;
  const parts = [{ v: signOf(arcsec) + String(d).padStart(2, '0'), u: '°' }];
  if (step < 3600) {
    parts.push({ v: String(m).padStart(2, '0'), u: '′' });
  }
  if (step < 60) {
    parts.push({ v: s.toFixed(places).padStart(places ? places + 3 : 2, '0'), u: '″' });
  }
  return parts;
}

/**
 * Like a printed atlas, this repeats only the fields that changed since the last
 * label.
 */
function changedParts(full: Part[], prev: Part[] | null): Part[] {
  if (!prev) {
    return full;
  }
  let same = 0;
  while (same < full.length - 1 && full[same]?.v === prev[same]?.v) {
    same++;
  }
  return full.slice(same);
}

/**
 * This finds where lines of constant RA and Dec cross the edges of a w by h view and
 * labels each edge with whichever coordinate runs along it.
 */
export function edgeTicks(
  w: number,
  h: number,
  sky: (x: number, y: number) => [number, number],
  target = 110,
): Tick[] {
  if (w < 40 || h < 40) {
    return [];
  }
  const [raC, decC] = sky(w / 2, h / 2);
  const [ra1, dec1] = sky(w / 2 + 100, h / 2);
  const perPx = (separation(raC, decC, ra1, dec1) * 3600) / 100;
  const decStep = DEC_STEPS.find((s) => s >= perPx * target) ?? 3600;
  const cosd = Math.cos((decC * Math.PI) / 180);
  const raStep = RA_STEPS.find((s) => s * 15 * cosd >= perPx * target) ?? 600;
  const unwrap = (ra: number) => {
    let d = ra - raC;
    if (d > 180) {
      d -= 360;
    }
    if (d < -180) {
      d += 360;
    }
    return raC + d;
  };

  const edges: [Tick['edge'], (t: number) => [number, number], number][] = [
    ['top', (t) => [t * w, 0], w],
    ['bottom', (t) => [t * w, h], w],
    ['left', (t) => [0, t * h], h],
    ['right', (t) => [w, t * h], h],
  ];
  const out: Tick[] = [];
  const N = 32;
  // Both arrays hold N + 1 samples.
  const span = (v: number[]) => Math.abs((v[N] ?? NaN) - (v[0] ?? NaN));
  for (const [edge, at, len] of edges) {
    const ra: number[] = [];
    const dec: number[] = [];
    for (let k = 0; k <= N; k++) {
      const [x, y] = at(k / N);
      const [r, d] = sky(x, y);
      ra.push((unwrap(r) / 15) * 3600);
      dec.push(d * 3600);
    }
    const useRa = span(ra) * 15 * cosd >= span(dec);
    const vals = useRa ? ra : dec;
    const step = useRa ? raStep : decStep;
    let prev: Part[] | null = null;
    for (const [k, v0] of vals.entries()) {
      const v1 = vals[k + 1];
      // The last sample has no segment after it.
      if (v1 === undefined) {
        continue;
      }
      const a = Math.floor(v0 / step);
      const b = Math.floor(v1 / step);
      if (a === b) {
        continue;
      }
      const v = Math.max(a, b) * step;
      const f = (v - v0) / (v1 - v0);
      const pos = ((k + f) / N) * len;
      const full = useRa ? raParts(v, step) : decParts(v, step);
      const parts = changedParts(full, prev);
      // A character is about 6 px wide, and a label this near the end would run over
      // the corner mark.
      const room = 4 + 3 * parts.map((p) => p.v + p.u).join(' ').length;
      if (pos < room || pos > len - room) {
        continue;
      }
      out.push({ edge, at: pos, parts });
      prev = full;
    }
  }
  return out;
}

const SCALE_STEPS = [
  0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 60, 120, 300,
] as const;

/**
 * This picks a round scale bar length in arcsec that comes out near `target` px, which
 * is between about 50 and 140 px by default.
 */
export function scaleBar(
  arcsecPerCssPx: number,
  target = 90,
): {
  arcsec: number;
  px: number;
  label: string;
} {
  const want = arcsecPerCssPx * target;
  let arcsec: number = SCALE_STEPS[0];
  for (const s of SCALE_STEPS) {
    if (s <= want * 1.4) {
      arcsec = s;
    }
  }
  const label = arcsec >= 60 ? `${String(arcsec / 60)}′` : `${String(arcsec)}″`;
  return { arcsec, px: arcsec / arcsecPerCssPx, label };
}
