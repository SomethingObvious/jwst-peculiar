import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  focusKind,
  parseRank,
  passesReview,
  placeAfter,
  runBase,
} from '../src/lib/checks';
import { TileFrame } from '../src/lib/frame';
import type { Filters, MosaicInfo, TileInfo, VerdictRecord } from '../src/lib/types';
import { tanOf } from '../src/lib/wcs';

describe('parseRank', () => {
  it('takes a whole number with spaces around it', () => {
    expect(parseRank('12')).toBe(12);
    expect(parseRank(' 7 ')).toBe(7);
  });

  it('refuses anything else', () => {
    expect(parseRank('12abc')).toBeNull();
    expect(parseRank('1.5')).toBeNull();
    expect(parseRank('-3')).toBeNull();
    expect(parseRank('')).toBeNull();
  });
});

describe('placeAfter', () => {
  it('finds the next object when a filter hid this one', () => {
    const order = Int32Array.of(2, 5, 9);
    expect([0, 2, 3, 5, 9, 12].map((i) => placeAfter(order, i))).toEqual([
      0, 1, 1, 2, 3, 3,
    ]);
    expect(placeAfter(new Int32Array(0), 4)).toBe(0);
  });
});

describe('runBase', () => {
  const here = 'https://example.org/viewer/index.html';

  it('takes a folder on this site and adds the slash', () => {
    expect(runBase(null, here)).toBe('./run/');
    expect(runBase('runs/a', here)).toBe('runs/a/');
    expect(runBase('https://example.org/other/', here)).toBe(
      'https://example.org/other/',
    );
  });

  it('refuses another site or cross-origin localhost', () => {
    expect(runBase('https://evil.example/run/', here)).toBeNull();
    expect(runBase('//evil.example/run/', here)).toBeNull();
    expect(runBase('file:///C:/run/', here)).toBeNull();
    expect(runBase('http://localhost:8765/run', here)).toBeNull();
    expect(runBase('http://127.0.0.1:8765/run/', here)).toBeNull();
    expect(runBase('/go?to=https://evil.example/run/', here)).toBeNull();
    expect(runBase('/go?', here)).toBeNull();
    expect(runBase('runs/a#frag', here)).toBeNull();
    expect(runBase('runs/a#', here)).toBeNull();
  });
});

describe('a mosaic without a WCS', () => {
  const tile = { x0: 100, y0: 200, size: 10 } as TileInfo;

  it('has no Tan when the cards are missing or not equatorial TAN', () => {
    expect(tanOf(undefined)).toBeNull();
    expect(tanOf({ CTYPE1: 'RA---SIN', CTYPE2: 'DEC--SIN' })).toBeNull();
    expect(tanOf({ CTYPE1: 'GLON-TAN', CTYPE2: 'GLAT-TAN' })).toBeNull();
    expect(tanOf({ CTYPE1: 'DEC--TAN', CTYPE2: 'RA---TAN' })).toBeNull();
  });

  it('keeps its mosaic pixels but has no sky or compass', () => {
    const f = new TileFrame(tile, {} as MosaicInfo, null, 10, 10);
    expect(f.toMosaic(0.5, 0.5)).toEqual([100.5, 209.5]);
    expect(f.toSky(0.5, 0.5)).toBeNull();
    expect(f.compass()).toBeNull();
  });
});

describe('passesReview', () => {
  const f = (verdict: Filters['verdict']): Filters => ({
    text: '',
    verdict,
    mosaic: '',
    lane: '',
  });
  const ring: VerdictRecord = {
    verdict: 'interesting',
    star: true,
    note: 'A Ring',
    updated: '',
  };

  it('filters on the verdict, the star, or the lack of a verdict', () => {
    expect(passesReview(f('all'), '', 'a', undefined)).toBe(true);
    expect(passesReview(f('unreviewed'), '', 'a', undefined)).toBe(true);
    expect(passesReview(f('unreviewed'), '', 'a', ring)).toBe(false);
    expect(passesReview(f('starred'), '', 'a', ring)).toBe(true);
    expect(passesReview(f('starred'), '', 'a', undefined)).toBe(false);
    expect(passesReview(f('interesting'), '', 'a', ring)).toBe(true);
    expect(passesReview(f('artifact'), '', 'a', ring)).toBe(false);
  });

  it('finds the text in the key and mosaic or the note', () => {
    expect(passesReview(f('all'), 'ring', 'a:1 jw01', ring)).toBe(true);
    expect(passesReview(f('all'), 'jw01', 'a:1 jw01', undefined)).toBe(true);
    expect(passesReview(f('all'), 'arc', 'a:1 jw01', ring)).toBe(false);
  });
});

describe('focusKind', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('treats text inputs and selects as typing, but not checkboxes or files', () => {
    const Input = function Input(
      this: { isContentEditable: boolean; type: string },
      type: string,
    ) {
      this.isContentEditable = false;
      this.type = type;
    } as unknown as new (type: string) => HTMLElement;
    const TextArea = function TextArea(this: { isContentEditable: boolean }) {
      this.isContentEditable = false;
    } as unknown as new () => HTMLElement;
    const Select = function Select(this: { isContentEditable: boolean }) {
      this.isContentEditable = false;
    } as unknown as new () => HTMLElement;
    vi.stubGlobal('HTMLInputElement', Input);
    vi.stubGlobal('HTMLTextAreaElement', TextArea);
    vi.stubGlobal('HTMLSelectElement', Select);

    expect(focusKind(new Input('text'))).toBe(true);
    expect(focusKind(new TextArea())).toBe(true);
    expect(focusKind(new Select())).toBe(true);
    expect(focusKind(new Input('checkbox'))).toBe(false);
    expect(focusKind(new Input('file'))).toBe(false);
    expect(focusKind(new Input('button'))).toBe(false);
    expect(focusKind({ isContentEditable: true } as unknown as HTMLElement)).toBe(true);
    expect(focusKind({ isContentEditable: false } as unknown as HTMLElement)).toBe(
      false,
    );
  });
});
