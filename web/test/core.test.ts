import { describe, expect, it, vi } from 'vitest';
import { Tan, decDms, icrsToGalactic, raHms } from '../src/lib/wcs';
import { TileCache } from '../src/lib/cache';
import { TileFrame, edgeTicks } from '../src/lib/frame';
import { NO_LANE, laneLabel, type MosaicInfo, type TileInfo } from '../src/lib/types';

describe('Tan', () => {
  // These are reference values from astropy 8.0.2 with the same keywords.
  const wcs = new Tan({
    CTYPE1: 'RA---TAN',
    CTYPE2: 'DEC--TAN',
    CRPIX1: 2274.5,
    CRPIX2: 2306.5,
    CRVAL1: 110.8375,
    CRVAL2: -73.4547,
    CD1_1: -1.6444620863753398e-5,
    CD1_2: 5.985352508199202e-6,
    CD2_1: -5.985352508199202e-6,
    CD2_2: -1.6444620863753398e-5,
  });

  it('maps pixels to sky like astropy', () => {
    const [ra, dec] = wcs.pix2world(100, 4000);
    expect(ra).toBeCloseTo(110.9988034943329, 10);
    expect(dec).toBeCloseTo(-73.46947188260971, 10);
    const [ra0, dec0] = wcs.pix2world(2274.5, 2306.5);
    expect(ra0).toBeCloseTo(110.8375, 12);
    expect(dec0).toBeCloseTo(-73.4547, 12);
  });

  it('maps sky to pixels like astropy', () => {
    const [x, y] = wcs.world2pix(110.9, -73.5);
    expect(x).toBeCloseTo(2206.8567283593407, 7);
    expect(y).toBeCloseTo(5086.385386365631, 7);
  });

  it('formats sexagesimal and galactic coordinates', () => {
    expect(raHms(110.8375)).toBe('07:23:21.00');
    expect(decDms(-73.4547, 2)).toBe('−73:27:16.92');
    expect(raHms(359.99999999)).toBe('00:00:00.00');
    // astropy goes through FK5 for galactic, which moves it by about 0.02 arcsec.
    const [l, b] = icrsToGalactic(110.8375, -73.4547);
    expect(l).toBeCloseTo(284.9938224656199, 4);
    expect(b).toBeCloseTo(-23.69871978177526, 4);
  });
  it('accepts TAN-SIP, off-diagonal CD matrices, and guards opposite-hemisphere sky', () => {
    const sip = new Tan({
      CTYPE1: 'RA---TAN-SIP',
      CTYPE2: 'DEC--TAN-SIP',
      CRPIX1: 50,
      CRPIX2: 50,
      CRVAL1: 10,
      CRVAL2: 20,
      CD1_2: -1e-5,
      CD2_1: 1e-5,
    });
    expect(sip.pix2world(50, 50)).toEqual([10, 20]);
    const [x, y] = sip.world2pix(190, -20);
    expect(Number.isNaN(x)).toBe(true);
    expect(Number.isNaN(y)).toBe(true);
  });
});

describe('TileFrame', () => {
  const wcs = new Tan({
    CTYPE1: 'RA---TAN',
    CTYPE2: 'DEC--TAN',
    CRPIX1: 106,
    CRPIX2: 206,
    CRVAL1: 150,
    CRVAL2: 2,
    CD1_1: -0.03 / 3600,
    CD2_2: 0.03 / 3600,
  });
  const tile = {
    x0: 100,
    y0: 200,
    size: 10,
    ra: 150,
    dec: 2,
  } as TileInfo;
  const mosaic = { pixel_scale_arcsec: 0.03 } as MosaicInfo;
  const f = new TileFrame(tile, mosaic, wcs, 10, 10);

  it("maps the top image row to the tile's highest mosaic row", () => {
    expect(f.toMosaic(0, 0)).toEqual([100, 210]);
    expect(f.toMosaic(5, 5)).toEqual([105, 205]);
    expect(f.toMosaic(10, 10)).toEqual([110, 200]);
  });

  it('round-trips mosaic pixels and maps image centre to tile RA/Dec', () => {
    expect(f.fromMosaic(...f.toMosaic(3.25, 7.75))).toEqual([3.25, 7.75]);
    const sky = f.toSky(f.width / 2, f.height / 2);
    expect(sky).not.toBeNull();
    expect(sky?.[0]).toBeCloseTo(tile.ra, 10);
    expect(sky?.[1]).toBeCloseTo(tile.dec, 10);
  });

  it('scales compact four-panel tiles to one panel width (112 px = size)', () => {
    const compact = {
      x0: 60,
      y0: 160,
      size: 80,
      ra: 150,
      dec: 2,
      compact: true,
    } as TileInfo;
    const cf = new TileFrame(compact, mosaic, wcs, 224, 224);
    expect(cf.arcsecPerPx * 112).toBeCloseTo(2.4, 10);
    // Each panel centre maps to the tile's mosaic centre (100, 200) rather than off by 2x.
    const wantSky = wcs.pix2world(101, 201);
    for (const [cx, cy] of [
      [56, 56],
      [168, 168],
    ] as const) {
      expect(cf.toMosaic(cx, cy)).toEqual([100, 200]);
      const sky = cf.toSky(cx, cy);
      expect(sky?.[0]).toBeCloseTo(wantSky[0], 10);
      expect(sky?.[1]).toBeCloseTo(wantSky[1], 10);
    }
    const sheet = new TileFrame({ ...compact, panels: 3 }, mosaic, wcs, 384, 384);
    expect(sheet.arcsecPerPx * 128).toBeCloseTo(2.4, 10);
    // Six panels fill only two rows, so this sheet is wider than it is tall.
    const short = new TileFrame({ ...compact, panels: 3 }, mosaic, wcs, 384, 256);
    expect(short.scaleY).toBe(short.scaleX);
    expect(short.toMosaic(64, 64)).toEqual([100, 200]);
    expect(short.toMosaic(320, 192)).toEqual([100, 200]);
  });
});

describe('edgeTicks', () => {
  it('keeps a full label clear of the corner marks', () => {
    // At 0.01 arcseconds per px, RA lines cross the top edge at 27, 177, 327, and 477 px.
    const sky = (x: number, y: number): [number, number] => [
      (100.018 * 15 - 0.01 * x) / 3600,
      (0.01 * y) / 3600,
    ];
    const top = edgeTicks(600, 600, sky).filter((t) => t.edge === 'top');
    expect(top.map((t) => Math.round(t.at))).toEqual([177, 327, 477]);
    expect(top[0]?.parts.map((p) => p.v + p.u)).toEqual(['00h', '01m', '39.9s']);
  });
});

describe('laneLabel', () => {
  it('names a Tier B lane and leaves any other as plain words', () => {
    expect(laneLabel('Q6_unimagined_ood')).toBe('Q6 · Unimagined');
    expect(laneLabel('explore')).toBe('explore');
    expect(laneLabel('Q9_not_named_yet')).toBe('Q9 not named yet');
    expect(laneLabel(NO_LANE)).toBe(NO_LANE);
  });
});

describe('TileCache', () => {
  it('stops the loads a step leaves behind and keeps the rest', async () => {
    const asked: [string, AbortSignal][] = [];
    vi.stubGlobal('fetch', (url: string, init: { signal: AbortSignal }) => {
      asked.push([url, init.signal]);
      // This never answers, like a slow server, and fails the way fetch does when
      // stopped.
      return new Promise((_resolve, reject) => {
        const stop = () => {
          reject(new DOMException('stopped', 'AbortError'));
        };
        if (init.signal.aborted) {
          stop();
        }
        init.signal.addEventListener('abort', stop);
      });
    });
    const cache = new TileCache('');
    const left = cache.get(0);
    const wanted = cache.get(1);
    void cache.prefetch([2], [1, 2]);
    await expect(left).rejects.toThrow('stopped');
    const stopped = (id: string) =>
      asked.filter(([url]) => url.includes(id)).map(([, signal]) => signal.aborted);
    expect(stopped('000000')).not.toContain(false);
    expect(stopped('000001')).toEqual([false]);
    expect(stopped('000002')).toEqual([false]);
    // Coming back asks again instead of handing over the stopped load.
    expect(cache.get(0)).not.toBe(left);
    expect(cache.get(1)).toBe(wanted);
    vi.unstubAllGlobals();
  });
});
