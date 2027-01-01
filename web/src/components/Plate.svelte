<script lang="ts">
  import { devicePixelRatio } from 'svelte/reactivity/window';
  import type { TileData } from '../lib/tiles';
  import { edgeTicks, scaleBar, type TileFrame } from '../lib/frame';
  import type { TileInfo } from '../lib/types';

  let {
    tile,
    data,
    error,
    frame,
    oncursor,
  }: {
    tile: TileInfo;
    data: TileData | null;
    error: string | null;
    frame: TileFrame | null;
    oncursor: (c: { ix: number; iy: number } | null) => void;
  } = $props();

  const M = 22;
  let canvas: HTMLCanvasElement | undefined = $state();
  let cw = $state(0);
  let ch = $state(0);
  // These store zoom relative to fit and the view centre as a fraction of the image,
  // so both carry across tiles.
  let rel = $state(1);
  let cfx = $state(0.5);
  let cfy = $state(0.5);

  const W = $derived(data?.width ?? 1);
  const H = $derived(data?.height ?? 1);
  const fitZoom = $derived(Math.max(1e-3, Math.min(cw / W, ch / H)));
  const zoom = $derived(fitZoom * rel);
  const cx = $derived(cfx * W);
  const cy = $derived(cfy * H);

  const toScreen = (ix: number, iy: number): [number, number] => [
    (ix - cx) * zoom + cw / 2,
    (iy - cy) * zoom + ch / 2,
  ];
  const toImage = (sx: number, sy: number): [number, number] => [
    (sx - cw / 2) / zoom + cx,
    (sy - ch / 2) / zoom + cy,
  ];

  export function fit() {
    rel = 1;
    cfx = 0.5;
    cfy = 0.5;
  }

  // Zoom stays between a quarter of fit and 64 screen pixels per image pixel.
  const clampRel = (r: number) => Math.min(64 / fitZoom, Math.max(0.25, r));

  // The view centre stays on the image, so some of it is always in view.
  function centreAt(fx: number, fy: number) {
    cfx = Math.min(1, Math.max(0, fx));
    cfy = Math.min(1, Math.max(0, fy));
  }

  export function oneToOne() {
    // A hidden plate has no size to measure 1:1 against.
    if (cw > 0 && ch > 0 && data) {
      rel = clampRel(1 / fitZoom);
    }
  }

  $effect(() => {
    const ctx = canvas?.getContext('2d');
    if (!canvas || !ctx) {
      return;
    }
    // The backing store follows the device's pixels, so a stamp stays sharp at 1:1.
    const dpr = devicePixelRatio.current ?? 1;
    const bw = Math.round(cw * dpr);
    const bh = Math.round(ch * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, cw, ch);
    if (!data) {
      return;
    }
    // The image is smoothed when shrunk, and pixels stay square once each one is
    // big enough to see.
    ctx.imageSmoothingEnabled = zoom < 2;
    const [x, y] = toScreen(0, 0);
    ctx.drawImage(data.bitmap, x, y, W * zoom, H * zoom);
  });

  /** This returns where the image's first w by h pixels show, or null under `min` px. */
  const shown = (w: number, h: number, min: number) => {
    const [x0, y0] = toScreen(0, 0);
    const [x1, y1] = toScreen(w, h);
    const l = Math.max(0, Math.round(x0));
    const t = Math.max(0, Math.round(y0));
    const r = Math.min(cw, Math.round(x1));
    const b = Math.min(ch, Math.round(y1));
    return data && r - l > min && b - t > min ? { l, t, w: r - l, h: b - t } : null;
  };
  // Furniture drawn over the canvas is kept to the part of the viewport that the
  // image covers.
  const vis = $derived(shown(W, H, 40) ?? { l: 0, t: 0, w: cw, h: ch });
  // The colour panel has the least noise, so the compass and scale bar go there and
  // shrink to keep its middle clear. A sheet's label already has the top of the panel.
  const home = $derived((frame && shown(frame.panelW, frame.panelH, 100)) ?? vis);
  const k = $derived(Math.min(1, home.w / 240));
  const north = $derived([
    home.l + home.w - 44 * k,
    tile.panels ? home.t + home.h - 44 * k : home.t + 44 * k,
  ]);
  const ruler = $derived([home.l + 14 * k, home.t + home.h - 16 * k]);
  const ticks = $derived(
    frame?.wcs && !tile.compact && data && cw > 0
      ? edgeTicks(
          vis.w,
          vis.h,
          (x, y) => frame.toSky(...toImage(vis.l + x, vis.t + y)) ?? [NaN, NaN],
        )
      : [],
  );
  // These are both arms at this scale, and the edges of the backing around them.
  const compass = $derived.by(() => {
    const c = frame?.compass();
    if (!c) {
      return null;
    }
    const [nx, ny, ex, ey] = [c.n[0] * k, c.n[1] * k, c.e[0] * k, c.e[1] * k];
    const l = Math.min(0, nx * 34, ex * 26) - 8;
    const t = Math.min(0, ny * 34, ey * 26) - 8;
    const r = Math.max(0, nx * 34, ex * 26) + 8;
    const b = Math.max(0, ny * 34, ey * 26) + 8;
    return { nx, ny, ex, ey, l, t, w: r - l, h: b - t };
  });
  const bar = $derived(
    frame ? scaleBar(frame.arcsecPerPx / zoom, Math.min(90, home.w * 0.4)) : null,
  );
  // These are the same edges in the frame's coordinates, which sit M outside the
  // viewport.
  const L = $derived(M + vis.l);
  const T = $derived(M + vis.t);
  const R = $derived(M + vis.l + vis.w);
  const B = $derived(M + vis.t + vis.h);
  const corners = $derived<[number, number, number, number][]>([
    [L - 0.5, T - 0.5, -1, -1],
    [R + 0.5, T - 0.5, 1, -1],
    [L - 0.5, B + 0.5, -1, 1],
    [R + 0.5, B + 0.5, 1, 1],
  ]);
  // One pointer drags to pan, two pointers pinch, and the wheel zooms about the
  // pointer.
  let drag: { x: number; y: number; cfx: number; cfy: number } | null = null;
  // eslint-disable-next-line svelte/prefer-svelte-reactivity -- Nothing on screen reads this map.
  const down = new Map<number, [number, number]>();

  function local(e: { clientX: number; clientY: number }): [number, number] {
    // Only the canvas sends these events, so it is bound by then.
    const r = canvas?.getBoundingClientRect() ?? new DOMRect();
    return [e.clientX - r.left, e.clientY - r.top];
  }

  /**
   * This zooms by `f` and keeps the image point under viewport point (sx, sy) where
   * it is.
   */
  function zoomAbout(sx: number, sy: number, f: number) {
    if (!data) {
      return;
    }
    const [ix, iy] = toImage(sx, sy);
    const next = clampRel(rel * f);
    const z = fitZoom * next;
    rel = next;
    centreAt((ix - (sx - cw / 2) / z) / W, (iy - (sy - ch / 2) / z) / H);
  }

  export function zoomBy(f: number) {
    zoomAbout(cw / 2, ch / 2, f);
  }

  /**
   * This moves the view by a share of the viewport, so (1, 0) shows what was one
   * screen to the right.
   */
  export function panBy(dx: number, dy: number) {
    centreAt(cfx + (dx * cw) / zoom / W, cfy + (dy * ch) / zoom / H);
  }

  function onpointerdown(e: PointerEvent) {
    if (e.button !== 0) {
      return;
    }
    canvas?.setPointerCapture(e.pointerId);
    down.set(e.pointerId, [e.clientX, e.clientY]);
    // A second finger turns the drag into a pinch.
    drag = down.size === 1 ? { x: e.clientX, y: e.clientY, cfx, cfy } : null;
  }

  function pinch(e: PointerEvent, was: [number, number]) {
    const other = [...down].find(([id]) => id !== e.pointerId)?.[1];
    if (!other) {
      return;
    }
    // The midpoint moves half as far as the finger that moved.
    centreAt(
      cfx - (e.clientX - was[0]) / 2 / zoom / W,
      cfy - (e.clientY - was[1]) / 2 / zoom / H,
    );
    const before = Math.hypot(was[0] - other[0], was[1] - other[1]);
    const after = Math.hypot(e.clientX - other[0], e.clientY - other[1]);
    if (before > 0 && after > 0) {
      const mid = {
        clientX: (e.clientX + other[0]) / 2,
        clientY: (e.clientY + other[1]) / 2,
      };
      zoomAbout(...local(mid), after / before);
    }
  }

  function onpointermove(e: PointerEvent) {
    const was = down.get(e.pointerId);
    if (was) {
      down.set(e.pointerId, [e.clientX, e.clientY]);
    }
    if (was && down.size === 2) {
      pinch(e, was);
    } else if (was && drag) {
      centreAt(
        drag.cfx - (e.clientX - drag.x) / zoom / W,
        drag.cfy - (e.clientY - drag.y) / zoom / H,
      );
    }
    if (!data) {
      return;
    }
    const [ix, iy] = toImage(...local(e));
    oncursor(ix >= 0 && iy >= 0 && ix < W && iy < H ? { ix, iy } : null);
  }

  function onpointerup(e: PointerEvent) {
    down.delete(e.pointerId);
    // The finger still down after a pinch carries on as a drag from where it is.
    const [rest] = down.values();
    drag = rest && down.size === 1 ? { x: rest[0], y: rest[1], cfx, cfy } : null;
    if (canvas?.hasPointerCapture(e.pointerId)) {
      canvas.releasePointerCapture(e.pointerId);
    }
  }

  function onwheel(e: WheelEvent) {
    e.preventDefault();
    zoomAbout(...local(e), Math.exp(-e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0018)));
  }
</script>

{#snippet part(p: { v: string; u: string }, lastPart: boolean)}
  {@const sup = p.u === 'h' || p.u === 'm' || p.u === 's'}
  <!-- The unit has a smaller font, so an em down would be further than an em up. -->
  <tspan>{p.v}</tspan><tspan class="u" dy={sup ? '-3.6' : undefined}>
    {p.u}
  </tspan>{#if sup || !lastPart}<tspan dy={sup ? '3.6' : undefined}>
      {lastPart ? '' : ' '}
    </tspan>{/if}
{/snippet}

<section class="plate" aria-label="Plate">
  <div class="toolbar">
    <button class="ctl" onclick={fit} title="Fit the stamp to the view (f)">
      Fit
    </button>
    <button class="ctl" onclick={oneToOne} title="One image pixel per screen pixel (0)">
      1:1
    </button>
    <span class="zoom num" title="Screen pixels per image pixel">
      {#if data}{zoom.toFixed(2)}<span class="u">&times;</span>{:else}--{/if}
    </span>
    {#if tile.panels}
      <p
        class="caption"
        title="The numbers after RGB are the filters shown in red, green, and blue. No Data means JWST did not cover this object in that filter."
      >
        This is one object as a colour composite, then in each JWST filter from short to
        long wavelength.
      </p>
    {/if}
  </div>

  <div class="stage">
    <div
      class="viewport"
      style:inset="{M}px"
      bind:clientWidth={cw}
      bind:clientHeight={ch}
    >
      <!-- svelte-ignore a11y_no_interactive_element_to_noninteractive_role -->
      <canvas
        bind:this={canvas}
        role="img"
        class:grab={Boolean(data)}
        class:sheet={Boolean(tile.panels)}
        {onpointerdown}
        {onpointermove}
        {onpointerup}
        onpointercancel={onpointerup}
        onpointerleave={() => {
          oncursor(null);
        }}
        {onwheel}
        ondblclick={fit}
        aria-label="Object {tile.rank}, drag to pan and scroll to zoom"
      ></canvas>

      {#if !data && !error}
        <div class="skeleton" aria-live="polite">
          <span class="label">Loading Rank {tile.rank}</span>
        </div>
      {/if}
      {#if error}
        <div class="failed" role="alert">
          <p>{error}</p>
        </div>
      {/if}

      <svg class="over" width={cw} height={ch} aria-hidden="true">
        {#if frame && frame.panels > 1}
          {@const [x, y] = toScreen(0, 0)}
          {@const side = frame.panelW * zoom}
          <!-- Noisy neighbours run together without a line between them. -->
          <pattern
            id="seams"
            {x}
            {y}
            width={side}
            height={side}
            patternUnits="userSpaceOnUse"
          >
            <path class="seam" d="M{side} 0 H0 V{side}" />
          </pattern>
          <rect {x} {y} width={W * zoom} height={H * zoom} fill="url(#seams)" />
        {/if}
        {#if compass}
          <g class="compass" transform="translate({north.join(' ')})">
            <rect
              class="backing"
              x={compass.l}
              y={compass.t}
              width={compass.w}
              height={compass.h}
              rx="3"
            />
            <circle r="2" />
            <line x2={compass.nx * 26} y2={compass.ny * 26} />
            <line x2={compass.ex * 18} y2={compass.ey * 18} />
            <text x={compass.nx * 34} y={compass.ny * 34} dy="0.35em">N</text>
            <text x={compass.ex * 26} y={compass.ey * 26} dy="0.35em">E</text>
          </g>
        {/if}
        {#if bar}
          <g class="scalebar" transform="translate({ruler.join(' ')})">
            <rect
              class="backing"
              x="-6"
              y="-21"
              width={bar.px + 12}
              height="26"
              rx="3"
            />
            <path d="M0 -4 V0 H{bar.px} V-4" />
            <text x={bar.px / 2} y="-8">{bar.label}</text>
          </g>
        {/if}
      </svg>
    </div>

    <svg class="frame" aria-hidden="true">
      <rect x={L - 0.5} y={T - 0.5} width={vis.w + 1} height={vis.h + 1} />
      {#each ticks as t, i (i)}
        {#if t.edge === 'top' || t.edge === 'bottom'}
          {@const x = L + t.at}
          {@const y = t.edge === 'top' ? T : B}
          <line x1={x} x2={x} y1={y} y2={t.edge === 'top' ? y + 6 : y - 6} />
          <text
            class="tl"
            {x}
            y={t.edge === 'top' ? T - 7 : B + 15}
            text-anchor="middle"
          >
            {#each t.parts as p, j (j)}{@render part(
                p,
                j === t.parts.length - 1,
              )}{/each}
          </text>
        {:else}
          {@const y = T + t.at}
          {@const x = t.edge === 'left' ? L : R}
          <line x1={x} x2={t.edge === 'left' ? x + 6 : x - 6} y1={y} y2={y} />
          <text
            class="tl"
            transform="translate({t.edge === 'left'
              ? L - 8
              : R + 8} {y}) rotate({t.edge === 'left' ? -90 : 90})"
            text-anchor="middle"
          >
            {#each t.parts as p, j (j)}{@render part(
                p,
                j === t.parts.length - 1,
              )}{/each}
          </text>
        {/if}
      {/each}
      {#each corners as [x, y, sx, sy], i (i)}
        <path
          class="corner"
          d="M{x + sx * 3} {y} H{x + sx * 12} M{x} {y + sy * 3} V{y + sy * 12}"
        />
      {/each}
    </svg>
  </div>
</section>

<style>
  .plate {
    display: grid;
    grid-template-rows: auto 1fr;
    min-width: 0;
    min-height: 0;
    background: var(--ground);
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-bottom: 1px solid var(--rule);
    min-height: 37px;
  }
  .zoom {
    color: var(--anno);
    min-width: 46px;
  }
  .zoom .u {
    color: var(--chalk-3);
    margin-left: 1px;
  }
  .caption {
    flex: 1 1 260px;
    margin: 0;
    color: var(--chalk-2);
    font-size: 11px;
  }
  .stage {
    position: relative;
    min-height: 0;
    overflow: hidden;
  }
  /* The Plate theme reads stamps as negatives, the way plates were read on a light
     table. */
  :global([data-theme='plate']) canvas {
    filter: grayscale(1) invert(1);
  }
  /* A sheet's first panel is there for its colour, and turning the hue back after the
     negative keeps red objects red. */
  :global([data-theme='plate']) canvas.sheet {
    filter: invert(1) hue-rotate(180deg);
  }
  .viewport {
    position: absolute;
    overflow: hidden;
    background: var(--ground-sunk);
  }
  canvas {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    display: block;
    touch-action: none;
    cursor: crosshair;
  }
  canvas.grab:active {
    cursor: grabbing;
  }
  .skeleton,
  .failed {
    position: absolute;
    inset: 0;
    display: grid;
    place-items: center;
    pointer-events: none;
    background: var(--ground-sunk);
  }
  .skeleton .label {
    color: var(--anno);
    background: var(--ground-sunk);
    padding: 4px 8px;
  }
  .failed p {
    max-width: 46ch;
    background: var(--ground-sunk);
    padding: 10px 14px;
    border: 1px solid var(--rule-strong);
    color: var(--chalk);
  }
  .over {
    position: absolute;
    inset: 0;
    pointer-events: none;
    overflow: visible;
  }
  /* The pattern cuts off the outer half of this stroke, which leaves a hairline. */
  .seam {
    fill: none;
    stroke: var(--rule-strong);
    stroke-width: 2;
  }
  .backing {
    fill: var(--ground-sunk);
    opacity: 0.8;
  }
  .compass line {
    stroke: var(--anno);
    stroke-width: 1.25;
  }
  .compass circle {
    fill: var(--anno);
  }
  .compass text,
  .scalebar text {
    fill: var(--anno);
    font-family: var(--font-num);
    font-variant-numeric: slashed-zero;
    font-size: 11px;
    text-anchor: middle;
    paint-order: stroke;
    stroke: var(--ground-sunk);
    stroke-width: 3px;
    stroke-linejoin: round;
  }
  .scalebar path {
    fill: none;
    stroke: var(--anno);
    stroke-width: 1.25;
  }
  .frame {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
  }
  .frame rect {
    fill: none;
    stroke: var(--rule-strong);
    stroke-width: 1;
  }
  .frame line,
  .corner {
    stroke: var(--anno);
    stroke-width: 1;
  }
  .tl {
    fill: var(--anno);
    font-family: var(--font-num);
    font-size: 11px;
    font-variant-numeric: tabular-nums slashed-zero;
  }
  .tl .u {
    font-size: 8px;
    fill: var(--anno-2);
  }
</style>
