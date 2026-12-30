<script lang="ts">
  import Glyph from './Glyph.svelte';
  import Locator from './Locator.svelte';
  import type { TileData } from '../lib/tiles';
  import type { TileFrame } from '../lib/frame';
  import { VERDICTS, type Bundle, type Theme, type Verdict } from '../lib/types';
  import { decDms, icrsToGalactic, raHms, signed } from '../lib/wcs';
  import type { Verdicts } from '../lib/verdicts.svelte';

  let {
    bundle,
    base,
    current,
    data,
    frame,
    cursor,
    verdicts,
    order,
    theme,
    advance = $bindable(),
    noteEl = $bindable(),
    onselect,
    onverdict,
    onstar,
  }: {
    bundle: Bundle;
    base: string;
    current: number;
    data: TileData | null;
    frame: TileFrame | null;
    cursor: { ix: number; iy: number } | null;
    verdicts: Verdicts;
    order: Int32Array;
    theme: Theme;
    advance: boolean;
    noteEl?: HTMLTextAreaElement | undefined;
    onselect: (i: number) => void;
    onverdict: (v: Verdict | null) => void;
    onstar: () => void;
  } = $props();

  const tile = $derived.by(() => {
    const t = bundle.tiles[current];
    if (!t) {
      throw new Error(`The list has no object ${String(current)}`);
    }
    return t;
  });
  const mosaic = $derived(bundle.mosaics[tile.mosaic]);
  const record = $derived(verdicts.map.get(tile.key));

  // With no pointer on the plate, the readout shows the stamp's centre, so it is
  // never empty.
  const probe = $derived.by(() => {
    if (cursor) {
      return { ...cursor, live: true };
    }
    return data ? { ix: data.width / 2, iy: data.height / 2, live: false } : null;
  });

  const read = $derived.by(() => {
    if (!probe || !data || !frame) {
      return null;
    }
    const px = Math.floor(probe.ix);
    const py = Math.floor(probe.iy);
    if (tile.compact) {
      // A compact tile or band sheet packs multiple panels, so a single-frame WCS
      // would sit on the seam.
      return {
        px,
        py,
        mosaic: null as [number, number] | null,
        sky: {
          ra: tile.ra,
          dec: tile.dec,
          gal: icrsToGalactic(tile.ra, tile.dec),
        },
      };
    }
    const sx = probe.live ? px + 0.5 : probe.ix;
    const sy = probe.live ? py + 0.5 : probe.iy;
    const sky = frame.toSky(sx, sy);
    return {
      px,
      py,
      mosaic: frame.toMosaic(sx, sy),
      sky: sky ? { ra: sky[0], dec: sky[1], gal: icrsToGalactic(...sky) } : null,
    };
  });

  const probeAside = $derived.by(() => {
    if (tile.compact) {
      return tile.panels ? 'band sheet' : '4-panel tile';
    }
    return probe?.live ? undefined : 'pointer off plate';
  });

  const sed = $derived.by(() => {
    const valid = (tile.sed ?? []).filter(([um]) => um > 0);
    if (!valid.length) {
      return null;
    }
    const minUm = Math.min(0.7, ...valid.map(([u]) => u));
    const maxUm = Math.max(4.84, ...valid.map(([u]) => u));
    const logSpan = Math.log(maxUm / minUm) || 1;
    const sedX = (um: number) => 8 + (Math.log(um / minUm) / logSpan) * 294;
    const errs = valid
      .map(([, , e]) => e)
      .filter((e) => e > 0)
      .sort((a, b) => a - b);
    const typErr = errs[Math.floor(errs.length / 2)] ?? 0;
    const cap = typErr > 0 ? 2 * typErr : Infinity;
    const maxAbs = Math.max(1e-6, ...valid.map(([, f]) => Math.abs(f)));
    const scale = typErr > 0 ? Math.max(typErr, 1e-6) : Math.max(0.1 * maxAbs, 1e-6);
    const sy = (v: number) => Math.asinh(v / scale);
    const hi = Math.max(0, ...valid.map(([, f, e]) => sy(f + Math.min(e, cap))));
    const lo = Math.min(0, ...valid.map(([, f, e]) => sy(f - Math.min(e, cap))));
    const y = (v: number) => 104 - ((sy(v) - lo) / (hi - lo || 1)) * 98;
    const clampY = (v: number) => Math.max(2, Math.min(106, y(v)));
    const pts = valid.map(([um, f, e]) => ({
      x: sedX(um),
      y: clampY(f),
      top: clampY(f + e),
      end: clampY(f - e),
      label: `${um.toFixed(2)} µm: ${f.toPrecision(3)} ± ${e.toPrecision(3)}`,
    }));
    const ticks = [0.5, 1, 2, 4, 8, 15, 25]
      .filter((u) => u >= minUm && u <= maxUm)
      .map((u) => ({ um: u, x: Math.max(22, Math.min(288, sedX(u))) }));
    return {
      zero: clampY(0),
      pts,
      ticks,
      summary: `Flux by wavelength: ${pts.map((p) => p.label).join(', ')}`,
    };
  });

  const arcsec = $derived((mosaic?.pixel_scale_arcsec ?? 0) * tile.size);
  // The note is saved after a pause in typing and whenever the tile changes.
  let draft = $state('');
  let draftKey = '';
  // This tracks whether the draft holds typing that is not saved yet. Without it, a
  // note that an import or another tab brought in would be overwritten by the stale
  // draft.
  let dirty = false;
  let timer: ReturnType<typeof setTimeout> | null = null;
  let copyTimer: ReturnType<typeof setTimeout> | null = null;
  function commitNote() {
    if (timer) {
      clearTimeout(timer);
    }
    timer = null;
    if (dirty && draftKey) {
      verdicts.update(draftKey, { note: draft });
    }
    dirty = false;
  }
  function typed() {
    dirty = true;
    if (timer) {
      clearTimeout(timer);
    }
    timer = setTimeout(commitNote, 700);
  }
  $effect(() => {
    const key = tile.key;
    const stored = verdicts.map.get(key)?.note ?? '';
    if (key !== draftKey) {
      commitNote();
      draftKey = key;
      draft = stored;
    } else if (!dirty) {
      draft = stored;
    }
  });
  $effect(() => {
    // A tab closed inside the pause would lose what was typed.
    const onBeforeUnload = (e: BeforeUnloadEvent) => {
      if (dirty) {
        commitNote();
        e.preventDefault();
      }
    };
    addEventListener('beforeunload', onBeforeUnload);
    addEventListener('pagehide', commitNote);
    return () => {
      removeEventListener('beforeunload', onBeforeUnload);
      removeEventListener('pagehide', commitNote);
      commitNote();
      if (copyTimer) {
        clearTimeout(copyTimer);
      }
    };
  });

  let copied = $state('');
  async function copy(text: string, what: string) {
    try {
      await navigator.clipboard.writeText(text);
      copied = what;
    } catch {
      copied = 'blocked';
    }
    if (copyTimer) {
      clearTimeout(copyTimer);
    }
    copyTimer = setTimeout(() => {
      copied = '';
      copyTimer = null;
    }, 1600);
  }
  const formatUpdated = (s: string) =>
    s.replace('T', ' ').replace(/(?:\.\d+)?(?:Z|\+00:00)$/u, ' UTC');

  const radius = $derived(Math.max(5, (arcsec / 2) * Math.SQRT2));
  const links = $derived.by(() => {
    const ra = tile.ra.toFixed(6);
    const dec = tile.dec.toFixed(6);
    const fovDeg = Math.max(0.01, (arcsec * 2) / 3600).toFixed(4);
    const pos = encodeURIComponent(`${ra} ${dec}`);
    return [
      {
        label: 'ESASky',
        href: `https://sky.esa.int/esasky/?target=${pos}&fov=${fovDeg}&cooframe=J2000&sci=true`,
      },
      {
        label: 'Aladin Lite',
        href: `https://aladin.cds.unistra.fr/AladinLite/?target=${pos}&fov=${fovDeg}&survey=CDS%2FP%2FDSS2%2Fcolor`,
      },
      {
        label: 'SIMBAD Cone',
        href: `https://simbad.cds.unistra.fr/simbad/sim-coo?Coord=${pos}&CooFrame=ICRS&Radius=${radius.toFixed(1)}&Radius.unit=arcsec&submit=submit%20query`,
      },
      {
        label: 'NED Cone',
        href: `https://ned.ipac.caltech.edu/conesearch?search_type=Near%20Position%20Search&in_csys=Equatorial&in_equinox=J2000&coordinates=${encodeURIComponent(`${ra}d ${dec}d`)}&radius=${(radius / 60).toFixed(3)}`,
      },
      {
        label: 'MAST Portal',
        href: `https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html?searchQuery=${pos}`,
      },
      {
        label: 'Legacy DR10',
        href: `https://www.legacysurvey.org/viewer?ra=${ra}&dec=${dec}&layer=ls-dr10&zoom=16`,
      },
    ];
  });

  // These handle import and export for the hosted demo where verdicts stay in the
  // browser.
  let importMsg = $state('');
  function exportCsv() {
    commitNote();
    const blob = new Blob([verdicts.toCsv(bundle)], { type: 'text/csv' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${bundle.run.id ?? bundle.run.name}-verdicts.csv`;
    a.click();
    setTimeout(() => {
      URL.revokeObjectURL(a.href);
    }, 1000);
  }
  async function importFile(e: Event & { currentTarget: HTMLInputElement }) {
    const f = e.currentTarget.files?.[0];
    e.currentTarget.value = '';
    if (!f) {
      return;
    }
    try {
      const { taken, skipped } = verdicts.importText(await f.text());
      const left = skipped
        ? ` Skipped ${String(skipped)} ${skipped === 1 ? 'row that moved, is' : 'rows that moved, are'} not in this list, or had nothing to import.`
        : '';
      importMsg = `Took ${String(taken)} ${taken === 1 ? 'object' : 'objects'} from ${f.name}.${left}`;
    } catch (err) {
      importMsg = `Couldn't read ${f.name}. ${err instanceof Error ? err.message : String(err)}`;
    }
  }
</script>

{#snippet head(title: string, aside?: string)}
  <h2 class="bh">
    <span class="label">{title}</span>
    <span class="rule"></span>
    {#if aside}<span class="aside num">{aside}</span>{:else}<span class="node"
      ></span>{/if}
  </h2>
{/snippet}

<!-- svelte-ignore a11y_no_noninteractive_tabindex -->
<aside class="readout" aria-label="Readout" tabindex="0">
  {#if tile.description}
    <section class="block">
      {@render head('Description')}
      <p class="about">{tile.description}</p>
    </section>
  {/if}

  <section class="block">
    {@render head(!tile.compact && probe?.live ? 'Cursor' : 'Centre', probeAside)}
    {#if read}
      <dl class="facts">
        {#if !tile.compact}
          <dt>Stamp px</dt>
          <dd class="num">{read.px}, {read.py}</dd>
        {/if}
        {#if read.mosaic}
          <dt>Mosaic px</dt>
          <dd class="num">{read.mosaic[0].toFixed(1)}, {read.mosaic[1].toFixed(1)}</dd>
        {/if}
        {#if read.sky}
          {@const { ra, dec, gal } = read.sky}
          <dt>RA</dt>
          <dd class="num">
            <b>{raHms(ra, 3)}</b><span class="sub">{ra.toFixed(6)}&deg;</span>
          </dd>
          <dt>Dec</dt>
          <dd class="num">
            <b>{decDms(dec, 2)}</b><span class="sub">{signed(dec, 6)}&deg;</span>
          </dd>
          <dt>Galactic</dt>
          <dd class="num">
            l {gal[0].toFixed(5)}&deg; <span class="gap"></span> b {signed(
              gal[1],
              5,
            )}&deg;
          </dd>
        {:else}
          <dt>Sky</dt>
          <dd class="dim">This mosaic has no WCS the viewer reads.</dd>
        {/if}
      </dl>
    {:else}
      <p class="quiet">Waiting for the stamp to load.</p>
    {/if}
  </section>

  <section class="block">
    {@render head('Object')}
    <dl class="facts">
      <dt>Rank</dt>
      <dd class="num">
        <b>{tile.rank.toLocaleString('en-CA')}</b>
        <span class="dim">of {bundle.tiles.length.toLocaleString('en-CA')}</span>
      </dd>
      <dt>Score</dt>
      <dd class="num">
        {#if tile.score === null}<b>unscored</b>
          <span class="dim">nothing was left to compare it with</span>{:else}<b>
            {tile.score.toFixed(4)}
          </b>{/if}
      </dd>
      {#if tile.artefact !== undefined}
        <dt>Artefact</dt>
        <dd class="num">
          <b>{tile.artefact.toFixed(2)}</b>
          <span class="dim">
            {#if tile.flagged}quarantined{:else if tile.artefact >= 0.7}high, but still
              ranked{:else}of 1{/if}
          </span>
        </dd>
      {/if}
      {#if tile.z_phot !== undefined}
        <dt>Photo-z</dt>
        <dd class="num">
          <b>{tile.z_phot.toFixed(2)}</b>
          <span class="dim">nearest catalogue match</span>
        </dd>
      {/if}
      <dt>Field</dt>
      <dd class="name mosaic" title={tile.mosaic}>{tile.mosaic}</dd>
      {#if tile.lane}
        <dt>Lane</dt>
        <dd class="num">{tile.lane}</dd>
      {/if}
      {#if tile.triage}
        <dt>Triage</dt>
        <dd class="num">{tile.triage}</dd>
      {/if}
      <dt>Centre</dt>
      <dd class="num">
        <b>{raHms(tile.ra)}</b> <b>{decDms(tile.dec)}</b><span class="sub">
          {tile.ra.toFixed(5)}&deg; {signed(tile.dec, 5)}&deg;
        </span>
      </dd>
      <dt>Size</dt>
      <dd class="num">
        {tile.size} px <span class="gap"></span>
        {arcsec.toFixed(2)}&Prime;
      </dd>
      <dt>Pixels</dt>
      <dd>
        {#if data}
          <span class="num">{data.width} &times; {data.height}</span>
        {:else}
          <span class="dim">Loading</span>
        {/if}
      </dd>
    </dl>
  </section>

  {#if tile.axes}
    <section class="block">
      {@render head('Why It Ranks', '−log10 p')}
      <dl class="facts">
        {#each Object.entries(tile.axes).sort((a, b) => b[1] - a[1]) as [name, v] (name)}
          <dt>{name.replace(/_/gu, ' ')}</dt>
          <dd class="num axis">
            {v.toFixed(1)}<i style:width="{Math.max(0, Math.min(100, v * 10))}%"></i>
          </dd>
        {/each}
      </dl>
      <p class="quiet">
        {#if tile.panels}
          Each value is the largest of several tests within this run, so a 3 is more
          common than one in a thousand.
        {:else}
          A 3 is about one object in a thousand on that test within this run.
        {/if}
        The values are not corrected for the number of tests, and the score is not a probability.
      </p>
    </section>
  {/if}

  {#if sed}
    <section class="block">
      {@render head('SED Shape', `${String(sed.pts.length)} bands`)}
      <svg class="sed" viewBox="0 0 310 120" role="img" aria-label={sed.summary}>
        <line class="zero" x1="0" x2="310" y1={sed.zero} y2={sed.zero} />
        {#each sed.pts as p, i (i)}
          <g>
            <title>{p.label}</title>
            <line x1={p.x} x2={p.x} y1={p.top} y2={p.end} />
            <circle cx={p.x} cy={p.y} r="2.5" />
          </g>
        {/each}
        {#each sed.ticks as t (t.um)}<text x={t.x} y="118">{t.um} µm</text>{/each}
      </svg>
      <p class="quiet">
        {#if tile.panels}
          This is flux density at the centre in a matched 0.18&Prime; beam, so it shows
          the shape of the SED and not the total flux.
        {:else}
          Flux density by wavelength from this list&rsquo;s SED column.
        {/if}
      </p>
    </section>
  {/if}

  <section class="block">
    {@render head(
      'Verdict',
      record?.updated ? formatUpdated(record.updated) : undefined,
    )}
    <div class="verdicts">
      {#each VERDICTS as v (v.id)}
        <button
          class="ctl vbtn"
          aria-pressed={record?.verdict === v.id}
          onclick={() => {
            onverdict(v.id);
          }}
        >
          <Glyph verdict={v.id} />
          <span>{v.label}</span>
          <kbd>{v.key}</kbd>
        </button>
      {/each}
      <button
        class="ctl vbtn"
        onclick={() => {
          onverdict(null);
        }}
        disabled={!record?.verdict}
      >
        <Glyph verdict={null} />
        <span>Clear</span>
        <kbd>Del</kbd>
      </button>
      <button class="ctl vbtn" aria-pressed={Boolean(record?.star)} onclick={onstar}>
        <Glyph verdict={record?.star ? 'star' : 'star-off'} size={11} />
        <span>{record?.star ? 'Starred' : 'Star'}</span>
        <kbd>s</kbd>
      </button>
    </div>
    <label class="note">
      <span class="fl label">Note <kbd>n</kbd></span>
      <textarea
        bind:this={noteEl}
        bind:value={draft}
        oninput={typed}
        onblur={commitNote}
        rows="3"
        placeholder="What you see here, for whoever follows it up"></textarea>
    </label>
    <label class="check">
      <input type="checkbox" bind:checked={advance} /> Next object after a verdict
    </label>
    {#if !bundle.writable}
      <div class="io">
        <button class="ctl" onclick={exportCsv}>Export CSV</button>
        <label class="ctl file">
          Import<input
            type="file"
            accept=".csv,.json,text/csv,application/json"
            onchange={importFile}
          />
        </label>
      </div>
      {#if importMsg}<p class="quiet" role="status">{importMsg}</p>{/if}
    {/if}
  </section>

  <section class="block">
    {@render head('Field Locator')}
    <Locator {bundle} {base} {current} {order} {theme} {onselect} />
  </section>

  <section class="block">
    {@render head('Links Out', 'object centre')}
    <ul class="links">
      {#each links as l (l.label)}
        <li>
          <a href={l.href} target="_blank" rel="noopener noreferrer">
            {l.label}
            <svg width="9" height="9" viewBox="0 0 9 9" aria-hidden="true">
              <path
                d="M3 1.5 H7.5 V6 M7.5 1.5 L1.5 7.5"
                fill="none"
                stroke="currentColor"
                stroke-width="1.1"
              />
            </svg>
          </a>
        </li>
      {/each}
    </ul>
    <div class="io">
      <button
        class="ctl"
        onclick={() => copy(`${tile.ra.toFixed(6)} ${tile.dec.toFixed(6)}`, 'deg')}
      >
        {copied === 'deg' ? 'Copied' : 'Copy Degrees'}
      </button>
      <button
        class="ctl"
        onclick={() =>
          copy(
            `${raHms(tile.ra)} ${tile.dec < 0 ? '-' : '+'}${decDms(Math.abs(tile.dec)).slice(1)}`,
            'sexa',
          )}
      >
        {copied === 'sexa' ? 'Copied' : 'Copy Sexagesimal'}
      </button>
      {#if copied === 'blocked'}<span class="dim small">
          The browser blocked the clipboard.
        </span>{/if}
    </div>
  </section>

  <section class="block">
    {@render head('List')}
    <dl class="facts">
      <dt>Name</dt>
      <dd class="name">{bundle.run.name}</dd>
      <dt>Written</dt>
      <dd class="num">{bundle.run.created.slice(0, 10)}</dd>
    </dl>
  </section>
</aside>

<style>
  .readout {
    overflow-y: auto;
    overflow-x: hidden;
    scrollbar-gutter: stable;
    min-height: 0;
    border-left: 1px solid var(--rule);
    background: var(--ground-2);
  }
  .block {
    padding: 10px 14px 12px;
    border-bottom: 1px solid var(--rule);
    display: grid;
    gap: 8px;
  }
  .bh {
    margin: 0;
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: inherit;
    font-weight: inherit;
  }
  .bh .label {
    color: var(--anno);
  }
  .bh .rule {
    flex: 1;
    height: 1px;
    background: var(--rule);
  }
  .bh .node {
    width: 4px;
    height: 4px;
    background: var(--anno);
    transform: rotate(45deg);
    opacity: 0.7;
  }
  .bh .aside {
    color: var(--chalk-3);
    font-size: 10px;
  }
  .about {
    margin: 0;
    color: var(--chalk);
    line-height: 1.5;
  }
  .facts {
    display: grid;
    grid-template-columns: 74px 1fr;
    gap: 3px 10px;
    margin: 0;
    align-items: baseline;
  }
  dt {
    color: var(--chalk-3);
    font-size: 11px;
  }
  dd {
    margin: 0;
    min-width: 0;
    color: var(--chalk);
  }
  dd b {
    font-weight: 500;
    color: var(--anno);
  }
  dd .sub {
    display: block;
    color: var(--chalk-3);
  }
  .gap {
    display: inline-block;
    width: 8px;
  }
  .mosaic {
    font-size: 13.5px;
    overflow-wrap: anywhere;
  }
  .axis {
    display: grid;
    grid-template-columns: 34px 1fr;
    align-items: center;
  }
  .axis i {
    height: 3px;
    background: var(--bar);
  }
  .sed line {
    stroke: var(--anno);
  }
  .sed .zero {
    stroke: var(--rule-strong);
  }
  .sed circle {
    fill: var(--anno);
  }
  .sed text {
    fill: var(--chalk-3);
    font-size: 9px;
    text-anchor: middle;
  }
  .quiet {
    margin: 0;
    color: var(--chalk-2);
    font-size: 11.5px;
  }
  .small {
    font-size: 11px;
  }
  .fl {
    color: var(--chalk-3);
  }
  .check {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    color: var(--chalk-2);
    cursor: pointer;
    white-space: nowrap;
  }
  .check input {
    accent-color: var(--anno);
    margin: 0;
  }
  .verdicts {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px;
  }
  .vbtn {
    display: flex;
    align-items: center;
    gap: 7px;
    height: 28px;
    color: var(--chalk);
  }
  .vbtn span {
    flex: 1;
    text-align: left;
  }
  .vbtn[aria-pressed='true'] span {
    color: var(--anno);
  }
  .note {
    display: grid;
    gap: 4px;
  }
  .note .fl {
    padding: 0;
    display: flex;
    gap: 6px;
    align-items: center;
  }
  textarea {
    resize: vertical;
    min-height: 54px;
    background: var(--ground-sunk);
    border: 1px solid var(--rule);
    border-radius: 2px;
    padding: 6px 8px;
    color: var(--chalk);
    line-height: 1.45;
  }
  textarea:focus {
    border-color: var(--anno);
    outline: none;
  }
  .io {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 6px;
  }
  .file {
    display: inline-grid;
    place-items: center;
    position: relative;
  }
  .file input {
    position: absolute;
    inset: 0;
    opacity: 0;
    cursor: pointer;
  }
  .file:focus-within {
    outline: 1px solid var(--anno);
  }
  .links {
    list-style: none;
    margin: 0;
    padding: 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 4px 12px;
  }
  .links a {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    text-decoration: none;
    min-height: 24px;
  }
  .links a:hover {
    text-decoration: underline;
  }
  @media (pointer: coarse) {
    .check,
    .links a {
      min-height: 44px;
    }
  }
</style>
