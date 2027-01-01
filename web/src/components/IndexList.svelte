<script lang="ts">
  import Glyph from './Glyph.svelte';
  import {
    NO_LANE,
    VERDICTS,
    laneLabel,
    shortMosaic,
    type Bundle,
    type Filters,
  } from '../lib/types';
  import { raHms, decDms } from '../lib/wcs';
  import type { Verdicts } from '../lib/verdicts.svelte';

  let {
    bundle,
    order,
    pos,
    current,
    verdicts,
    reviewed,
    filters = $bindable(),
    filterInput = $bindable(),
    onselect,
  }: {
    bundle: Bundle;
    order: Int32Array;
    pos: number;
    current: number;
    verdicts: Verdicts;
    reviewed: number;
    filters: Filters;
    filterInput?: HTMLInputElement | undefined;
    onselect: (index: number) => void;
  } = $props();

  // Rows are positioned in script, so the touch height cannot be set in CSS alone.
  const ROW = matchMedia('(pointer: coarse)').matches ? 44 : 40;
  let scroller: HTMLDivElement | undefined = $state();
  let scrollTop = $state(0);
  let height = $state(600);

  const scoreRange = $derived.by(() => {
    let lo = Infinity;
    let hi = -Infinity;
    for (const t of bundle.tiles) {
      if (t.score === null) {
        continue;
      }
      if (t.score < lo) {
        lo = t.score;
      }
      if (t.score > hi) {
        hi = t.score;
      }
    }
    if (lo > hi) {
      return [0, 1] as const;
    }
    return [lo, hi === lo ? lo + 1 : hi] as const;
  });

  const first = $derived(Math.max(0, Math.floor(scrollTop / ROW) - 4));
  const last = $derived(
    Math.min(order.length, Math.ceil((scrollTop + height) / ROW) + 4),
  );
  const visible = $derived(
    Array.from({ length: Math.max(0, last - first) }, (_, k) => first + k),
  );
  const rows = $derived(
    visible.flatMap((k) => {
      const i = order[k];
      const t = i === undefined ? undefined : bundle.tiles[i];
      return i === undefined || !t ? [] : [{ k, i, t }];
    }),
  );
  const mosaicNames = $derived(Object.keys(bundle.mosaics));
  const laneCounts = $derived.by(() => {
    const n: Record<string, number> = {};
    for (const t of bundle.tiles) {
      const lane = t.lane ?? NO_LANE;
      n[lane] = (n[lane] ?? 0) + 1;
    }
    return n;
  });
  const lanes = $derived(Object.keys(laneCounts).sort());
  // A Tier B list ends with quarantined objects for spot checks, and its queue did not
  // pick those. Without this count, the total looks like a mistake.
  const extras = $derived(lanes.length > 1 ? (laneCounts[NO_LANE] ?? 0) : 0);
  // This keeps the current row in view without animating, so stepping never waits
  // on a scroll.
  $effect(() => {
    if (!scroller || pos < 0) {
      return;
    }
    const top = pos * ROW;
    const st = scroller.scrollTop;
    if (top < st + ROW) {
      scroller.scrollTop = Math.max(0, top - ROW);
    } else if (top + ROW > st + height - ROW) {
      scroller.scrollTop = top + 2 * ROW - height;
    }
  });
</script>

<section class="index" aria-label="Ranked Candidates">
  <div class="controls">
    <label class="search">
      <span class="sr">Filter</span>
      <input
        class="ctl"
        type="search"
        placeholder="Filter by key, mosaic, or note"
        spellcheck="false"
        bind:value={filters.text}
        bind:this={filterInput}
      />
      <kbd>/</kbd>
    </label>
    <div class="picks">
      <select class="ctl" bind:value={filters.verdict} aria-label="Verdict filter">
        <option value="all">All Verdicts</option>
        <option value="unreviewed">Unreviewed</option>
        {#each VERDICTS as d (d.id)}
          <option value={d.id}>{d.label}</option>
        {/each}
        <option value="starred">Starred</option>
      </select>
      <select class="ctl" bind:value={filters.mosaic} aria-label="Mosaic filter">
        <option value="">All Mosaics</option>
        {#each mosaicNames as m (m)}
          <option value={m}>{shortMosaic(m)}</option>
        {/each}
      </select>
      {#if lanes.length > 1}
        <select class="ctl lanes" bind:value={filters.lane} aria-label="Lane filter">
          <option value="">All Lanes</option>
          {#each lanes as ln (ln)}
            <option value={ln}>{laneLabel(ln)} ({laneCounts[ln]})</option>
          {/each}
        </select>
      {/if}
    </div>
    <div class="counts">
      <span><b class="num">{order.length.toLocaleString('en-CA')}</b> shown</span>
      <span><b class="num">{reviewed.toLocaleString('en-CA')}</b> reviewed</span>
      <span>
        <b class="num">{bundle.tiles.length.toLocaleString('en-CA')}</b> total
      </span>
      {#if extras}
        <span class="split">
          {(bundle.tiles.length - extras).toLocaleString('en-CA')} queued, plus
          {extras.toLocaleString('en-CA')} quarantined extras
        </span>
      {/if}
    </div>
  </div>

  <div
    class="list"
    bind:this={scroller}
    bind:clientHeight={height}
    onscroll={(e) => (scrollTop = e.currentTarget.scrollTop)}
    role="listbox"
    aria-label="Candidates"
    tabindex="0"
    aria-activedescendant={rows.some((r) => r.i === current)
      ? `cand-${String(current)}`
      : undefined}
  >
    {#if order.length === 0}
      <div class="empty">
        <p>Nothing matches these filters.</p>
        <button
          class="ctl"
          onclick={() =>
            Object.assign(filters, {
              text: '',
              verdict: 'all',
              mosaic: '',
              lane: '',
            })}
        >
          Show Every Object
        </button>
      </div>
    {/if}
    <div class="spacer" style:height="{order.length * ROW}px">
      {#each rows as { k, i, t } (i)}
        {@const v = verdicts.map.get(t.key)}
        <button
          class="item"
          class:current={i === current}
          style:transform="translateY({k * ROW}px)"
          style:height="{ROW}px"
          id="cand-{i}"
          role="option"
          aria-selected={i === current}
          aria-setsize={order.length}
          aria-posinset={k + 1}
          tabindex="-1"
          onclick={() => {
            onselect(i);
            scroller?.focus({ preventScroll: true });
          }}
        >
          <span class="rank num">{t.rank}</span>
          <span class="mark">
            <Glyph verdict={v?.verdict ?? null} />{#if v?.verdict}<span class="sr">
                {VERDICTS.find((d) => d.id === v.verdict)?.label}
              </span>{/if}
          </span>
          <span class="mark">
            {#if v?.star}<Glyph verdict="star" size={11} /><span class="sr">
                Starred
              </span>{/if}
          </span>
          <span class="bar" aria-hidden="true">
            <i
              style:width="{t.score === null
                ? 0
                : Math.max(
                    2,
                    ((t.score - scoreRange[0]) / (scoreRange[1] - scoreRange[0])) * 100,
                  )}%"
            ></i>
          </span>
          <span class="score num">
            {t.score === null ? 'unscored' : t.score.toFixed(4)}
          </span>
          <span class="line2">
            {#if lanes.length > 1 && mosaicNames.length === 1}
              <!-- Every row would repeat the one field's name, so the lane goes here. -->
              <span class="mname">{laneLabel(t.lane ?? NO_LANE)}</span>
            {:else}
              {#if t.lane}<span class="lane num">{t.lane.split('_', 1)[0]}</span>{/if}
              <span class="mname name">{shortMosaic(t.mosaic)}</span>
            {/if}
            <span class="coord num" class:sky={!t.flagged}>
              {#if t.flagged}quarantined{:else}{raHms(t.ra, 1)} {decDms(t.dec, 0)}{/if}
            </span>
          </span>
        </button>
      {/each}
    </div>
  </div>
</section>

<style>
  /* A bare grid column grows to its widest child, and one long option label would push
     every row past the divider and under the plate. */
  .index {
    display: grid;
    grid-template: auto minmax(0, 1fr) / minmax(0, 1fr);
    container-type: inline-size;
    min-height: 0;
    border-right: 1px solid var(--rule);
    background: var(--ground-2);
  }
  .controls {
    padding: 10px 12px 8px;
    display: grid;
    grid-template-columns: minmax(0, 1fr);
    gap: 6px;
    border-bottom: 1px solid var(--rule);
  }
  .search {
    position: relative;
    display: block;
  }
  .search input {
    width: 100%;
    padding-right: 28px;
  }
  .search kbd {
    position: absolute;
    inset: 0 6px 0 auto;
    margin-block: auto;
  }
  /* Mosaic names run longer than verdicts do. */
  .picks {
    display: grid;
    grid-template-columns: minmax(0, 4fr) minmax(0, 5fr);
    gap: 6px;
  }
  .picks > select {
    min-width: 0;
    text-overflow: ellipsis;
  }
  .picks > .lanes {
    grid-column: 1 / -1;
  }
  .counts {
    display: flex;
    flex-wrap: wrap;
    gap: 2px 12px;
    color: var(--chalk-3);
    font-size: 11px;
    word-spacing: 2px;
    padding-top: 2px;
  }
  .split {
    flex-basis: 100%;
    word-spacing: normal;
  }
  .counts b {
    color: var(--anno);
    font-weight: 500;
  }
  .list {
    overflow-y: auto;
    overflow-x: hidden;
    position: relative;
    min-height: 0;
  }
  /* The outline sits inside the edge because the column clips anything outside it. */
  .list:focus-visible {
    outline-offset: -1px;
  }
  .spacer {
    position: relative;
  }
  .empty {
    margin: 16px 12px;
    color: var(--chalk-2);
  }
  .empty p {
    margin: 0 0 10px;
  }
  .item {
    position: absolute;
    left: 0;
    right: 0;
    top: 0;
    display: grid;
    grid-template-columns: 40px 14px 13px 1fr 50px;
    grid-template-rows: 18px 16px;
    column-gap: 6px;
    align-items: center;
    align-content: center;
    padding: 3px 12px 3px 0;
    border: 0;
    border-bottom: 1px solid var(--rule);
    background: transparent;
    text-align: left;
    cursor: pointer;
    color: var(--chalk);
  }
  .item:hover {
    background: var(--hover);
  }
  .item.current {
    background: var(--sel);
  }
  .rank {
    text-align: right;
    color: var(--chalk-2);
  }
  .current .rank {
    color: var(--anno);
  }
  .mark {
    display: grid;
    place-items: center;
    height: 14px;
  }
  .bar {
    height: 3px;
    background: var(--bar-track);
    position: relative;
  }
  .bar i {
    position: absolute;
    inset: 0 auto 0 0;
    background: var(--bar);
  }
  .score {
    text-align: right;
  }
  .line2 {
    grid-column: 2 / 6;
    grid-row: 2;
    display: flex;
    align-items: baseline;
    gap: 6px;
    min-width: 0;
  }
  .mname {
    flex: 1 1 auto;
    min-width: 0;
    font-size: 12.5px;
    color: var(--chalk);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .lane {
    flex: none;
    font-size: 9.5px;
    color: var(--anno);
    border: 1px solid var(--rule-strong);
    padding: 0 3px;
    border-radius: 2px;
  }
  .coord {
    flex: none;
    font-size: 10px;
    color: var(--chalk-2);
    white-space: nowrap;
  }
  /* A column this narrow would cut names short to fit coordinates, which the readout
     also has. */
  @container (width < 298px) {
    .sky {
      display: none;
    }
  }
</style>
