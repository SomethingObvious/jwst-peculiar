import { tileId } from './types';
import { responseReason } from './verdicts_io';

export interface TileData {
  index: number;
  width: number;
  height: number;
  bitmap: ImageBitmap;
}

/** This fetches and decodes one stamp. */
export async function loadTile(
  base: string,
  index: number,
  signal?: AbortSignal,
  rev?: string,
): Promise<TileData> {
  const qs = rev ? `?v=${encodeURIComponent(rev)}` : '';
  const url = `${base}tiles/${tileId(index)}.png${qs}`;
  const res = await fetch(url, { signal: signal ?? null });
  if (!res.ok) {
    if (res.status === 409) {
      throw new Error(await responseReason(res));
    }
    throw new Error(`${url} returned ${String(res.status)}`);
  }
  const bitmap = await createImageBitmap(await res.blob());
  return { index, width: bitmap.width, height: bitmap.height, bitmap };
}
