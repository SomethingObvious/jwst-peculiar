/// <reference types="vitest/config" />
import { svelte } from '@sveltejs/vite-plugin-svelte';
import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  plugins: [svelte()],
  build: {
    outDir: '../jwst_peculiar/viewer_static',
    emptyOutDir: true,
    target: 'es2022',
    assetsInlineLimit: 0,
    // public/ only holds a list to develop against, which must never ship in the
    // package.
    copyPublicDir: false,
  },
  test: {
    include: ['test/**/*.test.ts'],
  },
});
