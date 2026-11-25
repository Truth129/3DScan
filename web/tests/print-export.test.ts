import { describe, expect, it } from 'vitest';
import { defaultFilaments } from '../src/lib/print-export';

describe('default filaments', () => {
  // In rank order. Heart repeats the aorta's red; kidney is near red and liver near green.
  const segments = [
    { id: 'aorta', color: '#ff0000' },
    { id: 'lung', color: [0, 255, 0] },
    { id: 'heart', color: '#FF0000' },
    { id: 'spine', color: '#0000ff' },
    { id: 'kidney', color: '#e01010' },
    { id: 'liver', color: '#20d020' },
  ];
  it('gives the first distinct colours their own filaments, then puts each later colour on the nearest', () => {
    expect(defaultFilaments(segments, 3)).toEqual({ aorta: 1, lung: 2, heart: 1, spine: 3, kidney: 1, liver: 2 });
  });
  it('keeps one filament per colour while there are enough, and segments of one colour share it', () => {
    expect(defaultFilaments(segments, 16)).toEqual({ aorta: 1, lung: 2, heart: 1, spine: 3, kidney: 4, liver: 5 });
  });
  it('puts everything on the one filament there is', () => {
    expect(Object.values(defaultFilaments(segments, 1))).toEqual([1, 1, 1, 1, 1, 1]);
  });
  it('gives the scarce filaments to the most different colours, not the first ones ranked', () => {
    // The demo phantom in its default rank: two near reds come first, the blue lungs last.
    const phantom = [
      { id: 'kidney_left', color: '#d86a6a' },
      { id: 'kidney_right', color: '#d86a6a' },
      { id: 'aorta', color: '#e77676' },
      { id: 'spine', color: '#f5cc00' },
      { id: 'liver', color: '#cc6619' },
      { id: 'lung_left', color: '#66bdc9' },
      { id: 'lung_right', color: '#8bb5e4' },
    ];
    expect(defaultFilaments(phantom, 4)).toEqual({ kidney_left: 1, kidney_right: 1, aorta: 1, spine: 2, liver: 3, lung_left: 4, lung_right: 4 });
  });
});
