import { afterEach, describe, expect, it, vi } from 'vitest';
import { reactive } from 'vue';
import ScoredCandidates from '../src/components/ScoredCandidates.vue';
import { ApiError } from '../src/lib/api';
import { lesionApi, type ScoredCandidate, type ScoredList } from '../src/lib/lesions';
import { click, deferred, mount, settled } from './mounted';

const piece = (number: number, score: number | 'edited' | 'not_recorded', more: Partial<ScoredCandidate> = {}): ScoredCandidate => ({
  number,
  score: typeof score === 'number' ? score : null,
  score_missing: typeof score === 'number' ? null : score,
  slice_mm: 10,
  volume_ml: 1,
  slice: 84,
  point_slice: 85,
  point_ras: [number, -2, 3],
  ...more,
});
const list = (candidates: ScoredCandidate[], more: Partial<ScoredList> = {}): ScoredList => ({
  scored_by: 'PANTHER',
  slice_count: 129,
  small: 0,
  candidates,
  ...more,
});
const props = { caseId: 'c1', revisionId: 'r1', structureId: 'panther:x' };
type View = ReturnType<typeof mount>;
const rows = (view: View) => view.all(element => element.getAttribute('data-number') !== null);
const number = (element: { getAttribute(name: string): string | null }) => Number(element.getAttribute('data-number'));
const numbers = (view: View) => rows(view).map(number);
const button = (view: View, index: number) =>
  rows(view)
    [index].descendants()
    .find(element => element.tagName === 'BUTTON');
/** The words of the button that folds the list, when there is one. */
const folds = (view: View) =>
  view
    .all(element => element.tagName === 'BUTTON')
    .map(element => element.textContent!.trim())
    .filter(text => /^Show (fewer|\d+ more)$/.test(text));
const current = (view: View) =>
  rows(view)
    .filter((_, index) => button(view, index)!.getAttribute('aria-current') === 'true')
    .map(number);

afterEach(() => {
  vi.restoreAllMocks();
});

describe("the candidates of PANTHER's segment", () => {
  it('lists the highest model score first, the missing ones last and none left out', async () => {
    const read = vi
      .spyOn(lesionApi, 'scored')
      .mockResolvedValue(
        list([
          piece(1, 0.7104),
          piece(2, 'edited', { slice_mm: 9 }),
          piece(3, 0.9312, { slice_mm: 21.94, volume_ml: 3.93 }),
          piece(4, 0.7149),
          piece(5, 0.5001, { volume_ml: 0.002 }),
          piece(6, 'edited', { slice_mm: 12 }),
          piece(7, 0.999),
        ]),
      );
    const view = mount(ScoredCandidates, () => props);
    expect(view.text()).toContain('Measuring the candidates…');
    await settled();
    expect(read).toHaveBeenCalledWith('c1', 'r1', 'panther:x', expect.any(AbortSignal));
    expect(numbers(view)).toEqual([7, 3, 4, 1, 5]);
    expect(view.text()).toContain('7 candidates');
    expect(view.labelled('PANTHER candidates, highest model score first')).toBeTruthy();
    expect(view.text().match(/Model scores run from 0\.5 to 1\. They rank PANTHER's marks and are not the chance of a lesion\./g)).toHaveLength(1);
    // The place in the list, not the API's number, and the slice the views open at.
    for (const words of ['21.9 mm', 'model score 0.93', 'Slice 86 of 129 · 3.93 mL']) expect(rows(view)[1].textContent).toContain(words);
    expect(rows(view)[1].textContent!.trim()).toMatch(/^2/);
    expect(rows(view)[0].textContent).toContain('model score over 0.99');
    expect(rows(view)[4].textContent).toContain('under 0.01 mL');
    click(view.button('Show 2 more'));
    await settled();
    expect(numbers(view)).toEqual([7, 3, 4, 1, 5, 6, 2]);
    expect(rows(view)[5].textContent).toContain('no model score');
    expect(rows(view)[5].textContent).toContain('Edited after PANTHER ran.');
    expect(view.text()).not.toMatch(/%|score 0\.00|score 1\.00/);
    click(view.button('Show fewer'));
    await settled();
    expect(rows(view)).toHaveLength(5);
  });

  it('moves the views to the chosen candidate, and offers to fold only what it can hide', async () => {
    vi.spyOn(lesionApi, 'scored').mockResolvedValue(list([1, 2, 3, 4, 5, 6].map(value => piece(value, 1 - value / 20))));
    const select = vi.fn();
    const view = mount(ScoredCandidates, () => ({ ...props, onSelect: select }));
    await settled();
    expect(current(view)).toEqual([]);
    click(view.button('Show 1 more'));
    await settled();
    click(button(view, 5));
    await settled();
    expect(select).toHaveBeenLastCalledWith([6, -2, 3]);
    expect(current(view)).toEqual([6]);
    // The chosen row is the only one below the first five, so there is nothing to fold away.
    expect(folds(view)).toEqual([]);
    click(button(view, 1));
    await settled();
    expect(select).toHaveBeenLastCalledWith([2, -2, 3]);
    expect(current(view)).toEqual([2]);
    expect(folds(view)).toEqual(['Show fewer']);
    click(view.button('Show fewer'));
    await settled();
    expect(numbers(view)).toEqual([1, 2, 3, 4, 5]);
    expect(folds(view)).toEqual(['Show 1 more']);
  });

  it('keeps the chosen row when the list folds, and counts only the rows that are hidden', async () => {
    vi.spyOn(lesionApi, 'scored').mockResolvedValue(list([1, 2, 3, 4, 5, 6, 7].map(value => piece(value, 1 - value / 20))));
    const view = mount(ScoredCandidates, () => props);
    await settled();
    click(view.button('Show 2 more'));
    await settled();
    click(button(view, 6));
    await settled();
    click(view.button('Show fewer'));
    await settled();
    expect(numbers(view)).toEqual([1, 2, 3, 4, 5, 7]);
    expect(folds(view)).toEqual(['Show 1 more']);
  });

  it('says once that an older run kept no scores, and lists the largest first', async () => {
    vi.spyOn(lesionApi, 'scored').mockResolvedValue(
      list([piece(1, 'not_recorded', { slice_mm: 8 }), piece(2, 'not_recorded', { slice_mm: 20 })], { small: 1 }),
    );
    const view = mount(ScoredCandidates, () => props);
    await settled();
    expect(numbers(view)).toEqual([2, 1]);
    expect(view.labelled('PANTHER candidates, largest first')).toBeTruthy();
    expect(view.text()).toContain('No model scores: PANTHER ran before scores were kept. Run it again from Segment to get them.');
    expect(view.text().match(/model score/gi)).toHaveLength(1);
    expect(view.text()).toContain('1 more is too small to list.');
  });

  it('does not blame the run when every candidate was edited', async () => {
    vi.spyOn(lesionApi, 'scored').mockResolvedValue(list([piece(1, 'edited')]));
    const view = mount(ScoredCandidates, () => props);
    await settled();
    expect(view.text()).toContain('1 candidate');
    expect(view.text()).toContain('Edited after PANTHER ran.');
    expect(view.text()).not.toContain('ran before');
  });

  it('drops the list and a late reply when the revision changes', async () => {
    const at = reactive({ ...props }),
      late = deferred<ScoredList>(),
      next = deferred<ScoredList>();
    const read = vi.spyOn(lesionApi, 'scored').mockResolvedValueOnce(list([piece(1, 0.9)]));
    const view = mount(ScoredCandidates, () => ({ ...at }));
    await settled();
    click(button(view, 0));
    read.mockReturnValueOnce(late.promise).mockReturnValueOnce(next.promise);
    at.revisionId = 'r2';
    await settled();
    // The scores of one saved mask never stand under the next one.
    expect(rows(view)).toHaveLength(0);
    expect(view.text()).toContain('Measuring the candidates…');
    at.revisionId = 'r3';
    await settled();
    expect(read.mock.calls[1][3]!.aborted).toBe(true);
    next.resolve(list([piece(1, 0.6), piece(2, 0.7)]));
    await settled();
    late.resolve(list([piece(9, 0.99)]));
    await settled();
    expect(numbers(view)).toEqual([2, 1]);
    expect(current(view)).toEqual([]);
    view.unmount();
    expect(read.mock.calls[2][3]!.aborted).toBe(true);
  });

  it('asks once for room when it has opened, and not again when an edit reloads it', async () => {
    const at = reactive({ ...props }),
      loaded = vi.fn();
    vi.spyOn(lesionApi, 'scored').mockResolvedValue(list([piece(1, 0.9)]));
    const view = mount(ScoredCandidates, () => ({ ...at, onLoaded: () => loaded(rows(view).length) }));
    expect(loaded).not.toHaveBeenCalled();
    await settled();
    // The rows are there by then, so the segment list can scroll to them.
    expect(loaded.mock.calls).toEqual([[1]]);
    at.revisionId = 'r2';
    await settled();
    expect(rows(view)).toHaveLength(1);
    expect(loaded).toHaveBeenCalledTimes(1);
  });

  it('says why the list is missing, and reads it again on request', async () => {
    const read = vi.spyOn(lesionApi, 'scored').mockRejectedValueOnce(new TypeError('Failed to fetch'));
    const view = mount(ScoredCandidates, () => props);
    await settled();
    expect(view.text()).toContain('The candidates could not be listed. The workstation cannot be reached.');
    expect(view.text()).not.toContain('0 candidates');
    read.mockRejectedValueOnce(new ApiError(404, 'Segment not found'));
    click(view.button('Try again'));
    await settled();
    expect(view.text()).toContain('The candidates could not be listed. Segment not found');
    read.mockResolvedValueOnce(list([piece(1, 0.6)]));
    click(view.button('Try again'));
    await settled();
    expect(rows(view)).toHaveLength(1);
    expect(view.button('Try again')).toBeUndefined();
  });
});
