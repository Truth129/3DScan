import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { shallowRef } from 'vue';
import AnalysisPanel from '../src/components/AnalysisPanel.vue';
import LesionPanel from '../src/components/LesionPanel.vue';
import { api, ApiError } from '../src/lib/api';
import {
  lesionAlias,
  lesionApi,
  placeText,
  scoreText,
  sourceText,
  type LesionCandidate,
  type LesionPreview,
  type SearchedSource,
  type LesionSearch,
  type LesionSources,
} from '../src/lib/lesions';
import type { InteractiveReview, InteractiveStatus, Job, Revision } from '../src/types';
import { click, deferred, mount, settled, type MountedElement } from './mounted';

const revision = { id: 'r1', case_id: 'c1', reference_image_id: 'image', structures: [] } as unknown as Revision;
const offered: LesionSources = {
  sources: [
    { id: 'totalsegmentator:liver_lesions', name: 'Liver lesions', kind: 'model', available: true, reason: null },
    { id: 'totalsegmentator:lung_nodules', name: 'Lung nodules', kind: 'model', available: false, reason: 'Its model is not on the workstation.' },
    { id: 'voxtell', name: 'VoxTell', kind: 'model', available: true, reason: null },
    { id: 'saved:panther:x', name: 'Lesion candidates (PANTHER), saved segment', kind: 'saved', available: true, reason: null },
  ],
  anatomy: { available: true, reason: null },
};
const row = (rank: number, more: Partial<LesionCandidate> = {}): LesionCandidate => ({
  rank,
  strength: rank === 1 ? 'strong' : 'weak',
  sources: [{ source: 'voxtell', slice_mm: 9.1, volume_ml: 0.3, shown: true }],
  slice_mm: 9.1,
  longest_mm: 10,
  volume_ml: 0.3,
  voxel_count: 40,
  side: 'right',
  place: 'liver segment 6',
  level: 'L1',
  slice: 53,
  point_slice: 54,
  mean_hu: 60,
  contrast_hu: -40,
  centroid_ras: [1, 2, 3],
  point_ras: [10, 20, 30],
  bounds_ras: [
    [0, 0, 0],
    [20, 30, 40],
  ],
  several: false,
  cut_off: false,
  checks: [
    { kind: 'size', words: '9 mm', verdict: rank === 1 ? 'fits' : 'does_not_fit' },
    { kind: 'region', words: 'segment VI', verdict: 'fits' },
  ],
  ...more,
});
const source = (id: string, name: string, state: 'searched' | 'not_installed' | 'not_run' | 'failed', marks = 0) => ({
  id,
  name,
  state,
  reason: null,
  marks,
  small: 0,
});
const found = (count: number, more: Partial<LesionSearch> = {}, candidates?: LesionCandidate[]): LesionSearch => ({
  id: 's1',
  case_id: 'c1',
  revision_id: 'r1',
  job_id: 'j1',
  text: '9 mm subcapsular lesion in segment VI',
  created_at: '2026-12-25T00:00:00Z',
  state: 'completed',
  stage: 'Complete',
  error: null,
  sources: [source('voxtell', 'VoxTell', 'searched', count), source('totalsegmentator:lung_nodules', 'Lung nodules', 'not_installed')],
  anatomy: [],
  result: {
    unread: ['subcapsular'],
    unchecked: [],
    notes: [],
    slice_count: 105,
    candidates: candidates ?? Array.from({ length: count }, (_, index) => row(index + 1)),
  },
  verdict: null,
  ...more,
});
const waiting = (state: Job['status'] = 'queued') => found(0, { id: 's2', state, stage: 'Reading VoxTell', result: null });
const listed = (search: LesionSearch) => ({ ...search, candidates: search.result?.candidates.length ?? null });
const rows = (view: ReturnType<typeof mount>) => view.all(element => element.getAttribute('data-rank') !== null);
const showButton = (element: MountedElement) => element.descendants().find(item => item.className.includes('lesion-show'));
/** The searches of this case, newest first. */
const earlier = (view: ReturnType<typeof mount>) => view.all(element => element.className.includes('lesion-reopen'));
function type(element: MountedElement | undefined, value: string) {
  (element as unknown as HTMLTextAreaElement).value = value;
  element!.dispatchEvent(new Event('input'));
}
const props = { caseId: 'c1', revision, point: [4, 5, 6] };

beforeEach(() => {
  vi.spyOn(lesionApi, 'sources').mockResolvedValue(offered);
  vi.spyOn(lesionApi, 'list').mockResolvedValue([]);
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe('Find a described lesion', () => {
  it('lists every source with why one cannot run, and sends only the chosen ones', async () => {
    const start = vi.spyOn(lesionApi, 'start').mockResolvedValue(waiting());
    const view = mount(LesionPanel, () => props);
    await settled();
    expect(view.text().match(/Research use only/g)).toHaveLength(1);
    expect(view.text()).toContain('Sources · 3 of 4');
    expect(view.text()).toContain('Its model is not on the workstation.');
    expect(view.button('Find lesion')).toHaveProperty('disabled', true);

    type(view.labelled('Finding'), '  9 mm lesion in segment VI ');
    const boxes = view.all(element => element.tagName === 'INPUT') as unknown as HTMLInputElement[];
    expect(boxes.map(box => box.disabled)).toEqual([false, true, false, false, false]);
    boxes[0].checked = false;
    boxes[0].dispatchEvent(new Event('change'));
    await settled();
    view.labelled('Find a described lesion')!.dispatchEvent(new Event('submit'));
    await settled();
    expect(start).toHaveBeenCalledWith('c1', 'r1', '9 mm lesion in segment VI', ['voxtell', 'saved:panther:x'], true, {});
    expect(view.text()).toContain('Reading VoxTell');
    expect(view.button('Find lesion')).toHaveProperty('disabled', true);
    expect(view.labelled('Run on')).toBeUndefined();
  });

  it('runs its models on the chosen card, and asks for none when no model runs', async () => {
    const card = (id: string, label: string, available = true) => ({
      id,
      label,
      memory_gib: null,
      shares_display: false,
      available,
      reason: available ? null : 'Its last GPU check failed.',
    });
    const start = vi.spyOn(lesionApi, 'start').mockResolvedValue(found(0));
    vi.mocked(lesionApi.sources).mockResolvedValue({
      ...offered,
      inference_paths: [card('default', 'CPU'), card('nvidia', 'Test GPU'), card('old', 'Old GPU', false)],
    });
    const view = mount(LesionPanel, () => props);
    await settled();
    type(view.labelled('Finding'), 'liver lesion');
    await settled();
    const pick = async (id: string) => {
        const select = view.labelled('Run on') as unknown as HTMLSelectElement;
        select.value = id;
        select.dispatchEvent(new Event('change'));
        await settled();
      },
      submit = async () => {
        view.labelled('Find a described lesion')!.dispatchEvent(new Event('submit'));
        await settled();
      };
    await pick('nvidia');
    await submit();
    expect(start).toHaveBeenLastCalledWith('c1', 'r1', 'liver lesion', expect.any(Array), true, { inference_path: 'nvidia' });

    // A card that cannot run says why and stops the search, instead of another card taking it.
    await pick('old');
    expect(view.text()).toContain('Old GPU is unavailable: Its last GPU check failed.');
    expect(view.button('Find lesion')).toHaveProperty('disabled', true);
    await submit();
    expect(start).toHaveBeenCalledTimes(1);

    const boxes = view.all(element => element.tagName === 'INPUT') as unknown as HTMLInputElement[];
    for (const box of [boxes[0], boxes[2], boxes[4]]) {
      box.checked = false;
      box.dispatchEvent(new Event('change'));
    }
    await settled();
    expect(view.labelled('Run on')).toBeUndefined();
    await submit();
    expect(start).toHaveBeenLastCalledWith('c1', 'r1', 'liver lesion', ['saved:panther:x'], false, {});
  });

  it('shows a ranked list with what fits, what does not and the words not understood', async () => {
    vi.mocked(lesionApi.list).mockResolvedValue([listed(found(8))]);
    vi.spyOn(lesionApi, 'read').mockResolvedValue(found(8));
    const view = mount(LesionPanel, () => props);
    await settled();
    expect(rows(view)).toHaveLength(5);
    const first = rows(view)[0].textContent!;
    for (const words of ['9.1 mm', 'Strong match', 'Liver segment 6 · right side', 'Slice 55 of 105 · S 30 mm', 'VoxTell', 'Fits: 9 mm, segment VI'])
      expect(first).toContain(words);
    expect(rows(view)[1].textContent).toContain('Does not fit: 9 mm');
    expect(view.text()).toContain('Not understood: subcapsular');
    expect(view.text()).toContain('covers only what these sources marked: VoxTell.');
    click(view.button('Show 3 more'));
    await settled();
    expect(rows(view)).toHaveLength(8);
  });

  it('names no slice where the one that opens is not known', async () => {
    const search = found(1, {}, [row(1, { point_slice: null })]);
    vi.mocked(lesionApi.list).mockResolvedValue([listed(search)]);
    vi.spyOn(lesionApi, 'read').mockResolvedValue(search);
    const view = mount(LesionPanel, () => props);
    await settled();
    expect(rows(view)[0].textContent).toContain('S 30 mm');
    expect(rows(view)[0].textContent).not.toContain('Slice');
  });

  it('says the sources marked nothing, and still takes a verdict', async () => {
    vi.mocked(lesionApi.list).mockResolvedValue([listed(found(0))]);
    vi.spyOn(lesionApi, 'read').mockResolvedValue(found(0));
    const none = found(0, { verdict: { outcome: 'none', rank: null, point_ras: null } }),
      judge = vi.spyOn(lesionApi, 'judge').mockResolvedValue(none);
    const view = mount(LesionPanel, () => props);
    await settled();
    expect(view.text()).toContain('The sources marked nothing: VoxTell.');
    click(view.button('None of these'));
    await settled();
    expect(judge).toHaveBeenLastCalledWith('c1', 's1', { outcome: 'none' });
    click(view.button('It is at the crosshair'));
    await settled();
    expect(judge).toHaveBeenLastCalledWith('c1', 's1', { outcome: 'none', point_ras: [4, 5, 6] });
  });

  it('shows a candidate without saving it, and opens it as a draft in the editor that can run', async () => {
    vi.mocked(lesionApi.list).mockResolvedValue([listed(found(2))]);
    vi.spyOn(lesionApi, 'read').mockResolvedValue(found(2));
    const status = vi.spyOn(api, 'interactiveStatus').mockResolvedValue({ available: true } as InteractiveStatus);
    const review = { id: 'draft' } as InteractiveReview,
      draft = vi.spyOn(lesionApi, 'draft').mockResolvedValue(review);
    const show = vi.fn(),
      opened = vi.fn();
    const view = mount(LesionPanel, () => ({ ...props, shown: 'lesion-s1-1', onShow: show, onDraft: opened }));
    await settled();
    click(showButton(rows(view)[1]));
    expect(show.mock.lastCall![0]).toMatchObject({ caseId: 'c1', revisionId: 'lesion-s1-2', point: [10, 20, 30], structure: { id: 'lesion:s1-2' } });
    // The row already on the slices hides again.
    click(showButton(rows(view)[0]));
    expect(show.mock.lastCall![0]).toBeUndefined();
    click(view.button('Use this lesion'));
    await settled();
    expect(draft).toHaveBeenLastCalledWith('c1', 's1', 1, 'r1', 'nninteractive');
    expect(opened).toHaveBeenCalledWith(review);
    status.mockResolvedValue({ available: false } as InteractiveStatus);
    click(view.button('Use this lesion'));
    await settled();
    expect(draft).toHaveBeenLastCalledWith('c1', 's1', 1, 'r1', 'direct');
  });

  it('records which one was right, and takes it back', async () => {
    vi.mocked(lesionApi.list).mockResolvedValue([listed(found(2))]);
    vi.spyOn(lesionApi, 'read').mockResolvedValue(found(2));
    const right = found(2, { verdict: { outcome: 'candidate', rank: 1, point_ras: null } });
    const judge = vi.spyOn(lesionApi, 'judge').mockResolvedValueOnce(right).mockResolvedValueOnce(found(2));
    const view = mount(LesionPanel, () => ({ ...props, shown: 'lesion-s1-1' }));
    await settled();
    click(view.button('This is the right one'));
    await settled();
    expect(judge).toHaveBeenLastCalledWith('c1', 's1', { outcome: 'candidate', rank: 1 });
    expect(view.text()).toContain('2 listed, number 1 was right');
    click(view.button('✓ Right lesion'));
    await settled();
    expect(judge).toHaveBeenLastCalledWith('c1', 's1', { outcome: null });
    expect(view.text()).toContain('2 listed, no verdict');
  });

  it('follows a running search after a reload, and stops when the panel closes', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const tick = async (ms: number) => {
      for (let index = 0; index < 4; index++) await vi.advanceTimersByTimeAsync(index ? 0 : ms);
    };
    vi.mocked(lesionApi.list).mockResolvedValue([listed(waiting('running'))]);
    const read = vi.spyOn(lesionApi, 'read').mockResolvedValue(waiting('running'));
    const show = vi.fn();
    const view = mount(LesionPanel, () => ({ ...props, onShow: show }));
    await tick(0);
    expect(view.text()).toContain('Reading VoxTell');
    // A dropped connection is retried, and a search that has gone is not.
    read.mockRejectedValueOnce(new TypeError('offline'));
    await tick(1000);
    expect(view.text()).not.toContain('offline');
    read.mockResolvedValue({ ...found(1), id: 's2' });
    await tick(3000);
    expect(rows(view)).toHaveLength(1);
    const calls = read.mock.calls.length;
    await tick(10000);
    expect(read).toHaveBeenCalledTimes(calls);
    view.unmount();
    expect(show.mock.lastCall![0]).toBeUndefined();
  });

  it('keeps the list when a lesion from it is saved, and drops a late reply for another case', async () => {
    vi.mocked(lesionApi.list).mockResolvedValue([listed(found(2))]);
    vi.spyOn(lesionApi, 'read').mockResolvedValue(found(2));
    const { shallowRef } = await import('vue');
    const at = shallowRef<{ caseId: string; revision: Revision }>({ caseId: 'c1', revision });
    const view = mount(LesionPanel, () => at.value);
    await settled();
    at.value = { caseId: 'c1', revision: { ...revision, id: 'r2' } };
    await settled();
    expect(rows(view)).toHaveLength(2);
    expect(lesionApi.list).toHaveBeenCalledTimes(1);
    expect(lesionApi.sources).toHaveBeenLastCalledWith('c1', 'r2');

    const late = deferred<LesionSearch>();
    vi.mocked(lesionApi.read).mockReturnValueOnce(late.promise);
    click(view.all(element => element.className === 'lesion-reopen')[0]);
    vi.mocked(lesionApi.list).mockResolvedValue([]);
    at.value = { caseId: 'c2', revision: { ...revision, id: 'r9', reference_image_id: 'other' } };
    await settled();
    late.resolve(found(2));
    await settled();
    expect(rows(view)).toHaveLength(0);
  });

  it('takes a mark off the slices when its search makes way for a new one, also one chosen while that started', async () => {
    vi.mocked(lesionApi.list).mockResolvedValue([listed(found(3))]);
    vi.spyOn(lesionApi, 'read').mockResolvedValue(found(3));
    const started = deferred<LesionSearch>();
    vi.spyOn(lesionApi, 'start').mockReturnValue(started.promise);
    const shown = shallowRef<LesionPreview>();
    const view = mount(LesionPanel, () => ({ ...props, shown: shown.value?.revisionId, onShow: (next?: LesionPreview) => (shown.value = next) }));
    await settled();
    type(view.labelled('Finding'), '9 mm lesion');
    await settled();
    view.labelled('Find a described lesion')!.dispatchEvent(new Event('submit'));
    await settled();
    click(showButton(rows(view)[1]));
    await settled();
    // The old list is still the one on screen, so its mark may show.
    expect(shown.value?.revisionId).toBe(lesionAlias('s1', 2));
    started.resolve(waiting());
    await settled();
    expect(view.text()).toContain('Reading VoxTell');
    expect(shown.value).toBeUndefined();
  });

  it('takes a mark off the slices when another search opens late, and opens only the one asked for last', async () => {
    vi.mocked(lesionApi.list).mockResolvedValue(['s1', 's0', 's-1'].map(id => listed(found(3, { id }))));
    const read = vi.spyOn(lesionApi, 'read').mockResolvedValue(found(3));
    const shown = shallowRef<LesionPreview>();
    const view = mount(LesionPanel, () => ({ ...props, shown: shown.value?.revisionId, onShow: (next?: LesionPreview) => (shown.value = next) }));
    await settled();
    const first = deferred<LesionSearch>(),
      second = deferred<LesionSearch>();
    read.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
    click(earlier(view)[1]);
    click(earlier(view)[2]);
    click(showButton(rows(view)[1]));
    await settled();
    expect(shown.value?.revisionId).toBe(lesionAlias('s1', 2));
    second.resolve(found(3, { id: 's-1' }));
    await settled();
    expect(shown.value).toBeUndefined();
    click(showButton(rows(view)[1]));
    await settled();
    first.resolve(found(3, { id: 's0' }));
    await settled();
    expect(shown.value?.revisionId).toBe(lesionAlias('s-1', 2));
    expect(earlier(view).map(element => element.getAttribute('aria-current'))).toEqual([null, null, 'true']);
  });

  it('keeps following a search when another could not be opened', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const tick = async (ms: number) => {
      for (let index = 0; index < 4; index++) await vi.advanceTimersByTimeAsync(index ? 0 : ms);
    };
    vi.mocked(lesionApi.list).mockResolvedValue([listed(waiting('running')), listed(found(3))]);
    const read = vi.spyOn(lesionApi, 'read').mockResolvedValue(waiting('running'));
    const view = mount(LesionPanel, () => props);
    await tick(0);
    const old = deferred<LesionSearch>();
    read.mockReturnValueOnce(old.promise);
    click(earlier(view)[1]);
    await tick(1000);
    // The search on screen is still read while the other is on its way.
    expect(read).toHaveBeenCalledTimes(3);
    old.reject(new TypeError('offline'));
    await tick(0);
    expect(view.text()).toContain('Reading VoxTell');
    expect(view.text()).toContain('That search could not be opened. offline');
    read.mockResolvedValue(found(3, { id: 's2' }));
    await tick(1000);
    expect(rows(view)).toHaveLength(3);
    const calls = read.mock.calls.length;
    await tick(10000);
    expect(read).toHaveBeenCalledTimes(calls);
  });

  it('lists a search that started after another was opened, and keeps a verdict given while one could not be', async () => {
    vi.mocked(lesionApi.list).mockResolvedValue([listed(found(3)), listed(found(3, { id: 's0' }))]);
    const read = vi.spyOn(lesionApi, 'read').mockResolvedValue(found(3));
    const started = deferred<LesionSearch>();
    vi.spyOn(lesionApi, 'start').mockReturnValue(started.promise);
    const view = mount(LesionPanel, () => props);
    await settled();
    type(view.labelled('Finding'), '9 mm lesion');
    await settled();
    view.labelled('Find a described lesion')!.dispatchEvent(new Event('submit'));
    read.mockResolvedValue(found(3, { id: 's0' }));
    click(earlier(view)[1]);
    await settled();
    started.resolve(waiting());
    await settled();
    expect(earlier(view)).toHaveLength(3);
    expect(earlier(view)[2].getAttribute('aria-current')).toBe('true');
    expect(rows(view)).toHaveLength(3);

    const judged = deferred<LesionSearch>();
    vi.spyOn(lesionApi, 'judge').mockReturnValue(judged.promise);
    click(view.button('None of these'));
    read.mockRejectedValueOnce(new TypeError('offline'));
    click(earlier(view)[1]);
    await settled();
    judged.resolve(found(3, { id: 's0', verdict: { outcome: 'none' } as LesionSearch['verdict'] }));
    await settled();
    expect(view.button('✓ None of these')).toBeTruthy();
  });

  it('shows why a request was refused', async () => {
    vi.spyOn(lesionApi, 'start').mockRejectedValue(new ApiError(400, 'Choose at least one source that is available'));
    const view = mount(LesionPanel, () => props);
    await settled();
    type(view.labelled('Finding'), 'lesion');
    await settled();
    view.labelled('Find a described lesion')!.dispatchEvent(new Event('submit'));
    await settled();
    expect(view.text()).toContain('Choose at least one source that is available');
    expect(view.button('Find lesion')).toHaveProperty('disabled', false);
  });

  it('is one of the analyses, on CT and MR', async () => {
    for (const modality of ['CT', 'MR']) {
      const view = mount(AnalysisPanel, () => ({ ...props, native: true, modality }));
      const chooser = view.labelled('Choose analysis') as unknown as HTMLSelectElement;
      chooser.value = 'lesions';
      chooser.dispatchEvent(new Event('change'));
      await settled();
      expect(view.labelled('Finding')).toBeTruthy();
    }
  });
});

/** A search of PANTHER's saved segment beside VoxTell. `scores` gives each row's PANTHER entry, or none for a row it did not mark. */
const PANTHER = 'saved:panther_lesion_candidates:lesion_candidates';
type Score = number | 'edited' | 'not_recorded' | undefined;
const scoredSearch = (scores: Score[], more: Partial<LesionSearch> = {}) =>
  found(
    scores.length,
    {
      sources: [source('voxtell', 'VoxTell', 'searched', 1), { ...source(PANTHER, 'My renamed segment, saved segment', 'searched', 1), scored_by: 'PANTHER' }],
      ...more,
    },
    scores.map((score, index) =>
      row(index + 1, {
        sources:
          score === undefined
            ? [{ source: 'voxtell', slice_mm: 9.1, volume_ml: 0.3, shown: true }]
            : [
                {
                  source: PANTHER,
                  slice_mm: 21.94,
                  volume_ml: 0.3,
                  shown: true,
                  score: typeof score === 'number' ? score : null,
                  score_missing: typeof score === 'number' ? null : score,
                },
              ],
      }),
    ),
  );
const ranks = (view: ReturnType<typeof mount>) => rows(view).map(element => Number(element.getAttribute('data-rank')));
async function opened(search: LesionSearch, more: () => Record<string, unknown> = () => ({})) {
  vi.mocked(lesionApi.list).mockResolvedValue([listed(search)]);
  vi.spyOn(lesionApi, 'read').mockResolvedValue(search);
  const view = mount(LesionPanel, () => ({ ...props, ...more() }));
  await settled();
  return view;
}

describe("PANTHER's model score in a lesion search", () => {
  it('names whose score it is, apart from the match, and says briefly why one is missing', async () => {
    const view = await opened(scoredSearch([0.5512, 'edited', undefined, 0.9976]));
    const texts = rows(view).map(element => element.textContent!);
    expect(texts[0]).toContain('PANTHER model score 0.55');
    expect(texts[1]).toContain('No model score. Edited after PANTHER ran.');
    expect(texts[2]).toContain('No model score. Not marked by PANTHER.');
    expect(texts[3]).toContain('PANTHER model score over 0.99');
    for (const text of texts) expect(text).not.toMatch(/%|score 0\.00|score 1\.00/);
    expect(view.all(element => element.className.includes('lesion-strength'))[0].textContent).toBe('Strong match');
    expect(view.text().match(/Model scores run from 0\.5 to 1\. They rank PANTHER's marks and are not the chance of a lesion\./g)).toHaveLength(1);
  });

  it('starts at the best match, and orders by the full score with the missing ones last and none left out', async () => {
    const view = await opened(scoredSearch(['edited', 0.7104, 0.7149, undefined, 0.5001, 0.93, 0.7149]));
    expect(ranks(view)).toEqual([1, 2, 3, 4, 5]);
    expect(view.button('Best match')!.getAttribute('aria-pressed')).toBe('true');
    expect(view.labelled('Candidate lesions, best match first')).toBeTruthy();
    click(view.button('Show 2 more'));
    click(view.button('Model score'));
    await settled();
    // 3 and 2 both read 0.71, and 3 and 7 are equal.
    expect(ranks(view)).toEqual([6, 3, 7, 2, 5, 1, 4]);
    expect(view.button('Model score')!.getAttribute('aria-pressed')).toBe('true');
    expect(view.button('Best match')!.getAttribute('aria-pressed')).toBe('false');
    expect(view.labelled('Candidate lesions, highest model score first')).toBeTruthy();
    expect(view.text()).toContain('Highest model score first. The numbers keep the best match order.');
    click(view.button('Best match'));
    await settled();
    expect(ranks(view)).toEqual([1, 2, 3, 4, 5, 6, 7]);
  });

  it('keeps the mask on the slices with its own row in either order', async () => {
    const shown = shallowRef<LesionPreview>(),
      show = vi.fn((next?: LesionPreview) => void (shown.value = next));
    const view = await opened(scoredSearch([0.51, 0.6, 0.7, 0.8, 0.9, 0.95]), () => ({ shown: shown.value?.revisionId, onShow: show }));
    click(showButton(rows(view)[0]));
    await settled();
    const calls = show.mock.calls.length;
    click(view.button('Model score'));
    await settled();
    // The lowest score is sixth, below the first five, and stays listed while its mask shows.
    expect(ranks(view)).toEqual([6, 5, 4, 3, 2, 1]);
    const pressed = rows(view).filter(element => showButton(element)!.getAttribute('aria-pressed') === 'true');
    expect(pressed.map(element => element.getAttribute('data-rank'))).toEqual(['1']);
    expect(show).toHaveBeenCalledTimes(calls);
    click(showButton(rows(view)[0]));
    await settled();
    expect(shown.value?.revisionId).toBe(lesionAlias('s1', 6));
    expect(ranks(view)).toEqual([6, 5, 4, 3, 2]);
    expect(view.button('Show 1 more')).toBeTruthy();
  });

  it('takes the mask away with its list when another search arrives late, and starts that one at the best match', async () => {
    const shown = shallowRef<LesionPreview>();
    const first = scoredSearch([0.6, 0.9]),
      second = scoredSearch([0.7, 0.8], { id: 's0' });
    vi.mocked(lesionApi.list).mockResolvedValue([listed(first), listed(second)]);
    const read = vi.spyOn(lesionApi, 'read').mockResolvedValue(first);
    const view = mount(LesionPanel, () => ({ ...props, shown: shown.value?.revisionId, onShow: (next?: LesionPreview) => (shown.value = next) }));
    await settled();
    const late = deferred<LesionSearch>();
    read.mockReturnValueOnce(late.promise);
    click(earlier(view)[1]);
    click(view.button('Model score'));
    await settled();
    expect(ranks(view)).toEqual([2, 1]);
    click(showButton(rows(view)[0]));
    await settled();
    expect(shown.value?.revisionId).toBe(lesionAlias('s1', 2));
    late.resolve(second);
    await settled();
    expect(shown.value).toBeUndefined();
    expect(ranks(view)).toEqual([1, 2]);
    expect(view.button('Best match')!.getAttribute('aria-pressed')).toBe('true');

    // Offline, the list on screen stays, and so does the mark chosen from it.
    click(view.button('Model score'));
    await settled();
    click(showButton(rows(view)[0]));
    read.mockRejectedValueOnce(new TypeError('offline'));
    click(earlier(view)[0]);
    await settled();
    expect(shown.value?.revisionId).toBe(lesionAlias('s0', 2));
    expect(ranks(view)).toEqual([2, 1]);
  });

  it("says when the outline shown is another model's", async () => {
    const both = (panther: boolean) => {
      const search = scoredSearch([0.8]);
      search.result!.candidates[0].sources = [
        { source: 'voxtell', slice_mm: 24.7, volume_ml: 5, shown: !panther },
        { source: PANTHER, slice_mm: 21.94, volume_ml: 4, shown: panther, score: 0.8, score_missing: null },
      ];
      return opened(search, () => ({ shown: 'lesion-s1-1' }));
    };
    const words = "The score is for PANTHER's own 21.9 mm mark, not for the outline shown.";
    const other = await both(false);
    expect(other.text()).toContain(words);
    other.unmount();
    expect((await both(true)).text()).not.toContain(words);
  });

  it('says it once when no score was kept, and nothing at all about scores without PANTHER', async () => {
    const old = await opened(scoredSearch(['not_recorded', 'not_recorded', undefined]));
    expect(old.text().match(/No model score/g)).toHaveLength(1);
    expect(old.text()).toContain('No model scores are saved with this search. Run PANTHER again from Segment, then search again to get them.');
    expect(old.button('Model score')).toBeUndefined();
    expect(rows(old)).toHaveLength(3);
    old.unmount();
    // All edited is another reason, so the rows give it and nobody is sent to run PANTHER over the edits.
    const edited = await opened(scoredSearch(['edited', 'edited']));
    expect(edited.text()).not.toContain('ran before');
    expect(edited.text().match(/No model score\. Edited after PANTHER ran\./g)).toHaveLength(2);
    expect(edited.button('Model score')).toBeUndefined();
    edited.unmount();
    expect((await opened(found(3))).text()).not.toMatch(/model score|ran before|by PANTHER/i);
  });

  it('says once that PANTHER has no mark in the list, and only when it was searched', async () => {
    const without = (state: SearchedSource['state'], more: Partial<SearchedSource> = {}) => {
      const search = scoredSearch([undefined, undefined, undefined]);
      search.sources[1] = { ...search.sources[1], state, marks: 0, ...more };
      return opened(search);
    };
    for (const small of [0, 1]) {
      const view = await without('searched', { small });
      expect(view.text().match(/model score/gi)).toHaveLength(1);
      expect(view.text()).toContain('No model scores: PANTHER has no mark in this list.');
      expect(view.text()).not.toContain('ran before');
      expect(view.button('Model score')).toBeUndefined();
      expect(ranks(view)).toEqual([1, 2, 3]);
      view.unmount();
    }
    // A source that failed or was left out says so under the sources. What it would have marked is not known.
    for (const state of ['failed', 'not_run'] as const) {
      const view = await without(state, { reason: 'It could not be read.' });
      expect(view.text()).not.toMatch(/model score|no mark in this list/i);
      view.unmount();
    }
  });
});

describe('lesion wording', () => {
  it('gives a score two decimals, and never one that reads as certain', () => {
    expect([0.5003, 0.7134, 0.9949, 0.996, 1].map(scoreText)).toEqual(['0.50', '0.71', '0.99', 'over 0.99', 'over 0.99']);
  });
  it('names a place once, and never guesses a side', () => {
    expect(placeText({ place: 'left kidney', side: 'left', level: 'L2' })).toBe('Left kidney');
    expect(placeText({ place: 'liver segment 4', side: 'midline', level: null })).toBe('Liver segment 4 · midline');
    expect(placeText({ place: null, side: null, level: 'L1' })).toBe('Level of L1 · side unknown');
    expect(placeText({ place: null, side: 'left', level: null })).toBe('Place unknown · left side');
  });
  it('says what each source did', () => {
    expect(sourceText({ ...source('a', 'A', 'searched', 1), small: 2 })).toBe('1 mark, and 2 too small to list');
    expect(sourceText({ ...source('a', 'A', 'searched'), reason: 'Marked nothing in this scan.' })).toBe('marked nothing');
    expect(sourceText({ ...source('a', 'A', 'not_run'), reason: 'Run it from Segment to use it here.' })).toBe('not run. Run it from Segment to use it here.');
    expect(sourceText({ ...source('a', 'A', 'failed'), reason: 'Out of memory' })).toBe('failed. Out of memory');
    expect(sourceText({ ...source('a', 'A', 'not_installed'), reason: 'long text' })).toBe('not installed');
  });
});
