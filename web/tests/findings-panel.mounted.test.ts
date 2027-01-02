import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { shallowRef } from 'vue';
import AnalysisPanel from '../src/components/AnalysisPanel.vue';
import FindingsPanel from '../src/components/FindingsPanel.vue';
import { api, ApiError } from '../src/lib/api';
import { findingPreview, findingsApi, scoreText, type Finding, type FindingsOverview, type FindingsRun, type OrganFindings } from '../src/lib/findings';
import type { LesionPreview } from '../src/lib/lesions';
import type { InteractiveReview, InteractiveStatus, Job, Revision } from '../src/types';
import { click, deferred, mount, settled } from './mounted';

const NO_VOXEL = 'The model scored this and marked no voxel.';
const revision = { id: 'r1', case_id: 'c1', reference_image_id: 'image', structures: [] } as unknown as Revision;
const finding = (rank: number, score: number, more: Partial<Finding> = {}): Finding => ({
  rank,
  code: `code-${rank}`,
  disease: `finding ${rank}`,
  prompt: `name:finding ${rank}`,
  score,
  no_mask_reason: null,
  voxel_count: 40,
  volume_ml: 2.437,
  centroid_ras: [1, 2, 3],
  point_ras: [10, 20, -30],
  bounds_ras: [
    [0, 0, -40],
    [20, 30, 40],
  ],
  ...more,
});
const unmarked = (reason = NO_VOXEL): Partial<Finding> => ({
  no_mask_reason: reason,
  voxel_count: 0,
  volume_ml: 0,
  centroid_ras: null,
  point_ras: null,
  bounds_ras: null,
});
const organ = (id: string, region: string, findings: Finding[], more: Partial<OrganFindings> = {}): OrganFindings => ({
  organ: id,
  id,
  region,
  state: 'scored',
  reason: null,
  spacing_mm: 2,
  overlap: 0.98,
  findings,
  ...more,
});
const organs = [
  organ('liver', 'liver', [
    finding(1, 2.46, { disease: 'geographic enhancement', ...unmarked() }),
    finding(2, 0.87, { disease: 'lesion' }),
    ...[4, 5, 6, 7, 8].map(rank => finding(rank, -rank)),
  ]),
  organ('kidney_left', 'left kidney', [finding(3, -0.5)]),
  organ('prostate', 'prostate', [], { state: 'not_scored', reason: 'TotalSegmentator marked none in this scan.', spacing_mm: null, overlap: null }),
];
const run = (more: Partial<FindingsRun> = {}, listed = organs): FindingsRun => ({
  id: 'f1',
  case_id: 'c1',
  revision_id: 'r1',
  reference_image_id: 'image',
  state: 'completed',
  stage: 'Complete',
  error: null,
  created_at: '2027-01-01T00:00:00Z',
  summary: { findings: 8, organs_scored: 2, organs_not_scored: 1, top: null },
  result: { organs: listed },
  ...more,
});
const working = (state: Job['status'] = 'running', id = 'f2') => run({ id, state, stage: 'Finding the organs', summary: null, result: null });
const overview = (runs: FindingsRun[] = [], more: Partial<FindingsOverview> = {}): FindingsOverview => ({
  available: true,
  reason: null,
  runs: runs.map(item => ({ ...item, result: undefined })),
  ...more,
});
const rows = (view: ReturnType<typeof mount>) => view.all(element => element.getAttribute('data-rank') !== null);
const ranks = (view: ReturnType<typeof mount>) => rows(view).map(element => Number(element.getAttribute('data-rank')));
const organText = (view: ReturnType<typeof mount>, id: string) => view.all(element => element.getAttribute('data-organ') === id)[0].textContent!;
const rowButton = (view: ReturnType<typeof mount>, rank: number) =>
  rows(view)
    .find(element => element.getAttribute('data-rank') === String(rank))!
    .descendants()
    .find(element => element.tagName === 'BUTTON');
/** The runs of this scan, newest first. */
const earlier = (view: ReturnType<typeof mount>) =>
  view
    .all(element => element.className.includes('findings-earlier'))
    .flatMap(element => element.descendants())
    .filter(element => element.tagName === 'BUTTON');
const props = { caseId: 'c1', revision };
function serve(found: FindingsRun) {
  vi.mocked(findingsApi.overview).mockResolvedValue(overview([found]));
  return vi.spyOn(findingsApi, 'read').mockResolvedValue(found);
}

beforeEach(() => {
  vi.spyOn(findingsApi, 'overview').mockResolvedValue(overview());
});
afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
});

describe('Findings by organ', () => {
  it('lists the organs with their findings, best first, and every other one click away', async () => {
    serve(run());
    const view = mount(FindingsPanel, () => props);
    await settled();
    expect(ranks(view)).toEqual([1, 2, 4, 3]);
    expect(organText(view, 'liver')).toContain('7 findings');
    expect(organText(view, 'kidney_left')).toContain('Left kidney');
    expect(view.text()).toContain('8 findings');
    click(view.button('Show 4 more'));
    await settled();
    expect(ranks(view)).toEqual([1, 2, 4, 5, 6, 7, 8, 3]);
    click(view.button('Show fewer'));
    await settled();
    expect(ranks(view)).toEqual([1, 2, 4, 3]);
  });

  it('shows a score as an order and never as a chance, with one note and no dialog', async () => {
    serve(run());
    const view = mount(FindingsPanel, () => props);
    await settled();
    expect(organText(view, 'liver')).toContain('+0.9');
    expect(organText(view, 'kidney_left')).toContain('−0.5');
    expect(view.text()).not.toMatch(/%|percent|chance/i);
    expect(view.text().match(/non-commercial/g)).toHaveLength(1);
    expect(view.text().match(/not a probability/gi)).toHaveLength(1);
    expect(view.all(element => element.tagName === 'DIALOG' || element.getAttribute('role') === 'dialog')).toHaveLength(0);
  });

  it('says why an organ was not scored and why a finding has no mask', async () => {
    serve(
      run({}, [
        ...organs,
        organ('spleen', 'spleen', [finding(9, -9, unmarked('Its place is not certain.')), finding(10, -10, unmarked('Its place is not certain.'))]),
      ]),
    );
    const view = mount(FindingsPanel, () => props);
    await settled();
    expect(organText(view, 'prostate')).toContain('Not scored. TotalSegmentator marked none in this scan.');
    expect(organText(view, 'liver')).toContain(`No mask. ${NO_VOXEL}`);
    // Nothing to show on the slices, so nothing to press.
    expect(rowButton(view, 1)).toBeUndefined();
    // One reason for a whole organ is said once.
    expect(organText(view, 'spleen').match(/Its place is not certain/g)).toHaveLength(1);
  });

  it('moves to a voxel of the mask, hides it again, and opens it in the editor that can run', async () => {
    serve(run());
    const status = vi.spyOn(api, 'interactiveStatus').mockResolvedValue({ available: true } as InteractiveStatus);
    const review = { id: 'draft' } as InteractiveReview,
      draft = vi.spyOn(findingsApi, 'draft').mockResolvedValue(review);
    const show = vi.fn(),
      opened = vi.fn(),
      shown = shallowRef<string>();
    const view = mount(FindingsPanel, () => ({ ...props, shown: shown.value, onShow: show, onDraft: opened }));
    await settled();
    expect(view.button('Use this lesion')).toBeUndefined();
    click(rowButton(view, 2));
    expect(show.mock.lastCall![0]).toMatchObject({
      caseId: 'c1',
      revisionId: 'finding-f1-2',
      point: [10, 20, -30],
      structure: { id: 'finding:f1-2', name: 'Lesion, liver' },
    });
    shown.value = 'finding-f1-2';
    await settled();
    expect(rowButton(view, 2)!.getAttribute('aria-pressed')).toBe('true');
    click(view.button('Use this lesion'));
    await settled();
    expect(draft).toHaveBeenLastCalledWith('c1', 'f1', 2, 'r1', 'nninteractive');
    expect(opened).toHaveBeenCalledWith(review);
    status.mockResolvedValue({ available: false } as InteractiveStatus);
    click(view.button('Use this lesion'));
    await settled();
    expect(draft).toHaveBeenLastCalledWith('c1', 'f1', 2, 'r1', 'direct');
    click(rowButton(view, 2));
    expect(show.mock.lastCall![0]).toBeUndefined();
  });

  it('keeps the finding on the slices in the list when its organ is folded', async () => {
    serve(run());
    const view = mount(FindingsPanel, () => ({ ...props, shown: 'finding-f1-7' }));
    await settled();
    expect(ranks(view)).toEqual([1, 2, 4, 7, 3]);
    expect(view.button('Show 3 more')).toBeTruthy();
  });

  it('offers no fold when the finding on the slices is the only one below the first three', async () => {
    serve(
      run({}, [
        organ(
          'liver',
          'liver',
          [1, 2, 3, 4].map(rank => finding(rank, -rank)),
        ),
      ]),
    );
    const shown = shallowRef<string | undefined>('finding-f1-4');
    const view = mount(FindingsPanel, () => ({ ...props, shown: shown.value }));
    const folds = () => view.all(element => element.tagName === 'BUTTON' && /^Show (fewer|\d+ more)$/.test(element.textContent!.trim()));
    await settled();
    expect(ranks(view)).toEqual([1, 2, 3, 4]);
    expect(folds()).toHaveLength(0);
    shown.value = undefined;
    await settled();
    expect(ranks(view)).toEqual([1, 2, 3]);
    click(view.button('Show 1 more'));
    await settled();
    expect(ranks(view)).toEqual([1, 2, 3, 4]);
    expect(view.button('Show fewer')).toBeTruthy();
    shown.value = 'finding-f1-4';
    await settled();
    expect(folds()).toHaveLength(0);
  });

  it('says why it cannot run here, and still lists an earlier run', async () => {
    serve(run());
    vi.mocked(findingsApi.overview).mockResolvedValue(overview([run()], { available: false, reason: 'Disease Foundation is not installed.' }));
    const view = mount(FindingsPanel, () => props);
    await settled();
    expect(view.text()).toContain('Disease Foundation is not installed.');
    expect(view.button('Score again')).toHaveProperty('disabled', true);
    expect(rows(view)).toHaveLength(4);
  });

  it('follows its own run through a lost connection, and can cancel it', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const tick = async (ms: number) => {
      for (let index = 0; index < 4; index++) await vi.advanceTimersByTimeAsync(index ? 0 : ms);
    };
    vi.spyOn(findingsApi, 'start').mockResolvedValue({ id: 'f2', status: 'queued', stage: 'Queued', created_at: '2027-01-01T00:00:00Z' } as Job);
    const read = vi.spyOn(findingsApi, 'read').mockResolvedValue(working());
    const cancel = vi.spyOn(api, 'cancel').mockResolvedValue({} as Job);
    const view = mount(FindingsPanel, () => props);
    await tick(0);
    click(view.button('Score findings'));
    await tick(0);
    expect(findingsApi.start).toHaveBeenCalledWith('c1', 'r1');
    expect(view.text()).toContain('Queued');
    expect(view.button('Score findings')).toHaveProperty('disabled', true);
    await tick(1000);
    expect(view.text()).toContain('Finding the organs');
    click(view.button('Cancel'));
    await tick(0);
    expect(cancel).toHaveBeenCalledWith('f2');
    read.mockRejectedValueOnce(new TypeError('offline'));
    await tick(1000);
    expect(view.text()).toContain('Connection lost. Trying again.');
    read.mockResolvedValue(run({ id: 'f2' }));
    await tick(3000);
    expect(view.text()).not.toContain('Connection lost');
    expect(rows(view)).toHaveLength(4);
    const calls = read.mock.calls.length;
    await tick(10000);
    expect(read).toHaveBeenCalledTimes(calls);
  });

  it('follows the run that is already there when another was started first', async () => {
    vi.spyOn(findingsApi, 'start').mockRejectedValue(new ApiError(409, 'Findings are already being scored on this image.'));
    const view = mount(FindingsPanel, () => props);
    await settled();
    serve(working());
    click(view.button('Score findings'));
    await settled();
    expect(view.text()).toContain('Finding the organs');
    expect(view.all(element => element.getAttribute('role') === 'alert')).toHaveLength(0);
  });

  it('takes a mask off the slices when its run makes way for a new one, also one chosen while that started', async () => {
    serve(run());
    const started = deferred<Job>();
    vi.spyOn(findingsApi, 'start').mockReturnValue(started.promise);
    const shown = shallowRef<LesionPreview>();
    const view = mount(FindingsPanel, () => ({ ...props, shown: shown.value?.revisionId, onShow: (next?: LesionPreview) => (shown.value = next) }));
    await settled();
    click(view.button('Score again'));
    await settled();
    click(rowButton(view, 2));
    await settled();
    // The old list is still the one on screen, so its mask may show.
    expect(shown.value?.revisionId).toBe('finding-f1-2');
    started.resolve({ id: 'f2', status: 'queued', stage: 'Queued', created_at: '2027-01-01T00:00:00Z' } as Job);
    await settled();
    expect(view.text()).toContain('Queued');
    expect(rows(view)).toHaveLength(0);
    expect(shown.value).toBeUndefined();
  });

  it('takes a mask off the slices when another run opens late, and opens only the one asked for last', async () => {
    const read = serve(run());
    vi.mocked(findingsApi.overview).mockResolvedValue(overview([run(), run({ id: 'f0' }), run({ id: 'f-1' })]));
    const shown = shallowRef<LesionPreview>();
    const view = mount(FindingsPanel, () => ({ ...props, shown: shown.value?.revisionId, onShow: (next?: LesionPreview) => (shown.value = next) }));
    await settled();
    const first = deferred<FindingsRun>(),
      second = deferred<FindingsRun>();
    read.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
    click(earlier(view)[1]);
    click(earlier(view)[2]);
    click(rowButton(view, 2));
    await settled();
    expect(shown.value?.revisionId).toBe('finding-f1-2');
    second.resolve(run({ id: 'f-1' }));
    await settled();
    expect(shown.value).toBeUndefined();
    click(rowButton(view, 2));
    await settled();
    first.resolve(run({ id: 'f0' }));
    await settled();
    expect(shown.value?.revisionId).toBe('finding-f-1-2');
    expect(earlier(view).map(element => element.getAttribute('aria-current'))).toEqual([null, null, 'true']);
  });

  it('keeps following a run when another could not be opened', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const tick = async (ms: number) => {
      for (let index = 0; index < 4; index++) await vi.advanceTimersByTimeAsync(index ? 0 : ms);
    };
    const read = serve(working());
    vi.mocked(findingsApi.overview).mockResolvedValue(overview([working(), run()]));
    const view = mount(FindingsPanel, () => props);
    await tick(0);
    const old = deferred<FindingsRun>();
    read.mockReturnValueOnce(old.promise);
    click(earlier(view)[1]);
    await tick(1000);
    // The run on screen is still read while the other is on its way.
    expect(read).toHaveBeenCalledTimes(3);
    old.reject(new TypeError('offline'));
    await tick(0);
    expect(view.text()).toContain('Finding the organs');
    expect(view.text()).toContain('That run could not be opened. offline');
    read.mockResolvedValue(run({ id: 'f2' }));
    await tick(1000);
    expect(rows(view)).toHaveLength(4);
    const calls = read.mock.calls.length;
    await tick(10000);
    expect(read).toHaveBeenCalledTimes(calls);
  });

  it('lists a run that started after another was opened, and offers the only run again when it could not be read', async () => {
    const read = serve(run());
    vi.mocked(findingsApi.overview).mockResolvedValue(overview([run(), run({ id: 'f0' })]));
    const started = deferred<Job>();
    vi.spyOn(findingsApi, 'start').mockReturnValue(started.promise);
    const view = mount(FindingsPanel, () => props);
    await settled();
    click(view.button('Score again'));
    read.mockResolvedValue(run({ id: 'f0' }));
    click(earlier(view)[1]);
    await settled();
    started.resolve({ id: 'f2', status: 'queued', stage: 'Queued', created_at: '2027-01-01T00:00:00Z' } as Job);
    await settled();
    expect(earlier(view)).toHaveLength(3);
    expect(earlier(view)[2].getAttribute('aria-current')).toBe('true');
    expect(rows(view)).toHaveLength(4);

    serve(run());
    read.mockRejectedValueOnce(new TypeError('offline'));
    const again = mount(FindingsPanel, () => props);
    await settled();
    expect(again.text()).toContain('offline');
    click(earlier(again)[0]);
    await settled();
    expect(rows(again)).toHaveLength(4);
  });

  it('says how a run ended that has no list', async () => {
    serve(run({ state: 'failed', error: 'Disease Foundation needs a GPU.', summary: null, result: null }));
    const failed = mount(FindingsPanel, () => props);
    await settled();
    expect(failed.text()).toContain('Disease Foundation needs a GPU.');
    vi.mocked(findingsApi.read).mockRejectedValue(new ApiError(404, 'The results of this run are missing. Score the findings again.'));
    const gone = mount(FindingsPanel, () => props);
    await settled();
    expect(gone.text()).toContain('Score the findings again.');
  });

  it('keeps the list when a mask from it is saved, and drops a late reply for another case', async () => {
    const read = serve(run());
    const at = shallowRef<{ caseId: string; revision: Revision }>(props);
    const show = vi.fn();
    const view = mount(FindingsPanel, () => ({ ...at.value, onShow: show }));
    await settled();
    at.value = { caseId: 'c1', revision: { ...revision, id: 'r2' } };
    await settled();
    expect(rows(view)).toHaveLength(4);
    expect(findingsApi.overview).toHaveBeenCalledTimes(1);

    const late = deferred<FindingsRun>();
    read.mockReturnValueOnce(late.promise);
    at.value = { caseId: 'c2', revision: { ...revision, id: 'r8', reference_image_id: 'second' } };
    await settled();
    vi.mocked(findingsApi.overview).mockResolvedValue(overview());
    at.value = { caseId: 'c3', revision: { ...revision, id: 'r9', reference_image_id: 'third' } };
    await settled();
    late.resolve(run());
    await settled();
    expect(rows(view)).toHaveLength(0);
    view.unmount();
    expect(show.mock.lastCall![0]).toBeUndefined();
  });

  it('is one of the analyses on CT, and not on MR', async () => {
    const options = (modality: string) =>
      mount(AnalysisPanel, () => ({ ...props, native: true, modality }))
        .all(element => element.tagName === 'OPTION')
        .map(element => element.textContent);
    expect(options('CT')).toContain('Findings by organ');
    expect(options('MR')).not.toContain('Findings by organ');
    const view = mount(AnalysisPanel, () => ({ ...props, native: true, modality: 'CT' }));
    const chooser = view.labelled('Choose analysis') as unknown as HTMLSelectElement;
    chooser.value = 'findings';
    chooser.dispatchEvent(new Event('change'));
    await settled();
    expect(view.button('Score findings')).toBeTruthy();
  });
});

describe('finding wording', () => {
  it('signs a score, so one below 1 is not read as a share', () => {
    expect([2.46, 0.87, 0, -0.04, -3].map(scoreText)).toEqual(['+2.5', '+0.9', '0.0', '0.0', '−3.0']);
  });
  it('previews only a finding with a mask', () => {
    expect(findingPreview(run(), organs[0], organs[0].findings[0])).toBeUndefined();
    expect(findingPreview(run(), organs[1], organs[1].findings[0])!.structure).toMatchObject({
      name: 'Finding 3, left kidney',
      voxel_count: 40,
      volume_ml: 2.437,
    });
  });
});
