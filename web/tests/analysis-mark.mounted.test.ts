import { afterEach, expect, it, vi } from 'vitest';
import { h } from 'vue';
import App from '../src/App.vue';
import { api } from '../src/lib/api';
import { lesionApi, type LesionPreview, type ScoredList } from '../src/lib/lesions';
import type { Case, InteractiveReview, Revision } from '../src/types';
import { click, deferred, mount, settled } from './mounted';

const fake = vi.hoisted(() => ({
  show: undefined as any,
  shown: undefined as string | undefined,
  at: undefined as unknown,
  review: undefined as any,
  slices: {} as Record<string, unknown>,
}));
vi.mock('../src/components/AnalysisPanel.vue', () => ({
  default: {
    props: ['lesion', 'point'],
    emits: ['lesion'],
    setup(props: any, { emit }: any) {
      fake.show = (preview: unknown) => emit('lesion', preview);
      return () => {
        fake.shown = props.lesion;
        fake.at = props.point;
        return h('div');
      };
    },
  },
}));
const blank = vi.hoisted(() => () => ({ default: { inheritAttrs: false, render: () => null } }));
// Its header holds Current and Before.
vi.mock('../src/components/ModelViewport.vue', () => ({
  default: {
    inheritAttrs: false,
    setup:
      (_: unknown, { slots }: any) =>
      () =>
        slots.compare?.(),
  },
}));
vi.mock('../src/components/CTReviewRail.vue', () => ({
  default: {
    inheritAttrs: false,
    setup(_: unknown, { attrs }: any) {
      fake.slices = attrs;
      return () => null;
    },
  },
}));
vi.mock('../src/components/RefinementPanel.vue', blank);
vi.mock('../src/components/SegmentationControls.vue', blank);
vi.mock('../src/components/InteractiveReviewPanel.vue', () => ({
  default: {
    inheritAttrs: false,
    setup(_: unknown, { expose, emit }: any) {
      expose({ show: async () => {} });
      fake.review = (review: unknown) => {
        emit('state', review);
        emit('candidate', true);
      };
      return () => null;
    },
  },
}));

const preview = {
  caseId: 'case-a',
  revisionId: 'finding-f1-2',
  point: [1, 2, 3],
  structure: { id: 'finding:f1-2', name: 'Lesion, liver', color: '#ffb454', volume_ml: 1, voxel_count: 8, qc: [] },
} as unknown as LesionPreview;
const revision = {
  id: 'revision-a',
  case_id: 'case-a',
  created_at: '',
  review_status: 'unreviewed',
  source: 'totalsegmentator',
  kind: 'segmentation',
  geometry: {
    shape: [4, 4, 4],
    affine_ras: [
      [1, 0, 0, 0],
      [0, 1, 0, 0],
      [0, 0, 1, 0],
      [0, 0, 0, 1],
    ],
    spacing: [1, 1, 1],
    bounds_ras: [
      [0, 0, 0],
      [3, 3, 3],
    ],
    center_ras: [1.5, 1.5, 1.5],
  },
  reference_image_id: 'image',
  structures: [
    { id: 'heart', name: 'heart', group: 'heart', color: '#ff0000', voxel_count: 8, volume_ml: 1, task: 'total', qc: [] },
    { id: 'marks', name: 'renamed', group: 'body', color: '#ffff00', voxel_count: 8, volume_ml: 1, task: 'some_model', scored_by: 'PANTHER', qc: [] },
  ],
  qc: [],
  model_url: null,
} as unknown as Revision;
const item: Case = { id: 'case-a', label: 'Synthetic A', created_at: '', status: 'ready', active_revision_id: 'revision-a', series: [], synthetic: true };

/** The revision before the open one, and a draft's preview, which is no saved revision. */
const parent = { ...revision, id: 'revision-0' } as Revision;
const draft = { ...revision, id: 'correction-d1', model_manifest_url: '/draft' } as Revision;

async function openCase(shown = revision) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => Response.json({}, { status: 503 })),
  );
  vi.spyOn(api, 'cases').mockResolvedValue([item]);
  vi.spyOn(api, 'case').mockResolvedValue(item);
  vi.spyOn(api, 'markOpened').mockResolvedValue({ id: item.id });
  vi.spyOn(api, 'revision').mockImplementation(async (_, id) => (id === draft.id ? draft : shown));
  vi.spyOn(api, 'revisions').mockResolvedValue([shown, parent]);
  vi.spyOn(api, 'images').mockResolvedValue([]);
  vi.spyOn(api, 'jobs').mockResolvedValue([]);
  localStorage.setItem('scan3d-case', item.id);
  const view = mount(App, () => ({}));
  await settled();
  click(view.button('Analysis'));
  await settled();
  return view;
}

afterEach(() => {
  localStorage.removeItem('scan3d-case');
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it('shows a mark chosen in Analysis also when the page is in review, which draws only its own masks', async () => {
  const view = await openCase();
  const review = () => view.all(element => element.className.includes('review-action'))[0];
  click(review());
  await settled();
  expect(review().getAttribute('aria-pressed')).toBe('true');
  fake.show(preview);
  await settled();
  expect(review().getAttribute('aria-pressed')).toBe('false');
  expect(fake.shown).toBe('finding-f1-2');
  expect(view.labelled('Hide the lesion candidate')).toBeTruthy();
});

it("lists a scored segment's candidates under it, and choosing one takes another candidate's mask off the slices", async () => {
  const scored = vi.spyOn(lesionApi, 'scored').mockResolvedValue({
    scored_by: 'PANTHER',
    slice_count: 4,
    small: 0,
    candidates: [{ number: 1, score: 0.8, score_missing: null, slice_mm: 2, volume_ml: 1, slice: 1, point_slice: 2, point_ras: [3, 1, 2] }],
  });
  const view = await openCase();
  // The first segment is open, and no model scores its pieces.
  expect(scored).not.toHaveBeenCalled();
  click(view.labelled('Select Renamed'));
  await settled();
  expect(scored).toHaveBeenCalledWith('case-a', 'revision-a', 'marks', expect.any(AbortSignal));
  fake.show(preview);
  await settled();
  expect(fake.shown).toBe('finding-f1-2');
  click(view.all(element => element.className.includes('candidate-show'))[0]);
  await settled();
  expect(fake.shown).toBeUndefined();
  expect(view.labelled('Hide the lesion candidate')).toBeUndefined();
  expect(fake.at).toEqual([3, 1, 2]);
});

const pieces = (...scores: number[]): ScoredList => ({
  scored_by: 'PANTHER',
  slice_count: 4,
  small: 0,
  candidates: scores.map((score, index) => ({
    number: index + 1,
    score,
    score_missing: null,
    slice_mm: 2,
    volume_ml: 1,
    slice: 1,
    point_slice: index,
    point_ras: [index, 1, 2],
  })),
});
type View = Awaited<ReturnType<typeof openCase>>;
const candidates = (view: View) => view.all(element => element.className.includes('candidate-show'));
const section = (view: View) => view.labelled('Candidates')!.textContent!;

it('lists the candidates of the revision whose measurements show, with Before and back, also when a reply is late', async () => {
  const scored = vi.spyOn(lesionApi, 'scored').mockResolvedValue(pieces(0.8));
  const view = await openCase({ ...revision, parent_id: parent.id });
  click(view.labelled('Select Renamed'));
  await settled();
  click(candidates(view)[0]);
  await settled();
  expect(section(view)).not.toContain('Before');

  const late = deferred<ScoredList>();
  scored.mockReturnValueOnce(late.promise);
  click(view.button('Before'));
  await settled();
  expect(scored.mock.lastCall!.slice(0, 3)).toEqual(['case-a', 'revision-0', 'marks']);
  // The current pieces do not stand for the parent's, and the wait already says whose are coming.
  expect(candidates(view)).toHaveLength(0);
  expect(section(view)).toContain("Before: the parent revision's candidates. The CT slices keep the current masks.");

  click(view.button('Current'));
  await settled();
  late.resolve(pieces(0.93, 0.8));
  await settled();
  expect(scored.mock.lastCall![1]).toBe('revision-a');
  expect(candidates(view)).toHaveLength(1);
  expect(section(view)).not.toMatch(/Before|0\.93/);

  scored.mockResolvedValueOnce(pieces(0.8, 0.93));
  click(view.button('Before'));
  await settled();
  expect(candidates(view).map(element => element.textContent!.match(/0\.\d\d/)![0])).toEqual(['0.93', '0.80']);
  expect(candidates(view).some(element => element.getAttribute('aria-current'))).toBe(false);
  // A piece the active revision no longer has. The slices go to its place and keep the active masks.
  click(candidates(view)[0]);
  await settled();
  expect(fake.at).toEqual([1, 1, 2]);
  expect(fake.slices['revision-id']).toBe('revision-a');
});

it("says the candidates are the saved segment's while a draft's measurements show, and never asks for the draft's", async () => {
  const scored = vi.spyOn(lesionApi, 'scored').mockResolvedValue(pieces(0.8));
  const view = await openCase();
  click(view.labelled('Select Renamed'));
  await settled();
  expect(section(view)).not.toContain('draft');
  click(view.all(element => element.className.includes('review-action'))[0]);
  await settled();
  fake.review({
    id: 'd1',
    case_id: 'case-a',
    revision_id: 'revision-a',
    structure_id: 'marks',
    status: 'ready',
    generation: 1,
    prompts: [],
    candidate: { revision_id: draft.id, generation: 1, preview_3d_ready: true },
  } as unknown as InteractiveReview);
  await settled();
  expect(api.revision).toHaveBeenCalledWith('case-a', draft.id);
  expect(section(view)).toContain("The saved segment's candidates, without the draft's changes.");
  expect(candidates(view)).toHaveLength(1);
  expect(scored.mock.calls.map(call => call[1])).toEqual(['revision-a']);
});
