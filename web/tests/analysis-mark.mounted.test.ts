import { afterEach, expect, it, vi } from 'vitest';
import { h } from 'vue';
import App from '../src/App.vue';
import { api } from '../src/lib/api';
import type { LesionPreview } from '../src/lib/lesions';
import type { Case, Revision } from '../src/types';
import { click, mount, settled } from './mounted';

const fake = vi.hoisted(() => ({ show: undefined as any, shown: undefined as string | undefined }));
vi.mock('../src/components/AnalysisPanel.vue', () => ({
  default: {
    props: ['lesion'],
    emits: ['lesion'],
    setup(props: any, { emit }: any) {
      fake.show = (preview: unknown) => emit('lesion', preview);
      return () => {
        fake.shown = props.lesion;
        return h('div');
      };
    },
  },
}));
const blank = vi.hoisted(() => () => ({ default: { inheritAttrs: false, render: () => null } }));
vi.mock('../src/components/ModelViewport.vue', blank);
vi.mock('../src/components/AnatomyPanel.vue', blank);
vi.mock('../src/components/RefinementPanel.vue', blank);
vi.mock('../src/components/SegmentationControls.vue', blank);
vi.mock('../src/components/InteractiveReviewPanel.vue', () => ({
  default: {
    inheritAttrs: false,
    setup(_: unknown, { expose }: any) {
      expose({ show: async () => {} });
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
  structures: [{ id: 'heart', name: 'heart', group: 'heart', color: '#ff0000', voxel_count: 8, volume_ml: 1, task: 'total' }],
  qc: [],
  model_url: null,
} as unknown as Revision;
const item: Case = { id: 'case-a', label: 'Synthetic A', created_at: '', status: 'ready', active_revision_id: 'revision-a', series: [], synthetic: true };

afterEach(() => {
  localStorage.removeItem('scan3d-case');
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it('shows a mark chosen in Analysis also when the page is in review, which draws only its own masks', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => Response.json({}, { status: 503 })),
  );
  vi.spyOn(api, 'cases').mockResolvedValue([item]);
  vi.spyOn(api, 'case').mockResolvedValue(item);
  vi.spyOn(api, 'markOpened').mockResolvedValue({ id: item.id });
  vi.spyOn(api, 'revision').mockResolvedValue(revision);
  vi.spyOn(api, 'revisions').mockResolvedValue([revision]);
  vi.spyOn(api, 'images').mockResolvedValue([]);
  vi.spyOn(api, 'jobs').mockResolvedValue([]);
  localStorage.setItem('scan3d-case', item.id);
  const view = mount(App, () => ({}));
  await settled();
  click(view.button('Analysis'));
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
