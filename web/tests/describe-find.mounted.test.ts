import { afterEach, describe, expect, it, vi } from 'vitest';
import { h, ref } from 'vue';
import InteractiveReviewPanel from '../src/components/InteractiveReviewPanel.vue';
import { api, ApiError } from '../src/lib/api';
import type { InteractivePrompt, InteractiveReview, Job, Structure } from '../src/types';
import { createApp, FakeElement, press, settled } from './fake-dom';

const liver: Structure = {
  id: 'total:liver',
  name: 'Liver',
  task: 'total',
  group: 'Abdomen',
  color: '#c97a5b',
  volume_ml: 1500,
  voxel_count: 1000,
  centroid_ras: null,
  bounds_ras: null,
  qc: [],
};
const job: Job = { id: 'prediction', case_id: 'case', kind: 'review_predict', status: 'queued', stage: 'Queued', created_at: '' };

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function open() {
  let remote: InteractiveReview | undefined;
  // Include only adds is on, so predict's arguments show that a description's run carries it.
  vi.stubGlobal('localStorage', { getItem: (key: string) => (key === 'scan3d-ai-include-only-adds-v1' ? 'true' : null), setItem() {}, removeItem() {} });
  vi.spyOn(api, 'interactiveStatus').mockResolvedValue({ installed: true, model_available: true, available: true, text: { available: true, phrases: 14194 } });
  vi.spyOn(api, 'interactiveReviews').mockResolvedValue([]);
  vi.spyOn(api, 'textSuggestions').mockResolvedValue(['left kidney']);
  vi.spyOn(api, 'startInteractive').mockImplementation(async () => {
    remote = {
      id: 'draft',
      case_id: 'case',
      revision_id: 'scan',
      structure_id: liver.id,
      method: 'nninteractive',
      generation: 0,
      status: 'draft',
      prompts: [],
    };
    return remote;
  });
  vi.spyOn(api, 'interactivePrompts').mockImplementation(async (_case, _session, generation, prompts, options) => {
    remote = { ...remote!, generation: generation + 1, prompts, options };
    return remote;
  });
  vi.spyOn(api, 'predictInteractive').mockResolvedValue(job);
  vi.spyOn(api, 'interactiveReview').mockImplementation(async () => remote!);
  vi.spyOn(api, 'job').mockResolvedValue(job);
  const panel = ref<InstanceType<typeof InteractiveReviewPanel>>(),
    emitted: InteractivePrompt[][] = [];
  const root = new FakeElement('root');
  const app = createApp({
    render: () =>
      h(InteractiveReviewPanel, {
        ref: panel,
        caseId: 'case',
        revisionId: 'scan',
        selected: liver.id,
        structures: [liver],
        busy: false,
        active: true,
        onPrompts: (prompts: InteractivePrompt[]) => void emitted.push(prompts),
      }),
  });
  app.mount(root);
  for (let index = 0; index < 4; index++) await settled();
  await press(root.button('AI assist'));
  for (let index = 0; index < 4; index++) await settled();
  return { root, panel, emitted, unmount: () => app.unmount() };
}

const typeDescription = (root: FakeElement, value: string) =>
  (root.all.find(node => node.props['aria-label'] === 'Describe the structure')!.props.onInput as (event: unknown) => void)({ target: { value } });
const describeValue = (root: FakeElement) => root.all.find(node => node.props['aria-label'] === 'Describe the structure')!.props.value;
async function find(root: FakeElement) {
  (root.named('review-text-prompt')!.props.onSubmit as (event: unknown) => void)({ preventDefault() {} });
  for (let index = 0; index < 4; index++) await settled();
}

describe('Describe and Find', () => {
  it('asks for suggestions in a POST body, so the typed text is in no URL', async () => {
    const fetch = vi.fn().mockImplementation(async () => new Response('{"suggestions":["left kidney"]}', { status: 200 }));
    vi.stubGlobal('fetch', fetch);
    expect(await api.textSuggestions('left kid')).toEqual(['left kidney']);
    expect(fetch.mock.calls[0][0]).toBe('/api/interactive/text-suggestions');
    expect([fetch.mock.calls[0][1].method, JSON.parse(fetch.mock.calls[0][1].body)]).toEqual(['POST', { q: 'left kid' }]);
  });
  it('runs pending marks and the description in one save and one run, with Include only adds, and gives no viewer the description', async () => {
    const view = await open();
    typeDescription(view.root, '  left   kidney ');
    await vi.waitFor(() => expect(view.root.all.filter(node => node.tag === 'option' && node.props.value === 'left kidney')).toHaveLength(1));
    expect(api.textSuggestions).toHaveBeenCalledExactlyOnceWith('left kidney');
    // Found before its autosave, so the one save holds both.
    const mark: InteractivePrompt = { id: 'mark', kind: 'point', include: true, ras: [1, 2, 3] };
    view.panel.value!.addGesture(mark);
    await settled();
    expect(view.root.button('Find')!.props.disabled).toBeFalsy();
    await find(view.root);
    expect(api.interactivePrompts).toHaveBeenCalledOnce();
    expect(vi.mocked(api.interactivePrompts).mock.lastCall![3]).toEqual([mark, { id: expect.any(String), kind: 'text', include: true, text: 'left kidney' }]);
    expect(api.predictInteractive).toHaveBeenCalledExactlyOnceWith('case', 'draft', 1, false, undefined, true);
    expect(view.root.named('review-text-steps')!.content).toContain('“left kidney” · Include');
    expect(describeValue(view.root)).toBe('');
    // Once the run's poll has read the draft, the counts show again.
    await vi.waitFor(() => expect(view.root.named('review-toolbar-context')!.content).toContain('1 gesture · 1 description'), { timeout: 3000, interval: 20 });
    expect(view.emitted.flat().some(prompt => (prompt as { kind?: string }).kind === 'text')).toBe(false);
    view.unmount();
  });
  it('marks a description the draft holds with no result as not run, names it on its ×, and holds Refine whole mask for it', async () => {
    const view = await open();
    typeDescription(view.root, 'left kidney');
    await settled();
    await find(view.root);
    // The fake server never makes a result, as after a cancelled or failed run.
    await vi.waitFor(() => expect(view.root.named('review-toolbar-context')!.content).toContain('1 description'), { timeout: 3000, interval: 20 });
    expect(view.root.named('review-text-steps')!.content).toContain('“left kidney” · Include · not run');
    expect(view.root.all.some(node => node.tag === 'button' && node.props['aria-label'] === 'Remove the description “left kidney”')).toBe(true);
    await press(view.root.button('Options +'));
    expect(view.root.button('Refine whole mask')!.props.disabled).toBe(true);
    expect(view.root.content).toContain('Run the description first, then refine the whole mask.');
    view.unmount();
  });
  it('keeps the typed description when its save meets a conflict', async () => {
    const view = await open();
    vi.mocked(api.interactivePrompts).mockRejectedValueOnce(new ApiError(409, 'The correction draft changed; reload its current prompts'));
    typeDescription(view.root, 'left kidney');
    await settled();
    await find(view.root);
    expect(view.root.button('Reload saved work')).toBeDefined();
    expect(api.predictInteractive).not.toHaveBeenCalled();
    expect(describeValue(view.root)).toBe('left kidney');
    view.unmount();
  });
});
