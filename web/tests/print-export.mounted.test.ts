import { afterEach, describe, expect, it, vi } from 'vitest';
import PrintExport from '../src/components/PrintExport.vue';
import { api } from '../src/lib/api';
import type { PrintExportJob, PrintExportResult } from '../src/lib/print-export';
import type { Revision, Structure } from '../src/types';
import { click, mount, settled, type MountedElement } from './mounted';

// Smallest first is the default ranking: aorta, heart, liver. The aorta and heart share red.
const structures = [
  { id: 'liver', name: 'liver', voxel_count: 900, color: '#a0522d' },
  { id: 'heart', name: 'heart', voxel_count: 100, color: '#ff0000' },
  { id: 'aorta', name: 'aorta', voxel_count: 50, color: [255, 0, 0] },
  { id: 'gallbladder', name: 'gallbladder', voxel_count: 0, color: '#00ff00' },
] as Structure[];
const revision = { id: 'revision-a', case_id: 'case-a', structures, review_status: 'unreviewed' } as unknown as Revision;
const job = (status: PrintExportJob['status'], values: Partial<PrintExportJob> = {}): PrintExportJob => ({
  id: 'print-job-0001',
  case_id: 'case-a',
  revision_id: 'revision-a',
  kind: 'print_file_export',
  status,
  stage: status,
  created_at: '2026-11-25T00:00:00Z',
  ...values,
});

// What the backend reports for the dialog's default request.
const defaults: PrintExportResult = {
  format: '3mf',
  smoothing: 'light',
  resolve_overlaps: true,
  structures: [
    { id: 'aorta', filament: 1 },
    { id: 'heart', filament: 1 },
    { id: 'liver', filament: 2 },
  ],
  bytes: 4096,
  triangles: 900,
  parts: [
    { id: 'aorta', name: 'aorta', filament: 1, triangles: 100 },
    { id: 'heart', name: 'heart', filament: 1, triangles: 300 },
    { id: 'liver', name: 'liver', filament: 2, triangles: 500 },
  ],
  skipped: [],
};

async function dialog(exports: PrintExportJob[] = []) {
  vi.spyOn(api, 'printExportAvailability').mockResolvedValue({ available: true, exports });
  const view = mount(PrintExport, () => ({ caseId: 'case-a', revision, display: { heart: { visible: true } }, disabledReason: '' }));
  await settled();
  click(view.button('3D print…'));
  await settled();
  return view;
}
const input = (view: Awaited<ReturnType<typeof dialog>>, value: string) =>
  view.all(element => element.tagName === 'INPUT' && (element as unknown as { _value: string })._value === value)[0];
function change(element: MountedElement | undefined, checked?: boolean) {
  if (!element) throw new Error('Nothing to change.');
  if (checked !== undefined) (element as unknown as HTMLInputElement).checked = checked;
  element.dispatchEvent(new Event('change'));
}
/** The URLs the page opens to save a file. */
function downloads() {
  const links: string[] = [],
    make = document.createElement;
  vi.spyOn(document, 'createElement').mockImplementation(((tag: string) => {
    const element = make(tag) as unknown as HTMLAnchorElement;
    if (tag === 'a') {
      element.click = () => void links.push(element.href);
      element.remove = () => undefined;
    }
    return element;
  }) as typeof document.createElement);
  document.body.append = () => undefined;
  vi.stubGlobal(
    'fetch',
    vi.fn(async () => Response.json({ mode: 'off', user: { id: 'local' }, setup_required: false })),
  );
  return links;
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe('3D print export', () => {
  it('asks for a 3MF of every nonempty segment by default, ranked smallest first, each colour on its own filament', async () => {
    const view = await dialog(),
      create = vi.spyOn(api, 'exportPrint').mockResolvedValue(job('queued'));
    click(view.button('Prepare 3MF'));
    await settled();
    expect(create).toHaveBeenCalledExactlyOnceWith(
      'case-a',
      'revision-a',
      {
        format: '3mf',
        smoothing: 'light',
        resolve_overlaps: true,
        structures: [
          { id: 'aorta', filament: 1 },
          { id: 'heart', filament: 1 },
          { id: 'liver', filament: 2 },
        ],
      },
      expect.any(AbortSignal),
    );
  });
  it('asks for STL files with the chosen options and no filaments, then saves the file and names what was left out', async () => {
    const view = await dialog(),
      create = vi.spyOn(api, 'exportPrint').mockResolvedValue(
        job('completed', {
          result: {
            format: 'stl_zip',
            bytes: 2048,
            triangles: 1200,
            smoothing: 'none',
            resolve_overlaps: false,
            structures: [
              { id: 'heart', filament: 1 },
              { id: 'liver', filament: 1 },
            ],
            parts: [{ id: 'heart', name: 'heart', filament: 1, triangles: 1200 }],
            skipped: ['liver'],
          },
        }),
      );
    change(input(view, 'stl_zip'));
    change(input(view, 'none'));
    change(view.all(element => element.tagName === 'INPUT' && element.parentNode?.textContent === 'Resolve overlaps')[0], false);
    click(view.button('Select none'));
    await settled();
    change(input(view, 'liver'), true);
    await settled();
    change(input(view, 'heart'), true);
    await settled();
    click(view.button('Prepare ZIP'));
    await settled();
    expect(create).toHaveBeenCalledExactlyOnceWith(
      'case-a',
      'revision-a',
      { format: 'stl_zip', smoothing: 'none', resolve_overlaps: false, structures: [{ id: 'heart' }, { id: 'liver' }] },
      expect.any(AbortSignal),
    );
    expect(view.text()).toContain('Left out, as nothing of them remained: Liver.');
    const links = downloads();
    click(view.button('Download ZIP'));
    await settled();
    expect(links).toEqual(['/api/cases/case-a/revisions/revision-a/print-export/print-job-0001/file']);
  });
  it('follows a queued export until its file is ready', async () => {
    const view = await dialog();
    vi.spyOn(api, 'exportPrint').mockResolvedValue(job('queued'));
    const follow = vi
      .spyOn(api, 'job')
      .mockResolvedValueOnce(job('running', { stage: 'Writing the file' }))
      .mockResolvedValueOnce(job('completed', { result: defaults }));
    vi.useFakeTimers();
    try {
      click(view.button('Prepare 3MF'));
      await vi.advanceTimersByTimeAsync(0);
      expect(view.text()).toContain('Export queued');
      await vi.advanceTimersByTimeAsync(1400);
      expect(view.text()).toContain('Writing the file');
      await vi.advanceTimersByTimeAsync(1400);
    } finally {
      vi.useRealTimers();
    }
    expect(follow).toHaveBeenCalledTimes(2);
    expect(view.text()).toContain('3 parts ready as one 3MF');
    expect(view.button('Download 3MF')).toBeDefined();
  });
  it('offers a file made earlier with the same settings, such as before a reload, and only that file', async () => {
    const strong = job('completed', { id: 'print-job-0002', created_at: '2026-11-25T01:00:00Z', result: { ...defaults, smoothing: 'strong' } });
    const view = await dialog([strong, job('completed', { result: defaults })]);
    const links = downloads();
    click(view.button('Download 3MF'));
    await settled();
    change(input(view, 'strong'));
    await settled();
    click(view.button('Download 3MF'));
    await settled();
    expect(links).toEqual([
      '/api/cases/case-a/revisions/revision-a/print-export/print-job-0001/file',
      '/api/cases/case-a/revisions/revision-a/print-export/print-job-0002/file',
    ]);
    change(input(view, 'none'));
    await settled();
    expect(view.button('Download 3MF')).toBeUndefined();
    expect(view.button('Prepare 3MF')).toBeDefined();
  });
  it('keeps the filament count when its field is left blank', async () => {
    const saved = vi.fn();
    vi.stubGlobal('localStorage', { getItem: () => '4', setItem: saved, removeItem() {} });
    const view = await dialog(),
      create = vi.spyOn(api, 'exportPrint').mockResolvedValue(job('queued'));
    const field = view.all(element => element.tagName === 'INPUT' && element.parentNode?.textContent === 'Filaments')[0];
    (field as unknown as HTMLInputElement).value = '';
    change(field);
    await settled();
    expect(saved).not.toHaveBeenCalled();
    click(view.button('Prepare 3MF'));
    await settled();
    expect(create.mock.calls[0][2].structures).toEqual([
      { id: 'aorta', filament: 1 },
      { id: 'heart', filament: 1 },
      { id: 'liver', filament: 2 },
    ]);
  });
});
