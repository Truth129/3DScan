import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { CONSTANTS, VolumeViewport } from '@cornerstonejs/core';
import vtkPlane from '@kitware/vtk.js/Common/DataModel/Plane';
import vtkCamera from '@kitware/vtk.js/Rendering/Core/Camera';
import type { GPUVolumeSource } from '../src/lib/gpu-volume-data';
import type { VolumeDescriptor } from '../src/lib/ct-reslice';

const fake = vi.hoisted(() => {
  const images = new Map<string, any>(),
    volumes = new Map<string, any>(),
    engines: any[] = [],
    groups = new Map<string, any>();
  const eventTarget = new EventTarget();
  const segmentation = {
    addSegmentations: vi.fn(),
    removeSegmentation: vi.fn(),
    state: { addColorLUT: vi.fn(() => ++lut), removeColorLUT: vi.fn() },
    addLabelmapRepresentationToViewportMap: vi.fn((map: Record<string, Array<{ segmentationId: string }>>) => {
      queueMicrotask(() => {
        for (const [viewportId, entries] of Object.entries(map))
          for (const entry of entries)
            eventTarget.dispatchEvent(Object.assign(new Event('seg-rendered'), { detail: { viewportId, segmentationId: entry.segmentationId } }));
      });
    }),
    config: {
      color: { setSegmentIndexColor: vi.fn() },
      visibility: { setSegmentationRepresentationVisibility: vi.fn() },
      style: { setStyle: vi.fn(), setRenderInactiveSegmentations: vi.fn() },
    },
  };
  let lut = 0;
  let actorDelay: Promise<void> | undefined;
  class ImageVolume {
    volumeId: string;
    imageIds: string[];
    dimensions: number[];
    isPreScaled = false;
    vtkOpenGLTexture = { releaseGraphicsResources: vi.fn(), delete: vi.fn() };
    invalidate = vi.fn();
    voxelManager: any;
    imageData: any = { delete: vi.fn() };
    // As Cornerstone 5.28: the texture store frees the texture when the volume is destroyed.
    destroy() {
      this.vtkOpenGLTexture.releaseGraphicsResources();
      this.vtkOpenGLTexture.delete();
      this.imageData.delete();
      this.imageData = null;
    }
    constructor(props: any) {
      Object.assign(this, props);
      this.volumeId = props.volumeId;
      this.imageIds = props.imageIds;
      this.dimensions = props.dimensions;
      this.voxelManager = { getAtIJK: (i: number, j: number, k: number) => images.get(this.imageIds[k])?.getPixelData()[i + this.dimensions[0] * j] };
    }
  }
  class RenderingEngine {
    id: string;
    viewports = new Map<string, any>();
    destroyed = false;
    constructor(id: string) {
      this.id = id;
      engines.push(this);
    }
    setViewports(entries: any[]) {
      for (const entry of entries)
        this.viewports.set(entry.viewportId, {
          id: entry.viewportId,
          element: entry.element,
          canvas: {},
          orientation: entry.defaultOptions.orientation,
          camera: { viewPlaneNormal: [0, 0, 1], focalPoint: [0, 0, 0], position: [0, 0, 100], parallelScale: 80 },
          // The parallel scale that fits the slice to the pane, as Cornerstone's zoom compares against.
          fit: 80,
          getCamera() {
            return this.camera;
          },
          setCamera(camera: any) {
            this.camera = { ...this.camera, ...camera };
          },
          getZoom() {
            return this.fit / this.camera.parallelScale;
          },
          setZoom(zoom: number) {
            this.camera = { ...this.camera, parallelScale: this.fit / zoom };
          },
          setVolumes: vi.fn(async () => {
            await actorDelay;
          }),
          setProperties: vi.fn(),
          render: vi.fn(),
          jumpToWorld: vi.fn(),
          setOrientation: vi.fn(function (this: any, orientation: any) {
            this.orientation = orientation;
          }),
          resetCamera: vi.fn(),
          setBlendMode: vi.fn(),
          resetSlabThickness: vi.fn(),
          setSlabThickness: vi.fn(),
          canvasToWorld: ([x, y]: [number, number]) => [x, y, 0],
          worldToCanvas: ([x, y]: number[]) => [x, y],
        });
    }
    enableElement(entry: any) {
      this.setViewports([entry]);
    }
    disableElement(id: string) {
      this.viewports.delete(id);
    }
    getViewport(id: string) {
      return this.viewports.get(id);
    }
    getViewports() {
      return [...this.viewports.values()];
    }
    render = vi.fn();
    resize = vi.fn();
    destroy() {
      this.destroyed = true;
    }
  }
  const core = {
    CONSTANTS: { RENDERING_DEFAULTS: { MINIMUM_SLAB_THICKNESS: 0.05 } },
    ImageVolume,
    RenderingEngine,
    eventTarget,
    imageLoader: { registerImageLoader: vi.fn() },
    metaData: { addProvider: vi.fn() },
    cache: {
      setMaxCacheSize: vi.fn(),
      putImageSync: (id: string, image: any) => images.set(id, image),
      putVolumeSync: (id: string, volume: any) => volumes.set(id, volume),
      getImage: (id: string) => images.get(id),
      getVolume: (id: string) => volumes.get(id),
      removeImageLoadObject: (id: string) => images.delete(id),
      removeVolumeLoadObject: (id: string) => {
        volumes.get(id)?.destroy();
        volumes.delete(id);
      },
    },
    utilities: { VoxelManager: { createImageVoxelManager: vi.fn(() => ({})) } },
    Enums: {
      ViewportType: { ORTHOGRAPHIC: 'orthographic' },
      OrientationAxis: { AXIAL: 'axial', CORONAL: 'coronal', SAGITTAL: 'sagittal' },
      VOILUTFunctionType: { LINEAR_EXACT: 'LINEAR_EXACT' },
      // The camera event keeps its real name, so Cornerstone's own setCamera reaches the listeners under test.
      Events: { CAMERA_MODIFIED: 'CORNERSTONE_CAMERA_MODIFIED', IMAGE_RENDERED: 'rendered', VOI_MODIFIED: 'voi', WEBGL_CONTEXT_LOST: 'lost' },
      BlendModes: { COMPOSITE: 0, MAXIMUM_INTENSITY_BLEND: 1, MINIMUM_INTENSITY_BLEND: 2 },
    },
  };
  const tools = {
    addTool: vi.fn(),
    CrosshairsTool: { toolName: 'crosshairs' },
    WindowLevelTool: { toolName: 'window' },
    PanTool: { toolName: 'pan' },
    ZoomTool: { toolName: 'zoom' },
    segmentation,
    utilities: { segmentation: { triggerSegmentationRender: vi.fn() } },
    Enums: {
      MouseBindings: { Primary: 1, Secondary: 2, Auxiliary: 4, Wheel: 524288 },
      KeyboardBindings: { Ctrl: 17, Meta: 91 },
      Events: { CROSSHAIR_TOOL_CENTER_CHANGED: 'crosshair', SEGMENTATION_RENDERED: 'seg-rendered' },
      SegmentationRepresentations: { Labelmap: 'Labelmap' },
    },
    ToolGroupManager: {
      createToolGroup: (id: string) => {
        const crosshair = { setToolCenter: vi.fn(), computeToolCenter: vi.fn() };
        const group = {
          addTool: vi.fn(),
          addViewport: vi.fn(),
          setToolActive: vi.fn(),
          setToolEnabled: vi.fn(),
          setToolPassive: vi.fn(),
          setToolDisabled: vi.fn(),
          removeViewports: vi.fn(),
          getToolInstance: () => crosshair,
        };
        groups.set(id, group);
        return group;
      },
      destroyToolGroup: vi.fn((id: string) => groups.delete(id)),
    },
  };
  return {
    core,
    tools,
    images,
    volumes,
    engines,
    groups,
    actorDelay: (value?: Promise<void>) => {
      actorDelay = value;
    },
  };
});
vi.mock('../src/lib/cornerstone-runtime', () => ({
  cornerstoneLibraries: async () => ({ core: fake.core, tools: fake.tools }),
  destroyRenderingEngine: (engine?: { destroy(): void }) => engine?.destroy(),
}));
import { CornerstoneMPR, cornerstoneMPRCacheStats, cornerstoneOverlayMemoryBytes } from '../src/lib/cornerstone-mpr';

function hosts() {
  const element = () =>
    Object.assign(new EventTarget(), { dataset: {}, getBoundingClientRect: () => ({ width: 200, height: 150 }) }) as unknown as HTMLDivElement;
  return { axial: element(), coronal: element(), sagittal: element() };
}
function source(
  key = 'ct',
  values: Int16Array | Uint8Array | Float32Array = new Int16Array([1, 2, 3, 4, 5, 6, 7, 8]),
  originX = 0,
): GPUVolumeSource & { readSlab: ReturnType<typeof vi.fn> } {
  const descriptor: VolumeDescriptor = {
    schema_version: 1,
    key,
    kind: values instanceof Uint8Array ? 'mask' : 'ct',
    shape: [2, 2, 2],
    dtype: values instanceof Uint8Array ? 'uint8' : values instanceof Float32Array ? 'float32' : 'int16',
    affine_ras: [
      [-2, 0, 0, originX],
      [0, 3, 0, 0],
      [0, 0, 4, 0],
      [0, 0, 0, 1],
    ],
    slope: 1,
    intercept: 0,
    byte_length: values.byteLength,
    chunk_depth: 2,
    chunks: [{ index: 0, start_k: 0, depth: 2, byte_offset: 0, byte_length: values.byteLength, url: '/synthetic' }],
    quality: 'full',
    reference_image_id: 'same-source',
  };
  return { descriptor, readSlab: vi.fn(async (start: number, depth: number) => values.slice(start * 4, (start + depth) * 4).buffer) };
}
const owners: CornerstoneMPR[] = [];
async function create(input = source(), options = { maxBytes: 1024 * 1024 }) {
  const owner = await CornerstoneMPR.create(hosts(), input, {}, options);
  owners.push(owner);
  return owner;
}
beforeEach(() => {
  fake.actorDelay();
  fake.engines.length = 0;
  vi.clearAllMocks();
  vi.stubGlobal('requestAnimationFrame', (callback: () => void) => setTimeout(callback, 0));
  vi.stubGlobal('cancelAnimationFrame', (handle: ReturnType<typeof setTimeout>) => clearTimeout(handle));
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
    },
  );
});
afterEach(() => {
  for (const owner of owners.splice(0)) owner.dispose();
  vi.unstubAllGlobals();
  expect(cornerstoneMPRCacheStats()).toEqual({ owners: 0, images: 0, cpuBytes: 0 });
});

describe('shared native Cornerstone MPR ownership', () => {
  it('creates no hidden slice viewport and independently detaches and reattaches MPR around another visible view', async () => {
    const input = source();
    const owner = await CornerstoneMPR.createSource(input, { maxBytes: 1024 * 1024 });
    owners.push(owner);
    const engine = fake.engines[0],
      volume = [...fake.volumes.values()][0];
    expect(engine.getViewports()).toHaveLength(0);
    expect(owner.stats()).toMatchObject({ mprAttached: false, mprViewports: 0, volumeCopies: 1 });
    engine.viewports.set('visible-3d', { id: 'visible-3d' });
    const original = await owner.attachMPR(hosts());
    expect(engine.getViewports()).toHaveLength(4);
    original.release();
    expect(engine.getViewports()).toEqual([{ id: 'visible-3d' }]);
    expect(fake.groups.size).toBe(0);
    expect(fake.volumes.size).toBe(1);
    expect(volume.vtkOpenGLTexture.delete).not.toHaveBeenCalled();
    const current = await owner.attachMPR(hosts());
    original.release();
    expect(owner.stats()).toMatchObject({ mprAttached: true, mprViewports: 3, viewports: 4 });
    expect(input.readSlab).toHaveBeenCalledOnce();
    current.release();
    expect(engine.getViewports()).toHaveLength(1);
  });

  it('closes a shared source whose engine lost its context so the next viewer gets a fresh engine', async () => {
    const owner = await CornerstoneMPR.createSource(source(), { maxBytes: 1024 * 1024 });
    const other = await CornerstoneMPR.createSource(source(), { maxBytes: 1024 * 1024 });
    const lost = (id: string) => fake.core.eventTarget.dispatchEvent(Object.assign(new Event('lost'), { detail: { renderingEngineId: id } }));
    lost('unrelated-engine');
    lost(owner.id);
    expect(owner.isDisposed).toBe(false); // Borrowers handle the event first.
    await Promise.resolve();
    expect(owner.isDisposed).toBe(true);
    expect(other.isDisposed).toBe(false);
    other.dispose();
  });

  it('does not detach replacement MPR when an older attachment finishes after cancellation', async () => {
    const owner = await CornerstoneMPR.createSource(source(), { maxBytes: 1024 * 1024 });
    owners.push(owner);
    let unblock!: () => void;
    fake.actorDelay(
      new Promise<void>(resolve => {
        unblock = resolve;
      }),
    );
    const cancel = new AbortController();
    const old = owner.attachMPR(hosts(), {}, cancel.signal);
    const rejected = expect(old).rejects.toMatchObject({ name: 'AbortError' });
    await vi.waitFor(() => expect(fake.engines[0].getViewports()).toHaveLength(3));
    const oldIds = fake.engines[0].getViewports().map((viewport: any) => viewport.id);
    cancel.abort();
    fake.actorDelay();
    const current = await owner.attachMPR(hosts());
    const currentIds = fake.engines[0].getViewports().map((viewport: any) => viewport.id);
    expect(currentIds.every((id: string) => !oldIds.includes(id))).toBe(true);
    unblock();
    await rejected;
    expect(owner.stats()).toMatchObject({ mprAttached: true, mprViewports: 3, disposed: false });
    expect(fake.engines[0].getViewports().map((viewport: any) => viewport.id)).toEqual(currentIds);
    expect(fake.volumes.size).toBe(1);
    current.release();
  });

  it("does not report the tool's own starting centre as a move the reader made", async () => {
    const owner = await CornerstoneMPR.createSource(source(), { maxBytes: 1024 * 1024 });
    owners.push(owner);
    // Like Cornerstone, turning the crosshair on or off recomputes its centre and announces it.
    const announce = () =>
      fake.core.eventTarget.dispatchEvent(Object.assign(new Event('crosshair'), { detail: { toolGroupId: groupId, toolCenter: [0, 0, 0] } }));
    let groupId = '';
    const create = fake.tools.ToolGroupManager.createToolGroup;
    const spy = vi.spyOn(fake.tools.ToolGroupManager, 'createToolGroup').mockImplementation((id: string) => {
      groupId = id;
      const group = create(id);
      group.setToolPassive.mockImplementation(announce);
      group.setToolEnabled.mockImplementation(announce);
      return group;
    });
    const point = vi.fn();
    await owner.attachMPR(hosts(), { point });
    owner.setCrosshairs(false);
    owner.setCrosshairs(true);
    expect(point).not.toHaveBeenCalled();
    // A drag of the crosshair still is one.
    announce();
    expect(point).toHaveBeenCalledOnce();
    spy.mockRestore();
  });

  it('restores source-native edit orientation when the review panel reattaches', async () => {
    const owner = await create();
    owner.setNativeReview(true);
    const engine = fake.engines[0];
    const orientations = ['axial', 'coronal', 'sagittal'].map(plane => structuredClone(engine.getViewport(owner.viewportId(plane as any)).orientation));
    owner.detachMPR();
    const attachment = await owner.attachMPR(hosts());
    owner.setNativeReview(true);
    expect(['axial', 'coronal', 'sagittal'].map(plane => engine.getViewport(owner.viewportId(plane as any)).orientation)).toEqual(orientations);
    attachment.release();
  });

  it('keeps the zoom and centre of each slice when review locks the planes and when it releases them', async () => {
    const owner = await create(),
      viewport = fake.engines[0].getViewport(owner.viewportId('axial'));
    // Like Cornerstone, a new orientation refits the slice and discards the reader's zoom and pan.
    viewport.setOrientation.mockImplementation(function (this: any, orientation: any) {
      this.orientation = orientation;
      this.camera = { ...this.camera, focalPoint: [0, 0, 0], position: [0, 0, 100], parallelScale: 80 };
    });
    viewport.camera = { ...viewport.camera, focalPoint: [12, -7, 2], position: [12, -7, 102], parallelScale: 25 };
    owner.setNativeReview(true);
    expect(viewport.camera.parallelScale).toBe(25);
    expect(viewport.camera.focalPoint.slice(0, 2)).toEqual([12, -7]);
    viewport.camera = { ...viewport.camera, parallelScale: 40 };
    owner.setNativeReview(false);
    expect(viewport.camera.parallelScale).toBe(40);
    expect(viewport.camera.focalPoint.slice(0, 2)).toEqual([12, -7]);
  });

  it('centres every pane on a clicked point within its own plane, keeping zoom and slice depth', async () => {
    const owner = await create(),
      engine = fake.engines[0];
    const cameras = {
      axial: { viewPlaneNormal: [0, 0, 1], focalPoint: [4, 4, 5], position: [4, 4, 105], parallelScale: 25 },
      coronal: { viewPlaneNormal: [0, -1, 0], focalPoint: [4, 3, 4], position: [4, -97, 4], parallelScale: 12 },
    };
    for (const [plane, camera] of Object.entries(cameras)) engine.getViewport(owner.viewportId(plane as any)).camera = camera;
    owner.centreOn([10, 20, 30]); // RAS, so LPS [-10, -20, 30]
    expect(engine.getViewport(owner.viewportId('axial')).camera).toMatchObject({ focalPoint: [-10, -20, 5], position: [-10, -20, 105], parallelScale: 25 });
    expect(engine.getViewport(owner.viewportId('coronal')).camera).toMatchObject({ focalPoint: [-10, 3, 30], position: [-10, -97, 30], parallelScale: 12 });
  });

  it("keeps each reader's zoom against the fit when the panes change shape", async () => {
    let resized = () => {};
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(callback: () => void) {
          resized = callback;
        }
        observe() {}
        disconnect() {}
      },
    );
    const owner = await create(),
      engine = fake.engines[0],
      [axial, coronal] = (['axial', 'coronal'] as const).map(plane => engine.getViewport(owner.viewportId(plane)));
    coronal.camera.parallelScale = 40;
    // Like Cornerstone, a resize refits each pane, then puts back its old camera and so its height in mm.
    engine.resize.mockImplementation(() => {
      for (const viewport of engine.viewports.values()) viewport.fit = 120;
    });
    resized();
    expect(axial.camera.parallelScale).toBe(120);
    expect(coronal.camera.parallelScale).toBe(60);
  });

  it('uploads one reflected native volume once for all three viewports and releases every owned image', async () => {
    const input = source(),
      owner = await create(input);
    expect(fake.engines[0].viewports.size).toBe(3);
    expect(fake.volumes.size).toBe(1);
    expect(owner.geometry.bounds_ras).toEqual([
      [-3, -1.5, -2],
      [1, 4.5, 6],
    ]);
    const volume = [...fake.volumes.values()][0];
    expect(volume.direction.map((value: number) => value || 0)).toEqual([1, 0, 0, 0, -1, 0, 0, 0, 1]);
    expect([...fake.images.values()].map(image => [...image.getPixelData()])).toEqual([
      [1, 2, 3, 4],
      [5, 6, 7, 8],
    ]);
    for (const viewport of fake.engines[0].getViewports())
      expect(viewport.setVolumes).toHaveBeenCalledWith([{ volumeId: volume.volumeId, actorUID: volume.volumeId }], false, true);
    owner.setWindow(1200, -200);
    owner.setSlab('mip', 20);
    expect(input.readSlab).toHaveBeenCalledTimes(1);
    owner.dispose();
    expect(fake.images.size).toBe(0);
    expect(fake.volumes.size).toBe(0);
    expect(volume.vtkOpenGLTexture.delete).toHaveBeenCalledOnce();
    expect(fake.engines[0].destroyed).toBe(true);
  });

  it('preserves fractional MR signal and inversion without imposing CT presentation', async () => {
    const input = source('mr', new Float32Array([0, 0.125, 0.375, 0.5, 0.625, 0.75, 0.875, 1]));
    input.descriptor.modality = 'MR';
    input.descriptor.scalar = { units: 'signal' };
    input.descriptor.presentation = {
      units: 'signal',
      background_value: 0,
      default_window: 0.25,
      default_level: 0.125,
      photometric_interpretation: 'MONOCHROME1',
      preset_group: 'MR',
      preview_quantization_step: 0,
    };
    const owner = await create(input),
      volume = [...fake.volumes.values()][0];
    expect(volume.metadata.Modality).toBe('MR');
    expect(volume.metadata.PhotometricInterpretation).toBe('MONOCHROME1');
    expect([...fake.images.values()].flatMap(image => [...image.getPixelData()])).toEqual([0, 0.125, 0.375, 0.5, 0.625, 0.75, 0.875, 1]);
    expect([...fake.images.values()].every(image => image.invert && image.preScale.scalingParameters.modality === 'MR')).toBe(true);
    owner.setWindow(0.25, 0.125);
    for (const viewport of fake.engines[0].getViewports())
      expect(viewport.setProperties).toHaveBeenLastCalledWith(
        { voiRange: { lower: 0, upper: 0.25 }, VOILUTFunction: 'LINEAR_EXACT', invert: true },
        volume.volumeId,
        true,
      );
  });

  it('does not reset rotated patient cameras when controls configure the same mode, but Reset restores them', async () => {
    const owner = await create(),
      viewport = fake.engines[0].getViewports()[0];
    viewport.orientation = 'rotated';
    viewport.setOrientation.mockClear();
    owner.setNativeReview(false);
    owner.setSlab('minip', 12);
    owner.setCrosshairs(true);
    expect(viewport.orientation).toBe('rotated');
    expect(viewport.setOrientation).not.toHaveBeenCalled();
    owner.reset('axial');
    expect(viewport.orientation).toBe('axial');
    owner.setNativeReview(true);
    const native = viewport.orientation;
    viewport.setOrientation.mockClear();
    owner.setNativeReview(true);
    expect(viewport.orientation).toBe(native);
    expect(viewport.setOrientation).not.toHaveBeenCalled();
    owner.setSlab('mip', 12);
    expect(owner.stats().slabMode).toBe('mpr');
  });

  it('keeps independent overlapping current, added and removed labels, reuses them for palette edits, and never mutates worker masks', async () => {
    const owner = await create(),
      currentBytes = new Uint8Array([1, 1, 0, 0, 0, 0, 0, 0]),
      parentBytes = new Uint8Array([1, 0, 1, 0, 0, 0, 0, 0]);
    const current = source('current', currentBytes),
      parent = source('parent', parentBytes),
      other = source('other', new Uint8Array([1, 1, 0, 0, 0, 0, 0, 0]));
    const sources = {
      overlays: [
        { id: 'target', current, parent },
        { id: 'peer', current: other, parent: null },
      ],
    };
    const palette = [
      { id: 'target', color: '#fa1020' },
      { id: 'peer', color: '#2030fa' },
    ];
    expect(await owner.setOverlays(sources, palette, true, 0.4)).toBe(true);
    const masks = [...fake.volumes.values()].filter(volume => volume.volumeId !== owner.stats().volumeId);
    expect(masks).toHaveLength(3);
    expect([...fake.images.get(masks[0].imageIds[0]).getPixelData()]).toEqual([1, 2, 0, 0]);
    expect([...fake.images.get(masks[1].imageIds[0]).getPixelData()]).toEqual([0, 0, 1, 0]);
    expect([...fake.images.get(masks[2].imageIds[0]).getPixelData()]).toEqual([1, 1, 0, 0]);
    expect([...currentBytes]).toEqual([1, 1, 0, 0, 0, 0, 0, 0]);
    expect([...parentBytes]).toEqual([1, 0, 1, 0, 0, 0, 0, 0]);
    expect(owner.overlayUpdateMemoryBytes(sources, true)).toBe(0);
    owner.setOverlayPresentation([{ id: 'target', color: '#123456' }], 0.2, { fill: false, outline: true });
    expect(await owner.setOverlays(sources, palette, true, 0.4)).toBe(true);
    expect(current.readSlab).toHaveBeenCalledTimes(1);
    expect(parent.readSlab).toHaveBeenCalledTimes(1);
    expect(other.readSlab).toHaveBeenCalledTimes(1);
    expect(fake.tools.segmentation.config.color.setSegmentIndexColor).toHaveBeenCalledWith(expect.any(String), expect.any(String), 1, [18, 52, 86, 255]);
    expect(fake.tools.segmentation.state.addColorLUT).toHaveBeenCalledTimes(3);
    owner.dispose();
    expect(fake.tools.segmentation.state.removeColorLUT).toHaveBeenCalledTimes(3);
  });

  it('counts duplicated mask instances conservatively and releases staged data when initialization is cancelled', async () => {
    const mask = source('same', new Uint8Array(8));
    expect(
      cornerstoneOverlayMemoryBytes({
        overlays: [
          { id: 'a', current: mask, parent: mask },
          { id: 'b', current: mask, parent: null },
        ],
      }),
    ).toBe(96);
    let unblock!: () => void;
    fake.actorDelay(
      new Promise(resolve => {
        unblock = resolve;
      }),
    );
    const controller = new AbortController();
    const pending = CornerstoneMPR.create(hosts(), source(), {}, { maxBytes: 1024, signal: controller.signal });
    await vi.waitFor(() => expect(fake.volumes.size).toBe(1));
    controller.abort();
    unblock();
    await expect(pending).rejects.toMatchObject({ name: 'AbortError' });
    expect(fake.images.size).toBe(0);
    expect(fake.volumes.size).toBe(0);
    expect(fake.engines[0].destroyed).toBe(true);
  });

  it('releases an in-flight overlay when its owner is disposed without publishing a stale mask', async () => {
    const owner = await create(),
      mask = source('late-mask', new Uint8Array(8));
    let finish!: (value: ArrayBuffer) => void;
    mask.readSlab.mockImplementationOnce(
      () =>
        new Promise<ArrayBuffer>(resolve => {
          finish = resolve;
        }),
    );
    const pending = owner.setOverlays({ overlays: [{ id: 'target', current: mask, parent: null }] }, [{ id: 'target', color: '#abc' }]);
    await vi.waitFor(() => expect(mask.readSlab).toHaveBeenCalledOnce());
    owner.dispose();
    finish(new ArrayBuffer(8));
    expect(await pending).toBe(false);
    expect(fake.images.size).toBe(0);
    expect(fake.volumes.size).toBe(0);
    expect(fake.tools.segmentation.addSegmentations).not.toHaveBeenCalled();
  });

  it('rejects foreign mask grids before reading and rolls back without dropping the previous overlay or CT', async () => {
    const input = source(),
      owner = await create(input),
      original = source('original', new Uint8Array([1, 0, 0, 0, 0, 0, 0, 0]));
    await owner.setOverlays({ overlays: [{ id: 'target', current: original, parent: null }] }, [{ id: 'target', color: '#aaa' }]);
    const priorVolumes = [...fake.volumes.keys()];
    const outside = source('outside-grid', new Uint8Array(8), 2);
    await expect(owner.setOverlays({ overlays: [{ id: 'target', current: outside, parent: null }] }, [{ id: 'target', color: '#abc' }])).rejects.toThrow(
      'inside the source grid',
    );
    expect(outside.readSlab).not.toHaveBeenCalled();
    const next = source('next', new Uint8Array(8)),
      misaligned = source('misaligned', new Uint8Array(8), 0.5);
    await expect(
      owner.setOverlays({ overlays: [{ id: 'target', current: next, parent: misaligned }] }, [{ id: 'target', color: '#aaa' }], true),
    ).rejects.toThrow('native voxel centres');
    expect(misaligned.readSlab).not.toHaveBeenCalled();
    expect([...fake.volumes.keys()]).toEqual(priorVolumes);
    expect(owner.stats().overlayIds).toEqual(['target']);
    expect(input.readSlab).toHaveBeenCalledTimes(1);
  });
});

describe('slices of a turned camera', () => {
  type Vector = [number, number, number];
  const coronal = { focalPoint: [4, 3, 4] as Vector, position: [4, -97, 4] as Vector, viewUp: [0, 0, 1] as Vector };
  /**
   * A pane on Cornerstone's own setCamera, with a real camera and real clipping planes. A fake would
   * only restate how we think Cornerstone moves the planes that cut a slice out of each volume.
   */
  function realPane(owner: CornerstoneMPR) {
    const pane = fake.engines[0].getViewport(owner.viewportId('coronal')),
      // Cornerstone's camera is vtk.js's plus an aspect ratio, and it does not export that class.
      camera = { ...vtkCamera.newInstance({ parallelProjection: true }), getAspectRatio: () => undefined };
    const volumes = [{ slabThickness: 12 }, {}].map((entry, index) => {
      const planes = [vtkPlane.newInstance(), vtkPlane.newInstance()];
      return {
        ...entry,
        uid: `volume-${index}`,
        planes,
        actor: { isA: (type: string) => type === 'vtkVolume', getMapper: () => ({ getClippingPlanes: () => planes }) },
      };
    });
    delete pane.getCamera;
    delete pane.setCamera;
    Object.setPrototypeOf(pane, VolumeViewport.prototype);
    Object.assign(pane, {
      _actors: new Map(volumes.map(entry => [entry.uid, entry])),
      getRenderer: () => ({ getActiveCamera: () => camera }),
      getRotation: () => 0,
    });
    pane.setCamera(coronal);
    return { pane, volumes };
  }
  /** Turn a point about the patient's long axis through `centre`, as the axial pane's handle does. */
  function turn([x, y, z]: Vector, [cx, cy]: Vector, degrees: number): Vector {
    const angle = (degrees * Math.PI) / 180,
      [dx, dy] = [x - cx, y - cy];
    return [cx + dx * Math.cos(angle) - dy * Math.sin(angle), cy + dx * Math.sin(angle) + dy * Math.cos(angle), z];
  }
  function expectSlicesFollow({ pane, volumes }: ReturnType<typeof realPane>) {
    const { viewPlaneNormal, focalPoint } = pane.getCamera() as { viewPlaneNormal: Vector; focalPoint: Vector };
    for (const { slabThickness = CONSTANTS.RENDERING_DEFAULTS.MINIMUM_SLAB_THICKNESS, planes } of volumes as Array<{
      slabThickness?: number;
      planes: vtkPlane[];
    }>)
      [1, -1].forEach((side, index) => {
        planes[index].getNormal().forEach((value, axis) => expect(value).toBeCloseTo(side * viewPlaneNormal[axis], 9));
        planes[index].getOrigin().forEach((value, axis) => expect(value).toBeCloseTo(focalPoint[axis] - side * slabThickness * viewPlaneNormal[axis], 9));
      });
  }

  it.each<[string, Vector]>([
    ['a crosshair away from its middle', [14, 9, 4]],
    ['its own middle, where a click centred it', coronal.focalPoint],
  ])('cuts the CT and every mask where the pane looks, at every step of a turn about %s', async (_, centre) => {
    const owner = await create(),
      real = realPane(owner);
    fake.engines[0].render.mockClear();
    real.pane.render.mockClear();
    for (const step of [8, 8, 8]) {
      const { focalPoint, position, viewUp } = real.pane.getCamera();
      real.pane.setCamera({ focalPoint: turn(focalPoint, centre, step), position: turn(position, centre, step), viewUp });
      expectSlicesFollow(real);
    }
    expect(real.pane.getCamera().viewPlaneNormal[0]).toBeCloseTo(Math.sin((24 * Math.PI) / 180), 9);
    // Crosshairs already draws the panes it turns, so this must not ask for another frame.
    expect(real.pane.render).not.toHaveBeenCalled();
    expect(fake.engines[0].render).not.toHaveBeenCalled();
  });

  it('cuts them where the pane looks when a turned camera is put back, as a resize does', async () => {
    const owner = await create(),
      real = realPane(owner);
    real.pane.setCamera({ focalPoint: coronal.focalPoint, position: turn(coronal.position, coronal.focalPoint, 24), viewUp: coronal.viewUp });
    const turned = real.pane.getCamera();
    real.pane.setCamera(coronal);
    real.pane.setCamera(turned);
    expect(real.pane.getCamera().viewPlaneNormal).toEqual(turned.viewPlaneNormal);
    expectSlicesFollow(real);
  });
});
