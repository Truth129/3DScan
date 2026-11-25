<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, shallowRef, useId } from 'vue';
import { X } from '@lucide/vue';
import { api, printExportFileUrl } from '../lib/api';
import { displayStructures, type StructureColorOverrides } from '../lib/display-appearance';
import { defaultOverlapOrder, moveOverlapRank, nonemptySavedStructures } from '../lib/dicom-seg';
import { colorCss, prettyName } from '../lib/geometry';
import {
  MAX_FILAMENTS,
  clampFilaments,
  defaultFilaments,
  fileExtension,
  matchesPrintExport,
  pendingPrintExport,
  preparedKey,
  printExportRequest,
  printExportSummary,
  printRequestKey,
  readFilamentCount,
  saveFilamentCount,
  type PrintExportAvailability,
  type PrintExportJob,
  type PrintFormat,
  type PrintSmoothing,
} from '../lib/print-export';
import { sessionFailure, startDownload } from '../lib/session';
import { visibleVolumeMaskIds } from '../lib/volume-mask';
import type { Revision, ReviewStatus, StructureDisplay } from '../types';

// A narrow top bar hides the button and opens the dialog from a menu, so the dialog stays mounted.
const props = defineProps<{
  caseId: string;
  revision: Revision;
  display: StructureDisplay;
  disabledReason: string;
  colorOverrides?: StructureColorOverrides;
  hideTrigger?: boolean;
}>();
const dialog = ref<HTMLDialogElement>(),
  rankingList = ref<HTMLOListElement>(),
  opened = ref(false),
  selected = ref<string[]>([]),
  overlapOrder = ref<string[]>([]),
  format = ref<PrintFormat>('3mf'),
  smoothing = ref<PrintSmoothing>('light'),
  resolveOverlaps = ref(true),
  filamentCount = ref(readFilamentCount()),
  /** Filaments picked by hand. A pick above the current count falls back to the colour's default. */
  filamentPicks = ref<Record<string, number>>({}),
  formatName = useId(),
  smoothingName = useId();
const availability = shallowRef<PrintExportAvailability>(),
  /** The export this dialog follows: an unfinished one, the one it started, or the newest. */
  job = shallowRef<PrintExportJob>(),
  /** This revision's exports as last listed, newest first. */
  exports = shallowRef<PrintExportJob[]>([]),
  checking = ref(false),
  submitting = ref(false),
  error = ref(''),
  statusError = ref('');

const structures = computed(() => displayStructures(nonemptySavedStructures(props.revision.structures), props.colorOverrides ?? {}));
const visibleIds = computed(() => visibleVolumeMaskIds(structures.value, props.display));
const disabled = computed(() => props.disabledReason || (!structures.value.length ? 'This saved revision has no nonempty segments to print.' : ''));
const ranked = computed(() => overlapOrder.value.filter(id => selected.value.includes(id)));
const structure = (id: string) => structures.value.find(item => item.id === id);
const structureName = (id: string) => prettyName(structure(id)?.name ?? id);
const swatch = (id: string) => {
  const color = structure(id)?.color;
  return color === undefined ? undefined : colorCss(color);
};
const defaults = computed(() =>
  defaultFilaments(
    ranked.value.map(id => ({ id, color: structure(id)?.color })),
    filamentCount.value,
  ),
);
const filaments = computed(() =>
  Object.fromEntries(
    ranked.value.map(id => {
      const pick = filamentPicks.value[id];
      return [id, pick !== undefined && pick <= filamentCount.value ? pick : (defaults.value[id] ?? 1)];
    }),
  ),
);
const body = computed(() =>
  printExportRequest({
    format: format.value,
    smoothing: smoothing.value,
    resolveOverlaps: resolveOverlaps.value,
    ranked: ranked.value,
    filaments: filaments.value,
  }),
);
const bodyKey = computed(() => printRequestKey(body.value));
const pending = computed(() => pendingPrintExport(job.value));
const locked = computed(() => checking.value || submitting.value || pending.value);
const formLocked = computed(() => locked.value || !!disabled.value || !availability.value?.available);
const blocked = computed(() => formLocked.value || !!statusError.value || !selected.value.length);
/** A finished file these exact settings made, from this dialog or before a reload, so Download never saves another. */
const prepared = computed(() => (pending.value ? undefined : [job.value, ...exports.value].find(value => preparedKey(value) === bodyKey.value)));
const ready = computed(() => !!prepared.value);
/** The export the status describes: the file Download saves, or else the one followed. */
const shown = computed(() => prepared.value ?? job.value);
const extension = computed(() => fileExtension(format.value));
const summary = computed(() => (shown.value ? printExportSummary(shown.value) : ''));
const skipped = computed(() => (shown.value?.status === 'completed' ? (shown.value.result?.skipped ?? []) : []));
const showList = computed(() => (format.value === '3mf' && ranked.value.length > 0) || (resolveOverlaps.value && ranked.value.length > 1));
const reviewLabels: Record<ReviewStatus, string> = { unreviewed: 'Unreviewed', reviewed: 'Reviewed', corrected: 'Corrected' };
const formatHelp: Record<PrintFormat, string> = {
  '3mf': 'One object with a part per segment, each on its filament. In Bambu Studio each part opens on its filament, in place.',
  stl_zip:
    'One STL per segment, all in the same coordinates. In Bambu Studio, select all the files and answer Yes to loading them as one object with multiple parts.',
  stl: 'Every selected segment in one STL, for a single-colour print.',
};
const smoothingHelp: Record<PrintSmoothing, string> = {
  none: 'Keeps the voxel steps of the masks.',
  light: 'Softens the voxel steps. A segment one voxel across, such as a small vessel, keeps half its width.',
  strong: 'Smooths more. Segments a few voxels across print thinner, and one a voxel across can vanish.',
};
let previousFocus: HTMLElement | undefined,
  disposed = false,
  timer: ReturnType<typeof setTimeout> | undefined,
  controller: AbortController | undefined;
const message = (reason: unknown) => (reason instanceof Error ? reason.message : 'The export request could not finish.');

async function open() {
  if (disabled.value) return;
  previousFocus = document.activeElement instanceof HTMLElement ? document.activeElement : undefined;
  if (!opened.value) {
    selected.value = structures.value.map(item => item.id);
    overlapOrder.value = defaultOverlapOrder(structures.value);
  }
  opened.value = true;
  dialog.value?.showModal();
  await nextTick();
  dialog.value?.querySelector<HTMLButtonElement>('[aria-label="Close 3D print export"]')?.focus();
  await load();
}
function close() {
  dialog.value?.close();
  if (previousFocus?.isConnected) previousFocus.focus({ preventScroll: true });
}
function stop() {
  clearTimeout(timer);
  controller?.abort();
  controller = undefined;
}
function begin() {
  stop();
  const request = new AbortController();
  controller = request;
  return { signal: request.signal, current: () => !disposed && !request.signal.aborted };
}
function schedule() {
  if (!disposed && pending.value) timer = setTimeout(() => void poll(), 1400);
}
/** This revision's exports, newest first. An unfinished one is the one to follow. */
async function load() {
  if (submitting.value || disposed) return;
  const attempt = begin();
  checking.value = true;
  statusError.value = '';
  try {
    const result = await api.printExportAvailability(props.caseId, props.revision.id, attempt.signal);
    if (!attempt.current()) return;
    availability.value = result;
    const listed = (result.exports ?? [])
      .filter(value => matchesPrintExport(value, props.caseId, props.revision.id))
      .sort((a, b) => b.created_at.localeCompare(a.created_at));
    exports.value = listed;
    job.value = listed.find(pendingPrintExport) ?? listed.find(value => value.id === job.value?.id) ?? listed[0] ?? job.value;
    error.value = '';
  } catch (reason) {
    if (attempt.current()) statusError.value = message(reason);
  } finally {
    if (attempt.current()) {
      checking.value = false;
      schedule();
    }
  }
}
async function poll() {
  const id = job.value?.id;
  if (!id || disposed) return;
  const attempt = begin();
  try {
    const value = (await api.job(id, attempt.signal)) as PrintExportJob;
    if (!attempt.current()) return;
    if (value.id !== id || !matchesPrintExport(value, props.caseId, props.revision.id))
      throw new Error('The export status returned a different job. Check again.');
    job.value = value;
    schedule();
  } catch (reason) {
    if (attempt.current()) statusError.value = `${message(reason)} Check again to follow the same export.`;
  }
}
async function prepare() {
  if (blocked.value || disposed) return;
  const request = body.value,
    attempt = begin();
  submitting.value = true;
  error.value = '';
  try {
    const value = await api.exportPrint(props.caseId, props.revision.id, request, attempt.signal);
    if (!attempt.current()) return;
    job.value = value;
    schedule();
  } catch (reason) {
    if (attempt.current()) error.value = `${message(reason)} Check again before preparing another file.`;
  } finally {
    if (attempt.current()) submitting.value = false;
  }
}
/** Preparing can outlast the dialog, so saving is a second click rather than a surprise download. */
function saveFile() {
  if (!prepared.value) return void prepare();
  startDownload(printExportFileUrl(props.caseId, props.revision.id, prepared.value.id)).catch(reason => {
    error.value = sessionFailure(reason);
  });
}
function setFilamentCount(event: Event) {
  const input = event.target as HTMLInputElement;
  // A blank field, or text a number field cannot hold, keeps the count rather than reading as 0.
  if (input.value.trim()) {
    filamentCount.value = clampFilaments(Number(input.value));
    saveFilamentCount(filamentCount.value);
  }
  input.value = String(filamentCount.value);
}
function pickFilament(id: string, event: Event) {
  filamentPicks.value = { ...filamentPicks.value, [id]: Number((event.target as HTMLSelectElement).value) };
}
async function moveRank(id: string, offset: -1 | 1) {
  overlapOrder.value = moveOverlapRank(overlapOrder.value, selected.value, id, offset);
  await nextTick();
  // A keyed reorder can drop focus, and reaching an end disables the pressed button.
  const buttons = rankingList.value?.children[ranked.value.indexOf(id)]?.querySelectorAll<HTMLButtonElement>('.rank-move'),
    pressed = buttons?.[offset < 0 ? 0 : 1];
  (pressed?.disabled ? buttons?.[offset < 0 ? 1 : 0] : pressed)?.focus();
}
onBeforeUnmount(() => {
  disposed = true;
  stop();
  dialog.value?.close();
});
const label = computed(() => (pending.value ? 'Preparing print file…' : '3D print…'));
defineExpose({ open, disabled, label });
</script>

<template>
  <button
    v-show="!hideTrigger"
    class="button secondary compact print-export-action"
    type="button"
    :disabled="!!disabled"
    :title="disabled || 'Save segments as files for a 3D printer.'"
    @click="open"
  >
    {{ label }}
  </button>
  <dialog
    ref="dialog"
    class="print-export-dialog"
    aria-labelledby="print-export-title"
    aria-describedby="print-export-description"
    @cancel.prevent="close"
    @click="$event.target === dialog && close()"
  >
    <header>
      <span class="eyebrow">3D print</span
      ><button class="icon-button" type="button" aria-label="Close 3D print export" title="Close 3D print export" @click="close"><X /></button>
    </header>
    <h2 id="print-export-title">Print saved segments.</h2>
    <p id="print-export-description">Save the segments of this saved revision as meshes for a 3D printer, each in its place.</p>
    <p class="revision-scope">Revision {{ revision.id.slice(0, 8) }} · {{ reviewLabels[revision.review_status] }} · sizes in millimetres</p>

    <p v-if="checking" role="status">Checking export availability…</p>
    <p v-if="availability && !availability.available" class="export-error" role="status">
      {{ availability.reason || '3D print export is unavailable for this saved revision.' }}
    </p>
    <p v-if="disabled" class="export-error" role="status">{{ disabled }}</p>

    <fieldset class="choice-options" :disabled="formLocked">
      <legend>File</legend>
      <label><input v-model="format" type="radio" :name="formatName" value="3mf" /><span>Combined 3MF</span></label
      ><label><input v-model="format" type="radio" :name="formatName" value="stl_zip" /><span>STL per segment (ZIP)</span></label
      ><label><input v-model="format" type="radio" :name="formatName" value="stl" /><span>One combined STL</span></label>
      <p class="help">{{ formatHelp[format] }}</p>
    </fieldset>
    <fieldset class="choice-options" :disabled="formLocked">
      <legend>Smoothing</legend>
      <label><input v-model="smoothing" type="radio" :name="smoothingName" value="none" /><span>None</span></label
      ><label><input v-model="smoothing" type="radio" :name="smoothingName" value="light" /><span>Light</span></label
      ><label><input v-model="smoothing" type="radio" :name="smoothingName" value="strong" /><span>Strong</span></label>
      <p class="help">{{ smoothingHelp[smoothing] }}</p>
    </fieldset>

    <fieldset :disabled="formLocked">
      <legend>Segments · {{ selected.length }} of {{ structures.length }} selected</legend>
      <div class="selection-actions">
        <button type="button" class="text-button" @click="selected = structures.map(item => item.id)">Select all</button
        ><button
          type="button"
          class="text-button"
          :disabled="!visibleIds.length"
          :title="visibleIds.length ? 'Select only the segments switched on in the anatomy list' : 'No saved segment is switched on in the anatomy list.'"
          @click="selected = visibleIds"
        >
          Select visible</button
        ><button type="button" class="text-button" @click="selected = []">Select none</button>
      </div>
      <div class="segment-options">
        <label v-for="item in structures" :key="item.id"
          ><input v-model="selected" type="checkbox" :value="item.id" /><span class="swatch" :style="{ background: swatch(item.id) }"></span
          ><span>{{ prettyName(item.name) }}</span></label
        >
      </div>
      <p class="help">
        <template v-if="structures.length !== revision.structures.length">Empty masks are left out. </template>The anatomy list changes this selection only when
        you choose Select visible.
      </p>
      <label class="overlap-toggle"><input v-model="resolveOverlaps" type="checkbox" /><span>Resolve overlaps</span></label>
      <p class="help">
        {{
          resolveOverlaps
            ? 'Where segments overlap, the higher one keeps the overlap, so neighbouring parts share one boundary. Saved masks stay as they are.'
            : 'Each part keeps its whole mask, so overlapping parts print inside each other.'
        }}
      </p>
      <template v-if="format === '3mf'">
        <label class="filament-count"
          >Filaments<input type="number" min="1" :max="MAX_FILAMENTS" step="1" :value="filamentCount" @change="setFilamentCount"
        /></label>
        <p class="help">
          How many filaments the printer holds. Each colour has its own while there are enough; otherwise the most different colours take one each and the rest
          share the nearest.
        </p>
      </template>
      <template v-if="showList">
        <p class="list-caption">{{ resolveOverlaps && ranked.length > 1 ? 'Overlap ranking, highest first' : 'Filament per segment' }}</p>
        <ol ref="rankingList" class="part-list" :aria-label="resolveOverlaps && ranked.length > 1 ? 'Overlap ranking, highest first' : 'Filament per segment'">
          <li v-for="(id, index) in ranked" :key="id">
            <span v-if="resolveOverlaps && ranked.length > 1" class="part-rank">{{ index + 1 }}</span
            ><span class="swatch" :style="{ background: swatch(id) }"></span><span class="part-name">{{ structureName(id) }}</span
            ><select v-if="format === '3mf'" :value="filaments[id]" :aria-label="`Filament for ${structureName(id)}`" @change="pickFilament(id, $event)">
              <option v-for="number in filamentCount" :key="number" :value="number">Filament {{ number }}</option>
            </select>
            <template v-if="resolveOverlaps && ranked.length > 1"
              ><button
                type="button"
                class="icon-button rank-move"
                :disabled="index === 0"
                :aria-label="`Move ${structureName(id)} up`"
                @click="moveRank(id, -1)"
              >
                ↑</button
              ><button
                type="button"
                class="icon-button rank-move"
                :disabled="index === ranked.length - 1"
                :aria-label="`Move ${structureName(id)} down`"
                @click="moveRank(id, 1)"
              >
                ↓
              </button></template
            >
          </li>
        </ol>
      </template>
    </fieldset>

    <div v-if="shown" class="export-status" :class="{ 'export-error': shown.status === 'failed' }" role="status" aria-live="polite">
      <template v-if="pending"
        ><span class="spinner"></span>
        <div>
          <strong>{{ shown.status === 'queued' ? 'Export queued' : 'Preparing the print file' }}</strong>
          <p>{{ shown.stage }}</p>
        </div></template
      >
      <template v-else-if="shown.status === 'completed'">{{ summary || 'Export completed.' }}</template>
      <template v-else-if="shown.status === 'failed'">{{ shown.error || 'The export failed. Check again before retrying.' }}</template>
      <template v-else>{{ summary }}</template>
    </div>
    <p v-if="skipped.length" class="help">Left out, as nothing of them remained: {{ skipped.map(prettyName).join(', ') }}.</p>
    <p v-if="pending" class="help">You may close this panel. The file is prepared on the workstation.</p>
    <p v-else-if="shown?.status === 'completed' && !ready" class="help">Prepare a file to save one with these settings.</p>
    <p v-if="error" class="export-error" role="alert">{{ error }}</p>
    <p v-if="statusError" class="export-error" role="alert">{{ statusError }}</p>
    <button v-if="statusError || error" class="button secondary compact" type="button" :disabled="checking || submitting" @click="load">Check again</button>
    <footer>
      <button class="button secondary" type="button" @click="close">Close</button>
      <button class="button primary" type="button" :disabled="!ready && blocked" @click="saveFile">
        {{ submitting ? 'Queuing…' : `${ready ? 'Download' : 'Prepare'} ${extension}` }}
      </button>
    </footer>
  </dialog>
</template>

<style scoped>
.print-export-dialog {
  width: min(610px, calc(100vw - 32px));
  max-height: calc(100vh - 32px);
  overflow: auto;
  margin: auto;
  padding: 24px;
  border: 1px solid var(--line-strong);
  border-radius: 10px;
  background: var(--panel);
  color: var(--white);
  box-shadow: 0 22px 80px #0009;
}
.print-export-dialog::backdrop {
  background: #0c0f0dbb;
  backdrop-filter: blur(4px);
}
header,
footer,
.selection-actions,
.export-status {
  display: flex;
  align-items: center;
  gap: 12px;
}
header,
footer {
  justify-content: space-between;
}
h2 {
  margin: 15px 0 10px;
  font-size: 22px;
  letter-spacing: -0.5px;
}
p {
  font-size: 12px;
  color: var(--text-secondary);
  line-height: 1.65;
}
.revision-scope {
  font-size: 11px;
  color: var(--muted);
}
fieldset {
  min-width: 0;
  border: 0;
  padding: 0;
  margin: 18px 0 0;
}
legend {
  padding: 0 0 8px;
  font-size: 11px;
  color: var(--muted);
}
.choice-options {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 16px;
}
.choice-options label,
.overlap-toggle,
.filament-count {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
}
.choice-options .help {
  flex-basis: 100%;
  margin: 0;
}
.selection-actions {
  flex-wrap: wrap;
  margin-bottom: 10px;
}
.segment-options {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
  max-height: 210px;
  overflow: auto;
}
.segment-options label {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 8px;
  font-size: 12px;
  border: 1px solid var(--line);
  border-radius: 5px;
}
.segment-options input,
.swatch {
  flex-shrink: 0;
}
.swatch {
  width: 10px;
  height: 10px;
  border-radius: 2px;
  box-shadow: inset 0 0 0 1px #0006;
}
.overlap-toggle,
.filament-count {
  margin-top: 6px;
}
.filament-count input {
  width: 64px;
}
.list-caption {
  margin: 12px 0 6px;
  font-size: 11px;
  color: var(--muted);
}
.part-list {
  display: grid;
  gap: 6px;
  max-height: 210px;
  margin: 0;
  padding: 0;
  overflow: auto;
  list-style: none;
}
.part-list li {
  display: flex;
  align-items: center;
  gap: 6px;
  padding: 5px 8px;
  font-size: 12px;
  border: 1px solid var(--line);
  border-radius: 5px;
}
.part-rank {
  min-width: 2ch;
  color: var(--muted);
  text-align: right;
}
.part-name {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.export-status {
  margin: 16px 0;
  padding: 12px;
  border: 1px solid var(--line);
  border-radius: 6px;
  font-size: 12px;
  line-height: 1.6;
}
.export-status p {
  margin: 4px 0 0;
}
.export-error {
  color: #edbdaf;
}
.help {
  font-size: 11px;
}
footer {
  flex-wrap: wrap;
  border-top: 1px solid var(--line);
  padding-top: 17px;
  margin-top: 18px;
}
@media (max-width: 520px) {
  .segment-options {
    grid-template-columns: 1fr;
  }
}
</style>
