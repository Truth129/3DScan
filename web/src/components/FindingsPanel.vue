<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { api, ApiError } from '../lib/api';
import {
  capitalised,
  FINDINGS_NOTICE,
  findingAlias,
  findingPreview,
  findingsApi,
  FIRST_FINDINGS,
  scoreText,
  type Finding,
  type FindingsRun,
  type OrganFindings,
} from '../lib/findings';
import { isActive, volumeText, type LesionPreview } from '../lib/lesions';
import type { InteractiveReview, Revision } from '../types';

/** `shown` is the finding the views show now, by its preview revision, so the list follows the page. */
const props = defineProps<{ caseId: string; revision: Revision; shown?: string }>();
const emit = defineEmits<{ show: [preview: LesionPreview | undefined]; draft: [review: InteractiveReview] }>();

const available = ref(false),
  reason = ref<string | null>(null),
  listed = ref<FindingsRun[]>([]),
  run = shallowRef<FindingsRun>(),
  loading = ref(false),
  starting = ref(false),
  lost = ref(false),
  opening = ref(0),
  /** Organs whose every finding is listed. */
  unfolded = ref<string[]>([]),
  error = ref('');

const running = computed(() => isActive(run.value));
const isShown = (row: Finding) => !!run.value && props.shown === findingAlias(run.value.id, row.rank);
const organs = computed(() =>
  (run.value?.result?.organs ?? []).map(organ => {
    const all = unfolded.value.includes(organ.id),
      first = organ.findings[0]?.no_mask_reason,
      foldable = organ.findings.filter((row, index) => index >= FIRST_FINDINGS && !isShown(row));
    return {
      ...organ,
      all,
      rows: organ.findings.filter(row => all || !foldable.includes(row)),
      /** How many rows folding hides. The one on the slices is never among them. */
      foldable: foldable.length,
      /** One reason for every finding, such as a place that is not certain, is said once. */
      unmarked: first && organ.findings.length > 1 && organ.findings.every(row => row.no_mask_reason === first) ? first : undefined,
    };
  }),
);
const count = (value: number) => `${value} finding${value === 1 ? '' : 's'}`;
const failure = (caught: unknown, fallback: string) => (caught instanceof Error ? caught.message : fallback);

let controller: AbortController | undefined,
  timer: number | undefined,
  unmounted = false;
/** Moves when the image changes or another run is asked for, so a late reply cannot replace what came after it. */
let turn = 0;
/** Moves with every install, so only the newest one is polled. Opening another leaves it alone until that has arrived. */
let installs = 0;

function install(next: FindingsRun | undefined) {
  clearTimeout(timer);
  const from = ++installs;
  lost.value = false;
  if (next?.id !== run.value?.id) {
    unfolded.value = [];
    // A mask chosen while the other run was on its way goes with its own list.
    emit('show', undefined);
  }
  run.value = next;
  if (!next) return;
  listed.value = listed.value.map(item => (item.id === next.id ? { ...next, result: undefined } : item));
  if (isActive(next)) timer = window.setTimeout(() => void follow(next.id, from), 1000);
}
async function follow(id: string, from: number) {
  try {
    const next = await findingsApi.read(props.caseId, id);
    if (from === installs && !unmounted) install(next);
  } catch (caught) {
    if (from !== installs || unmounted) return;
    if (caught instanceof ApiError && caught.status === 404) {
      install(undefined);
      error.value = caught.message;
      return;
    }
    lost.value = true;
    timer = window.setTimeout(() => void follow(id, from), 3000);
  }
}
async function open(id: string) {
  const from = ++turn;
  error.value = '';
  try {
    const next = await findingsApi.read(props.caseId, id);
    if (from === turn && !unmounted) install(next);
  } catch (caught) {
    if (from !== turn || unmounted) return;
    const why = failure(caught, 'The findings could not be opened.');
    error.value = run.value ? `That run could not be opened. ${why}` : why;
  }
}
async function load() {
  controller?.abort();
  const reading = (controller = new AbortController()),
    from = ++turn;
  loading.value = true;
  error.value = '';
  try {
    const next = await findingsApi.overview(props.caseId, props.revision.id, reading.signal);
    if (controller !== reading || unmounted) return;
    available.value = next.available;
    reason.value = next.reason;
    listed.value = next.runs;
    // The newest run opens, so one left running is followed again after a reload.
    if (next.runs[0] && from === turn) await open(next.runs[0].id);
  } catch (caught) {
    if (controller === reading && !reading.signal.aborted) error.value = failure(caught, 'Earlier findings could not be loaded.');
  } finally {
    if (controller === reading) loading.value = false;
  }
}
// The findings belong to the scan, so saving a mask from them leaves the list where it is.
watch(
  [() => props.caseId, () => props.revision.reference_image_id],
  () => {
    install(undefined);
    available.value = false;
    reason.value = null;
    listed.value = [];
    void load();
  },
  { immediate: true },
);
onBeforeUnmount(() => {
  unmounted = true;
  controller?.abort();
  clearTimeout(timer);
  emit('show', undefined);
});

async function start() {
  if (!available.value || running.value || starting.value) return;
  const from = ++turn,
    reading = controller;
  starting.value = true;
  error.value = '';
  try {
    const job = await findingsApi.start(props.caseId, props.revision.id);
    if (controller !== reading || unmounted) return;
    const next: FindingsRun = {
      id: job.id,
      case_id: props.caseId,
      revision_id: props.revision.id,
      reference_image_id: props.revision.reference_image_id ?? '',
      state: job.status,
      stage: job.stage,
      error: job.error ?? null,
      created_at: job.created_at,
      summary: null,
      result: null,
    };
    listed.value = [next, ...listed.value];
    // Another run opened in the meantime stays. This one is in the list.
    if (from === turn) install(next);
  } catch (caught) {
    if (controller !== reading || unmounted) return;
    // Another window started one first. It is followed here as well.
    if (caught instanceof ApiError && caught.status === 409 && from === turn) await load();
    else error.value = failure(caught, 'The findings could not be scored.');
  } finally {
    starting.value = false;
  }
}
async function cancel() {
  if (!run.value) return;
  try {
    await api.cancel(run.value.id);
  } catch (caught) {
    error.value = failure(caught, 'The run could not be cancelled.');
  }
}
function fold(organ: OrganFindings) {
  unfolded.value = unfolded.value.includes(organ.id) ? unfolded.value.filter(id => id !== organ.id) : [...unfolded.value, organ.id];
}
function show(organ: OrganFindings, row: Finding) {
  if (run.value) emit('show', isShown(row) ? undefined : findingPreview(run.value, organ, row));
}
async function use(row: Finding) {
  const current = run.value;
  if (!current || opening.value) return;
  opening.value = row.rank;
  error.value = '';
  try {
    // Without nnInteractive the mask still opens, in the editor that needs no model.
    const assisted = await api.interactiveStatus().then(
      status => status.available,
      () => false,
    );
    const review = await findingsApi.draft(props.caseId, current.id, row.rank, props.revision.id, assisted ? 'nninteractive' : 'direct');
    if (!unmounted) emit('draft', review);
  } catch (caught) {
    if (!unmounted) error.value = failure(caught, 'The finding could not be opened for correction.');
  } finally {
    opening.value = 0;
  }
}
</script>

<template>
  <section class="findings-panel" aria-labelledby="findings-heading">
    <div class="findings-heading">
      <h3 id="findings-heading" class="eyebrow">Findings by organ</h3>
      <span class="pill findings-research">Research</span>
    </div>
    <p class="help">{{ FINDINGS_NOTICE }}</p>
    <p v-if="reason" class="findings-warning" role="status">{{ reason }}</p>
    <div class="findings-run">
      <button type="button" class="button primary compact" :disabled="!available || running || starting" @click="start">
        {{ starting ? 'Starting…' : run?.result ? 'Score again' : 'Score findings' }}
      </button>
      <button v-if="running" type="button" class="text-button" @click="cancel">Cancel</button>
    </div>

    <p v-if="error" class="findings-error" role="alert">{{ error }}</p>
    <p v-if="loading && !run" class="help" role="status">Looking for earlier findings…</p>

    <div v-if="run" class="findings-result" :data-run-state="run.state">
      <p v-if="running" class="help" role="status">{{ lost ? 'Connection lost. Trying again.' : run.stage || 'Queued' }}</p>
      <p v-else-if="run.state === 'cancelled'" class="help" role="status">This run was cancelled.</p>
      <p v-else-if="run.state === 'failed'" class="findings-error" role="alert">{{ run.error || 'This run failed.' }}</p>
      <template v-if="run.result">
        <p v-if="run.summary" class="help" role="status">
          {{ count(run.summary.findings) }}, numbered from the highest score in the scan. Select one to show its mask.
        </p>
        <section v-for="organ in organs" :key="organ.id" class="findings-organ" :aria-label="capitalised(organ.region)" :data-organ="organ.id">
          <div class="findings-organ-top">
            <h4>{{ capitalised(organ.region) }}</h4>
            <small v-if="organ.state === 'scored'"
              >{{ count(organ.findings.length) }}{{ organ.spacing_mm === null ? '' : ` · seen at ${organ.spacing_mm.toFixed(1)} mm` }}</small
            >
          </div>
          <p v-if="organ.state === 'not_scored'" class="findings-why">Not scored. {{ organ.reason }}</p>
          <p v-if="organ.unmarked" class="findings-why">No masks. {{ organ.unmarked }}</p>
          <ol v-if="organ.rows.length" class="findings-list" :aria-label="`${capitalised(organ.region)}, highest score first`">
            <li v-for="row in organ.rows" :key="row.rank" class="findings-row" :class="{ shown: isShown(row) }" :data-rank="row.rank">
              <component
                :is="row.no_mask_reason ? 'div' : 'button'"
                class="findings-show"
                v-bind="row.no_mask_reason ? {} : { type: 'button', 'aria-pressed': isShown(row), title: isShown(row) ? 'Hide this mask' : 'Show this mask' }"
                v-on="row.no_mask_reason ? {} : { click: () => show(organ, row) }"
              >
                <b>{{ row.rank }}</b>
                <span class="findings-name">{{ capitalised(row.disease) }}</span>
                <span class="findings-score">score {{ scoreText(row.score) }}</span>
                <small v-if="row.point_ras">{{ volumeText(row) }} · S {{ row.point_ras[2].toFixed(0) }} mm</small>
                <small v-else-if="!organ.unmarked">No mask. {{ row.no_mask_reason }}</small>
              </component>
              <button v-if="isShown(row)" type="button" class="button primary compact findings-use" :disabled="!!opening" @click="use(row)">
                {{ opening === row.rank ? 'Opening…' : 'Use this lesion' }}
              </button>
            </li>
          </ol>
          <button v-if="organ.foldable" type="button" class="text-button" :aria-expanded="organ.all" @click="fold(organ)">
            {{ organ.all ? 'Show fewer' : `Show ${organ.foldable} more` }}
          </button>
        </section>
      </template>
    </div>

    <details v-if="listed.length > (run ? 1 : 0)" class="findings-earlier">
      <summary>Runs of this scan · {{ listed.length }}</summary>
      <ul>
        <li v-for="item in listed" :key="item.id">
          <button type="button" class="text-button" :aria-current="item.id === run?.id ? 'true' : undefined" @click="open(item.id)">
            {{ new Date(item.created_at).toLocaleString() }} · {{ item.summary ? count(item.summary.findings) : item.state }}
          </button>
        </li>
      </ul>
    </details>
  </section>
</template>

<style scoped>
.findings-panel {
  padding: 14px;
}
.findings-heading,
.findings-organ-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
.findings-heading h3,
.findings-organ h4 {
  margin: 0;
}
.findings-research {
  border-color: #7b6837;
  background: #4d3f25;
  color: #ecd8a9;
}
.findings-panel .help,
.findings-warning,
.findings-error,
.findings-why {
  margin: 8px 0 0;
  font-size: 10px;
  line-height: 1.5;
  overflow-wrap: anywhere;
}
.findings-warning {
  color: #dfbb83;
}
.findings-error {
  color: #edbdaf;
}
.findings-why {
  color: var(--text-secondary);
}
.findings-run {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 10px;
}
.findings-result {
  margin-top: 14px;
  padding-top: 4px;
  border-top: 1px solid var(--line);
}
.findings-organ {
  margin-top: 14px;
}
.findings-organ h4 {
  font-size: 12px;
  font-weight: 500;
  color: var(--white);
}
.findings-organ-top small {
  font-size: 9px;
  color: var(--muted);
}
.findings-list {
  display: grid;
  gap: 4px;
  margin: 6px 0 4px;
  padding: 0;
  list-style: none;
}
.findings-row {
  padding: 6px 8px;
  border: 1px solid var(--line);
  border-radius: 5px;
  background: var(--surface);
}
.findings-row.shown {
  border-color: #ffb454;
}
.findings-show {
  display: grid;
  grid-template-columns: 22px 1fr auto;
  align-items: baseline;
  gap: 2px 6px;
  width: 100%;
  padding: 0;
  border: 0;
  background: none;
  color: var(--text-secondary);
  font: inherit;
  font-size: 11px;
  line-height: 1.4;
  text-align: left;
}
button.findings-show {
  cursor: pointer;
}
button.findings-show .findings-name {
  color: var(--white);
}
.findings-show:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 3px;
}
.findings-show b {
  font: 10px var(--mono);
  color: var(--muted);
}
.findings-name {
  overflow-wrap: anywhere;
}
.findings-score {
  font: 10px var(--mono);
  white-space: nowrap;
}
.findings-show small {
  grid-column: 2 / -1;
  font-size: 9px;
  color: var(--muted);
}
.findings-use {
  margin-top: 8px;
}
.findings-earlier {
  margin-top: 14px;
  padding-top: 10px;
  border-top: 1px solid var(--line);
  font-size: 10px;
  color: var(--text-secondary);
}
.findings-earlier summary {
  cursor: pointer;
}
.findings-earlier ul {
  margin: 6px 0 0;
  padding: 0;
  list-style: none;
}
.findings-earlier [aria-current] {
  color: var(--white);
}
</style>
