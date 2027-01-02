<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { api, ApiError } from '../lib/api';
import { pathBlocked, pathField, pathOptionText, pathStatus, SEGMENT_PATH_KEY, usePathChoice } from '../lib/inference-path';
import {
  FIRST_ROWS,
  LESION_NOTICE,
  MAX_FINDING,
  STRENGTHS,
  byScore,
  fitGroups,
  isActive,
  lesionAlias,
  lesionApi,
  lesionDownloadUrl,
  lesionPreview,
  noScores,
  scoreHelp,
  scoreMissingText,
  scoreText,
  placeText,
  sourceText,
  verdictText,
  type LesionCandidate,
  type LesionPreview,
  type LesionSearch,
  type LesionSources,
  type LesionVerdict,
  type ListedSearch,
} from '../lib/lesions';
import type { InteractiveReview, Point, Revision } from '../types';

/** `shown` is the candidate the views show now, by its preview revision, so the list follows the page. */
const props = defineProps<{ caseId: string; revision: Revision; point?: Point; shown?: string }>();
const emit = defineEmits<{ show: [preview: LesionPreview | undefined]; draft: [review: InteractiveReview] }>();

const text = ref(''),
  offered = shallowRef<LesionSources>(),
  left = ref<string[]>([]),
  anatomy = ref(true);
const listed = ref<ListedSearch[]>([]),
  search = shallowRef<LesionSearch>(),
  loading = ref(false),
  starting = ref(false),
  opening = ref(0),
  judging = ref(false),
  all = ref(false),
  order = ref<'match' | 'score'>('match'),
  error = ref('');

const available = computed(() => offered.value?.sources.filter(source => source.available) ?? []);
const chosen = computed(() => available.value.filter(source => !left.value.includes(source.id)).map(source => source.id));
const running = computed(() => isActive(search.value));
const anatomyChosen = computed(() => anatomy.value && !!offered.value?.anatomy.available);
/** The card Segment uses, chosen in either place. Saved segments alone run no model, so they need none. */
const { selected: path, notice: pathNotice, settle, choose } = usePathChoice(SEGMENT_PATH_KEY);
const paths = computed(() => offered.value?.inference_paths ?? []);
const picksCard = computed(
  () => paths.value.length > 1 && (anatomyChosen.value || available.value.some(source => source.kind === 'model' && chosen.value.includes(source.id))),
);
const blocked = computed(() => picksCard.value && pathBlocked(paths.value, path.value));
const pathLine = computed(() =>
  pathStatus(
    paths.value.find(row => row.id === path.value),
    pathNotice.value,
  ),
);
const candidates = computed(() => search.value?.result?.candidates ?? []);
/** The model whose marks are scored, and its own entry in a row, which can show another model's mask. */
const scorer = computed(() => search.value?.sources.find(source => source.scored_by));
const own = (row: LesionCandidate) => row.sources.find(member => member.source === scorer.value?.id);
const scored = computed(() => candidates.value.some(row => own(row)?.score != null));
/** Why there is no score: said on each row, or once above the list when the whole run kept none. */
const unrecorded = computed(() => candidates.value.some(row => own(row)?.score_missing === 'not_recorded'));
const explained = computed(() => !unrecorded.value && candidates.value.some(own));
/** It was read, and nothing it marked is listed: no mark, or only ones too small. The sources say which. */
const unlisted = computed(() => scorer.value?.state === 'searched' && !!candidates.value.length && !candidates.value.some(own));
const byModelScore = computed(() => scored.value && order.value === 'score');
const ordered = computed(() =>
  byModelScore.value ? [...candidates.value].sort((a, b) => byScore(own(a)?.score, own(b)?.score) || a.rank - b.rank) : candidates.value,
);
/** The row whose mask is on the slices stays listed wherever the order puts it. */
const rows = computed(() => ordered.value.filter((row, index) => all.value || index < FIRST_ROWS || isShown(row)));
const more = computed(() => candidates.value.length - rows.value.length);
const searchedNames = computed(() => search.value?.sources.filter(source => source.state === 'searched').map(source => source.name) ?? []);
const sourceNames = (row: LesionCandidate) =>
  row.sources.map(member => search.value?.sources.find(source => source.id === member.source)?.name ?? member.source).join(' + ');
const isShown = (row: LesionCandidate) => !!search.value && props.shown === lesionAlias(search.value.id, row.rank);
const isRight = (row: LesionCandidate) => search.value?.verdict?.outcome === 'candidate' && search.value.verdict.rank === row.rank;
const none = computed(() => search.value?.verdict?.outcome === 'none');
const contrastText = (value: number | null) => {
  const rounded = Math.round(value ?? 0);
  return value === null ? '' : rounded ? `${Math.abs(rounded)} HU ${rounded < 0 ? 'below' : 'above'} its surroundings` : 'as dense as its surroundings';
};
const details = (row: LesionCandidate) =>
  [
    `${row.longest_mm.toFixed(1)} mm longest in 3D`,
    `${row.volume_ml.toFixed(2)} mL`,
    row.mean_hu === null ? '' : `${Math.round(row.mean_hu)} HU`,
    contrastText(row.contrast_hu),
  ]
    .filter(Boolean)
    .join(' · ');
const sizes = (row: LesionCandidate) =>
  row.sources
    .map(member => `${search.value?.sources.find(source => source.id === member.source)?.name ?? member.source} ${member.slice_mm.toFixed(1)} mm`)
    .join(' · ');
const failure = (reason: unknown, fallback: string) => (reason instanceof Error ? reason.message : fallback);

let controller: AbortController | undefined,
  timer: number | undefined,
  unmounted = false;
/** Moves when the case changes or another search is asked for, so a late reply cannot replace what came after it. */
let turn = 0;
/** Moves with every install, so only the newest one is polled. Opening another leaves it alone until that has arrived. */
let installs = 0;

function install(next: LesionSearch | undefined) {
  clearTimeout(timer);
  const from = ++installs;
  if (next?.id !== search.value?.id) {
    all.value = false;
    order.value = 'match';
    // A mark chosen while the other search was on its way goes with its own list.
    emit('show', undefined);
  }
  search.value = next;
  const entry = next && listed.value.find(item => item.id === next.id);
  if (entry) Object.assign(entry, { state: next.state, verdict: next.verdict, candidates: next.result?.candidates.length ?? null });
  if (isActive(next)) timer = window.setTimeout(() => void follow(next!.id, from), 1000);
}
async function follow(id: string, from: number) {
  try {
    const next = await lesionApi.read(props.caseId, id);
    if (from === installs && !unmounted) install(next);
  } catch (reason) {
    if (from !== installs || unmounted) return;
    if (reason instanceof ApiError && reason.status === 404) error.value = 'This search is no longer available.';
    else timer = window.setTimeout(() => void follow(id, from), 3000);
  }
}
async function open(id: string) {
  const from = ++turn;
  error.value = '';
  try {
    const next = await lesionApi.read(props.caseId, id);
    if (from === turn && !unmounted) install(next);
  } catch (reason) {
    if (from !== turn || unmounted) return;
    const why = failure(reason, 'The search could not be opened.');
    error.value = search.value ? `That search could not be opened. ${why}` : why;
  }
}
async function load() {
  controller?.abort();
  const reading = (controller = new AbortController()),
    from = ++turn;
  loading.value = true;
  error.value = '';
  try {
    const next = await lesionApi.list(props.caseId, reading.signal);
    if (controller !== reading) return;
    listed.value = next;
    // The newest search opens, so one left running is followed again after a reload.
    if (next[0] && from === turn) await open(next[0].id);
  } catch (reason) {
    if (controller === reading && !reading.signal.aborted) error.value = failure(reason, 'Earlier searches could not be loaded.');
  } finally {
    if (controller === reading) loading.value = false;
  }
}
// A search belongs to the scan, so saving a lesion from it leaves the list where it is.
watch(
  [() => props.caseId, () => props.revision.reference_image_id],
  () => {
    install(undefined);
    listed.value = [];
    void load();
  },
  { immediate: true },
);
let asked = 0;
watch(
  [() => props.caseId, () => props.revision.id],
  async () => {
    const request = ++asked;
    try {
      const next = await lesionApi.sources(props.caseId, props.revision.id);
      if (request !== asked || unmounted) return;
      offered.value = next;
      settle(paths.value);
    } catch (reason) {
      if (request === asked && !unmounted) error.value = failure(reason, 'The available models could not be listed.');
    }
  },
  { immediate: true },
);
onBeforeUnmount(() => {
  unmounted = true;
  controller?.abort();
  clearTimeout(timer);
  emit('show', undefined);
});

function toggle(id: string, on: boolean) {
  left.value = on ? left.value.filter(item => item !== id) : [...left.value, id];
}
async function run() {
  const finding = text.value.trim();
  if (!finding || !chosen.value.length || running.value || starting.value || blocked.value) return;
  const from = ++turn,
    reading = controller;
  starting.value = true;
  error.value = '';
  try {
    const card = picksCard.value ? pathField(paths.value, path.value) : {};
    const next = await lesionApi.start(props.caseId, props.revision.id, finding, chosen.value, anatomyChosen.value, card);
    if (controller !== reading || unmounted) return;
    listed.value = [{ ...next, candidates: null }, ...listed.value];
    // Another search opened in the meantime stays. This one is in the list.
    if (from === turn) install(next);
  } catch (reason) {
    if (controller === reading && !unmounted) error.value = failure(reason, 'The search could not start.');
  } finally {
    starting.value = false;
  }
}
async function cancel() {
  const id = search.value?.job_id;
  if (!id) return;
  try {
    await api.cancel(id);
  } catch (reason) {
    error.value = failure(reason, 'The search could not be cancelled.');
  }
}
function show(row: LesionCandidate) {
  if (search.value) emit('show', isShown(row) ? undefined : lesionPreview(search.value, row));
}
async function use(row: LesionCandidate) {
  const current = search.value;
  if (!current || opening.value) return;
  opening.value = row.rank;
  error.value = '';
  try {
    // Without nnInteractive the lesion still opens, in the editor that needs no model.
    const assisted = await api.interactiveStatus().then(
      status => status.available,
      () => false,
    );
    const review = await lesionApi.draft(props.caseId, current.id, row.rank, props.revision.id, assisted ? 'nninteractive' : 'direct');
    if (!unmounted) emit('draft', review);
  } catch (reason) {
    if (!unmounted) error.value = failure(reason, 'The lesion could not be opened for correction.');
  } finally {
    opening.value = 0;
  }
}
async function judge(outcome: LesionVerdict['outcome'] | null, more: { rank?: number; point_ras?: Point } = {}) {
  const current = search.value;
  if (!current || judging.value) return;
  const still = () => search.value?.id === current.id && !unmounted;
  judging.value = true;
  error.value = '';
  try {
    const next = await lesionApi.judge(props.caseId, current.id, { outcome, ...more });
    if (still()) install(next);
  } catch (reason) {
    if (still()) error.value = failure(reason, 'The verdict could not be saved.');
  } finally {
    judging.value = false;
  }
}
</script>

<template>
  <section class="lesion-panel" aria-labelledby="lesion-heading">
    <div class="lesion-heading">
      <h3 id="lesion-heading" class="eyebrow">Find a described lesion</h3>
      <span class="pill lesion-research">Research</span>
    </div>
    <p class="help">{{ LESION_NOTICE }}</p>

    <form class="lesion-form" aria-label="Find a described lesion" @submit.prevent="run">
      <label class="field"
        >One finding<textarea
          v-model="text"
          aria-label="Finding"
          rows="2"
          :maxlength="MAX_FINDING"
          autocomplete="off"
          placeholder="9 mm lesion in segment VI"
          @keydown.enter.exact.prevent="run"
        ></textarea>
      </label>
      <details class="lesion-sources">
        <summary>Sources · {{ chosen.length }} of {{ offered?.sources.length ?? 0 }}</summary>
        <label v-for="source in offered?.sources" :key="source.id" class="lesion-source" :class="{ unavailable: !source.available }">
          <input
            type="checkbox"
            :checked="chosen.includes(source.id)"
            :disabled="!source.available"
            @change="toggle(source.id, ($event.target as HTMLInputElement).checked)"
          /><span
            >{{ source.name }}<small v-if="source.reason">{{ source.reason }}</small></span
          >
        </label>
        <label v-if="offered?.anatomy.available" class="lesion-source">
          <input v-model="anatomy" type="checkbox" /><span
            >Segment missing organs<small>Only to name each lesion's place. They are not saved as segments.</small></span
          >
        </label>
      </details>
      <label v-if="picksCard" class="field"
        >Run on<select :value="path" :disabled="running || starting" aria-label="Run on" @change="choose(($event.target as HTMLSelectElement).value)">
          <option v-for="row in paths" :key="row.id" :value="row.id" :disabled="!row.available">{{ pathOptionText(row) }}</option>
        </select></label
      >
      <p v-if="picksCard && pathLine" class="help">{{ pathLine }}</p>
      <div class="lesion-run">
        <button type="submit" class="button primary compact" :disabled="!text.trim() || !chosen.length || running || starting || blocked">
          {{ starting ? 'Starting…' : 'Find lesion' }}
        </button>
        <button v-if="running" type="button" class="text-button" @click="cancel">Cancel</button>
      </div>
    </form>

    <p v-if="error" class="lesion-error" role="alert">{{ error }}</p>
    <p v-if="loading && !search" class="help" role="status">Looking for earlier searches…</p>

    <div v-if="search" class="lesion-result" :data-search-state="search.state">
      <p class="lesion-finding">{{ search.text }}</p>
      <p v-if="running" class="help" role="status">{{ search.stage || 'Queued' }}</p>
      <p v-else-if="search.state === 'cancelled'" class="help" role="status">This search was cancelled.</p>
      <p v-else-if="search.state === 'failed'" class="lesion-error" role="alert">{{ search.error || 'This search failed.' }}</p>
      <template v-if="search.result">
        <p v-if="search.result.unread.length" class="lesion-warning">Not understood: {{ search.result.unread.join(', ') }}</p>
        <p v-if="search.result.unchecked.length" class="help">Not checked, appearance only: {{ search.result.unchecked.join(', ') }}</p>
        <p v-for="note in search.result.notes" :key="note" class="help">{{ note }}</p>
        <p v-if="candidates.length" class="help" role="status">
          {{ byModelScore ? 'Highest model score first. The numbers keep the best match order.' : 'Best match first.' }} The search covers only what these
          sources marked: {{ searchedNames.join(', ') }}.
        </p>
        <p v-else class="lesion-empty" role="status">
          {{ searchedNames.length ? `The sources marked nothing: ${searchedNames.join(', ')}.` : 'No source could be read.' }}
        </p>

        <p v-if="unrecorded" class="help">{{ noScores(scorer!.scored_by!, 'search') }}</p>
        <p v-else-if="unlisted" class="help">No model scores: {{ scorer!.scored_by }} has no mark in this list.</p>
        <template v-else-if="scored">
          <p class="help">{{ scoreHelp(scorer!.scored_by!) }}</p>
          <div class="lesion-order">
            <span id="lesion-order">Order</span>
            <div class="comparison-toggle" role="group" aria-labelledby="lesion-order">
              <button type="button" :class="{ active: !byModelScore }" :aria-pressed="!byModelScore" @click="order = 'match'">Best match</button
              ><button type="button" :class="{ active: byModelScore }" :aria-pressed="byModelScore" @click="order = 'score'">Model score</button>
            </div>
          </div>
        </template>
        <ol
          v-if="candidates.length"
          class="lesion-list"
          :aria-label="byModelScore ? 'Candidate lesions, highest model score first' : 'Candidate lesions, best match first'"
        >
          <li v-for="row in rows" :key="row.rank" class="lesion-row" :class="{ shown: isShown(row), right: isRight(row) }" :data-rank="row.rank">
            <button
              type="button"
              class="lesion-show"
              :aria-pressed="isShown(row)"
              :title="isShown(row) ? 'Hide this lesion' : 'Show this lesion'"
              @click="show(row)"
            >
              <span class="lesion-top"
                ><b>{{ row.rank }}</b
                ><strong>{{ row.slice_mm.toFixed(1) }} mm</strong><span class="lesion-strength" :class="row.strength">{{ STRENGTHS[row.strength] }}</span></span
              >
              <span class="lesion-place">{{ placeText(row) }}</span>
              <span class="lesion-where"
                >{{ row.point_slice == null ? '' : `Slice ${row.point_slice + 1} of ${search.result.slice_count} · ` }}S
                {{ row.point_ras[2].toFixed(0) }} mm</span
              >
              <span class="lesion-from">{{ sourceNames(row) }}</span>
              <template v-if="explained">
                <span v-if="own(row)?.score != null" class="lesion-score"
                  >{{ scorer!.scored_by }} model score <em>{{ scoreText(own(row)!.score!) }}</em></span
                >
                <span v-else class="lesion-score">No model score. {{ scoreMissingText(own(row)?.score_missing, scorer!.scored_by!) }}</span>
              </template>
              <span v-for="group in fitGroups(row)" :key="group.verdict" class="lesion-fit" :class="group.verdict">{{ group.label }}: {{ group.words }}</span>
            </button>
            <p v-if="row.several" class="lesion-flag">May be more than one lesion in one mark.</p>
            <p v-if="row.cut_off" class="lesion-flag">Reaches the edge of the scan.</p>
            <div v-if="isShown(row)" class="lesion-details">
              <p>{{ details(row) }}</p>
              <p v-if="row.sources.length > 1">{{ sizes(row) }}</p>
              <p v-if="own(row)?.score != null && !own(row)!.shown">
                The score is for {{ scorer!.scored_by }}'s own {{ own(row)!.slice_mm.toFixed(1) }} mm mark, not for the outline shown.
              </p>
            </div>
            <div v-if="isShown(row) || isRight(row)" class="lesion-actions">
              <button type="button" class="button primary compact" :disabled="!!opening" @click="use(row)">
                {{ opening === row.rank ? 'Opening…' : 'Use this lesion' }}
              </button>
              <button
                type="button"
                class="button secondary compact"
                :aria-pressed="isRight(row)"
                :disabled="judging"
                @click="judge(isRight(row) ? null : 'candidate', isRight(row) ? {} : { rank: row.rank })"
              >
                {{ isRight(row) ? '✓ Right lesion' : 'This is the right one' }}
              </button>
            </div>
          </li>
        </ol>
        <button v-if="more > 0" type="button" class="text-button" @click="all = true">Show {{ more }} more</button>

        <div class="lesion-verdict">
          <button type="button" class="button secondary compact" :aria-pressed="none" :disabled="judging" @click="judge(none ? null : 'none')">
            {{ none ? '✓ None of these' : 'None of these' }}
          </button>
          <button v-if="none" type="button" class="text-button" :disabled="judging || !point" @click="judge('none', { point_ras: point })">
            {{ search.verdict?.point_ras ? 'Move its place to the crosshair' : 'It is at the crosshair' }}
          </button>
        </div>
        <p v-if="none && search.verdict?.point_ras" class="help" role="status">
          Marked at {{ search.verdict.point_ras.map(value => value.toFixed(1)).join(', ') }}, RAS mm.
        </p>
      </template>
      <details v-if="!running" class="lesion-sources">
        <summary>What each source did</summary>
        <ul>
          <li v-for="source in [...search.sources, ...search.anatomy.filter(item => item.state !== 'waiting')]" :key="source.id" :class="source.state">
            <span>{{ source.name }}</span
            ><small>{{ search.anatomy.includes(source) && source.state === 'searched' ? 'used to name places' : sourceText(source) }}</small>
          </li>
        </ul>
      </details>
    </div>

    <details v-if="listed.length" class="lesion-sources lesion-earlier">
      <summary>Searches of this case · {{ listed.length }}</summary>
      <ul>
        <li v-for="item in listed" :key="item.id">
          <button type="button" class="lesion-reopen" :aria-current="item.id === search?.id ? 'true' : undefined" @click="open(item.id)">
            <span>{{ item.text }}</span
            ><small
              >{{ new Date(item.created_at).toLocaleString() }} ·
              {{ item.candidates === null ? item.state : `${item.candidates} listed, ${verdictText(item.verdict)}` }}</small
            >
          </button>
        </li>
      </ul>
      <a class="text-button" :href="lesionDownloadUrl(caseId)" download>Download JSON</a><span class="help lesion-download"> without the typed text</span>
    </details>
  </section>
</template>

<style scoped>
.lesion-panel {
  padding: 14px;
}
.lesion-heading {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
.lesion-heading h3 {
  margin: 0;
}
.lesion-research {
  border-color: #7b6837;
  background: #4d3f25;
  color: #ecd8a9;
}
.lesion-panel .help {
  margin: 8px 0 0;
  font-size: 10px;
  line-height: 1.5;
}
.lesion-form .field {
  gap: 5px;
  margin: 10px 0 0;
  font-size: 10px;
}
.lesion-form textarea {
  min-width: 0;
  padding: 6px 8px;
  border: 1px solid var(--control-border);
  border-radius: 4px;
  background: var(--surface);
  color: var(--white);
  font: 12px/1.4 inherit;
  font-family: inherit;
  resize: vertical;
}
.lesion-form select {
  padding: 6px;
  font-size: 11px;
}
.lesion-sources {
  margin-top: 8px;
  font-size: 10px;
  color: var(--text-secondary);
}
.lesion-sources summary {
  cursor: pointer;
}
.lesion-source {
  display: flex;
  align-items: flex-start;
  gap: 7px;
  margin-top: 6px;
  line-height: 1.4;
}
.lesion-source input {
  margin: 1px 0 0;
}
.lesion-source small,
.lesion-sources li small {
  display: block;
  color: var(--muted);
  font-size: 9px;
}
.lesion-source.unavailable {
  color: var(--muted);
}
.lesion-sources ul {
  margin: 6px 0 0;
  padding: 0;
  list-style: none;
}
.lesion-sources li {
  margin-top: 5px;
  overflow-wrap: anywhere;
}
.lesion-sources li.failed small {
  color: #edbdaf;
}
.lesion-run,
.lesion-actions,
.lesion-verdict {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-top: 10px;
}
.lesion-error,
.lesion-warning,
.lesion-flag {
  margin: 8px 0 0;
  font-size: 10px;
  color: #dfbb83;
}
.lesion-error {
  color: #edbdaf;
}
.lesion-result {
  margin-top: 14px;
  padding-top: 12px;
  border-top: 1px solid var(--line);
}
.lesion-finding {
  margin: 0;
  font-size: 12px;
  line-height: 1.4;
  overflow-wrap: anywhere;
}
.lesion-empty {
  margin: 10px 0 0;
  font-size: 11px;
}
.lesion-list {
  display: grid;
  gap: 6px;
  margin: 10px 0 8px;
  padding: 0;
  list-style: none;
}
.lesion-row {
  padding: 8px 9px;
  border: 1px solid var(--line);
  border-radius: 5px;
  background: var(--surface);
}
.lesion-row.shown {
  border-color: #ffb454;
}
.lesion-row.right {
  background: var(--surface-active);
}
.lesion-show {
  display: grid;
  gap: 3px;
  width: 100%;
  padding: 0;
  border: 0;
  background: none;
  color: var(--text-secondary);
  font: inherit;
  font-size: 10px;
  line-height: 1.4;
  text-align: left;
  cursor: pointer;
}
.lesion-show:focus-visible,
.lesion-reopen:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 3px;
}
.lesion-top {
  display: flex;
  align-items: baseline;
  gap: 8px;
}
.lesion-top b {
  min-width: 14px;
  font: 11px var(--mono);
  color: var(--muted);
}
.lesion-top strong {
  font-size: 13px;
  font-weight: 500;
  color: var(--white);
}
.lesion-strength {
  margin-left: auto;
  padding: 1px 6px;
  border: 1px solid var(--line);
  border-radius: 3px;
  font-size: 9px;
  white-space: nowrap;
}
.lesion-strength.strong {
  border-color: #4f8f77;
  color: #9fdcc3;
}
.lesion-strength.possible {
  border-color: #7b6837;
  color: #ecd8a9;
}
.lesion-order {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-top: 10px;
  font-size: 10px;
  color: var(--text-secondary);
}
/* A finger needs more than a pointer: as high as the app's other row buttons at this width. */
@media (max-width: 1000px) {
  .lesion-order button {
    min-height: 36px;
    padding-inline: 12px;
  }
}
.lesion-score em {
  font: 11px var(--mono);
  color: var(--white);
}
.lesion-place {
  font-size: 11px;
  color: var(--white);
}
.lesion-where {
  font: 9px var(--mono);
}
.lesion-fit.fits {
  color: #9fdcc3;
}
.lesion-fit.nearly {
  color: #ecd8a9;
}
.lesion-fit.does_not_fit {
  color: #edbdaf;
}
.lesion-fit.not_checked {
  color: var(--muted);
}
.lesion-details p {
  margin: 6px 0 0;
  font-size: 10px;
  line-height: 1.5;
  color: var(--text-secondary);
}
.lesion-reopen {
  display: block;
  width: 100%;
  padding: 0;
  border: 0;
  background: none;
  color: inherit;
  font: inherit;
  text-align: left;
  cursor: pointer;
}
.lesion-reopen[aria-current] span {
  color: var(--white);
}
.lesion-earlier {
  margin-top: 14px;
  padding-top: 10px;
  border-top: 1px solid var(--line);
}
.lesion-earlier > a {
  display: inline-block;
  margin-top: 8px;
}
.lesion-panel .lesion-download {
  margin: 0;
}
</style>
