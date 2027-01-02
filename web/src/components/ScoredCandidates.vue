<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import { ApiError } from '../lib/api';
import {
  byScore,
  FIRST_ROWS,
  lesionApi,
  noScores,
  scoreHelp,
  scoreMissingText,
  scoreText,
  volumeText,
  type ScoredCandidate,
  type ScoredList,
} from '../lib/lesions';
import type { Point } from '../types';

/**
 * The candidates of a segment whose model scores them, under its row in the segment list. `note` says
 * whose they are when the slices or the measurements above show another version.
 */
const props = defineProps<{ caseId: string; revisionId: string; structureId: string; note?: string }>();
/** `loaded` once the first list is drawn, so what holds it can scroll it into view. */
const emit = defineEmits<{ select: [point: Point]; loaded: [] }>();

const list = shallowRef<ScoredList>(),
  error = ref(''),
  all = ref(false),
  /** The row chosen last, by the API's number. It keeps the reader's place while the slices are scrolled. */
  chosen = ref(0);

const scored = computed(() => !!list.value?.candidates.some(row => row.score !== null));
const unrecorded = computed(() => !!list.value?.candidates.some(row => row.score_missing === 'not_recorded'));
const order = computed(() => (scored.value ? 'highest model score first' : 'largest first'));
/** A row's number is its place here, because the API's own is not in score order. */
const places = computed(() =>
  [...(list.value?.candidates ?? [])]
    .sort((a, b) => byScore(a.score, b.score) || b.slice_mm - a.slice_mm || b.volume_ml - a.volume_ml || a.number - b.number)
    .map((row, index) => ({ row, place: index + 1 })),
);
/** The rows a folded list hides. The chosen one is never among them. */
const foldable = computed(() => places.value.filter(({ row, place }) => place > FIRST_ROWS && row.number !== chosen.value));
const rows = computed(() => places.value.filter(entry => all.value || !foldable.value.includes(entry)));

let controller: AbortController | undefined,
  listed = false;
async function load() {
  controller?.abort();
  const reading = (controller = new AbortController());
  // The scores of one revision's mask never stand under the next one while that is read.
  list.value = undefined;
  error.value = '';
  all.value = false;
  chosen.value = 0;
  try {
    const next = await lesionApi.scored(props.caseId, props.revisionId, props.structureId, reading.signal);
    if (controller === reading) list.value = next;
  } catch (reason) {
    if (controller === reading) error.value = reason instanceof ApiError ? reason.message : 'The workstation cannot be reached.';
  }
  // Not after an edit: the reader may have scrolled elsewhere while it was saved.
  if (controller !== reading || listed) return;
  listed = !!list.value;
  await nextTick();
  if (controller === reading) emit('loaded');
}
watch([() => props.caseId, () => props.revisionId, () => props.structureId], load, { immediate: true });
onBeforeUnmount(() => {
  controller?.abort();
  controller = undefined;
});

function choose(row: ScoredCandidate) {
  chosen.value = row.number;
  emit('select', [...row.point_ras]);
}
</script>

<template>
  <section class="candidates" aria-label="Candidates">
    <p v-if="note" class="candidates-note" role="status">{{ note }}</p>
    <template v-if="error">
      <p class="candidates-error" role="alert">The candidates could not be listed. {{ error }}</p>
      <button type="button" class="text-button" @click="load">Try again</button>
    </template>
    <p v-else-if="!list" class="help" role="status">Measuring the candidates…</p>
    <template v-else>
      <div class="candidates-top">
        <h3>{{ places.length }} candidate{{ places.length === 1 ? '' : 's' }}</h3>
        <small v-if="places.length > 1">{{ order }}</small>
      </div>
      <p v-if="unrecorded" class="help">{{ noScores(list.scored_by, 'segment') }}</p>
      <p v-else-if="scored" class="help">{{ scoreHelp(list.scored_by) }}</p>
      <ol v-if="places.length" class="candidates-list" :aria-label="`${list.scored_by} candidates, ${order}`">
        <li v-for="{ row, place } in rows" :key="row.number" class="candidate-row" :class="{ chosen: row.number === chosen }" :data-number="row.number">
          <button
            type="button"
            class="candidate-show"
            :aria-current="row.number === chosen ? 'true' : undefined"
            title="Move the slices to this candidate"
            @click="choose(row)"
          >
            <b>{{ place }}</b>
            <span class="candidate-size">{{ row.slice_mm.toFixed(1) }} mm</span>
            <span v-if="!unrecorded" class="candidate-score">{{ row.score === null ? 'no model score' : `model score ${scoreText(row.score)}` }}</span>
            <small>Slice {{ row.point_slice + 1 }} of {{ list.slice_count }} · {{ volumeText(row) }}</small>
            <small v-if="!unrecorded && row.score === null">{{ scoreMissingText(row.score_missing, list.scored_by) }}</small>
          </button>
        </li>
      </ol>
      <button v-if="foldable.length" type="button" class="text-button" :aria-expanded="all" @click="all = !all">
        {{ all ? 'Show fewer' : `Show ${foldable.length} more` }}
      </button>
      <p v-if="list.small" class="help">{{ list.small }} more {{ list.small === 1 ? 'is' : 'are' }} too small to list.</p>
    </template>
  </section>
</template>

<style scoped>
.candidates-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
.candidates h3 {
  margin: 0;
  font-size: 12px;
  font-weight: 500;
  color: var(--white);
}
.candidates-top small {
  font-size: 9px;
  color: var(--muted);
}
.candidates .help,
.candidates-note,
.candidates-error {
  margin: 4px 0 0;
  font-size: 10px;
  line-height: 1.5;
  overflow-wrap: anywhere;
}
/* The colour of Before's label in the 3D view. */
.candidates-note {
  margin-bottom: 6px;
  color: #ecd8a9;
}
.candidates-error {
  margin-bottom: 6px;
  color: #edbdaf;
}
.candidates-list {
  display: grid;
  gap: 4px;
  margin: 6px 0 4px;
  padding: 0;
  list-style: none;
}
.candidate-row {
  padding: 6px 8px;
  border: 1px solid var(--line);
  border-radius: 5px;
  background: var(--surface);
}
.candidate-row.chosen {
  border-color: #ffb454;
}
.candidate-show {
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
  cursor: pointer;
}
.candidate-show:focus-visible {
  outline: 2px solid var(--accent);
  outline-offset: 3px;
}
.candidate-show b {
  font: 10px var(--mono);
  color: var(--muted);
}
.candidate-size {
  color: var(--white);
}
.candidate-score {
  font: 10px var(--mono);
  white-space: nowrap;
}
.candidate-show small {
  grid-column: 2 / -1;
  font-size: 9px;
  color: var(--muted);
}
</style>
