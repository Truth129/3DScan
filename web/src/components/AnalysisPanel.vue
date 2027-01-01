<script setup lang="ts">
import { computed, onBeforeUnmount, ref, shallowRef, watch } from 'vue';
import CoronaryPanel from './CoronaryPanel.vue';
import FindingsPanel from './FindingsPanel.vue';
import LesionPanel from './LesionPanel.vue';
import ReportPanel from './ReportPanel.vue';
import LandmarkReport from './LandmarkReport.vue';
import SpineReport from './SpineReport.vue';
import BodyStats from './BodyStats.vue';
import { hasCoronaryLumen, type CoronaryTube } from '../lib/coronary';
import {
  ANALYSIS_STORAGE_KEY,
  type AortaResult,
  type BodyStatsResult,
  type PulmonaryResult,
  type ReportOverlay,
  type ReportResult,
  type SpineResult,
} from '../lib/reports';
import type { ReportExportRequest } from '../lib/dicom-view';
import type { LesionPreview } from '../lib/lesions';
import type { InteractiveReview, Job, Point, Revision } from '../types';

/**
 * The side panel's Analysis tab: one chooser, then the chosen analysis. A later report adds one entry here.
 * `modality` is the revision's image's: an MR offers only what runs on MR.
 */
const props = defineProps<{ caseId: string; revision: Revision; point?: Point; native: boolean; busy?: boolean; modality?: string; lesion?: string }>();
const emit = defineEmits<{
  select: [id: string, point: Point];
  tube: [tube: CoronaryTube | undefined];
  overlay: [overlay: ReportOverlay | undefined];
  job: [job: Job];
  dicom: [request: ReportExportRequest];
  lesion: [preview: LesionPreview | undefined];
  draft: [review: InteractiveReview];
}>();

const ANALYSES = [
  { id: 'coronary', label: 'Coronary FFR', mr: false },
  { id: 'aorta', label: 'Aorta', mr: false },
  { id: 'pulmonary', label: 'Pulmonary arteries', mr: false },
  { id: 'spine', label: 'Spine fractures', mr: false },
  { id: 'body_stats', label: 'Body stats', mr: true },
  { id: 'lesions', label: 'Find a described lesion', mr: true },
  { id: 'findings', label: 'Findings by organ', mr: false },
] as const;
type AnalysisId = (typeof ANALYSES)[number]['id'];

function remembered(): AnalysisId | undefined {
  try {
    const stored = localStorage.getItem(ANALYSIS_STORAGE_KEY);
    return ANALYSES.find(item => item.id === stored)?.id;
  } catch {
    return undefined;
  }
}
const mr = computed(() => props.modality === 'MR');
const offered = computed(() => ANALYSES.filter(item => !mr.value || item.mr));
const lumen = computed(() => hasCoronaryLumen(props.revision.structures));
// Until someone chooses, the default follows the revision: FFR where there is a lumen to analyse. A
// choice this modality does not offer is kept for the next CT.
const stored = ref(remembered());
const choice = computed<AnalysisId>(() =>
  offered.value.some(item => item.id === stored.value) ? stored.value! : mr.value ? 'body_stats' : lumen.value ? 'coronary' : 'aorta',
);
/** Every analysis but Coronary FFR, the lesion search and the findings is a measurement report, drawn with its result view under its chooser label. */
const report = computed(() => {
  const id = choice.value;
  return id === 'coronary' || id === 'lesions' || id === 'findings' ? undefined : { id, label: ANALYSES.find(item => item.id === id)!.label };
});
// The panel checks the result's report before drawing it, so it is that report's own shape.
const landmarkResult = (result: ReportResult) => result as AortaResult | PulmonaryResult;
const spineResult = (result: ReportResult) => result as SpineResult;
const bodyStatsResult = (result: ReportResult) => result as BodyStatsResult;
function choose(event: Event) {
  const id = ANALYSES.find(item => item.id === (event.target as HTMLSelectElement).value)?.id;
  if (!id) return;
  stored.value = id;
  try {
    localStorage.setItem(ANALYSIS_STORAGE_KEY, id);
  } catch {
    /* The choice still holds for this page. */
  }
}
// Coronary FFR stays mounted once opened, so a look at another analysis keeps its inputs, the analysis
// chosen and a run being followed. Its tube draws only while it is the analysis on screen.
const coronaryOpened = ref(choice.value === 'coronary'),
  tube = shallowRef<CoronaryTube>();
// Leaving a report takes its drawing with it.
watch(choice, id => {
  if (id === 'coronary') coronaryOpened.value = true;
  else emit('overlay', undefined);
});
watch([tube, choice], () => emit('tube', choice.value === 'coronary' ? tube.value : undefined));
// The panels inside clear their own drawings as they close; this covers a close that skips them.
onBeforeUnmount(() => {
  emit('tube', undefined);
  emit('overlay', undefined);
});
</script>

<template>
  <section class="analysis-panel" aria-label="Analysis">
    <label class="field analysis-choice"
      >Analysis<select :value="choice" aria-label="Choose analysis" @change="choose">
        <option v-for="item in offered" :key="item.id" :value="item.id">{{ item.label }}</option>
      </select></label
    >
    <CoronaryPanel
      v-if="lumen && coronaryOpened"
      v-show="choice === 'coronary'"
      :case-id="caseId"
      :revision="revision"
      :point="point"
      :native="native"
      @select="(id, at) => emit('select', id, at)"
      @tube="tube = $event"
    />
    <p v-else-if="choice === 'coronary'" class="help analysis-needs">Coronary FFR needs a coronary artery segment from a coronary model in the Task list.</p>
    <LesionPanel
      v-if="choice === 'lesions'"
      :case-id="caseId"
      :revision="revision"
      :point="point"
      :shown="lesion"
      @show="emit('lesion', $event)"
      @draft="emit('draft', $event)"
    />
    <FindingsPanel
      v-if="choice === 'findings'"
      :case-id="caseId"
      :revision="revision"
      :shown="lesion"
      @show="emit('lesion', $event)"
      @draft="emit('draft', $event)"
    />
    <!-- Keyed by report, so a switch between reports starts from that report's own state. -->
    <ReportPanel
      v-if="report"
      :key="report.id"
      :case-id="caseId"
      :revision="revision"
      :report="report.id"
      :title="report.label"
      :busy="busy"
      @job="emit('job', $event)"
    >
      <template #default="{ result }">
        <SpineReport
          v-if="result.report === 'spine' && report.id === 'spine'"
          :case-id="caseId"
          :result="spineResult(result)"
          :title="report.label"
          @select="(id, at) => emit('select', id, at)"
          @overlay="emit('overlay', $event)"
          @dicom="emit('dicom', $event)"
        />
        <BodyStats
          v-else-if="result.report === 'body_stats' && report.id === 'body_stats'"
          :case-id="caseId"
          :result="bodyStatsResult(result)"
          :title="report.label"
          @dicom="emit('dicom', $event)"
        />
        <LandmarkReport
          v-else-if="result.report === report.id"
          :case-id="caseId"
          :result="landmarkResult(result)"
          :title="report.label"
          @select="(id, at) => emit('select', id, at)"
          @overlay="emit('overlay', $event)"
          @dicom="emit('dicom', $event)"
        />
      </template>
    </ReportPanel>
  </section>
</template>

<style scoped>
.analysis-choice {
  flex-direction: row;
  align-items: center;
  gap: 8px;
  margin: 0;
  padding: 12px 14px 0;
  font-size: 10px;
}
.analysis-choice select {
  flex: 1;
  min-width: 0;
  padding: 6px;
  font-size: 11px;
}
.analysis-needs {
  margin: 10px 14px 14px;
  font-size: 10px;
  line-height: 1.5;
}
</style>
