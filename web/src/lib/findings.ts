import type { Bounds, InteractiveReview, Job, Point } from '../types';
import { request, revisionUrl } from './api';
import type { LesionPreview } from './lesions';

/** Findings by organ, scored by Disease Foundation. Coordinates are patient RAS mm. */
export const FINDINGS_NOTICE =
  'Research and non-commercial use only. Not for diagnostic use. A score only puts findings in order. It is not a probability, and a high one can be wrong.';
/** Findings of each organ shown before the rest are asked for. None is ever left out. */
export const FIRST_FINDINGS = 3;

export interface Finding {
  /** Its place among all findings of the scan, from 1. It names the finding in this run only. */
  rank: number;
  code: string;
  disease: string;
  prompt: string;
  /** A logit: it has no limits, can be negative, and 0 is not a threshold. */
  score: number;
  /** A sentence to show when there is no mask. Then the positions are null. */
  no_mask_reason: string | null;
  voxel_count: number;
  volume_ml: number;
  centroid_ras: Point | null;
  /** The mask's own voxel nearest its centroid, which can lie outside the mask. */
  point_ras: Point | null;
  bounds_ras: Bounds | null;
}
export interface OrganFindings {
  organ: string;
  id: string;
  region: string;
  state: 'scored' | 'not_scored';
  reason: string | null;
  /** The coarsest voxel the model saw the organ at. */
  spacing_mm: number | null;
  overlap: number | null;
  findings: Finding[];
}
export interface FindingsRun {
  /** Also its job's ID. */
  id: string;
  case_id: string;
  revision_id: string;
  reference_image_id: string;
  state: Job['status'];
  stage: string;
  error: string | null;
  created_at: string;
  summary: { findings: number; organs_scored: number; organs_not_scored: number; top: { region: string; disease: string; score: number } | null } | null;
  /** Only a read of one run carries it. */
  result?: { organs: OrganFindings[] } | null;
}
export interface FindingsOverview {
  available: boolean;
  /** Why this image cannot be scored here, as a sentence to show. */
  reason: string | null;
  runs: FindingsRun[];
}

const startUrl = (id: string, rid: string) => `${revisionUrl(id, rid)}/disease-findings`;
const runUrl = (id: string, run: string) => `/api/cases/${encodeURIComponent(id)}/disease-findings/${encodeURIComponent(run)}`;
export const findingsApi = {
  overview: (id: string, rid: string, signal?: AbortSignal) => request<FindingsOverview>(startUrl(id, rid), { signal }),
  start: (id: string, rid: string) => request<Job>(startUrl(id, rid), { method: 'POST' }),
  read: (id: string, run: string) => request<FindingsRun>(runUrl(id, run)),
  draft: (id: string, run: string, rank: number, revision_id: string, method: 'nninteractive' | 'direct') =>
    request<InteractiveReview>(`${runUrl(id, run)}/findings/${rank}/draft`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ revision_id, method }),
    }),
};

export const capitalised = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
export const findingAlias = (run: string, rank: number) => `finding-${run}-${rank}`;
/** Always with its sign, so a score such as 0.9 is not read as 90%. */
export function scoreText(score: number): string {
  const size = Math.abs(score).toFixed(1);
  return size === '0.0' ? size : `${score < 0 ? '−' : '+'}${size}`;
}

/** A finding's mask as the viewers take a segment, from the preview's own revision. Undefined when it has none. */
export function findingPreview(run: FindingsRun, organ: OrganFindings, row: Finding): LesionPreview | undefined {
  if (!row.point_ras || !row.centroid_ras || !row.bounds_ras) return undefined;
  return {
    caseId: run.case_id,
    revisionId: findingAlias(run.id, row.rank),
    point: [...row.point_ras],
    structure: {
      id: `finding:${run.id}-${row.rank}`,
      name: capitalised(`${row.disease}, ${organ.region}`),
      task: 'disease_findings',
      group: 'Custom',
      color: '#ffb454',
      volume_ml: row.volume_ml,
      voxel_count: row.voxel_count,
      centroid_ras: row.centroid_ras,
      bounds_ras: row.bounds_ras,
      qc: [],
    },
  };
}
