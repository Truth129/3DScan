import type { Bounds, InferencePathRow, InteractiveReview, Job, Point, Structure } from '../types';
import { request, revisionUrl } from './api';

/** Find a described lesion. Coordinates are patient RAS mm. Typed text can hold patient details, so it never reaches a URL or browser storage. */
export const LESION_NOTICE = 'Research use only. Not for diagnostic use.';
export const MAX_FINDING = 500;
/** Rows shown before the rest are asked for. None is ever left out. */
export const FIRST_ROWS = 5;

export interface LesionSource {
  id: string;
  name: string;
  kind: 'model' | 'saved';
  available: boolean;
  /** Why it cannot be chosen, or that it has already run and marked nothing. */
  reason: string | null;
}
export interface LesionSources {
  sources: LesionSource[];
  /** Whether organs the revision lacks can be segmented, only to name each candidate's place. */
  anatomy: { available: boolean; reason: string | null };
  inference_paths?: InferencePathRow[];
}
export interface SearchedSource {
  id: string;
  name: string;
  state: 'waiting' | 'searched' | 'not_run' | 'not_installed' | 'failed';
  reason: string | null;
  marks?: number;
  small?: number;
}
export type LesionFit = 'fits' | 'nearly' | 'does_not_fit' | 'not_checked';
export interface LesionCandidate {
  rank: number;
  strength: 'strong' | 'possible' | 'weak';
  sources: { source: string; slice_mm: number; volume_ml: number; shown: boolean }[];
  slice_mm: number;
  longest_mm: number;
  volume_ml: number;
  voxel_count: number;
  side: 'left' | 'right' | 'midline' | null;
  place: string | null;
  level: string | null;
  slice: number;
  mean_hu: number | null;
  contrast_hu: number | null;
  centroid_ras: Point;
  /** The lesion's own voxel nearest its centroid, which can lie outside a curved one. */
  point_ras: Point;
  bounds_ras: Bounds;
  several: boolean;
  cut_off: boolean;
  checks: { kind: string; words: string; verdict: LesionFit }[];
}
export interface LesionResult {
  unread: string[];
  unchecked: string[];
  notes: string[];
  slice_count: number;
  candidates: LesionCandidate[];
}
export interface LesionVerdict {
  outcome: 'candidate' | 'none';
  rank: number | null;
  point_ras: Point | null;
}
export interface LesionSearch {
  id: string;
  case_id: string;
  revision_id: string;
  job_id: string;
  text: string;
  created_at: string;
  state: Job['status'];
  stage: string;
  error: string | null;
  sources: SearchedSource[];
  anatomy: SearchedSource[];
  result: LesionResult | null;
  verdict: LesionVerdict | null;
}
export type ListedSearch = Omit<LesionSearch, 'result'> & { candidates: number | null };
/** The candidate the views show, over the saved segments and without saving it. */
export interface LesionPreview {
  caseId: string;
  revisionId: string;
  structure: Structure;
  point: Point;
}

const json = (method: string, value: unknown): RequestInit => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(value) });
const caseUrl = (id: string) => `/api/cases/${encodeURIComponent(id)}`;
const searchUrl = (id: string, search: string) => `${caseUrl(id)}/lesion-searches/${encodeURIComponent(search)}`;
export const lesionDownloadUrl = (id: string) => `${caseUrl(id)}/lesion-searches.json`;
export const lesionApi = {
  sources: (id: string, rid: string, signal?: AbortSignal) => request<LesionSources>(`${revisionUrl(id, rid)}/lesion-sources`, { signal }),
  start: async (id: string, revision_id: string, text: string, sources: string[], anatomy: boolean, card: { inference_path?: string }) =>
    (await request<{ search: LesionSearch }>(`${caseUrl(id)}/lesion-searches`, json('POST', { revision_id, text, sources, anatomy, ...card }))).search,
  list: async (id: string, signal?: AbortSignal) => (await request<{ searches: ListedSearch[] }>(`${caseUrl(id)}/lesion-searches`, { signal })).searches,
  read: (id: string, search: string, signal?: AbortSignal) => request<LesionSearch>(searchUrl(id, search), { signal }),
  judge: (id: string, search: string, verdict: { outcome: LesionVerdict['outcome'] | null; rank?: number; point_ras?: Point }) =>
    request<LesionSearch>(`${searchUrl(id, search)}/verdict`, json('PUT', verdict)),
  draft: (id: string, search: string, rank: number, revision_id: string, method: 'nninteractive' | 'direct') =>
    request<InteractiveReview>(`${searchUrl(id, search)}/candidates/${rank}/draft`, json('POST', { revision_id, method })),
};

export const isActive = (search: { state: Job['status'] } | undefined) => !!search && ['queued', 'running'].includes(search.state);
export const STRENGTHS: Record<LesionCandidate['strength'], string> = { strong: 'Strong match', possible: 'Possible match', weak: 'Weak match' };
export const lesionAlias = (search: string, rank: number) => `lesion-${search}-${rank}`;

/** "Liver segment 6 · right side", leaving out a side the place already names. */
export function placeText(row: Pick<LesionCandidate, 'place' | 'side' | 'level'>): string {
  const place = row.place ?? (row.level ? `Level of ${row.level}` : 'Place unknown'),
    named = /\b(left|right)\b/.test(place),
    side = row.side === 'midline' ? 'midline' : row.side ? `${row.side} side` : 'side unknown';
  return [place[0].toUpperCase() + place.slice(1), named ? '' : side].filter(Boolean).join(' · ');
}

const FITS: [LesionFit, string][] = [
  ['fits', 'Fits'],
  ['nearly', 'Nearly fits'],
  ['does_not_fit', 'Does not fit'],
  ['not_checked', 'Not checked'],
];
/** The text's own words, grouped by how this candidate fits them. */
export const fitGroups = (row: Pick<LesionCandidate, 'checks'>) =>
  FITS.flatMap(([verdict, label]) => {
    const words = row.checks.filter(check => check.verdict === verdict).map(check => check.words);
    return words.length ? [{ verdict, label, words: words.join(', ') }] : [];
  });

const plural = (count: number, one: string) => `${count} ${one}${count === 1 ? '' : 's'}`;
/** What each source did, for the line under a search. */
export function sourceText(source: SearchedSource): string {
  if (source.state === 'searched') {
    const small = source.small ? `, and ${source.small} too small to list` : '';
    return `${source.marks ? plural(source.marks, 'mark') : 'marked nothing'}${small}`;
  }
  const state = { waiting: 'not reached', not_run: 'not run', not_installed: 'not installed', failed: 'failed' }[source.state];
  return source.reason && source.state !== 'not_installed' ? `${state}. ${source.reason}` : state;
}

export function verdictText(verdict: LesionVerdict | null): string {
  if (!verdict) return 'no verdict';
  if (verdict.outcome === 'candidate') return `number ${verdict.rank} was right`;
  return verdict.point_ras ? 'none of these, place marked' : 'none of these';
}

/** A candidate as the viewers take a segment. Its mask comes from the preview's own revision. */
export function lesionPreview(search: LesionSearch, row: LesionCandidate): LesionPreview {
  return {
    caseId: search.case_id,
    revisionId: lesionAlias(search.id, row.rank),
    point: [...row.point_ras] as Point,
    structure: {
      id: `lesion:${search.id}-${row.rank}`,
      name: row.place ? `Lesion, ${row.place}` : `Lesion candidate ${row.rank}`,
      task: 'lesion_search',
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
