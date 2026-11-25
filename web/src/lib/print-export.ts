import type { Job } from '../types';
import { normalizeStructureColor } from './display-appearance';

/** A file to print reaches no receiver and never changes the revision, like the other file exports. */
export const PRINT_EXPORT_KIND = 'print_file_export';
export type PrintFormat = '3mf' | 'stl_zip' | 'stl';
export type PrintSmoothing = 'none' | 'light' | 'strong';
export const MAX_FILAMENTS = 16;
export const DEFAULT_FILAMENTS = 4;
const FILAMENTS_KEY = 'scan3d-print-filaments';

/** List order is the overlap rank, highest first. Only a 3MF carries filaments. */
export interface PrintExportRequest {
  format: PrintFormat;
  smoothing: PrintSmoothing;
  resolve_overlaps: boolean;
  structures: { id: string; filament?: number }[];
}
export interface PrintExportPart {
  id: string;
  name: string;
  filament: number;
  triangles: number;
}
export interface PrintExportResult {
  format: PrintFormat;
  smoothing: PrintSmoothing;
  resolve_overlaps: boolean;
  /** The request's segments in rank order, as the backend stored them. */
  structures: { id: string; filament: number }[];
  bytes: number;
  triangles: number;
  parts: PrintExportPart[];
  /** Names of segments that ended empty, such as one covered by higher ranked segments. */
  skipped: string[];
}
export interface PrintExportJob extends Job {
  result?: PrintExportResult;
}
export interface PrintExportAvailability {
  available: boolean;
  reason?: string;
  exports: PrintExportJob[];
}

export const fileExtension = (format: PrintFormat) => (format === '3mf' ? '3MF' : format === 'stl_zip' ? 'ZIP' : 'STL');
export const pendingPrintExport = (job?: Job) => !!job && ['queued', 'running'].includes(job.status);
export const matchesPrintExport = (job: Job, caseId: string, revisionId: string) =>
  job.kind === PRINT_EXPORT_KIND && job.case_id === caseId && job.revision_id === revisionId;

/** What makes the file: a request and a finished export's result agree on it only when they would make the same file. */
export const printRequestKey = (request: Pick<PrintExportRequest, 'format' | 'smoothing' | 'resolve_overlaps' | 'structures'>) =>
  JSON.stringify([
    request.format,
    request.smoothing,
    request.resolve_overlaps,
    // Only a 3MF carries filaments; the backend stores 1 for the others.
    request.structures.map(item => (request.format === '3mf' ? [item.id, item.filament ?? 1] : item.id)),
  ]);
/** A finished export's request, or nothing for one without a file. */
export const preparedKey = (job?: PrintExportJob) => (job?.status === 'completed' && job.result?.structures ? printRequestKey(job.result) : undefined);

export const clampFilaments = (value: number) => (Number.isFinite(value) ? Math.min(MAX_FILAMENTS, Math.max(1, Math.round(value))) : DEFAULT_FILAMENTS);
/** How many filaments the printer holds, kept per browser. */
export function readFilamentCount(): number {
  try {
    const stored = localStorage.getItem(FILAMENTS_KEY);
    return stored === null ? DEFAULT_FILAMENTS : clampFilaments(Number(stored));
  } catch {
    return DEFAULT_FILAMENTS;
  }
}
export function saveFilamentCount(value: number) {
  try {
    localStorage.setItem(FILAMENTS_KEY, String(clampFilaments(value)));
  } catch {
    // The count is a convenience; the next dialog starts at the default.
  }
}

const rgb = (hex: string) => [1, 3, 5].map(index => parseInt(hex.slice(index, index + 2), 16));
const distance = (a: number[], b: number[]) => a.reduce((total, value, index) => total + (value - b[index]) ** 2, 0);

/**
 * Filament numbers by colour, for segments in rank order. Each distinct colour has its own filament while
 * there are enough. Otherwise the most different colours take one each, picked farthest first from the
 * top-ranked colour, so near shades never use up the filaments, and every other colour joins the nearest.
 * Filaments are numbered in the rank order of their first segment. One colour, one filament.
 */
export function defaultFilaments(segments: readonly { id: string; color: unknown }[], count: number): Record<string, number> {
  if (!segments.length) return {};
  const hexes = segments.map(({ color }) => normalizeStructureColor(color) ?? '#808080'),
    distinct = [...new Set(hexes)],
    colors = distinct.map(rgb),
    chosen = [0],
    // Each colour's distance to the nearest chosen one.
    nearest = colors.map(value => distance(value, colors[0]));
  while (chosen.length < Math.min(clampFilaments(count), colors.length)) {
    const next = nearest.indexOf(Math.max(...nearest));
    chosen.push(next);
    colors.forEach((value, index) => (nearest[index] = Math.min(nearest[index], distance(value, colors[next]))));
  }
  const numbers = new Map<number, number>(),
    byColor = new Map<string, number>();
  colors.forEach((value, index) => {
    const distances = chosen.map(choice => distance(value, colors[choice])),
      group = chosen[distances.indexOf(Math.min(...distances))];
    if (!numbers.has(group)) numbers.set(group, numbers.size + 1);
    byColor.set(distinct[index], numbers.get(group)!);
  });
  return Object.fromEntries(segments.map(({ id }, index) => [id, byColor.get(hexes[index])!]));
}

/** The body the dialog sends: the selected segments in rank order, with filaments for a 3MF only. */
export function printExportRequest(options: {
  format: PrintFormat;
  smoothing: PrintSmoothing;
  resolveOverlaps: boolean;
  ranked: readonly string[];
  filaments: Readonly<Record<string, number>>;
}): PrintExportRequest {
  return {
    format: options.format,
    smoothing: options.smoothing,
    resolve_overlaps: options.resolveOverlaps,
    structures: options.ranked.map(id => (options.format === '3mf' ? { id, filament: options.filaments[id] ?? 1 } : { id })),
  };
}

const plural = (count: number, one: string, many: string) => `${count.toLocaleString()} ${count === 1 ? one : many}`;
function size(bytes: number) {
  if (bytes < 1024 ** 2) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / 1024 ** 2).toFixed(bytes < 10 * 1024 ** 2 ? 1 : 0)} MB`;
}
export function printExportSummary(job: PrintExportJob): string {
  const result = job.result;
  if (job.status === 'cancelled') return 'Export cancelled.';
  if (job.status !== 'completed' || !result) return '';
  const what = result.format === '3mf' ? 'one 3MF' : result.format === 'stl_zip' ? 'a ZIP of STL files' : 'one STL';
  return `${plural(result.parts.length, 'part', 'parts')} ready as ${what} · ${plural(result.triangles, 'triangle', 'triangles')} · ${size(result.bytes)}.`;
}
