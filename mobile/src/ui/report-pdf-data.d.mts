import type { ResultRecord } from './data/mock';

export function reportFilename(): string;
export function reportExamDay(record: ResultRecord): string;
export interface ReportMeasurements {
  left: number | null;
  right: number | null;
  gdi: number | null;
  cadence: number | null;
  gap: number | null;
}
export function reportMeasurements(record: ResultRecord): ReportMeasurements;
export function reportHistory(subjectId: string, selected: ResultRecord, records: ResultRecord[] | null): ResultRecord[];
