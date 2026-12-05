import type { ResultRecord, Subject } from './data/mock';

export function reportFilename(subject: Subject, record: ResultRecord): string;
export function reportExamDay(record: ResultRecord): string;
export function reportAnalysisDay(record: ResultRecord): string;
export function latestReportRecord(subjectId: string, records: ResultRecord[]): ResultRecord | null;
export interface ReportMeasurements {
  left: number | null;
  right: number | null;
  gdi: number | null;
  cadence: number | null;
  gap: number | null;
}
export function reportMeasurements(record: ResultRecord): ReportMeasurements;
export function reportHistory(subjectId: string, selected: ResultRecord, records: ResultRecord[] | null): ResultRecord[];
