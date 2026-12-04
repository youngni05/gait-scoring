import type { Measurement } from '../../mobile/src/api/client';

export function measurementDate(row: Measurement) {
  if (row.analysis_status == null && row.analysis_started_at) {
    return { dateBasis: 'analysis_start' as const, measuredAt: row.analysis_started_at };
  }
  return { dateBasis: 'legacy_capture' as const, measuredAt: row.measured_at ?? '' };
}
