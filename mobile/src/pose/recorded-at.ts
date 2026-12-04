/** UI uses Korean calendar dates; the existing wire contract keeps an explicit timezone. */
export function koreanMetadataTime(date: Date | null | undefined): string | null {
  if (!(date instanceof Date) || !Number.isFinite(date.getTime()) || date.getUTCFullYear() < 1970) return null;
  const local = new Date(date.getTime() + 9 * 60 * 60 * 1000);
  return local.toISOString().slice(0, 23) + '+09:00';
}
export function isCalendarDay(day: string): boolean {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(day)) return false;
  const parsed = new Date(day + 'T00:00:00Z');
  return Number.isFinite(parsed.getTime()) && parsed.toISOString().slice(0, 10) === day;
}
export function resolveRecordedAt(day: string, metadata: string | null) {
  if (!day) return { recordedAt: metadata ? metadata.slice(0, 10) + 'T00:00:00+09:00' : '', recordedAtSource: 'metadata' as const };
  return { recordedAt: isCalendarDay(day) ? day + 'T00:00:00+09:00' : '', recordedAtSource: 'user_entered' as const };
}
