import type { Subject } from './mock';

/** Short UUID prefixes for every subject. Extend only groups with a shared prefix. */
export function subjectCodes(subjects: readonly Subject[]): Map<string, string> {
  const groups = new Map<string, { id: string; normalized: string }[]>();
  for (const subject of new Map(subjects.map(subject => [subject.id, subject])).values()) {
    const normalized = subject.id.replaceAll('-', '').toUpperCase();
    const prefix = normalized.slice(0, 6);
    const group = groups.get(prefix) ?? [];
    group.push({ id: subject.id, normalized });
    groups.set(prefix, group);
  }

  const codes = new Map<string, string>();
  for (const group of groups.values()) {
    let length = 6;
    while (length < 32 && new Set(group.map(subject => subject.normalized.slice(0, length))).size < group.length) length++;
    for (const subject of group) codes.set(subject.id, subject.normalized.slice(0, length));
  }
  return codes;
}

/** Only namesakes have an entry. A null code means the birth date is sufficient. */
export function namesakeCodes(subjects: readonly Subject[]): Map<string, string | null> {
  const allCodes = subjectCodes(subjects);
  const groups = new Map<string, Subject[]>();
  for (const subject of subjects) {
    const name = subject.name.trim();
    const group = groups.get(name);
    if (group) group.push(subject);
    else groups.set(name, [subject]);
  }

  const codes = new Map<string, string | null>();
  for (const group of groups.values()) {
    if (group.length < 2) continue;
    const birthCounts = new Map<string, number>();
    for (const { birth } of group) {
      birthCounts.set(birth, (birthCounts.get(birth) ?? 0) + 1);
    }

    group.forEach(subject => {
      const birthDistinguishes = subject.birth && birthCounts.get(subject.birth) === 1;
      codes.set(subject.id, birthDistinguishes ? null : allCodes.get(subject.id)!);
    });
  }
  return codes;
}
