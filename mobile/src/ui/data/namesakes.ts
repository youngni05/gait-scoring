import type { Subject } from './mock';

/** Only namesakes have an entry. A null code means the birth date is sufficient. */
export function namesakeCodes(subjects: readonly Subject[]): Map<string, string | null> {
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

    const ids = group.map(subject => subject.id.replaceAll('-', '').toUpperCase());
    let length = 6;
    while (new Set(ids.map(id => id.slice(0, length))).size < ids.length) length++;
    group.forEach((subject, index) => {
      const birthDistinguishes = subject.birth && birthCounts.get(subject.birth) === 1;
      codes.set(subject.id, birthDistinguishes ? null : ids[index]!.slice(0, length));
    });
  }
  return codes;
}
