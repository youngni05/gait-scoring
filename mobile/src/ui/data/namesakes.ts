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
    const births = new Set(group.map(subject => subject.birth));
    if (!births.has('') && births.size === group.length) {
      for (const subject of group) codes.set(subject.id, null);
      continue;
    }

    const ids = group.map(subject => subject.id.replaceAll('-', '').toUpperCase());
    let length = 6;
    while (new Set(ids.map(id => id.slice(0, length))).size < ids.length) length++;
    group.forEach((subject, index) => codes.set(subject.id, ids[index]!.slice(0, length)));
  }
  return codes;
}
