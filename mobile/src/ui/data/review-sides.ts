export type Side = 'left' | 'right';
export type Choice = Side | 'unknown' | 'issue' | null;
export interface Contact {frame: number; ms: number}
export interface ReviewSegment {id: string; contacts: Contact[]}

export function suggestedSides(choices: Choice[]): Choice[] {
  let next: Side | null = null;
  return choices.map(choice => {
    if (choice === 'issue') {
      next = null;
      return choice;
    }
    if (!next && (choice === 'left' || choice === 'right')) next = choice;
    const result: Choice = choice ?? next;
    if (next) next = next === 'left' ? 'right' : 'left';
    return result;
  });
}
