import { useRef, useState } from 'react';
import { ageOn, displayDay, type SubjectSummary } from '../data';
import './subject-filters.css';

export const allSubjects = { period: '전체', count: '전체', sex: '전체', age: '전체', start: '', end: '' };
type Filters = typeof allSubjects;

export function matchesSubject(s: SubjectSummary, filters: Filters, today: string) {
  if (filters.sex !== '전체' && s.sex !== filters.sex) return false;
  if (filters.age !== '전체') {
    if (!s.birth) return false;
    const age = ageOn(s.birth, new Date(today + 'T12:00:00'));
    const group = age < 60 ? '60세 미만' : age < 70 ? '60대' : age < 80 ? '70대' : '80세 이상';
    if (!Number.isFinite(age) || group !== filters.age) return false;
  }
  const count = s.resultCount === 0 ? '기록 없음' : s.resultCount === 1 ? '1건' : '2건 이상';
  if (filters.count !== '전체' && filters.count !== count) return false;
  if (filters.period === '전체') return true;
  if (!s.latestMeasuredAt) return false;
  const day = displayDay(s.latestMeasuredAt);
  if (filters.period === '직접 지정') return day >= filters.start && day <= filters.end;
  const days = (Date.parse(today) - Date.parse(day)) / 86400000;
  const limit = filters.period === '오늘' ? 1 : filters.period === '최근 7일' ? 7 : 30;
  return days >= 0 && days < limit;
}

export function SubjectFilters({ value, onApply, subjects, today }: {
  value: Filters; onApply: (filters: Filters) => void; subjects: SubjectSummary[]; today: string;
}) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [draft, setDraft] = useState(value);
  const [open, setOpen] = useState(false);
  const active = [value.period, value.count, value.sex, value.age].filter(v => v !== '전체').length;
  const custom = draft.period === '직접 지정';
  const valid = !custom || Boolean(draft.start && draft.end && draft.start <= draft.end);
  function change(key: keyof Filters, next: string) { setDraft(previous => ({ ...previous, [key]: next })); }
  function choices(key: 'period' | 'count', title: string, options: string[]) {
    return <fieldset><legend>{title}</legend><div className="subject-options">{options.map(option =>
      <label key={option}><input type="radio" name={key} checked={draft[key] === option} onChange={() => change(key, option)} /><span>{option}</span></label>
    )}</div></fieldset>;
  }
  return <>
    <button type="button" aria-haspopup="dialog" onClick={() => {
      setDraft(value); setOpen(true); dialog.current?.showModal();
    }}>필터{active > 0 && ' ' + active}</button>
    <dialog className="sheet subject-filter-sheet" ref={dialog} aria-labelledby="subject-filter-title" onClose={() => setOpen(false)}>
      <header><h2 id="subject-filter-title">필터</h2><button onClick={() => dialog.current?.close()}>닫기</button></header>
      {choices('period', '최근 분석일', ['전체', '오늘', '최근 7일', '최근 30일', '직접 지정'])}
      {custom && <div className="subject-range">
        <label>시작일<input type="date" value={draft.start} max={draft.end || undefined} onChange={e => change('start', e.target.value)} /></label>
        <label>종료일<input type="date" value={draft.end} min={draft.start || undefined} onChange={e => change('end', e.target.value)} /></label>
      </div>}
      {choices('count', '분석 횟수', ['전체', '기록 없음', '1건', '2건 이상'])}
      <label>성별<select value={draft.sex} onChange={e => change('sex', e.target.value)}>
        <option>전체</option><option value="여">여성</option><option value="남">남성</option>
      </select></label>
      <label>연령대<select value={draft.age} onChange={e => change('age', e.target.value)}>
        {['전체','60세 미만','60대','70대','80세 이상'].map(age => <option key={age}>{age}</option>)}
      </select></label>
      <footer><button onClick={() => setDraft(allSubjects)}>필터 초기화</button>
        <button className="btn-primary" disabled={!valid} onClick={() => { onApply(draft); dialog.current?.close(); }}>
          {valid ? (open ? subjects.filter(s => matchesSubject(s, draft, today)).length : 0) + '명 보기' : '기간을 확인해 주세요'}
        </button></footer>
    </dialog>
  </>;
}
