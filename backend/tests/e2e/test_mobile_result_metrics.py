"""Render the actual mobile list and report with deterministic recording API responses."""
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import unittest
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit
from urllib.request import urlopen

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[3]


def record(name, intervals):
    steps = []
    clock = 0
    for side, duration in intervals:
        steps.append(dict(landing_side=side, start_ms=clock, stop_ms=clock+duration))
        clock += duration
    segment = dict(segment_id='walk', direction='image_right', start_ms=0, stop_ms=clock,
                   gait=dict(quality_reasons=[], steps=steps))
    tracking = dict(status='ok', transitions=[], possible_transitions=0, checked_transitions=0,
                    contact_radius_ms=75)
    report = dict(segment_id='walk', metrics=[dict(id='rhythm', evidence=dict(tracking=tracking))])
    visit = dict(id=name, subject_id='p1', captured_at='2026-01-01T00:00:00Z',
                 bridge=dict(sampling=dict(frame_count=60, missing_pose_frames=0)),
                 analysis=dict(segments=[segment], current_report=dict(segments=[report])))
    # An old non-null symmetry field must never be mistaken for a time in seconds.
    row = dict(id=name, subjectId='p1', fileName=name, measuredAt=visit['captured_at'],
               serverState='ready', symmetry=8.1, gdi=None, cadence=None, curves={}, missing={},
               ageAtCapture=None, heightAtCapture=None)
    return dict(**row, preview=visit), dict(**row, live=visit)


class MobileResultMetricTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        cls.ui = f'http://127.0.0.1:{port}'
        log = tempfile.TemporaryFile()
        cls.addClassCleanup(log.close)
        server = subprocess.Popen(
            ['node', 'node_modules/vite/bin/vite.js', 'mobile', '--host', '127.0.0.1',
             '--port', str(port), '--strictPort'], cwd=ROOT,
            env={**os.environ, 'VITE_TEAM_API_BASE': cls.ui+'/api'},
            stdout=log, stderr=subprocess.STDOUT)
        cls.addClassCleanup(server.wait, timeout=10)
        cls.addClassCleanup(server.terminate)
        deadline = time.monotonic()+30
        while True:
            try:
                with urlopen(cls.ui, timeout=1) as response:
                    if response.status == 200:
                        break
            except (URLError, TimeoutError):
                pass
            if server.poll() is not None or time.monotonic() >= deadline:
                log.seek(0)
                raise RuntimeError('Vite could not serve the mobile entry point: '+log.read().decode(errors='replace'))
            time.sleep(.1)
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(channel=os.environ.get('PLAYWRIGHT_CHROMIUM_CHANNEL'))
        cls.addClassCleanup(cls.browser.close)

    def setUp(self):
        self.page = self.browser.new_page(viewport=dict(width=390, height=844))
        self.addCleanup(self.page.close)

    def test_capture_sort_preserves_time_while_cards_show_only_korean_day(self):
        rows = [dict(id=name, name=name, birth='', sex=None, heightCm=None,
                     isFavorite=favorite, latestCapturedAt=stamp, latestMeasuredAt="2026-12-01T00:00:00Z", resultCount=1) for name, stamp, favorite in [
                         ('김오전', '2026-12-04T09:00:00+09:00', False),
                         ('이오후', '2026-12-04T07:00:00Z', False),  # 16:00 on the same Korean day
                         ('홍미상', None, True)]]
        self.page.route('**/api/team/participant-summaries', lambda route: route.fulfill(json=rows))
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects')
        sort = self.page.get_by_role('combobox', name='목록 정렬')
        cards = self.page.locator('.subject-cards .list-btn')
        expect(sort).to_have_value('name')
        expect(cards).to_contain_text(['홍미상', '김오전', '이오후'])
        sort.select_option('recent')
        expect(cards).to_contain_text(['이오후', '김오전', '홍미상'])
        sort.select_option('old')
        expect(cards).to_contain_text(['김오전', '이오후', '홍미상'])
        expect(cards.first).to_contain_text('최근 촬영일 2026.12.04')
        expect(cards.first).not_to_contain_text('09:00')
        expect(cards.last).to_contain_text('결과 1건')
        expect(cards.last).not_to_contain_text('촬영일 미확인')
        self.page.get_by_role('button', name='필터', exact=True).click()
        dialog = self.page.get_by_role('dialog')
        dialog.get_by_text('직접 지정', exact=True).click()
        dialog.get_by_label('시작일').fill('2026-12-04')
        dialog.get_by_label('종료일').fill('2026-12-04')
        dialog.get_by_role('button', name='2명 보기').click()
        expect(cards).to_have_count(2)
        expect(cards).to_contain_text(['김오전', '이오후'])

    def test_age_sort_uses_displayed_age_and_puts_unknown_birth_last(self):
        rows = [dict(id=name, name=name, birth=birth, isFavorite=favorite, latestCapturedAt=stamp,
                     resultCount=0) for name, birth, favorite, stamp in [
            ('가동갑', '1980-05-02', False, None), ('나동갑', '1980-06-01', False, None),
            ('다어림', '2000-01-01', True, None), ('라연장', '1950-01-01', False, '2025-01-01'),
            ('마미상', '', True, '2026-01-01')]]
        self.page.clock.set_fixed_time('2026-08-01T00:00:00Z')
        self.page.route('**/api/team/participant-summaries', lambda route: route.fulfill(json=rows))
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects')
        sort = self.page.get_by_role('combobox', name='목록 정렬')
        expect(sort).to_have_value('name')
        expect(sort.get_by_role('option')).to_have_text(['이름순', '나이순', '최근 촬영 순', '오래된 촬영 순'])
        expect(self.page.get_by_text('촬영일 미확인', exact=False)).to_have_count(0)
        expect(self.page.get_by_text('분석 결과 없음', exact=False)).to_have_count(0)
        sort.select_option('age')
        expect(self.page.locator('.subject-cards .list-btn')).to_contain_text(
            ['라연장', '가동갑', '나동갑', '다어림', '마미상'])

    def test_age_filter_and_cards_use_korean_birthday_on_a_device_still_on_previous_day(self):
        page = self.browser.new_page(timezone_id='America/Los_Angeles', viewport=dict(width=390, height=844))
        self.addCleanup(page.close)
        page.clock.set_fixed_time('2026-12-04T16:00:00Z')
        rows = [dict(id=name, name=name, birth=birth, sex=None, heightCm=None,
                     latestMeasuredAt=None, latestCapturedAt=None, resultCount=0) for name, birth in [
                         ('오늘생일', '1956-12-05'), ('내일생일', '1956-12-06')]]
        page.route('**/api/team/participant-summaries', lambda route: route.fulfill(json=rows))
        page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        page.goto(self.ui+'/#/subjects')
        self.assertEqual(page.evaluate('new Date().getDate()'), 4)
        cards = page.locator('.subject-cards .list-btn')
        expect(cards.filter(has_text='오늘생일')).to_contain_text('70세')
        expect(cards.filter(has_text='내일생일')).to_contain_text('69세')
        for band, name, age in [('70대', '오늘생일', '70세'), ('60대', '내일생일', '69세')]:
            page.get_by_role('button', name='필터', exact=False).click()
            dialog = page.get_by_role('dialog')
            dialog.get_by_label('연령대').select_option(band)
            dialog.get_by_role('button', name='1명 보기').click()
            expect(cards).to_have_count(1)
            expect(cards).to_contain_text(name)
            expect(cards).to_contain_text(age)

    def test_old_server_capture_summary_reads_all_pages_and_never_uses_analysis_time(self):
        rows = [dict(id=name, name=name, birth='', sex=None, heightCm=None, resultCount=1,
                     latestMeasuredAt='2026-12-04T09:00:00Z') for name in ['p1', 'p2', 'p3']]
        self.page.route('**/api/team/participant-summaries', lambda r: r.fulfill(json=rows))
        records = [dict(id=str(i), dateBasis='legacy_capture', measuredAt='2026-04-01T00:00:00+09:00')
                   for i in range(20)]
        records.append(dict(id='corrected', dateBasis='capture', captureDay='2026-04-07', measuredAt='2026-04-07T09:00:00+09:00'))
        def summaries(route):
            offset = int(parse_qs(urlsplit(route.request.url).query)['offset'][0])
            items = records if '/p1/' in route.request.url else [
                dict(id='analysis-only', dateBasis='analysis_start', measuredAt=rows[1]['latestMeasuredAt'])]
            if '/p3/' in route.request.url:
                items = [dict(id='late', dateBasis='legacy_capture', measuredAt='2026-04-07T07:00:00Z')]
            route.fulfill(json=dict(offset=offset, limit=20, total=len(items), items=items[offset:offset+20]))
        self.page.route('**/recording-summaries?*', summaries)
        self.page.route('**/recordings/analysis-only', lambda r: r.fulfill(json=dict(
            id='analysis-only', subjectId='p2', serverState='legacy', captureDay=None, curves={}, missing={})))
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects')
        cards = self.page.locator('.subject-cards .list-btn')
        expect(cards.filter(has_text='p1')).to_contain_text('최근 촬영일 2026.04.07')
        expect(cards.filter(has_text='p2')).to_contain_text('결과 1건')
        expect(cards.filter(has_text='p2')).not_to_contain_text('촬영일 미확인')
        self.page.get_by_role('combobox', name='목록 정렬').select_option('old')
        expect(cards).to_contain_text(['p1', 'p3', 'p2'])
        self.page.get_by_role('combobox', name='목록 정렬').select_option('recent')
        expect(cards).to_contain_text(['p3', 'p1', 'p2'])

    def test_old_server_deletion_reloads_only_the_affected_subject(self):
        rows = [dict(id=id, name=id, birth='', sex=None, heightCm=None, resultCount=1)
                for id in ['affected', 'healthy']]
        requests = []
        def participants(route):
            requests.append('participants')
            route.fulfill(json=rows)
        def summaries(route):
            id = urlsplit(route.request.url).path.split('/')[-2]
            offset = int(parse_qs(urlsplit(route.request.url).query)['offset'][0])
            requests.append((id, offset))
            if id == 'affected' and requests.count((id, 0)) == 1:
                items = [dict(id='stale', dateBasis='capture', measuredAt='2026-06-10')] if offset == 0 else [dict(id='deleted')]
                total = 2
            else:
                day = '2026-06-01' if id == 'affected' else '2026-06-05'
                items, total = [dict(id=id+'-remaining', dateBasis='capture', measuredAt=day)], 1
            route.fulfill(json=dict(offset=offset, limit=20, total=total, items=items))
        self.page.route('**/api/team/participant-summaries', participants)
        self.page.route('**/recording-summaries?*', summaries)
        def deleted(route):
            requests.append('deleted')
            route.fulfill(status=404, json=dict(detail='Measurement not found'))
        self.page.route('**/recordings/deleted', deleted)
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects')
        cards = self.page.locator('.subject-cards .list-btn')
        expect(cards.filter(has_text='affected')).to_contain_text('최근 촬영일 2026.06.01')
        expect(cards.filter(has_text='healthy')).to_contain_text('최근 촬영일 2026.06.05')
        self.page.get_by_role('combobox', name='목록 정렬').select_option('recent')
        expect(cards).to_contain_text(['healthy', 'affected'])
        # Mount may start and cancel a list request before the summaries arrive.
        self.assertNotIn('participants', requests[requests.index('deleted') + 1:])
        self.assertCountEqual([r for r in requests if isinstance(r, tuple)],
                              [('affected', 0), ('affected', 1), ('affected', 0), ('healthy', 0)])

    def test_old_server_sorts_same_day_by_report_capture_time(self):
        stamps = {'morning': '2026-06-09T23:15:00Z', 'afternoon': '2026-06-10T16:45:00+09:00'}
        rows = [dict(id=id, name=id, birth='', sex=None, heightCm=None, resultCount=1) for id in stamps]
        self.page.route('**/api/team/participant-summaries', lambda route: route.fulfill(json=rows))

        def summaries(route):
            id = urlsplit(route.request.url).path.split('/')[-2]
            route.fulfill(json=dict(offset=0, limit=20, total=1, items=[
                dict(id=id, dateBasis='analysis_start', measuredAt='2026-07-01T12:00:00Z')]))

        def detail(route):
            id = urlsplit(route.request.url).path.split('/')[-1]
            report = dict(record=dict(captured_at=stamps[id])) if id == 'morning' else dict(captured_at=stamps[id])
            route.fulfill(json=dict(id=id, subjectId=id, serverState='legacy', live=report, curves={}, missing={},
                                    dateBasis='analysis_start', captureDay='2026-06-10', measuredAt='2026-07-01T12:00:00Z'))

        self.page.route('**/recording-summaries?*', summaries)
        self.page.route('**/api/team/recordings/*', detail)
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects')
        cards = self.page.locator('.subject-cards .list-btn')
        sort = self.page.get_by_role('combobox', name='목록 정렬')
        sort.select_option('old')
        expect(cards).to_contain_text(['morning', 'afternoon'])
        sort.select_option('recent')
        expect(cards).to_contain_text(['afternoon', 'morning'])
        for card in cards.all():
            expect(card).to_contain_text('최근 촬영일 2026.06.10')

    def test_old_server_second_deletion_keeps_latest_record_at_page_boundary(self):
        rows = [dict(id=id, name=id, birth='', sex=None, heightCm=None, resultCount=1) for id in ['affected', 'healthy']]
        records = [dict(id='first'), dict(id='second')] + [
            dict(id=str(i), dateBasis='capture', measuredAt='2026-06-01') for i in range(19)
        ] + [dict(id='boundary', dateBasis='capture', measuredAt='2026-06-12')]
        deleted_ids, healthy_offsets = [], []
        self.page.route('**/api/team/participant-summaries', lambda route: route.fulfill(json=rows))

        def summaries(route):
            offset = int(parse_qs(urlsplit(route.request.url).query)['offset'][0])
            items = records
            if '/healthy/' in route.request.url:
                items = [dict(id='stable', dateBasis='capture', measuredAt='2026-06-05')]
                healthy_offsets.append(offset)
            route.fulfill(json=dict(offset=offset, limit=20, total=len(items), items=items[offset:offset+20]))

        def deleted(route):
            id = urlsplit(route.request.url).path.split('/')[-1]
            deleted_ids.append(id)
            records.remove(dict(id=id))
            route.fulfill(status=404, json=dict(detail='Measurement not found'))

        self.page.route('**/recording-summaries?*', summaries)
        self.page.route('**/api/team/recordings/*', deleted)
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects')
        cards = self.page.locator('.subject-cards .list-btn')
        expect(cards.filter(has_text='affected')).to_contain_text('최근 촬영일 2026.06.12')
        self.page.get_by_role('combobox', name='목록 정렬').select_option('recent')
        expect(cards).to_contain_text(['affected', 'healthy'])
        self.assertEqual(deleted_ids, ['first', 'second'])
        self.assertEqual(healthy_offsets, [0])

    def test_old_server_total_shrinks_between_pages_without_detail_404(self):
        rows = [dict(id=id, name=id, birth='', sex=None, heightCm=None, resultCount=1)
                for id in ['affected', 'healthy']]
        records = [dict(id=str(i), dateBasis='capture', measuredAt='2026-06-01') for i in range(21)]
        records[0]['measuredAt'] = '2026-06-30'
        records[-1]['measuredAt'] = '2026-06-12'
        calls = []

        def participants(route):
            calls.append('participants')
            route.fulfill(json=rows)

        def summaries(route):
            id = urlsplit(route.request.url).path.split('/')[-2]
            offset = int(parse_qs(urlsplit(route.request.url).query)['offset'][0])
            calls.append((id, offset))
            if id == 'affected' and offset == 20 and len(records) == 21:
                records.pop(0)
            items = records if id == 'affected' else [dict(id='stable', dateBasis='capture', measuredAt='2026-06-05')]
            route.fulfill(status=200, json=dict(offset=offset, limit=20, total=len(items), items=items[offset:offset+20]))

        self.page.on('request', lambda req: calls.append('detail') if '/team/recordings/' in req.url else None)
        self.page.route('**/api/team/participant-summaries', participants)
        self.page.route('**/recording-summaries?*', summaries)
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects')
        cards = self.page.locator('.subject-cards .list-btn')
        expect(cards.filter(has_text='affected')).to_contain_text('최근 촬영일 2026.06.12')
        expect(cards.filter(has_text='healthy')).to_contain_text('최근 촬영일 2026.06.05')
        self.assertEqual([c[1] for c in calls if isinstance(c, tuple) and c[0] == 'affected'], [0, 20, 0])
        self.assertEqual(calls.count(('healthy', 0)), 1)
        self.assertNotIn('participants', calls[calls.index(('affected', 20)) + 1:])
        self.assertNotIn('detail', calls)

    def open_sort_list(self, supported):
        rows = []
        for day in ['02', '01']:
            summary, _ = record('r'+day, [])
            summary['measuredAt'] = f'2026-01-{day}T12:00:00Z'
            rows.append(summary)
        pending = []
        requested_sorts = []

        def summaries(route):
            sort = parse_qs(urlsplit(route.request.url).query)['sort'][0]
            requested_sorts.append(sort)
            body = dict(items=rows, total=2, offset=0, limit=20)
            if supported:
                body['sort'] = sort
                if sort == 'oldest':
                    body['items'] = rows[::-1]
                    pending.append((route, body))
                    return
            route.fulfill(json=body)

        self.page.route('**/api/team/participants/p1/recording-summaries?*', summaries)
        self.page.route('**/api/participants/p1', lambda route: route.fulfill(
            json=dict(id='p1', name='합성 대상자', gender='F', birth_date=None, height_cm=None)))
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects/p1/results')
        return pending, requested_sorts

    def test_legacy_server_only_offers_newest_sort(self):
        _, requested_sorts = self.open_sort_list(supported=False)
        sort = self.page.get_by_role('combobox', name='결과 정렬')
        cards = self.page.locator('.record-btn')
        expect(sort.get_by_role('option', name='오래된 순')).to_have_js_property('disabled', True)
        expect(self.page.get_by_text('현재 서버에서는 최신순으로만 조회할 수 있습니다.')).to_be_visible()
        self.assertTrue(requested_sorts)
        self.assertEqual(set(requested_sorts), {'newest'})
        before_keypress = requested_sorts.copy()
        sort.focus()
        sort.press('ArrowDown')
        expect(sort).to_have_value('newest')
        expect(cards.first).to_contain_text('2026.01.02')
        expect(cards.first).not_to_contain_text('오후')
        expect(cards.last).not_to_contain_text('측정', use_inner_text=True)
        expect(cards.last).to_contain_text('2026.01.01')
        expect(cards.first.get_by_text('최신', exact=True)).to_be_visible()
        expect(cards.last.get_by_text('최신', exact=True)).to_have_count(0)
        self.assertEqual(requested_sorts, before_keypress)

    def test_keyboard_sort_keeps_focus_while_loading_and_after_results_arrive(self):
        pending, _ = self.open_sort_list(supported=True)
        sort = self.page.get_by_role('combobox', name='결과 정렬')
        cards = self.page.locator('.record-btn')
        expect(cards.first).to_contain_text('2026.01.02')
        sort.focus()
        with self.page.expect_request('**/recording-summaries?*sort=oldest*'):
            sort.press('ArrowDown')
        expect(sort).to_be_focused()
        expect(sort).to_have_value('newest')
        expect(cards.first).to_contain_text('2026.01.02')
        route, body = pending.pop()
        route.fulfill(json=body)
        expect(cards.first).to_contain_text('2026.01.01')
        expect(cards.last).to_contain_text('2026.01.02')
        expect(cards.first.get_by_text('최신', exact=True)).to_have_count(0)
        expect(cards.last.get_by_text('최신', exact=True)).to_be_visible()
        expect(sort).to_have_value('oldest')
        expect(sort).to_be_focused()

    def test_favorite_order_changes_only_after_reload(self):
        rows = [dict(id=name, name=name, birth='', latestMeasuredAt=None, latestCapturedAt=None, resultCount=0, isFavorite=False)
                for name in ('김민수', '김영수', '박지수')]
        self.page.route('**/api/team/participant-summaries', lambda route: route.fulfill(json=rows))

        def save(route):
            rows[1]['isFavorite'] = route.request.method == 'PUT'
            route.fulfill(status=204)

        self.page.route('**/favorite', save)
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects')
        cards = self.page.locator('.subject-cards .list-btn')
        self.page.get_by_role('searchbox').fill('김')
        expect(cards).to_have_count(2)
        star = self.page.get_by_role('button', name='김영수 즐겨찾기')
        star.click()
        expect(star).to_have_attribute('aria-pressed', 'true')
        expect(cards.first).to_contain_text('김민수')
        self.page.reload()
        expect(cards).to_have_count(3)
        expect(cards.first).to_contain_text('김영수')
        expect(star).to_have_attribute('aria-pressed', 'true')
        star.click()
        expect(star).to_have_attribute('aria-pressed', 'false')
        expect(cards.first).to_contain_text('김영수')
        self.page.reload()
        expect(star).to_have_attribute('aria-pressed', 'false')
        expect(cards.first).to_contain_text('김민수')

    def test_namesakes_keep_their_identity_through_search_and_detail(self):
        examples = [
            ('abcdef10', ' 김민수 ', '1954-03-12'),
            ('abcdef20', '김민수', '1954-03-12'),
            ('11111111', '김민지', '1954-03-12'),
            ('22222222', '박영수', ''),
            ('33333333', '박영수', '1952-11-03'),
            ('44444444', '이정희', '1958-06-21'),
            ('55555555', '이정희', '1958-06-22'),
            ('66666666', '김민수', '1954-03-13'),
        ]
        rows = [dict(id=prefix+'-0000-4000-8000-000000000001', name=name, birth=birth,
                     sex=None, heightCm=None, latestMeasuredAt=None, latestCapturedAt=None, resultCount=0)
                for prefix, name, birth in examples]
        self.page.route('**/api/team/participant-summaries', lambda route: route.fulfill(json=rows))
        self.page.route('**/api/team/participant-summaries/'+rows[1]['id'],
                        lambda route: route.fulfill(json=rows[1]))
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects')
        cards = self.page.locator('.subject-cards .list-btn')
        expect(cards).to_have_count(8)
        expect(cards.filter(has_text='대상자 코드 ABCDEF1')).to_contain_text('생년월일 1954.03.12')
        expect(cards.filter(has_text='대상자 코드 ABCDEF2')).to_contain_text('생년월일 1954.03.12')
        expect(cards.filter(has_text='김민지')).not_to_contain_text('생년월일')
        expect(cards.filter(has_text='대상자 코드 222222')).to_contain_text('생년월일 미등록')
        for name, day in [('박영수', '1952.11.03'), ('이정희', '1958.06.21'),
                          ('이정희', '1958.06.22'), ('김민수', '1954.03.13')]:
            card = cards.filter(has_text='생년월일 '+day)
            expect(card).to_contain_text(name)
            expect(card).not_to_contain_text('대상자 코드')
        self.page.get_by_role('searchbox').fill('김')
        expect(cards).to_have_count(4)
        expect(self.page.get_by_text('총 4명', exact=True)).to_be_visible()
        expect(cards.last).to_contain_text('김민지')
        self.page.get_by_role('button', name='검색어 지우기').click()
        expect(cards).to_have_count(8)
        cards.filter(has_text='ABCDEF2').click()
        self.page.wait_for_url('**#/subjects/'+rows[1]['id'])
        self.page.reload()
        expect(self.page.locator('.subject-identity-head .subject-code')).to_have_text('ABCDEF2')
        expect(self.page.locator('.subject-facts')).not_to_contain_text('대상자 코드')

    def test_all_subject_codes_appear_beside_names_on_detail(self):
        examples = [
            ('46c85900', '김지환', '2003-01-28', '46C859'),
            ('abcdef10', '김민수', '1954-03-12', 'ABCDEF1'),
            ('abcdef20', '박영수', '', 'ABCDEF2'),
            ('11111111', '이정희', '1958-06-21', '111111'),
            ('22222222', '이정희', '1958-06-22', '222222'),
            ('33333333', '가나다라마바사아자차카타파하가나다라마바사아자차카타파하', '', '333333'),
        ]
        rows = [dict(id=prefix+'-0000-4000-8000-000000000001', name=name, birth=birth,
                     sex='남', heightCm=180, latestMeasuredAt=None, latestCapturedAt=None, resultCount=0)
                for prefix, name, birth, _ in examples]
        listing = '**/api/team/participant-summaries'
        self.page.route(listing, lambda route: route.fulfill(json=rows))
        self.page.route(listing+'/*', lambda route: route.fulfill(
            json=next(row for row in rows if row['id'] == route.request.url.rsplit('/', 1)[1])))
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        for index, row in enumerate(rows):
            with self.subTest(name=row['name']):
                self.page.set_viewport_size(dict(width=320 if index == len(rows)-1 else 390, height=844))
                self.page.goto(self.ui+'/#/subjects/'+row['id'])
                code = self.page.locator('.subject-identity-head .subject-code')
                expect(code).to_have_text(examples[index][3])
                expect(code).to_have_attribute('aria-label', '대상자 코드 '+examples[index][3])
                expect(self.page.locator('.subject-facts > div')).to_have_count(4)
                expect(self.page.get_by_role('button', name='대상자 정보 수정')).to_be_visible()
                self.assertTrue(self.page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'))
                if index == 0:
                    heading = self.page.get_by_role('heading', name=row['name']).bounding_box()
                    code_box = code.bounding_box()
                    self.assertGreater(code_box['x'], heading['x']+heading['width'])
                    self.assertLess(abs((code_box['y']+code_box['height']/2)-(heading['y']+heading['height']/2)), 4)
                if index in (0, len(rows)-1):
                    expect(self.page.locator('.splash')).to_have_count(0)
                    self.page.evaluate('document.fonts.ready')
                    output = ROOT/'mobile/local-output'
                    output.mkdir(parents=True, exist_ok=True)
                    self.page.screenshot(path=str(output/f'subject-code-{index}.png'), full_page=True)

    def test_detail_stays_visible_when_namesake_lookup_fails(self):
        subject = dict(id='abcdef10-0000-4000-8000-000000000001', name='김민수', birth='',
                       sex=None, heightCm=None, latestMeasuredAt=None, latestCapturedAt=None, resultCount=0)
        namesake = dict(subject, id='12345678-0000-4000-8000-000000000002')
        details = []

        def detail(route):
            details.append(route.request.url)
            route.fulfill(json=subject)

        listing = '**/api/team/participant-summaries'
        self.page.route(listing+'/'+subject['id'], detail)
        self.page.route(listing, lambda route: route.fulfill(status=503, json={}))
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects/'+subject['id'])
        expect(self.page.get_by_role('heading', name=subject['name'])).to_be_visible()
        expect(self.page.get_by_text('대상자 코드를 불러오지 못했어요.')).to_be_visible()
        request_count = len(details)
        self.page.unroute(listing)
        self.page.route(listing, lambda route: route.fulfill(json=[subject, namesake]))
        self.page.get_by_role('button', name='대상자 코드 다시 불러오기').click()
        expect(self.page.get_by_text('ABCDEF', exact=True)).to_be_visible()
        expect(self.page.get_by_text('대상자 코드를 불러오지 못했어요.')).to_have_count(0)
        self.assertEqual(len(details), request_count)

    def test_recording_list_and_detail_agree_on_unsigned_seconds_zero_and_missing(self):
        samples = [
            ('negative', [('left', 350), ('right', 500)]*2, '0.15'),
            ('zero', [('left', 500), ('right', 500)]*2, '0.00'),
            ('one-sided', [('left', 500)]*4, None),
        ]
        summaries = []
        details = {}
        for name, intervals, _ in samples:
            summary, details[name] = record(name, intervals)
            summaries.append(summary)
        self.page.route('**/api/team/recordings/*', lambda route: route.fulfill(
            json=details[route.request.url.rsplit('/', 1)[-1]]))
        self.page.route('**/api/team/participants/p1/recording-summaries?*', lambda route: route.fulfill(
            json=dict(items=summaries, limit=20, offset=0, total=len(summaries))))
        self.page.route('**/api/participants/p1', lambda route: route.fulfill(
            json=dict(id='p1', name='합성 대상자', gender='F', birth_date=None, height_cm=None)))
        self.page.add_init_script("sessionStorage.setItem('team-access-token','synthetic-test')")
        self.page.goto(self.ui+'/#/subjects/p1/results')
        cards = self.page.locator('.record-btn')
        expect(cards).to_have_count(len(samples))
        for index, (name, _, expected) in enumerate(samples):
            with self.subTest(name=name):
                item = cards.nth(index)
                metric = item.locator('.metric-grid3 > div').filter(
                    has=self.page.get_by_text('좌우 걸음 시간 차', exact=True))
                expect(metric.locator('.v')).to_have_text(expected+'초' if expected else '—')
                item.click()
                self.page.wait_for_url('**#/subjects/p1/results/'+name)
                timing = self.page.locator('.ov-rows dt').filter(has_text='좌우 걸음 시간')
                if expected is None:
                    expect(timing.locator('small')).to_have_text('한 걸음 평균')
                    expect(self.page.locator('.ov-rows .lr .right').first).to_contain_text('—')
                else:
                    expect(timing.locator('small')).to_have_text('차이 '+expected+'초')
                self.page.go_back()

    def test_file_date_prefills_missing_capture_day_and_remains_editable(self):
        self.page.goto(self.ui+'/?demo=ui#/login')
        self.page.get_by_label('아이디', exact=True).fill('demo')
        self.page.get_by_label('비밀번호', exact=True).fill('demo')
        self.page.get_by_role('button', name='로그인', exact=True).click()
        self.page.wait_for_url('**#/subjects')
        self.page.evaluate("location.hash='/subjects/s1/analyze'")
        picker = self.page.locator('input[type=file]')
        # 15:30 UTC falls on the next calendar day in Korea.
        picker.evaluate("""input => {
          const file = new File([new Uint8Array(8)], 'undated.mp4',
                                {type:'video/mp4', lastModified:Date.parse('2025-06-09T15:30:00Z')});
          const data = new DataTransfer();
          data.items.add(file);
          input.files = data.files;
          input.dispatchEvent(new Event('change', {bubbles:true}));
        }""")
        field = self.page.get_by_label('촬영일', exact=True)
        expect(field).to_have_text('2025.06.10')
        expect(self.page.get_by_text('파일 날짜', exact=True).locator('+ dd')).to_have_text('2025.06.10')
        field.click()
        self.page.get_by_role('button', name='2025-06-08', exact=True).click()
        expect(field).to_have_text('2025.06.08')
        field.click()
        self.page.get_by_role('button', name='선택 해제').click()
        expect(field).to_have_text('촬영일 선택')

    def test_file_pick_shows_date_before_metadata_finishes(self):
        self.page.route('**/src/pose/browser-video-source.ts*', lambda route: route.fulfill(
            content_type='application/javascript',
            body="export class BrowserVideoSource {} "
                 "export function readCaptureTime(){return new Promise(r=>window.finishDateRead=r)}"))
        self.page.goto(self.ui+'/?demo=ui#/login')
        self.page.get_by_label('아이디', exact=True).fill('demo')
        self.page.get_by_label('비밀번호', exact=True).fill('demo')
        self.page.get_by_role('button', name='로그인', exact=True).click()
        self.page.wait_for_url('**#/subjects')
        self.page.evaluate("location.hash='/subjects/s1/analyze'")
        field = self.page.get_by_label('촬영일', exact=True)
        start = self.page.get_by_role('button', name='분석 시작', exact=True)
        for action, stamp, expected in [
            ('auto', None, '2025.06.10'),
            ('auto', '2025-06-07T08:15:00+09:00', '2025.06.07'),
            ('edit', '2025-06-07T08:15:00+09:00', '2025.06.08'),
            ('clear', '2025-06-07T08:15:00+09:00', '촬영일 선택'),
        ]:
            with self.subTest(action=action, stamp=stamp):
                self.page.locator('input[type=file]').evaluate("""input => {
                  const data = new DataTransfer();
                  data.items.add(new File([new Uint8Array(8)], 'selected.mp4',
                      {type:'video/mp4', lastModified:Date.parse('2025-06-09T15:30:00Z')}));
                  input.files = data.files;
                  input.dispatchEvent(new Event('change', {bubbles:true}));
                }""")
                expect(start).to_be_disabled()
                expect(field).to_have_text('2025.06.10')
                if action != 'auto':
                    field.click()
                    label = '2025-06-08' if action == 'edit' else '선택 해제'
                    self.page.get_by_role('button', name=label, exact=True).click()
                self.page.evaluate('stamp => window.finishDateRead(stamp)', stamp)
                expect(start).to_be_enabled()
                expect(field).to_have_text(expected)

    def test_demo_keeps_its_original_symmetry_metric(self):
        self.page.goto(self.ui+'/?demo=ui#/login')
        self.page.get_by_label('아이디', exact=True).fill('demo')
        self.page.get_by_label('비밀번호', exact=True).fill('demo')
        self.page.get_by_role('button', name='로그인', exact=True).click()
        self.page.wait_for_url('**#/subjects')
        self.page.evaluate("location.hash='/subjects/s1/results'")
        item = self.page.locator('.record-btn').first
        metric = item.locator('.metric-grid3 > div').filter(has=self.page.get_by_text('좌우 대칭', exact=True))
        expect(metric.locator('.v')).to_have_text('8.1')
        item.click()
        symmetry = self.page.locator('.card').filter(has=self.page.get_by_role('button', name='계산 방식 보기'))
        expect(symmetry.get_by_text('8.1', exact=True)).to_be_visible()
        expect(symmetry.get_by_text('단위 확정 예정', exact=True)).to_be_visible()
