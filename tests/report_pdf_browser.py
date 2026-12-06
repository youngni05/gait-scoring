"""Built HappyWalk UI -> synthetic API responses -> actual PDF downloads.

Run after npm run build:mobile with the Playwright dependency from
backend/requirements-e2e.txt. No database, credentials or real participant data.
"""
import json
import os
from datetime import date, timedelta
from pathlib import Path
import unittest
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = 'http://127.0.0.1:5197'
PERSON = dict(id='pdf-person', name='김행복 (합성 검증)', gender='F', birth_date='1948-04-12', height_cm='158')
DOWNLOAD = '보행 분석 보고서 다운로드'


def exam_day(index):
    return (date(2026, 11, 10) + timedelta(days=index)).isoformat()


def fixture(index):
    rid = 'pdf-exam-' + str(index)
    day = exam_day(index)
    clock, steps = 0, []
    for side in ['left', 'right'] * 4:
        start = clock
        clock += 500 + (index * 10 if side == 'left' else 0)
        steps.append(dict(landing_side=side, start_ms=start, stop_ms=clock))
    live = dict(id=rid, subject_id=PERSON['id'], captured_at=day+'T00:00:00+09:00', capture_mode='guided',
                source_sha256=rid, tracking_policy_id='synthetic',
                bridge=dict(sampling=dict(frame_count=150, missing_pose_frames=0)),
                analysis=dict(source_id=rid, provenance=dict(extractor=dict(name='MediaPipe', delegate='CPU')),
                    segments=[dict(segment_id='walk', direction='image_right', start_ms=0, stop_ms=6000,
                        gait=dict(quality_reasons=[], steps=steps),
                        gdi=dict(models=dict(normal100=dict(status='available', value=dict(left=80+index, right=76+index)))))],
                    current_report=dict(segments=[dict(segment_id='walk', metrics=[dict(id='rhythm', evidence=dict(
                        tracking=dict(status='ok', checked_transitions=1, possible_transitions=1,
                                      transitions=[], contact_radius_ms=75)))])])) )
    return dict(id=rid, subjectId=PERSON['id'], live=live, serverState='ready', measuredAt=live['captured_at'],
                captureDay=day, analysisStartedAt=live['captured_at'], dateBasis='capture', ageAtCapture=78, heightAtCapture=158,
                gdi=None, cadence=None, symmetry=None, missing={}, curves={}, fileName='합성 검증')


class PdfDownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print('Starting Playwright PDF download verification', flush=True)
        cls.pw = sync_playwright().start()
        cls.addClassCleanup(cls.pw.stop)
        options = dict(headless=True, timeout=15000)
        if os.getenv('HAPPYWALK_TEST_CHROMIUM'):
            options['executable_path'] = os.environ['HAPPYWALK_TEST_CHROMIUM']
        if os.getenv('HAPPYWALK_TEST_SINGLE_PROCESS') == '1':
            options['args'] = ['--single-process', '--disable-gpu']
        cls.browser = cls.pw.chromium.launch(**options)
        cls.addClassCleanup(cls.browser.close)
        cls.output = ROOT / 'tmp/pdf-completion-verification'
        cls.output.mkdir(parents=True, exist_ok=True)

    def open_subject(self, total, history_failure=False, detail_failure=False, font_failure=False):
        context = self.browser.new_context(viewport=dict(width=390, height=844), accept_downloads=True)
        self.addCleanup(context.close)
        page = context.new_page()
        page.set_default_timeout(15000)
        rows = [fixture(i) for i in range(total, 0, -1)]
        self.assertEqual(len({r['id'] for r in rows}), total)
        requests = []
        summary = dict(id=PERSON['id'], name=PERSON['name'], sex='여', birth=PERSON['birth_date'],
                       heightCm=158, resultCount=total, latestMeasuredAt=exam_day(total) if total else None, recentVisits=[])
        def serve(route):
            path = urlparse(route.request.url).path
            if path.startswith('/api/'):
                requests.append((route.request.method, path))
                if path.endswith('/participant-summaries/'+PERSON['id']):
                    return route.fulfill(json=summary)
                if path.endswith('/participant-summaries'):
                    return route.fulfill(json=[summary])
                if path.endswith('/participants/'+PERSON['id']):
                    return route.fulfill(json=PERSON)
                if '/recordings/pdf-exam-' in path:
                    if detail_failure:
                        return route.fulfill(status=500, json=dict(detail='synthetic unavailable'))
                    return route.fulfill(json=fixture(int(path.rsplit('-', 1)[1])))
                if path.endswith('/recordings'):
                    offset = int(parse_qs(urlparse(route.request.url).query).get('offset', ['0'])[0])
                    return route.fulfill(status=500, json={}) if history_failure else route.fulfill(json=rows[offset:offset+20])
                if path.endswith('/me'):
                    return route.fulfill(json=dict(id='synthetic-user', login_id='PDF 검증'))
                return route.fulfill(status=404, json={})
            asset = (ROOT/'mobile/dist'/(path.lstrip('/') or 'index.html')).resolve()
            if not asset.is_relative_to((ROOT/'mobile/dist').resolve()) or not asset.is_file():
                return route.fulfill(status=404, body='Not found')
            if font_failure and asset.suffix == '.woff2':
                return route.abort()
            return route.fulfill(path=asset)
        page.route(ORIGIN+'/**', serve)
        page.add_init_script("""
          sessionStorage.setItem('team-access-token','synthetic-test-token');
          window.pdfLabels = [];
          const original = CanvasRenderingContext2D.prototype.fillText;
          CanvasRenderingContext2D.prototype.fillText = function(value, ...args) {
            window.pdfLabels.push(String(value));
            return original.call(this, value, ...args);
          };
        """)
        page.goto(ORIGIN+'/#/subjects/'+PERSON['id'])
        expect(page.get_by_role('button', name=DOWNLOAD, exact=True)).to_be_visible()
        return page, requests

    def download(self, page, name, latest=4, button=DOWNLOAD):
        with page.expect_download() as pending:
            page.get_by_role('button', name=button, exact=True).click()
        downloaded = pending.value
        self.assertEqual(downloaded.suggested_filename, f"해피워크_{PERSON['name']}_{exam_day(latest).replace('-', '')}.pdf")
        path = self.output/(name+'.pdf')
        downloaded.save_as(path)
        data = path.read_bytes()
        self.assertTrue(data.startswith(b'%PDF-1.4\n'))
        self.assertTrue(data.rstrip().endswith(b'%%EOF'))
        self.assertIn(b'/DCTDecode', data)
        self.assertIsNone(downloaded.failure())
        expect(page.get_by_role('link', name='PDF 다시 다운로드', exact=True)).to_have_count(0)
        expect(page.locator('a[download]')).to_have_count(0)
        return page.evaluate('window.pdfLabels')

    def test_single_and_four_and_ten_history(self):
        for total, count in [(1,1), (4,4), (14,10), (24,10)]:
            with self.subTest(total=total):
                page, requests = self.open_subject(total)
                labels = self.download(page, f'latest-history-{total}', latest=total)
                self.assertIn(PERSON['name'], labels)
                self.assertIn('REPORT ID  pdf-exam-'+str(total), labels)
                self.assertIn('최근 검사 '+str(count)+'회', labels)
                self.assertIn(f'좌 {80+total:.1f}  /  우 {76+total:.1f}', labels)
                self.assertIn(str(round(60/(.5+total*.005))), labels)
                self.assertIn(f'{total/100:.2f}초', labels)
                self.assertNotIn('분석 소견', labels)
                self.assertNotIn('대상자 ID', labels)
                self.assertNotIn(PERSON['id'], labels)
                self.assertIn('성별', labels)
                self.assertIn('여', labels)
                chart_dates = [x for x in labels if len(x) == 8 and x.startswith(('26.11.', '26.12.'))]
                self.assertEqual(len(chart_dates), count*3)
                expected = [exam_day(i)[2:].replace('-', '.') for i in range(total-count+1, total+1)]
                self.assertEqual(chart_dates, expected*3)
                self.assertTrue(all(method == 'GET' for method, _ in requests), requests)

    def test_history_failure_does_not_export_an_outdated_report(self):
        page, _ = self.open_subject(4, history_failure=True)
        downloads = []
        page.on('download', lambda download: downloads.append(download))
        page.get_by_role('button', name=DOWNLOAD, exact=True).click()
        expect(page.get_by_role('heading', name='다운로드하지 못했습니다')).to_be_visible()
        self.assertEqual(downloads, [])
        page.route('**/participants/pdf-person/recordings?*', lambda route: route.fulfill(json=[fixture(i) for i in range(4,0,-1)]))
        labels = self.download(page, 'history-retry', button='다시 시도')
        self.assertIn('최근 검사 4회', labels)

    def test_detail_failure_does_not_export_stale_values(self):
        page, _ = self.open_subject(4, detail_failure=True)
        downloads = []
        page.on('download', lambda download: downloads.append(download))
        page.get_by_role('button', name=DOWNLOAD, exact=True).click()
        expect(page.get_by_role('heading', name='다운로드하지 못했습니다')).to_be_visible()
        self.assertEqual(downloads, [])
        page.route('**/recordings/pdf-exam-4', lambda route: route.fulfill(json=fixture(4)))
        labels = self.download(page, 'detail-retry', button='다시 시도')
        self.assertIn('좌 84.0  /  우 80.0', labels)

    def test_font_failure_does_not_export_unreadable_korean(self):
        page, _ = self.open_subject(4, font_failure=True)
        downloads = []
        page.on('download', lambda download: downloads.append(download))
        page.get_by_role('button', name=DOWNLOAD, exact=True).click()
        expect(page.get_by_role('heading', name='다운로드하지 못했습니다')).to_be_visible()
        self.assertEqual(downloads, [])
        page.route('**/*.woff2', lambda route: route.fulfill(
            path=ROOT/'mobile/dist/fonts/wanted-sans/WantedSansVariable.woff2'))
        labels = self.download(page, 'font-retry', button='다시 시도')
        self.assertIn(PERSON['name'], labels)

    def test_download_uses_latest_at_click_even_when_subject_summary_is_old(self):
        page, _ = self.open_subject(4)
        page.route('**/participants/pdf-person/recordings?*', lambda route: route.fulfill(json=[fixture(i) for i in range(5,0,-1)]))
        labels = self.download(page, 'latest-at-click', latest=5)
        self.assertIn('REPORT ID  pdf-exam-5', labels)
        self.assertIn('최근 검사 5회', labels)
        self.assertIn('좌 85.0  /  우 81.0', labels)

    def test_download_button_is_below_history_and_absent_from_an_old_result(self):
        page, _ = self.open_subject(14)
        buttons = page.locator('.subject-actions button')
        self.assertEqual(buttons.count(), 3)
        expect(buttons.nth(1)).to_contain_text('이전 결과 조회')
        expect(buttons.nth(2)).to_have_accessible_name(DOWNLOAD)
        expect(page.locator('.splash')).to_have_count(0)
        page.evaluate('document.fonts.ready')
        page.screenshot(path=self.output/'subject-download-button.png', full_page=True)
        page.goto(ORIGIN+'/#/subjects/'+PERSON['id']+'/results/pdf-exam-4')
        expect(page.get_by_role('heading', name='분석 결과지', exact=True)).to_be_visible()
        expect(page.get_by_role('button', name='결과 다운로드', exact=True)).to_have_count(0)
        expect(page.get_by_role('button', name=DOWNLOAD, exact=True)).to_have_count(0)
        page.goto(ORIGIN+'/#/subjects/'+PERSON['id'])
        labels = self.download(page, 'after-old-result', latest=14)
        self.assertIn('REPORT ID  pdf-exam-14', labels)
        self.assertIn('최근 검사 10회', labels)

    def test_chart_dates_use_capture_dates_when_analysis_dates_differ(self):
        page, _ = self.open_subject(4)
        rows = [{**fixture(i), 'captureDay': f'2026-10-{i:02d}'} for i in range(4, 0, -1)]
        page.route('**/participants/pdf-person/recordings?*', lambda route: route.fulfill(json=rows))
        page.route('**/recordings/pdf-exam-4', lambda route: route.fulfill(json=rows[0]))
        labels = self.download(page, 'capture-date-chart')
        chart_dates = [label for label in labels if label.startswith('26.10.')]
        self.assertEqual(chart_dates, ['26.10.01', '26.10.02', '26.10.03', '26.10.04'] * 3)
        self.assertIn('2026.10.04', labels)
        self.assertNotIn(exam_day(4)[2:].replace('-', '.'), labels)

    def test_no_completed_results_does_not_download(self):
        page, _ = self.open_subject(0)
        downloads = []
        page.on('download', lambda download: downloads.append(download))
        page.get_by_role('button', name=DOWNLOAD, exact=True).click()
        expect(page.get_by_text('아직 다운로드할 완료된 분석 결과가 없습니다.', exact=True)).to_be_visible()
        self.assertEqual(downloads, [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
