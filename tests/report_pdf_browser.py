"""Built HappyWalk UI -> synthetic API responses -> actual PDF downloads.

Run after npm run build:mobile with the Playwright dependency from
backend/requirements-e2e.txt. No database, credentials or real participant data.
"""
import json
import os
from pathlib import Path
import unittest
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import sync_playwright, expect

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = 'http://127.0.0.1:5197'
PERSON = dict(id='pdf-person', name='김행복 (합성 검증)', gender='F', birth_date='1948-04-12', height_cm='158')


def fixture(index):
    rid = 'pdf-exam-' + str(index)
    day = f'2026-11-{index:02d}'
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
                captureDay=day, dateBasis='capture', ageAtCapture=78, heightAtCapture=158,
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

    def open_report(self, total, selected, history_failure=False, detail_failure=False, font_failure=False):
        context = self.browser.new_context(viewport=dict(width=390, height=844), accept_downloads=True)
        self.addCleanup(context.close)
        page = context.new_page()
        page.set_default_timeout(15000)
        rows = [fixture(i) for i in range(total, 0, -1)]
        self.assertEqual(len({r['id'] for r in rows}), total)
        requests = []
        detail_reads = 0
        def serve(route):
            nonlocal detail_reads
            path = urlparse(route.request.url).path
            if path.startswith('/api/'):
                requests.append((route.request.method, path))
                if path.endswith('/participants/'+PERSON['id']):
                    return route.fulfill(json=PERSON)
                if '/recordings/pdf-exam-' in path:
                    detail_reads += 1
                    if detail_failure and detail_reads > 1:
                        return route.fulfill(status=500, json=dict(detail='synthetic unavailable'))
                    return route.fulfill(json=fixture(selected))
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
        page.goto(ORIGIN+'/#/subjects/'+PERSON['id']+'/results/pdf-exam-'+str(selected))
        expect(page.get_by_role('button', name='결과 다운로드', exact=True)).to_be_visible()
        return page, requests

    def download(self, page, name, button='결과 다운로드'):
        with page.expect_download() as pending:
            page.get_by_role('button', name=button, exact=True).click()
        downloaded = pending.value
        self.assertEqual(downloaded.suggested_filename, '보행 검사 결과 보고서.pdf')
        path = self.output/(name+'.pdf')
        downloaded.save_as(path)
        data = path.read_bytes()
        self.assertTrue(data.startswith(b'%PDF-1.4\n'))
        self.assertTrue(data.rstrip().endswith(b'%%EOF'))
        self.assertIn(b'/DCTDecode', data)
        self.assertIsNone(downloaded.failure())
        return page.evaluate('window.pdfLabels')

    def test_single_and_four_and_ten_history(self):
        for total, selected, count in [(1,1,1), (4,4,4), (14,14,10), (14,4,4), (24,24,10)]:
            with self.subTest(total=total, selected=selected):
                page, requests = self.open_report(total, selected)
                labels = self.download(page, f'history-{total}-selected-{selected}')
                self.assertIn(PERSON['name'], labels)
                self.assertIn('REPORT ID  pdf-exam-'+str(selected), labels)
                self.assertIn('최근 검사 '+str(count)+'회', labels)
                self.assertIn(f'좌 {80+selected:.1f}  /  우 {76+selected:.1f}', labels)
                self.assertIn(str(round(60/(.5+selected*.005))), labels)
                self.assertIn(f'{selected/100:.2f}초', labels)
                self.assertNotIn('분석 소견', labels)
                chart_dates = [x for x in labels if len(x) == 8 and x.startswith('26.11.')]
                self.assertEqual(len(chart_dates), count*3)
                self.assertNotIn('26.11.'+f'{selected+1:02d}', chart_dates)
                self.assertTrue(all(method == 'GET' for method, _ in requests), requests)
                with page.expect_download() as again:
                    page.get_by_role('link', name='PDF 다시 다운로드', exact=True).click()
                self.assertEqual(again.value.suggested_filename, '보행 검사 결과 보고서.pdf')

    def test_history_failure_is_explicit_and_keeps_selected_record(self):
        page, _ = self.open_report(4,4,history_failure=True)
        labels = self.download(page, 'history-unavailable')
        self.assertIn('이전 기록 조회 실패 · 이번 검사만 표시', labels)
        self.assertIn('좌 84.0  /  우 80.0', labels)
        self.assertEqual(sum(x.startswith('26.11.') for x in labels), 3)

    def test_detail_failure_does_not_export_stale_values(self):
        page, _ = self.open_report(4,4,detail_failure=True)
        downloads = []
        page.on('download', lambda download: downloads.append(download))
        page.get_by_role('button', name='결과 다운로드', exact=True).click()
        expect(page.get_by_role('heading', name='다운로드하지 못했습니다')).to_be_visible()
        self.assertEqual(downloads, [])
        page.route('**/recordings/pdf-exam-4', lambda route: route.fulfill(json=fixture(4)))
        labels = self.download(page, 'detail-retry', button='다시 시도')
        self.assertIn('좌 84.0  /  우 80.0', labels)

    def test_font_failure_does_not_export_unreadable_korean(self):
        page, _ = self.open_report(4,4,font_failure=True)
        downloads = []
        page.on('download', lambda download: downloads.append(download))
        page.get_by_role('button', name='결과 다운로드', exact=True).click()
        expect(page.get_by_role('heading', name='다운로드하지 못했습니다')).to_be_visible()
        self.assertEqual(downloads, [])
        page.route('**/*.woff2', lambda route: route.fulfill(
            path=ROOT/'mobile/dist/fonts/wanted-sans/WantedSansVariable.woff2'))
        labels = self.download(page, 'font-retry', button='다시 시도')
        self.assertIn(PERSON['name'], labels)


if __name__ == '__main__':
    unittest.main(verbosity=2)
