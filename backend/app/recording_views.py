"""Read projections for the UI; no inference or model parameter changes."""
import math


def legacy_curves(result):
    curves, missing = {}, {}
    for joint in ("hip", "knee", "ankle"):
        graph = getattr(result, joint + "_graph_json", None) if result else None
        if (isinstance(graph, dict) and graph.get("schema_version") == "gait-cycle-degrees-1"
                and all(isinstance(graph.get(side), list) and len(graph[side]) == 51
                        and all(type(v) in (int, float) and math.isfinite(v) for v in graph[side])
                        for side in ("left", "right"))):
            curves[joint] = {side: graph[side] for side in ("left", "right")}
        else:
            missing[joint] = "저장된 그래프가 없습니다." if graph is None else "그래프 축·단위가 확인되지 않아 표시하지 않습니다."
    return curves, missing


# Project only the fields used by the existing visitGdi/walkingEstimate functions.
# Curve arrays and raw coordinates never leave PostgreSQL here.
_PREVIEW = """CASE WHEN r.report_json IS NULL THEN NULL ELSE jsonb_build_object(
         %(identity)s
         'side_review', (SELECT jsonb_build_object('segments', jsonb_object_agg(key, jsonb_build_object('steps', value->'steps')))
              FROM jsonb_each(r.report_json#>'{side_review,segments}')),
         'local_step_intervals_by_segment', r.report_json->'local_step_intervals_by_segment',
         'analysis', jsonb_build_object(%(source)s
           'segments', coalesce((SELECT jsonb_agg(jsonb_build_object(
             'segment_id', s->'segment_id', 'direction', s->'direction',
             'start_ms', s->'start_ms', 'stop_ms', s->'stop_ms',
             'gdi', jsonb_build_object('models', jsonb_build_object('normal100', jsonb_build_object(
               'status', s#>'{gdi,models,normal100,status}', 'value', s#>'{gdi,models,normal100,value}'))
               || CASE WHEN jsonb_typeof(s#>'{gdi,models,n8_s0}') = 'object' THEN jsonb_build_object('n8_s0', jsonb_build_object(
                 'status', s#>'{gdi,models,n8_s0,status}', 'value', s#>'{gdi,models,n8_s0,value}',
                 'model_version', s#>'{gdi,models,n8_s0,model_version}', 'frames_used', s#>'{gdi,models,n8_s0,frames_used}'))
                 ELSE '{}'::jsonb END),
             'gait', jsonb_build_object('method_id', s#>'{gait,method_id}', 'steps', s#>'{gait,steps}', 'quality_reasons', s#>'{gait,quality_reasons}')
           ) ORDER BY ordinal) FROM jsonb_array_elements(coalesce(r.report_json#>'{analysis,segments}', '[]'))
             WITH ORDINALITY AS segments(s, ordinal)), '[]'),
           'current_report', jsonb_build_object('segments', coalesce((SELECT jsonb_agg(jsonb_build_object(
             'segment_id', c->'segment_id',
             'metrics', jsonb_path_query_array(c, '$.metrics[*] ? (@.id == "rhythm")') %(knee)s
           ) ORDER BY ordinal) FROM jsonb_array_elements(coalesce(r.report_json#>'{analysis,current_report,segments}', '[]'))
             WITH ORDINALITY AS reports(c, ordinal)), '[]'))
         ) || CASE WHEN r.report_json#>>'{analysis,gdi,method}' = 'ab-walk-d/1'
           THEN jsonb_build_object('gdi', jsonb_build_object(
             'method', 'ab-walk-d/1', 'model_version', r.report_json#>'{analysis,gdi,model_version}',
             'status', r.report_json#>'{analysis,gdi,status}', 'value', r.report_json#>'{analysis,gdi,value}',
             'window_count', r.report_json#>'{analysis,gdi,window_count}'))
           WHEN jsonb_typeof(r.report_json#>'{analysis,gdi,model_version}') = 'string'
           THEN jsonb_build_object('gdi', jsonb_build_object('model_version', r.report_json#>'{analysis,gdi,model_version}'))
           ELSE '{}'::jsonb END
       ) END"""
_LIST_PREVIEW = _PREVIEW % dict(identity="", source="", knee="")
_VISIT_PREVIEW = _PREVIEW % dict(
    identity="'id', m.id, 'subject_id', m.participant_id, 'captured_at', coalesce(to_jsonb(to_char(m.corrected_capture_at AT TIME ZONE 'Asia/Seoul', 'YYYY-MM-DD\"T\"HH24:MI:SS\"+09:00\"')), r.report_json->'captured_at'), "
    "'source_sha256', r.report_json->'source_sha256',",
    source="'source_id', r.report_json#>'{analysis,source_id}',",
    knee="""|| coalesce((SELECT jsonb_agg(jsonb_build_object('id', 'knee', 'evidence', jsonb_build_object(
           'source_frame_count', k#>'{evidence,source_frame_count}',
           'source_frames_contiguous', k#>'{evidence,source_frames_contiguous}',
           'coverage', k#>'{evidence,coverage}', 'supported_range_deg', k#>'{evidence,supported_range_deg}')))
         FROM jsonb_array_elements(c->'metrics') k WHERE k->>'id' = 'knee'), '[]'::jsonb)""",
)

_SUMMARY_SELECT = """
SELECT m.id, m.participant_id, m.received_at, CAST(m.corrected_capture_at AT TIME ZONE 'Asia/Seoul' AS date) AS corrected_day,
       CASE WHEN m.corrected_capture_at IS NOT NULL THEN m.corrected_capture_age ELSE m.age END AS age, m.analysis_status,
       coalesce(m.corrected_capture_at, CASE WHEN m.analysis_status IS NULL THEN m.analysis_started_at END, m.measured_at) AS measured_at,
       CASE WHEN m.corrected_capture_at IS NOT NULL THEN 'capture'
            WHEN m.analysis_status IS NULL AND m.analysis_started_at IS NOT NULL THEN 'analysis_start'
            WHEN m.analysis_status IS NULL THEN 'legacy_capture' ELSE 'capture' END AS date_basis,
       m.processing_metadata->'height_cm' AS height_cm,
       m.processing_metadata->>'file_name' AS file_name,
       r.gdi_score, r.cadence_spm,
       """ + _LIST_PREVIEW + """ AS preview
FROM gait_measurements m
LEFT JOIN gait_analysis_results r ON r.measurement_id = m.id
WHERE m.participant_id = :participant_id
"""

def summary_sql(sort):
    date_order, id_order = ("ASC NULLS FIRST", "DESC") if sort == "oldest" else ("DESC NULLS LAST", "ASC")
    order = f"measured_at {date_order}, received_at {date_order}, id {id_order}"
    return f"""
WITH page AS (
    {_SUMMARY_SELECT}
    ORDER BY {order}
    LIMIT :limit OFFSET :offset
), totals AS (
    SELECT count(*) AS total FROM gait_measurements WHERE participant_id = :participant_id
)
SELECT totals.total, page.*
FROM totals LEFT JOIN page ON TRUE
ORDER BY {order}
"""

# Only dated, analyzed captures enter the compact subject card. The full history
# remains available separately, including earlier visits outside this window.
RECENT_VISITS_SQL = """
SELECT """ + _VISIT_PREVIEW + """
FROM gait_measurements m
JOIN gait_analysis_results r ON r.measurement_id = m.id
WHERE m.participant_id = :participant_id AND r.report_json IS NOT NULL
  AND (m.corrected_capture_at IS NOT NULL OR r.report_json->>'captured_at' IS NOT NULL)
ORDER BY coalesce(m.corrected_capture_at, m.measured_at) DESC NULLS LAST, m.id
LIMIT 4
"""
