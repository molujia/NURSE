"""Build shared method inputs from observed SREGym records."""

import json
import warnings
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

PHASES = ('healthy-train', 'normal', 'incident')


def load_json(root, name):
    return json.loads((root / name).read_text(encoding='utf-8'))


def merge_metric_groups(result, samples):
    """Preserve registered metric families, including those with no observed series."""
    for metric, rows in samples.items():
        family = result.setdefault(metric, {})
        for row in rows:
            key = tuple(sorted(row['metric'].items()))
            family.setdefault(key, {}).update(row['values'])


def attributes(pairs):
    return {row['key']: next(iter(row['value'].values()), None) for row in pairs}


def span_groups(chunks, *, completed_window=None):
    output = defaultdict(dict)
    for group in chunks:
        resource = attributes(group.get('resource', {}).get('attributes', []))
        service = resource.get('service.name')
        if not service:
            continue
        for scope in group.get('scopeSpans', []):
            for span in scope.get('spans', []):
                fields = attributes(span.get('attributes', []))
                start = int(span['startTimeUnixNano']) / 1e9
                end = int(span['endTimeUnixNano']) / 1e9
                if completed_window is not None:
                    lo, hi = completed_window
                    if not lo <= start <= end < hi:
                        continue
                code = fields.get('http.response.status_code', fields.get('http.status_code', 0))
                is_error = int(code or 0) >= 400 or str(span.get('status', {}).get('code')) in {
                    '2', 'STATUS_CODE_ERROR',
                }
                output[span['traceId']][span['spanId']] = {
                    'id': span['spanId'], 'parent': span.get('parentSpanId'), 'service': service,
                    'pod': resource.get('k8s.pod.name'), 'uid': resource.get('k8s.pod.uid'),
                    'name': span['name'], 'time': start, 'elapsed': max(0, end - start),
                    'error': int(is_error), 'http': int(code or 0),
                }
    return list(output.values())


@dataclass
class Case:
    services: tuple
    features: tuple
    X: dict
    metrics_observed: dict
    traces: dict
    graph: np.ndarray
    time: dict
    coverage: dict


def prepare(root, *, completed_spans_only=False):
    windows = {p: load_json(root, p + '-http.json') for p in PHASES}
    step = load_json(root, 'window.json')['metric_step']
    pods = {pod: row for p in PHASES
            for pod, row in load_json(root, p + '-pods.json').items() if row['service']}
    services = tuple(sorted({v['service'] for v in pods.values()}))
    if not services:
        raise ValueError('no SREGym deployment identities')
    ids = {name: i for i, name in enumerate(services)}
    metric = load_json(root, 'metrics.json')
    features = tuple(metric)
    traces = {p: span_groups(load_json(root, p + '-jaeger.json'), completed_window=(windows[p]['start'], windows[p]['end'])
                             if completed_spans_only else None) for p in PHASES}
    graph = np.zeros((len(ids), len(ids)), dtype=np.float32)
    values, masks, grids, coverage = {}, {}, {}, {}

    from drain3 import TemplateMiner

    miner = TemplateMiner()
    for line in (root / 'healthy-train-logs.jsonl').read_text(encoding='utf-8').splitlines():
        miner.add_log_message(json.loads(line)['message'])

    for phase, window in windows.items():
        start, end = window['start'], window['end']
        grids[phase] = np.arange(start, end, step)
        length = len(grids[phase])
        shape = (length, len(ids))
        m = np.full((*shape, len(features)), np.nan)
        bucket_log = np.zeros((*shape, 3), dtype=np.float32)
        bucket_trace = np.zeros((*shape, 3), dtype=np.float32)
        log_services, trace_services = set(), set()

        for metric_index, field in enumerate(features):
            by_cell = defaultdict(list)
            for series in metric[field]:
                labels = series['metric']
                service = pods.get(labels.get('pod'), {}).get('service')
                if labels.get('job') == 'sregym-astronomy-http':
                    service = labels.get('deployment')
                if service not in ids:
                    continue
                for instant, raw in series['values']:
                    value = float(raw)
                    if start <= instant < end and np.isfinite(value):
                        by_cell[(int((instant - start) / step), ids[service])].append(value)
            for (time_index, service), data in by_cell.items():
                m[time_index, service, metric_index] = np.mean(data)

        for line in (root / (phase + '-logs.jsonl')).read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            if row['service'] not in ids or not start <= row['time'] < end:
                continue
            log_services.add(row['service'])
            cell = bucket_log[int((row['time'] - start) / step), ids[row['service']]]
            cell[0] += 1
            cell[1] += miner.match(row['message']) is None
            cell[2] += any(word in row['message'].lower() for word in ('error', 'exception', 'failed'))

        for trail in traces[phase]:
            for row in trail.values():
                source, instant = row['service'], row['time']
                if source not in ids or not start <= instant < end:
                    continue
                trace_services.add(source)
                cell = bucket_trace[int((instant - start) / step), ids[source]]
                cell[0] += 1
                cell[1] += row['error']
                cell[2] += row['elapsed']
                parent = trail.get(row['parent'], {}).get('service')
                if phase != 'incident' and parent in ids and parent != source:
                    graph[ids[parent], ids[source]] = 1
        np.divide(bucket_trace[:, :, 2], bucket_trace[:, :, 0], out=bucket_trace[:, :, 2],
                  where=bucket_trace[:, :, 0] > 0)
        masks[phase] = np.isfinite(m)
        values[phase] = (m, bucket_log, bucket_trace)
        coverage[phase] = {
            'metric_bins': int(masks[phase].sum()), 'bins': length,
            'metric_services': [s for s in ids if masks[phase][:, ids[s]].any()],
            'log_services': sorted(log_services), 'trace_services': sorted(trace_services),
            'trace_count': len(traces[phase]), 'log_count': int(bucket_log[:, :, 0].sum()),
        }

    if min(grid.size for grid in grids.values()) < 4:
        raise ValueError('insufficient time bins')
    if min(len(v['metric_services']) for v in coverage.values()) < 5:
        raise ValueError('insufficient distinct services with observed metrics')
    training = values['healthy-train'][0]
    # The observability mask preserves which cells were actually measured.
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nan_to_num(np.nanmedian(training, axis=0))
    for phase, (m, log, tr) in values.items():
        values[phase] = (np.where(masks[phase], m, median), log, tr)
    return Case(services, features, values, masks, traces, graph, grids, coverage)
