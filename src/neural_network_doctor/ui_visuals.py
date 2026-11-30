"""Small, read-only visualizations of recorded investigation data."""
from __future__ import annotations

import json
import re


def _q(value: object) -> str:
    return json.dumps(str(value), ensure_ascii=False)


def workflow_dot(lines: list[str]) -> str:
    stages = [('baseline', 'Baseline training'), ('diagnosis', 'Diagnosis'),
              ('research', 'Research'), ('modification', 'Modification'),
              ('experiment', 'Experiment tool'), ('evaluation', 'Evaluation'), ('routing', 'Continue or stop')]
    graph = ['digraph workflow {', 'graph [rankdir=LR, bgcolor="transparent", pad="0.1"];',
             'node [shape=box, style="rounded,filled", fillcolor="#f0f4f6", color="#a5b7c0", fontcolor="#173345", fontname="Arial"];',
             'edge [color="#668b9c", arrowsize="0.6"];']
    for key, title in stages:
        events = [line for line in lines if line.startswith(f'Event: {key}:')]
        status = ('active' if ': started' in events[-1] else 'completed') if events else 'waiting / unknown'
        color = {'active': '#cceaff', 'completed': '#d3f5e5', 'waiting / unknown': '#f0f4f6'}[status]
        graph.append(f'{key} [label={_q(title + chr(10) + status)}, fillcolor={_q(color)}];')
    graph.extend(['baseline -> diagnosis -> research -> modification -> experiment -> evaluation -> routing;',
                  'routing -> diagnosis [style=dashed, label="continue", constraint=false];',
                  'best [label="Selected model", fillcolor="#d3f5e5"];',
                  'routing -> best [label="stop"];',
                  'knowledge [label="Local knowledge + ChromaDB", fillcolor="#e2f4f2"];',
                  'knowledge -> research [style=dashed];', '}'])
    return '\n'.join(graph)


def architecture_layers(summary: str) -> list[str]:
    """Parse only recognizable layers in the inspector's recorded summary."""
    input_shape = re.search(r"input shape (\([^;]+\))", summary)
    section = re.search(r"; layers(?: \(Dense fields: units, activation, parameters\))?: (.*?); parameters:", summary)
    if not section:
        return []
    layers = [f"Input {input_shape.group(1)}"] if input_shape else []
    for part in section.group(1).split(" -> "):
        dense = re.search(r"(?:hidden |output )?Dense\((\d+),\s*([^,]+),\s*(\d+)\)", part)
        generic_dense = re.search(r"Dense\(index=\d+,\s*units=(\d+),\s*activation=([^,]+),\s*params=(\d+)\)", part)
        dropout = re.search(r"Dropout\(index=\d+,\s*rate=([^,]+),\s*params=(\d+)\)", part)
        if dense or generic_dense:
            match = dense or generic_dense
            layers.append(f"Dense · {match.group(1)} units\n{match.group(2)} · {match.group(3)} params")
        elif dropout:
            layers.append(f"Dropout · rate {dropout.group(1)}")
        else:
            return []  # Never silently omit an unrecognized layer.
    return layers


def architecture_dot(summary: str, baseline: list[str] | None = None) -> str | None:
    layers = architecture_layers(summary)
    if not layers:
        return None
    lines = ['digraph architecture {', 'graph [rankdir=TB, bgcolor="transparent", pad="0.1", nodesep="0.2", ranksep="0.3"];',
             'node [shape=box, style="rounded,filled", color="#8ba6ba", fillcolor="#edf5f8", fontcolor="#132d40", fontname="Arial", margin="0.16,0.10"];',
             'edge [color="#7392a4", arrowsize="0.6"];']
    for index, layer in enumerate(layers):
        changed = baseline is not None and (index >= len(baseline) or layer != baseline[index])
        color = '#cff5e7' if changed else '#edf5f8'
        lines.append(f'n{index} [label={_q(layer)}, fillcolor={_q(color)}];')
        if index:
            lines.append(f'n{index-1} -> n{index};')
    return '\n'.join([*lines, '}'])


def lineage_dot(result: dict, baseline_ref: str | None) -> str:
    """Only draw an edge when the saved parent reference is known."""
    metric = result.get('objective', {}).get('metric_name', 'validation_accuracy')
    best = result.get('best_model')
    refs = {baseline_ref: 'baseline'} if baseline_ref else {}
    for item in result.get('experiments', []):
        if item.get('model_ref'):
            refs[item['model_ref']] = f"e{item['experiment_number']}"
    base_score = result.get('baseline_score', result.get('baseline_accuracy'))
    base_label = f"Baseline\n{metric}: {base_score if base_score is not None else 'unavailable'}"
    if best and best == baseline_ref:
        base_label += '\nSELECTED BEST'
    lines = ['digraph lineage {', 'graph [rankdir=LR, bgcolor="transparent", pad="0.2", nodesep="0.35", ranksep="0.5"];',
             'node [shape=box, style="rounded,filled", fontname="Arial", color="#9eafba", fillcolor="#f1f5f6", fontcolor="#203647", margin="0.15,0.12"];',
             'edge [color="#7695a4", arrowsize="0.7"];', f'baseline [label={_q(base_label)}];']
    scores = {baseline_ref: base_score} if baseline_ref else {}
    scores.update({item.get('model_ref'): item.get('validation_metrics', {}).get(metric) for item in result.get('experiments', []) if item.get('model_ref')})
    for item in result.get('experiments', []):
        number = item['experiment_number']
        node = f'e{number}'
        details = result.get('candidate_details', {}).get(str(number), {})
        parent = details.get('parent_model_ref')
        score = item.get('validation_metrics', {}).get(metric)
        mod = details.get('modification') or {}
        kind = mod.get('kind', 'Modification unavailable') if isinstance(mod, dict) else 'Modification unavailable'
        label = f"Experiment {number}\n{kind}\n{metric}: {score if score is not None else 'unavailable'}"
        parent_score = scores.get(parent)
        if score is not None and parent_score is not None:
            improved = score > parent_score if metric == 'validation_accuracy' else score < parent_score
            label += '\n' + ('improved vs parent' if improved else 'no improvement vs parent')
        if item.get('model_ref') == best and best:
            label += '\nSELECTED BEST'
        color = '#cff5e7' if item.get('model_ref') == best and best else '#e5f1fc'
        lines.append(f'{node} [label={_q(label)}, fillcolor={_q(color)}];')
        if parent in refs:
            lines.append(f'{refs[parent]} -> {node};')
        else:
            unknown = f'u{number}'
            lines.extend([f'{unknown} [label="Parent unavailable", style="rounded,dashed"];', f'{unknown} -> {node} [style=dashed];'])
    for failure in result.get('failed_experiments', []):
        number = failure['experiment_number']
        label = f"Experiment {number}\nFailed · no measured score"
        lines.append(f'f{number} [label={_q(label)}, fillcolor="#fae6e5"];')
    return '\n'.join([*lines, '}'])
