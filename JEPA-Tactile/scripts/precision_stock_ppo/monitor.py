"""Summarize production milestone evaluations and the preceding training window."""
import csv
import json
from statistics import mean

import numpy as np

MILESTONES = {
    5000: 'Reference for the remaining run',
    7500: 'Effect of training at 5° with 15-decision dwell',
    10000: 'Comparison with stock PPO at equal training scale',
    12500: 'Retention after 5,000 updates with 30-decision dwell',
    15000: 'Scaling under the final objective',
    17500: 'Progress on the most difficult angles',
    20000: 'Final assessment',
}


def trials(rows):
    strict = [r for r in rows if r['strict']]
    dropped = [r for r in rows if r['drop']]
    speeds = [r['speed_first_reach'] for r in rows if r['speed_first_reach'] is not None]
    errors = [r['final_error'] for r in rows]
    bins = [0, 5, 10, 20, 45, 90, 181]
    return dict(trials=len(rows), strict_reaches=len(strict), strict_reach_rate=len(strict)/len(rows),
                terminal_successes=sum(r['terminal'] for r in rows),
                terminal_rate=mean(r['terminal'] for r in rows),
                conditional_terminal_after_strict=sum(r['terminal'] for r in strict)/len(strict) if strict else None,
                drops_before_first_reach=sum(r['first_reach_tick'] is None for r in dropped),
                drops_after_first_reach=sum(r['first_reach_tick'] is not None for r in dropped),
                mean_first_reach_speed_rad_s=mean(speeds) if speeds else None,
                mean_longest_5deg_dwell_seconds=mean(r['longest_dwell'] for r in rows)/30,
                max_longest_5deg_dwell_seconds=max(r['longest_dwell'] for r in rows)/30,
                final_error_quantiles_deg=dict(zip(('p10','p25','p50','p75','p90'),
                                                    np.percentile(errors,[10,25,50,75,90]).tolist())),
                final_error_histogram=dict(bin_edges_deg=bins, counts=np.histogram(errors,bins)[0].tolist()))


def training_window(rows, checkpoint):
    window = [r for r in rows if checkpoint-250 < r['updates'] <= checkpoint]
    if not window:
        return None
    out = dict(first_update=window[0]['updates'], last_update=window[-1]['updates'],
               logged_updates=len(window), reward_means={k:mean(r[k] for r in window)
                                        for k in window[0] if k.startswith('reward/')})
    for mode in ('fixed','successive'):
        sums = {k:sum(r[mode][k] for r in window) for k in ('episodes','drops','terminal','verified_goals')}
        total = sums['episodes']
        sums.update(drop_rate=sums['drops']/total if total else None,
                    terminal_rate=sums['terminal']/total if total else None,
                    verified_goals_per_episode=sums['verified_goals']/total if total else None)
        if all('decisions' in r[mode] for r in window):
            sums['decisions'] = sum(r[mode]['decisions'] for r in window)
        out[mode] = sums
    if all('decisions' in out[mode] for mode in ('fixed','successive')):
        total = out['fixed']['decisions'] + out['successive']['decisions']
        out['actual_decision_fraction'] = {m:out[m]['decisions']/total for m in ('fixed','successive')}
    else:
        out['actual_decision_fraction'] = None
    return out


def publish(root, training, results):
    fixed = {r['completed']:r for r in results if r['protocol']=='fixed' and r['ticks']==298}
    native = {r['completed']:r for r in results if r['protocol']=='native' and r['ticks']==300}
    report = dict(latest_logged_update=training[-1]['updates'] if training else None,
                  expected_final_update=20000,
                  measurement_notes={
                    'training': 'Trailing 250 updates. Mode rates use completed training episodes.',
                    'decision_fraction': 'Null when per-decision mode counts were absent from the running trainer.',
                    'first_reach': 'First entry within 5 degrees. Dwell and terminal stats come from paired episode records.',
                    'final_error': 'Last eligible physical state per trial, including the last state at a drop.'},
                  milestones=[])
    original = root.parent/'contact-hierarchy-8551104'/'evaluation.json'
    if original.is_file():
        reference = json.loads(original.read_text())
        by_angle = reference['per_angle']['298']
        report['equal_scale_stock_reference'] = dict(
            updates=reference['training_updates'], trials=sum(r['samples'] for r in by_angle.values()),
            strict_reaches=sum(r['strict_reached'] for r in by_angle.values()),
            terminal_successes=sum(r['terminal'] for r in by_angle.values()),
            exact_180_terminal=by_angle['180']['terminal'], exact_180_trials=by_angle['180']['samples'])
    angle_rows = []
    for update, question in MILESTONES.items():
        entry = dict(updates=update, decisions=update*131072, question=question,
                     training=training_window(training,update) if training and training[-1]['updates']>=update else None,
                     fixed=None, native=None)
        if update in fixed:
            evaluation = fixed[update]
            rows = evaluation['episodes']
            entry['fixed'] = trials(rows)
            entry['fixed']['worst_angle_terminal_rate'] = evaluation['worst_angle']
            for angle in sorted({r['requested_angle'] for r in rows}):
                summary = trials([r for r in rows if r['requested_angle']==angle])
                angle_rows.append(dict(updates=update, decisions=update*131072, angle_deg=angle,
                                       **{k:v for k,v in summary.items() if not isinstance(v,dict)}))
        if update in native:
            result = native[update]['aggregate']
            entry['native'] = {k:result[k] for k in ('n','native_goals','median_goals','max_goals','drop')}
        report['milestones'].append(entry)
    tmp = root/'milestone-monitor.tmp'
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(root/'milestone-monitor.json')
    if angle_rows:
        tmp = root/'milestone-per-angle.tmp'
        with tmp.open('w',newline='') as out:
            writer = csv.DictWriter(out,list(angle_rows[0]))
            writer.writeheader()
            writer.writerows(angle_rows)
        tmp.replace(root/'milestone-per-angle.csv')
