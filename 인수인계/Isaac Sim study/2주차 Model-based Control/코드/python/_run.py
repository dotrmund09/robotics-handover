"""Shared CLI for the five MATLAB-to-Python examples."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from _core import compute


def main(name, lesson):
    number = lesson.split('_')[0]
    parser = argparse.ArgumentParser(description=f'Python control lesson {lesson}')
    parser.add_argument('--show', action='store_true', help='Open static plot windows')
    parser.add_argument('--animate', action='store_true', help='Play robot and graph animations')
    parser.add_argument('--gif', action='store_true', help='Save all original-cadence animation GIFs')
    parser.add_argument('--seed', type=int, default=0, help='Workspace random seed; 0 matches MATLAB rng(0)')
    parser.add_argument('--output-dir', type=Path,
                        default=Path(__file__).resolve().parents[1]/'결과'/('model_based_control_'+lesson))
    args = parser.parse_args()
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/week2-matplotlib')
    import matplotlib
    if not (args.show or args.animate):
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from _plots import figures, animate

    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    data = compute(name, args.seed)
    np.savez_compressed(output/(number+'_01_results.npz'), **data)
    t = data['time']
    keys = [k for k in data if k != 'time' and np.ndim(data[k]) in (1, 2)
            and len(data[k]) == len(t) and not k.endswith('_display_all')]
    values = [t[:, None]]
    labels = ['time_s']
    for key in keys:
        value = np.asarray(data[key]).reshape(len(t), -1)
        values.append(value)
        labels.extend([key] if value.shape[1] == 1 else [f'{key}_{i+1}' for i in range(value.shape[1])])
    np.savetxt(output/(number+'_02_results.csv'), np.column_stack(values), delimiter=',',
               header=','.join(labels), comments='')
    summary = {'example': name, 'samples': len(t), 'duration_s': float(t[-1]),
               'seed': args.seed, 'final_joint_deg': {}, 'maximum_abs': {}}
    if name.startswith('two_link'):
        summary['final_error_deg'] = {mode: float(data['q_des_deg'][-1]-data['q_'+mode+'_deg'][-1])
                                      for mode in ['P', 'PD', 'PID', 'PDGC']}
        summary['final_gravity_compensation_Nm'] = float(-data['K_g']*np.sin(data['q_PDGC'][-1]))
    for key, value in data.items():
        if key in ['q_deg', 'q_des_deg', 'q_actual_deg', 'q_P_deg', 'q_PD_deg', 'q_PID_deg', 'q_PDGC_deg']:
            summary['final_joint_deg'][key] = np.asarray(value[-1]).tolist()
        if key in ['q_error_deg', 'dq_error_deg', 'tau_cmd', 'q_dot_deg', 'q_ddot_deg', 'cartesian_error']:
            summary['maximum_abs'][key] = np.max(np.abs(value), axis=0).tolist()
    plots, descriptors = figures(name, data)
    summary['lesson'] = lesson
    summary['plots'] = []
    for index, (key, fig) in enumerate(plots.items(), start=4):
        filename = f'{number}_{index:02d}_{key}.png'
        fig.savefig(output/filename, dpi=110)
        summary['plots'].append(filename)
    (output/(number+'_03_summary.json')).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    print(f'SAVED RESULTS: {output}')
    if args.animate or args.gif:
        numbered = [(fig, update, frames, interval, f'{number}_{i:02d}_{label}')
                    for i, (fig, update, frames, interval, label) in enumerate(descriptors, start=20)]
        animate(numbered, output, gif=args.gif, show=args.animate or args.show)
    elif args.show:
        plt.show()
    plt.close('all')
