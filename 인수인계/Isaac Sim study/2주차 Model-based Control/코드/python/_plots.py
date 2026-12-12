"""Matplotlib plots and animations using the independently computed arrays."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

COLORS = ['#0072BD', '#D95319', '#EDB120']


def figures(name, d):
    """Return (named figures, animation descriptors). MATLAB display offsets stay intact."""
    plots, animations = {}, []
    t = d['time']
    if name.startswith('two_link'):
        for mode in ['P', 'PD', 'PID', 'PDGC']:
            title = 'PD + Gravity Compensation' if mode == 'PDGC' else mode
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(t, d['q_des_deg'], 'k--', label='Desired')
            ax.plot(t, d['q_'+mode+'_deg'], label='Actual')
            ax.axvline(0.5, color='gray', ls=':')
            ax.set(xlabel='Time (s)', ylabel='Joint Position (deg)', title=title+' Control')
            ax.legend(); ax.grid()
            plots['position_'+mode] = fig
            fig, ax = plt.subplots(figsize=(7.2, 7.2))
            ax.set(xlim=(-0.8, 0.8), ylim=(-0.15, 0.85), xlabel='x (m)', ylabel='z (m)')
            ax.set_aspect('equal'); ax.grid()
            actual, = ax.plot([], [], '-ko', lw=5, label='Actual')
            desired, = ax.plot([], [], 'k--', label='Desired')
            ax.plot(0, 0, 'ks'); ax.legend()

            def update(k, ax=ax, actual=actual, desired=desired, mode=mode, title=title):
                for artist, angle in [(actual, d['q_'+mode][k]), (desired, d['q_des'][k])]:
                    artist.set_data([0, 0.4*np.sin(angle), 0.7*np.sin(angle)],
                                    [0, 0.4*np.cos(angle), 0.7*np.cos(angle)])
                ax.set_title(f'{title}: t={t[k]:.2f} s, q={d["q_"+mode+"_deg"][k]:.2f} deg')
                return actual, desired

            indices = np.arange(0, len(t), 10)
            update(int(indices[-1]))
            plots['animation_'+mode] = fig
            animations.append((fig, update, indices, 10.0, 'animation_'+mode))
        comparison, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True)
        for ax, mode in zip(axes.flat, ['P', 'PD', 'PID', 'PDGC']):
            ax.plot(t, d['q_des_deg'], 'k--', label='Desired')
            ax.plot(t, d['q_'+mode+'_deg'], label='Actual')
            ax.axvline(0.5, color='gray', ls=':')
            ax.set(xlabel='Time (s)', ylabel='Joint Position (deg)',
                   title='PD + Gravity Compensation' if mode == 'PDGC' else mode)
            ax.grid(); ax.legend()
        comparison.tight_layout()
        plots['controller_comparison'] = comparison
        return plots, animations

    pd = 'q_actual' in d
    fig = plt.figure(figsize=(8.5, 8.2))
    ax = fig.add_subplot(projection='3d')
    sc = ax.scatter(d['X_workspace'], d['Y_workspace'], d['Z_workspace'],
                    s=0.5, c=d['Z_workspace'], cmap='turbo', alpha=0.3)
    fig.colorbar(sc, ax=ax, shrink=0.5, label='Height z (m)')
    target = d['cartesian_des'] if pd else d['cartesian_traj']
    actual_path = d['cartesian_actual'] if pd else d.get('cartesian_fk', target)
    ax.plot(*target.T, 'k--' if pd else 'k-', label='Desired path')
    waypoints = d.get('waypoints', np.array([[0.20, -0.30, 0.86], [0.20, 0.52, 0.62]]))
    if name == 'cartesian':
        ax.plot(*waypoints.T, 'ko')
    else:
        for point in waypoints:
            ax.plot(*point.reshape(3, 1), 'ko')
    if pd:
        ax.plot(*actual_path.T, 'k-', label='Actual full path')
        ax.plot(*d['P_initial'].reshape(3, 1), 'ks', mfc='white')
    if name == 'joint_trapezoidal_p1_p5':
        ax.plot(*waypoints.T, 'k--', lw=1.2, label='Straight reference')
    for i, p in enumerate(waypoints):
        ax.text(*(p+0.01), str(i+1))
    if name == 'cartesian':
        y, z = np.meshgrid([-0.35, 0.57], [0.58, 0.90])
        ax.plot_surface(np.full_like(y, 0.20), y, z, alpha=0.04)
    robot, = ax.plot([], [], [], '-ko', lw=4)
    trail, = ax.plot([], [], [], lw=2, label='Actual path')
    marker, = ax.plot([], [], [], 'yp', mec='black', ms=12)
    for end in np.eye(3)*0.18:
        ax.quiver(0, 0, 0, *end, color='black')
    ax.set(xlim=(-0.2, 0.75), ylim=(-0.75, 0.75), zlim=(-0.15, 1.05),
           xlabel='x_b (m)', ylabel='y_b (m)', zlabel='z_b (m)')
    ax.set_box_aspect((0.95, 1.5, 1.2)); ax.view_init(25, 42)
    ax.legend(loc='upper left')
    plots['robot'] = fig

    joint_fig, axes = plt.subplots(3, 3, figsize=(10, 9), squeeze=False)
    cursors, growing = [], []
    for j in range(3):
        for c in range(3):
            a = axes[j, c]
            a.grid(); a.set_xlabel('Time (s)')
            a.axhline(0, color='gray', ls=':', lw=0.7)
            if pd:
                if c < 2:
                    key = 'q' if c == 0 else 'dq'
                    a.plot(t, d[key+'_display_all'][:, j], '--', color=COLORS[j],
                           label='Desired (display offset)')
                    a.plot(t, d[key+'_actual_deg'][:, j], color=COLORS[j], label='Actual')
                    a.legend(fontsize=7)
                else:
                    a.plot(t, d['tau_cmd'][:, j], color=COLORS[j])
                for key in ['P1_time', 'P5_time']:
                    if key in d:
                        a.axvline(d[key], color='gray', ls=':')
                label = ['Position', 'Velocity', 'PD Torque'][c]
                unit = ['deg', 'deg/s', 'Torque'][c]
            else:
                key = ['q_deg', 'q_dot_deg', 'q_ddot_deg'][c]
                values = d[key][:, j]
                line, = a.plot(t, values, color=COLORS[j])
                dot, = a.plot(t[-1], values[-1], 'o', color=COLORS[j])
                growing.append((line, values)); cursors.append((dot, values))
                margin = 1 if np.ptp(values) < 1e-8 else 0.12*np.ptp(values)
                a.set_ylim(values.min()-margin, values.max()+margin)
                a.set_xlim(0, t[-1])
                for wt in d.get('waypoint_time', []):
                    a.axvline(wt, color='gray', ls=':', lw=0.5)
                label, unit = ['Position', 'Velocity', 'Acceleration'][c], ['deg', 'deg/s', 'deg/s²'][c]
            a.set_title(f'Joint {j+1} {label}', fontsize=10); a.set_ylabel(unit)
    joint_fig.tight_layout()
    plots['joint_states'] = joint_fig
    if name == 'cartesian':
        profile, axs = plt.subplots(3, 1, figsize=(8, 7.5))
        for a, key, label in zip(axs, ['path_s', 'path_v', 'path_a'], ['s (m)', 'v (m/s)', 'a (m/s²)']):
            a.plot(t, d[key]); a.set_ylabel(label); a.grid()
        axs[-1].set_xlabel('Time (s)'); profile.tight_layout()
        plots['path_profile'] = profile
    if pd:
        columns = 1 if name.startswith('joint_PD') else 2
        error_fig, axs = plt.subplots(3, columns, figsize=(8, 7), squeeze=False)
        for j in range(3):
            for c in range(columns):
                key = ['q_error_deg', 'dq_error_deg'][c]
                a = axs[j, c]
                a.plot(t, d[key][:, j]); a.grid()
                a.set(xlabel='Time (s)', ylabel='deg' if c == 0 else 'deg/s',
                      title=f'Joint {j+1} '+['Position Error', 'Velocity Error'][c])
                for key in ['P1_time', 'P5_time']:
                    if key in d:
                        a.axvline(d[key], color='gray', ls=':')
        error_fig.tight_layout(); plots['tracking_error'] = error_fig

    def update(k):
        robot.set_data_3d(*d['robot_points'][k].T)
        trail.set_data_3d(*actual_path[:k+1:5 if pd else 1].T)
        marker_path = target if name == 'cartesian' else actual_path
        marker.set_data_3d(*marker_path[k:k+1].T)
        ax.set_title(f'{name}\nt = {t[k]:.2f} s')
        for line, values in growing:
            line.set_data(t[:k+1], values[:k+1])
        for dot, values in cursors:
            dot.set_data([t[k]], [values[k]])
        if growing:
            joint_fig.canvas.draw_idle()
        return robot, trail, marker

    indices = np.arange(0, len(t), 5 if pd else 1)
    update(int(indices[-1]))
    animations.append((fig, update, indices, 10.0, 'robot'))
    return plots, animations


def animate(descriptors, output_dir, gif=False, show=False):
    """Interactive playback uses source cadence; GIF export uses the same frame indices."""
    active = []
    for fig, update, indices, interval, name in descriptors:
        update(int(indices[0]))
        animation = FuncAnimation(fig, update, frames=indices, interval=interval,
                                  repeat=False, blit=False)
        active.append(animation)
        if gif:
            animation.save(output_dir/(name+'.gif'), writer=PillowWriter(fps=1000/interval), dpi=70)
        if not show:
            plt.close(fig)
    if show:
        plt.show()
    return active
