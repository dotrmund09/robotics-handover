"""Independent NumPy translations of the five MATLAB study calculations.

Reference data is not required at runtime.
All calculations use float64 and retain the original semi-implicit Euler order.
"""
from __future__ import annotations

import numpy as np

NAMES = (
    "cartesian", "joint_trapezoidal_p1_p5", "joint_zero_p1_p5",
    "joint_PD_control_zero_p1_p5", "two_link_step_P_PD_PID_PD_gravity",
)
P_START = np.array([0.20, -0.30, 0.86])
P_END = np.array([0.20, 0.52, 0.62])


def time_grid(end, dt):
    """MATLAB (0:dt:end)' followed by exact endpoint append."""
    t = np.arange(int(np.floor(end / dt)) + 1, dtype=float) * dt
    if t[-1] < end:
        t = np.append(t, end)
    return t


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def ik(point, reference):
    x, y, z = point
    rho, zl = np.hypot(x, y), z - 0.3
    c = (rho**2 + zl**2 - 0.4**2 - 0.3**2) / (2 * 0.4 * 0.3)
    if abs(c) > 1 + 1e-9:
        raise ValueError(f"Unreachable target: {point}")
    c = np.clip(c, -1, 1)
    s = np.sqrt(max(0, 1 - c**2))
    q3 = np.arctan2([s, -s], c)
    q2 = wrap(np.arctan2(rho, zl) - np.arctan2(0.3*np.sin(q3), 0.4+0.3*np.cos(q3)))
    candidates = np.column_stack((np.full(2, np.arctan2(y, x)), q2, q3))
    valid = np.all((candidates >= [-np.pi/2, -1.8, -2]) &
                   (candidates <= [np.pi/2, 1.8, 2]), axis=1)
    cost = np.linalg.norm(wrap(candidates - reference), axis=1)
    cost[~valid] = np.inf
    if not valid.any():
        raise ValueError("No IK solution satisfies joint limits")
    return candidates[np.argmin(cost)]


def fk(q):
    q = np.asarray(q)
    q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2]
    r = 0.4*np.sin(q2) + 0.3*np.sin(q2+q3)
    return np.stack((r*np.cos(q1), r*np.sin(q1),
                     0.3+0.4*np.cos(q2)+0.3*np.cos(q2+q3)), axis=-1)


def robot_points(q):
    q = np.asarray(q)
    p = np.zeros(q.shape[:-1] + (4, 3))
    p[..., 1, 2] = 0.3
    p[..., 2, :] = np.stack((0.4*np.sin(q[..., 1])*np.cos(q[..., 0]),
                              0.4*np.sin(q[..., 1])*np.sin(q[..., 0]),
                              0.3+0.4*np.cos(q[..., 1])), axis=-1)
    p[..., 3, :] = fk(q)
    return p


def matlab_gradient(y, t):
    """MATLAB gradient uses centered secants, including nonuniform last dt."""
    result = np.empty_like(y)
    result[1:-1] = (y[2:] - y[:-2]) / (t[2:] - t[:-2])[:, None]
    result[0] = (y[1] - y[0]) / (t[1] - t[0])
    result[-1] = (y[-1] - y[-2]) / (t[-1] - t[-2])
    return result


def joint_profile(start, end, dt):
    delta = wrap(end - start)
    beta = 0.25
    total = max(1.0, np.max(abs(delta)/((1-beta)*np.deg2rad(60))),
                np.max(np.sqrt(abs(delta)/(beta*(1-beta)*np.deg2rad(120)))))
    ta = beta * total
    accel = 1 / (ta * (total-ta))
    vel = accel * ta
    t = time_grid(total, dt)
    u, du, ddu = (np.zeros_like(t) for _ in range(3))
    for k, tk in enumerate(t):
        if tk <= ta:
            u[k], du[k], ddu[k] = 0.5*accel*tk**2, accel*tk, accel
        elif tk <= total-ta:
            u[k], du[k] = 0.5*accel*ta**2 + vel*(tk-ta), vel
        else:
            remaining = total - tk
            u[k], du[k], ddu[k] = 1-0.5*accel*remaining**2, accel*remaining, -accel
    u[0], u[-1], du[0], du[-1] = 0, 1, 0, 0
    return t, start+u[:, None]*delta, du[:, None]*delta, ddu[:, None]*delta


def workspace(seed=0):
    # MATLAB rng(0, 'twister') uses the MT19937 default seed 5489.
    rng = np.random.RandomState(5489 if seed == 0 else seed)
    q = np.column_stack((-np.pi/2+np.pi*rng.rand(30000),
                          -1.8+3.6*rng.rand(30000), -2+4*rng.rand(30000)))
    xyz = fk(q)
    return dict(Q1=q[:, 0], Q2=q[:, 1], Q3=q[:, 2],
                X_workspace=xyz[:, 0], Y_workspace=xyz[:, 1], Z_workspace=xyz[:, 2])


def cartesian():
    length = np.linalg.norm(P_END - P_START)
    direction = (P_END - P_START) / length
    vmax, amax = 0.20, 0.40
    vp = vmax if length >= vmax**2/amax else np.sqrt(length*amax)
    ta = vp/amax
    da = 0.5*amax*ta**2
    dc = max(0.0, length-2*da)
    tc = dc/vp
    total = 2*ta+tc
    t = time_grid(total, 0.01)
    s, v, a = (np.zeros_like(t) for _ in range(3))
    for k, tk in enumerate(t):
        if tk <= ta:
            s[k], v[k], a[k] = 0.5*amax*tk**2, amax*tk, amax
        elif tk <= ta+tc:
            s[k], v[k] = da+vp*(tk-ta), vp
        else:
            tau = tk-ta-tc
            s[k], v[k], a[k] = da+dc+vp*tau-0.5*amax*tau**2, vp-amax*tau, -amax
    s[0], s[-1], v[0], v[-1] = 0, length, 0, 0
    target = P_START+s[:, None]*direction
    target[0], target[-1] = P_START, P_END
    q = np.zeros_like(target)
    previous = np.zeros(3)
    for k, point in enumerate(target):
        q[k] = previous = ik(point, previous)
    continuous = np.unwrap(q, axis=0)
    dq = matlab_gradient(continuous, t)
    ddq = matlab_gradient(dq, t)
    wp_s = np.linspace(0, length, 10)
    wp_t = np.zeros(10)
    for i, si in enumerate(wp_s):
        if i == 0:
            wp_t[i] = 0
        elif i == 9:
            wp_t[i] = total
        elif si <= da:
            wp_t[i] = np.sqrt(2*si/amax)
        elif si <= da+dc:
            wp_t[i] = ta+(si-da)/vp
        else:
            wp_t[i] = total-np.sqrt(2*(length-si)/amax)
    return dict(time=t, path_s=s, path_v=v, path_a=a, q_traj=q,
                q_continuous=continuous, q_dot=dq, q_ddot=ddq,
                q_deg=np.rad2deg(continuous), q_dot_deg=np.rad2deg(dq),
                q_ddot_deg=np.rad2deg(ddq), cartesian_traj=target,
                cartesian_fk=fk(q), cartesian_error=np.linalg.norm(fk(q)-target, axis=1),
                waypoints=np.linspace(P_START, P_END, 10), waypoint_time=wp_t,
                waypoint_distance=wp_s, T_total=total, L_total=length)


def joint_trapezoidal():
    start = ik(P_START, np.zeros(3))
    end = ik(P_END, start)
    t, q, dq, ddq = joint_profile(start, end, 0.01)
    return dict(time=t, q_start=start, q_end=end, q_traj=q, q_dot=dq, q_ddot=ddq,
                q_deg=np.rad2deg(q), q_dot_deg=np.rad2deg(dq), q_ddot_deg=np.rad2deg(ddq),
                cartesian_traj=fk(q), T_total=t[-1])


def joint_pd(hold):
    start = ik(P_START, np.zeros(3))
    end = ik(P_END, start)
    t1, q1, v1, a1 = joint_profile(np.zeros(3), start, 0.002)
    t2, q2, v2, a2 = joint_profile(start, end, 0.002)
    t = np.concatenate((t1, t1[-1]+t2[1:]))
    qd, vd, ad = (np.concatenate((x, y[1:])) for x, y in [(q1, q2), (v1, v2), (a1, a2)])
    p5_time = t[-1]
    if hold:
        ht = np.arange(1, 501)*0.002
        t = np.concatenate((t, p5_time+ht))
        qd = np.concatenate((qd, np.tile(end, (500, 1))))
        vd = np.concatenate((vd, np.zeros((500, 3))))
        ad = np.concatenate((ad, np.zeros((500, 3))))
    q, v, a, tau = (np.zeros_like(qd) for _ in range(4))
    for k in range(len(t)):
        tau[k] = 400*(qd[k]-q[k])+40*(vd[k]-v[k])
        a[k] = tau[k]  # original J_eff = [1, 1, 1], tau_max = inf
        if k < len(t)-1:
            dt = t[k+1]-t[k]
            v[k+1] = v[k]+a[k]*dt
            q[k+1] = q[k]+v[k+1]*dt
    result = dict(time=t, q_P1=start, q_P5=end, q_des=qd, dq_des=vd, ddq_des=ad,
                  q_actual=q, dq_actual=v, ddq_actual=a, tau_cmd=tau,
                  q_error=qd-q, dq_error=vd-v, cartesian_des=fk(qd),
                  cartesian_actual=fk(q), P_initial=fk(np.zeros(3)),
                  P1_time=t1[-1], T_total=t[-1])
    if hold:
        result['P5_time'] = p5_time
    for key in ['q_des', 'dq_des', 'ddq_des', 'q_actual', 'dq_actual', 'ddq_actual', 'q_error', 'dq_error']:
        result[key+'_deg'] = np.rad2deg(result[key])
    # Preserve the original visualization-only offset for every joint.
    ratio, pmin, vmin = (0.01, 0.01, 0.01) if hold else (0, 0.30, 0.50)
    for key, minimum in [('q', pmin), ('dq', vmin)]:
        desired, actual = result[key+'_des_deg'], result[key+'_actual_deg']
        span = np.ptp(np.concatenate((desired, actual)), axis=0)
        result[key+'_display_all'] = desired+np.maximum(minimum, ratio*span)
    return result


def two_link():
    t = time_grid(6.0, 0.001)
    n = len(t)
    desired = np.where(t >= 0.5, np.deg2rad(15), 0.0)
    inertia = 0.0346+2.5*0.20**2+0.0117+1.5*(0.40+0.15)**2
    gravity = 9.81*(2.5*0.20+1.5*(0.40+0.15))
    integral = np.zeros(n)
    result = dict(time=t, q_des=desired, dq_des=np.zeros(n),
                  q_des_deg=np.rad2deg(desired), J_eq=inertia, K_g=gravity)
    for mode in ['P', 'PD', 'PID', 'PDGC']:
        q, v, a = (np.zeros(n) for _ in range(3))
        for k in range(n):
            error = desired[k]-q[k]
            torque = 400*error
            if mode != 'P':
                torque += 20*(0-v[k])
            if mode == 'PID':
                if k < n-1:
                    integral[k+1] = integral[k]+error*0.001
                torque += 80*integral[min(k+1, n-1)]
            if mode == 'PDGC':
                torque += -gravity*np.sin(q[k])
            a[k] = (torque+gravity*np.sin(q[k]))/inertia
            if k < n-1:
                v[k+1] = v[k]+a[k]*0.001
                q[k+1] = q[k]+v[k+1]*0.001
        result.update({f'q_{mode}': q, f'dq_{mode}': v, f'ddq_{mode}': a,
                       f'q_{mode}_deg': np.rad2deg(q)})
    result['integral_error'] = integral
    return result


def compute(name, seed=0):
    functions = dict(zip(NAMES, [cartesian, joint_trapezoidal, lambda: joint_pd(False),
                                 lambda: joint_pd(True), two_link]))
    result = functions[name]()
    if name != NAMES[-1]:
        result.update(workspace(seed))
        q = result.get('q_actual', result.get('q_traj'))
        result['robot_points'] = robot_points(q)
    return result
