# N-Body in class project

# Initial Conditions and Variables, Packages, and Modules

import numpy as np
import matplotlib.pyplot as plt
import time
import os


mass_ball = 200     # Mass of the ball (big particle)
mass_particle = 1       # Mass of small particles

radious_ball = 5       # Radious of the ball
radious_particles = 0.5     # Radious of the small particles

N_particles = 10**4

initial_V_x_ball = 0.   # The ball starts at rest (from the plan)

Initial_V_y_ball = 0.   # The ball starts at rest (from the plan)

gravity_const = 0.0125     # default g, in simulation units (kT = 1, m = 1)
"""
Note (From Javad): our plan sweeps g = 0.006, 0.0125, 0.025 and 0.05 (G_VALUES, set
below with the box), in simulation units where kT = 1 and m = 1. gravity_const is
only the default g, used when a function is called without one. Don't use 9.8: the
ball would fall at about 16, far faster than the gas particles (typical speed
about 1), and reach the floor within about 10 time units, so there would be no
slow, steady fall to measure the drag on.
"""


# ==============================================================================
# Initial and boundary conditions
# ==============================================================================
#
# Boundary conditions: a closed box with four rigid walls. A gas particle that
# reaches a wall bounces back elastically (Find_wall_hits and Reflect_off_wall,
# called by Handle_collisions every step). The ball has no wall rule: Stop_check
# ends the run before the ball gets near the floor, a side wall or the top.
#
# Initial conditions (from the plan):
#   ball       in the middle of the box, top_gap below the top wall, at rest
#   particles  at random places spread evenly over the box, none overlapping a
#              wall or the ball, with random thermal velocities at temperature kT

box_width = 100.0      # W
box_height = 200.0     # H: a tall box gives a long, steady fall (170 units)
box = (0.0, box_width, 0.0, box_height)      # (x_min, x_max, y_min, y_max)

kT = 1.0               # gas temperature (so the thermal speed sqrt(kT / m) is 1)
top_gap = 10.0         # the ball starts this far below the top wall

G_VALUES = (0.006, 0.0125, 0.025, 0.05)     # the g values our plan sweeps over


def Initial_conditions(box, rng, n_particles=None, kT=kT, exact_kT=True):
    """Starting positions and velocities of the ball and the gas particles.

    box          (x_min, x_max, y_min, y_max)
    rng          random number generator, e.g. np.random.default_rng(seed).
                 The same seed always gives the same starting state.
    n_particles  number of gas particles (default N_particles)
    kT           gas temperature
    exact_kT     True = scale the velocities so the gas starts at exactly kT

    Returns particle_pos, particle_vel (n_particles x 2 arrays) and
    ball_pos, ball_vel (2 numbers each).
    """
    if n_particles is None:
        n_particles = N_particles
    m = mass_particle
    R, r = radious_ball, radious_particles
    contact = R + r                  # centres closer than this = overlapping the ball
    x_min, x_max, y_min, y_max = box

    # Ball: in the middle, top_gap below the top wall, at rest.
    ball_pos = np.array([(x_min + x_max) / 2, y_max - top_gap - R])
    ball_vel = np.array([initial_V_x_ball, Initial_V_y_ball], dtype=float)

    # Particles: random x and y, spread evenly between "r in from one wall" and
    # "r in from the other wall", so no particle starts overlapping a wall.
    particle_pos = np.column_stack([
        rng.uniform(x_min + r, x_max - r, n_particles),
        rng.uniform(y_min + r, y_max - r, n_particles),
    ])

    # No particle may start inside the ball. Any that did get a new random place
    # (they are not deleted, so there are always exactly n_particles), until none
    # is left inside. The particles don't interact, so they may overlap each other.
    while True:
        dist2 = ((particle_pos[:, 0] - ball_pos[0]) ** 2
                 + (particle_pos[:, 1] - ball_pos[1]) ** 2)
        inside = np.flatnonzero(dist2 < contact * contact)
        if inside.size == 0:
            break
        particle_pos[inside, 0] = rng.uniform(x_min + r, x_max - r, inside.size)
        particle_pos[inside, 1] = rng.uniform(y_min + r, y_max - r, inside.size)

    # Velocities at temperature kT (Maxwell-Boltzmann): each component, vx and vy,
    # is a normal (Gaussian) random number with average 0 and spread sqrt(kT / m).
    particle_vel = rng.normal(0.0, np.sqrt(kT / m), size=(n_particles, 2))

    if n_particles > 1:            # (with 1 particle, as in the wall test, skip this)
        # Remove the small average velocity left by chance, so the gas as a whole
        # isn't drifting (a drifting gas would push the ball).
        particle_vel -= particle_vel.mean(axis=0)
        if exact_kT:
            # Scale all speeds by the same factor so the gas temperature
            # (KE_gas / number of particles, as in Gas_temperature) is exactly kT.
            temperature = 0.5 * m * np.sum(particle_vel ** 2) / n_particles
            particle_vel *= np.sqrt(kT / temperature)

    return particle_pos, particle_vel, ball_pos, ball_vel


# Energy Function
# Done in the Quantity computation section below: Total_energy_parts gives the
# KE of the gas, the KE and PE of the ball, the total energy and the gas temperature.

def Advance_one_step(particle_pos, particle_vel, ball_pos, ball_vel, box, counter, dt, g):
    """Move the particles and disk in place and return the gas impulse on the disk."""

    particle_pos += particle_vel * dt
    ball_pos += ball_vel * dt
    ball_pos[1] -= 0.5 * g * dt**2
    ball_vel[1] -= g * dt

    return Handle_collisions(particle_pos, particle_vel, ball_pos, ball_vel, box, counter)


# Collision resolution (Position/Velocity update)
# Handle_collisions (in Find collisions, below) calls these two functions.

def Reflect_off_wall(particle_pos, particle_vel, ids, wall, box, r):
    # ids  = the particles that crossed this wall
    # wall = "left", "right", "bottom" or "top"
    # Mirror each one back inside the wall and flip its velocity component into the wall.
    # Change particle_pos and particle_vel directly; return nothing.
    x_min, x_max, y_min, y_max = box

    """
    # Which coordinate this wall stops (0 = x, 1 = y), and the line where a
    particle's centre touches the wall (one radius r in from the wall).
    """
    if wall == "left":
        axis, line = 0, x_min + r
    elif wall == "right":
        axis, line = 0, x_max - r
    elif wall == "bottom":
        axis, line = 1, y_min + r
    elif wall == "top":
        axis, line = 1, y_max - r
    else:
        raise ValueError("unknown wall: " + str(wall))
    
    """
    # Mirror the position: a particle that went a distance d past the line
    ends up the same distance d back inside it.
    """
    particle_pos[ids, axis] = 2 * line - particle_pos[ids, axis]

    """
    # Flip the velocity component that points into the wall. The other component
    doesn't change, so the speed stays the same (an elastic bounce).
    """
    particle_vel[ids, axis] = -particle_vel[ids, axis]


def Resolve_ball_hit(i, particle_pos, particle_vel, ball_pos, ball_vel, m, M, contact):
    # i = one particle inside the ball (centres closer than contact = R + r)
    # If it is moving toward the ball, apply the elastic collision rule to it and the ball.
    # Either way, move it back outside the ball.
    # Change particle_pos, particle_vel and ball_vel directly (never ball_pos),
    # and return dV, the change in the ball's velocity (zeros if it was moving away).

    # n = unit vector from the ball's centre to the particle's centre
    sep = particle_pos[i] - ball_pos
    d = np.sqrt(sep @ sep)            # distance between the centres (less than contact)
    n = sep / d

    # The particle's velocity as seen from the ball, and its part along n.
    # A negative v_n means the particle is moving toward the ball.
    v_rel = particle_vel[i] - ball_vel
    v_n = v_rel @ n

    dV = np.zeros(2)
    if v_n < 0:
        # Elastic collision rule (overview tab). Only the parts along n change:
        #   particle:  dv = -(2M / (m + M)) * v_n * n   (bounces away from the ball)
        #   ball:      dV = +(2m / (m + M)) * v_n * n   (pushed away from the particle)
        # Momentum m*dv + M*dV = 0 and kinetic energy are both unchanged.
        particle_vel[i] -= (2 * M / (m + M)) * v_n * n
        dV = (2 * m / (m + M)) * v_n * n
        ball_vel += dV                # "+=" changes ball_vel itself, as Handle_collisions needs

    # Move the particle back outside the ball. It was (contact - d) inside the
    # surface, so put it the same distance outside, plus a tiny bit so the same
    # hit can't be found again next step.
    particle_pos[i] = ball_pos + (2 * contact - d + 1e-12) * n
    return dV



# Find collisions (Javad)

# Once per time step, after the ball and the particles have moved:
#   1. find every particle that crossed a wall, and every particle inside the ball,
#   2. pass each collision to the two collision resolution functions above,
#   3. count the collisions and add up the impulses since the last record.
#      The impulse the gas gives the ball is our drag measurement.

# Positions and velocities are numpy arrays:
#   particle_pos, particle_vel : N_particles x 2 (one row per particle: x, y)
#   ball_pos, ball_vel         : 2 numbers (x, y)
# box = (x_min, x_max, y_min, y_max), from the initial and boundary conditions.

# In the main loop (Run_simulation, near the end of the file, does this):
#     counter = HitCounter()                     # once, before the loop
#     ...each step:
#     Advance_one_step(particle_pos, particle_vel, ball_pos, ball_vel, box, counter, dt, g)
#     t = step * dt
#     ...after saving each record (it reads counter.ball_hits, counter.wall_hits,
#        counter.ball_impulse / record time, counter.total_ball_impulse):
#     counter.reset_record()

def Find_wall_hits(particle_pos, box, r):
    """Find the particles that are overlapping a wall.

    A particle overlaps a wall when its centre is closer than its radius r to the
    wall (for the left wall: x < x_min + r).
    Returns a dictionary {"left": ids, "right": ids, "bottom": ids, "top": ids},
    where ids is an array of particle numbers. A particle in a corner is in two
    lists, because it bounces off two walls.
    """
    x_min, x_max, y_min, y_max = box
    x = particle_pos[:, 0]          # x position of every particle
    y = particle_pos[:, 1]          # y position of every particle

    # np.flatnonzero gives the number of every particle where the condition is True.
    # A particle exactly touching a wall is not a hit yet, so these are strict < and >.
    return {
        "left": np.flatnonzero(x < x_min + r),
        "right": np.flatnonzero(x > x_max - r),
        "bottom": np.flatnonzero(y < y_min + r),
        "top": np.flatnonzero(y > y_max - r),
    }


def Find_ball_hits(particle_pos, ball_pos, contact):
    """Find the particles that are inside the ball, deepest first.

    A particle touches the ball when their centres are closer than
    contact = radious_ball + radious_particles.
    Returns an array of particle numbers. Usually it is empty or holds one
    particle, because dt is chosen to give about 0.06 ball hits per step.
    """
    # Squared distance from the ball's centre to every particle's centre.
    # Comparing squared distances saves 10,000 square roots every step.
    dx = particle_pos[:, 0] - ball_pos[0]
    dy = particle_pos[:, 1] - ball_pos[1]
    dist2 = dx * dx + dy * dy


    inside = np.flatnonzero(dist2 < contact * contact)
    """
    # The particle furthest inside goes first (the pseudocode's rule). The order
    only matters in the rare steps where two particles hit the ball at once.
    """
    return inside[np.argsort(dist2[inside], kind="stable")]


class HitCounter:
    """Keeps count of the collisions and the impulses they give.

    Since the last record (set back to zero by reset_record):
        ball_hits      particles that bounced off the ball
        wall_hits      wall bounces (a bounce in a corner counts as two)
        ball_impulse   impulse the gas gave the ball, the sum of M * dV.
                       Divided by the record time, it is the drag force.
        wall_impulse   impulse the walls gave the gas (for the momentum check)
        found()        ball_hits + wall_hits: all collisions found

    Whole run (never set back to zero):
        total_ball_hits, total_wall_hits
        total_ball_impulse   the running impulse J from the pseudocode. The drag
                             measurement uses its change over the steady window.
        total_wall_impulse
        receding             particles found inside the ball that were already
                             moving away, so they didn't bounce. Should stay about 0.
        multi_hit_steps      steps with 2 or more ball hits. If this is more than
                             about 1% of the steps, dt is too big.
        steps                steps counted so far
    """

    def __init__(self):
        self.total_ball_hits = 0
        self.total_wall_hits = 0
        self.total_ball_impulse = np.zeros(2)     # (x, y)
        self.total_wall_impulse = np.zeros(2)
        self.receding = 0
        self.multi_hit_steps = 0
        self.steps = 0
        self.reset_record()                       # sets the "since last record" numbers to 0

    def reset_record(self):
        """Start counting a new record. Call it right after a record is saved."""
        self.ball_hits = 0
        self.wall_hits = 0
        self.ball_impulse = np.zeros(2)
        self.wall_impulse = np.zeros(2)

    def found(self):
        """All collisions found since the last record."""
        return self.ball_hits + self.wall_hits


def Handle_collisions(particle_pos, particle_vel, ball_pos, ball_vel, box, counter):
    """Find this step's collisions, have them resolved, and count them.

    Order, from the pseudocode: walls first, then the ball. Ball hits are handled
    one at a time, and each one uses the ball velocity left by the one before.
    That is what keeps the total energy exactly constant.

    Returns the impulse the gas gave the ball in this step (it is also added to counter).
    """
    # The masses and radii are read here, from the variables at the top of the file,
    # so a run with a different ball size or mass picks up the new values.
    m, M, r = mass_particle, mass_ball, radious_particles
    contact = radious_ball + radious_particles     # centres closer than this = touching

    # 1. Particles against the walls 
    for wall, ids in Find_wall_hits(particle_pos, box, r).items():
        if ids.size == 0:
            continue                                     # nothing crossed this wall
        v_before = particle_vel[ids].copy()              # kept to measure the wall's impulse
        Reflect_off_wall(particle_pos, particle_vel, ids, wall, box, r)   # bounce them back inside

        # The wall's impulse = the change in momentum of the particles it bounced.
        impulse = m * (particle_vel[ids] - v_before).sum(axis=0)
        counter.wall_hits += ids.size
        counter.total_wall_hits += ids.size
        counter.wall_impulse += impulse
        counter.total_wall_impulse += impulse

    # 2. Particles against the ball 
    step_impulse = np.zeros(2)      # impulse on the ball during this step
    hits = 0                        # particles that really bounced off the ball
    for i in Find_ball_hits(particle_pos, ball_pos, contact):
        pos_before = ball_pos.copy()
        vel_before = ball_vel.copy()
        dV = Resolve_ball_hit(i, particle_pos, particle_vel, ball_pos, ball_vel, m, M, contact)
        dV = np.asarray(dV, dtype=float)

        # Two checks on Resolve_ball_hit. If either fails, the energy would quietly
        # stop being conserved, so stop the run with a clear message instead.
        if not np.array_equal(ball_pos, pos_before):
            raise ValueError("Resolve_ball_hit moved the ball; it may only change ball_vel")
        if not np.allclose(ball_vel - vel_before, dV, rtol=0.0, atol=1e-12):
            raise ValueError("Resolve_ball_hit must change ball_vel in place by the dV it returns")

        if np.any(dV):
            # A real bounce: the ball's momentum changed by M * dV.
            hits += 1
            step_impulse += M * dV
        else:
            # The particle was inside the ball but already moving away: no bounce.
            counter.receding += 1

    # 3. Add this step's numbers to the counter
    counter.ball_hits += hits
    counter.total_ball_hits += hits
    counter.ball_impulse += step_impulse
    counter.total_ball_impulse += step_impulse
    if hits >= 2:
        counter.multi_hit_steps += 1
    counter.steps += 1
    return step_impulse


def Check_geometry(particle_pos, ball_pos, box, tol=1e-9):
    """The Geometry check from our validation plan (assigned to Find collisions).

    Call it right after Handle_collisions, for example every step while debugging.
    It counts particles still inside the ball and particles still overlapping a wall.
    Both counts should always be 0. Anything else means a hit was missed (a particle
    went through the ball) or a particle was put back in the wrong place.

    tol ignores overlaps smaller than 1e-9, which come only from rounding.
    A NaN position counts as outside the box.
    Returns (number inside the ball, number outside the box).
    """
    r = radious_particles
    contact = radious_ball + radious_particles
    x_min, x_max, y_min, y_max = box
    x = particle_pos[:, 0]
    y = particle_pos[:, 1]

    dist2 = (x - ball_pos[0]) ** 2 + (y - ball_pos[1]) ** 2
    inside_ball = np.count_nonzero(dist2 < (contact - tol) ** 2)

    outside_box = np.count_nonzero(
        (x < x_min + r - tol) | (x > x_max - r + tol)       # past a side wall
        | (y < y_min + r - tol) | (y > y_max - r + tol)     # past the floor or the top
        | ~np.isfinite(x) | ~np.isfinite(y)                 # NaN or infinite
    )
    return int(inside_ball), int(outside_box)


# Stopping function (Javad) 
# This is basically the termination function

"""
# The normal end is just before the ball reaches the floor: the drag measurement
needs the steady fall above the floor, nothing after hitting the floor is drag
data, and we have no collision rule for the ball hitting a wall.

# In the main loop, at the end of every step:
     stop, reason = Stop_check(ball_pos, ball_vel, t, box, t_end)
     if stop:
         break
 Save `reason` with the run. "floor" is the normal end. "time limit" means t_end
 was too short. "not finite" means something broke, so throw that run away.
"""

def Stop_check(ball_pos, ball_vel, t, box, t_end, floor_gap=10.0, wall_gap=5.0):
    """Decide whether the run should stop after this step.

    ball_pos, ball_vel   the ball's position and velocity (2 numbers each)
    t                    the current time
    box                  (x_min, x_max, y_min, y_max)
    t_end                the time limit
    floor_gap            stop when the ball's bottom is closer than this to the floor
    wall_gap             stop when the ball is closer than this to a side wall or the top

    Returns (stop, reason): stop is True or False, and reason is "not finite",
    "floor", "side wall", "top wall", "time limit", or "" when the run goes on.
    """
    R = radious_ball

    # 1. Broken run: a NaN or infinite position or velocity. Checked first because
    #    any comparison with NaN is False, so the checks below would never notice
    #    it and the run would go on until t_end.
    if not (np.all(np.isfinite(ball_pos)) and np.all(np.isfinite(ball_vel))):
        return True, "not finite"

    x_min, x_max, y_min, y_max = box
    x, y = ball_pos

    # 2. Normal end: the ball's bottom edge (y - R) is within floor_gap of the floor.
    if (y - R) - y_min < floor_gap:
        return True, "floor"

    # 3. The ball drifted sideways to within wall_gap of the left or right wall.
    if (x - R) - x_min < wall_gap or x_max - (x + R) < wall_gap:
        return True, "side wall"

    # 4. The ball was pushed up to within wall_gap of the top wall. Very unlikely:
    #    it starts 10 below the top and gravity pulls it down.
    if y_max - (y + R) < wall_gap:
        return True, "top wall"

    # 5. Out of time.
    if t >= t_end:
        return True, "time limit"

    return False, ""


def Compute_time_step(box, g=gravity_const, kT=1.0, overlap_frac=0.01,
                      hits_per_step=0.1, gravity_frac=0.01, verbose=True):
    """Choose the time step dt for a run.

    box            (x_min, x_max, y_min, y_max)
    g              gravity for this run (simulation units)
    kT             gas temperature (1 in our units, so the thermal speed is 1)
    overlap_frac   largest move per step, as a fraction of the contact radius
    hits_per_step  largest expected number of ball hits per step
    gravity_frac   largest change in ball speed per step from gravity, as a
                   fraction of the thermal speed

    Returns (dt, info): info is a dictionary with the numbers behind the choice.
    """
    m, M = mass_particle, mass_ball
    R, r = radious_ball, radious_particles
    contact = R + r                      # centres closer than this = a hit
    x_min, x_max, y_min, y_max = box

    # Number density: particles per unit area that their centres can reach.
    area = (x_max - x_min - 2 * r) * (y_max - y_min - 2 * r)
    n = N_particles / area
    v_th = np.sqrt(kT / m)               # thermal speed (spread of one velocity component)

    # Fastest particle we expect to see. In 2D the chance that one particle is faster
    # than v is exp(-v^2 / (2 v_th^2)); pick v so that only 0.01 particles out of N are.
    v_max = v_th * np.sqrt(2 * np.log(100 * N_particles))

    # Expected terminal speed of the ball, from the linear drag F = gamma * V.
    # Note: the gas particles have a radius, so the ball's effective width is
    # 2 * (R + r), not 2R.
    gamma = np.sqrt(2 * np.pi) * m * n * (2 * contact) * v_th
    V_term = M * g / gamma

    # 1. Overlap limit
    dt_overlap = overlap_frac * contact / (v_max + V_term)

    # 2. Hit-rate limit. A ball at rest is hit sqrt(2 pi) * n * contact * v_th times per
    #    unit time; a moving ball sweeps up about 2 * n * contact * V more. Adding the two
    #    slightly overestimates the rate, which is the safe side.
    hit_rate = n * contact * (np.sqrt(2 * np.pi) * v_th + 2 * V_term)
    dt_hits = hits_per_step / hit_rate

    # 3. Gravity limit (no limit if g = 0)
    dt_gravity = gravity_frac * v_th / g if g > 0 else np.inf

    dt_raw = min(dt_overlap, dt_hits, dt_gravity)

    # Round down to 1, 2 or 5 times a power of 10.
    power = 10.0 ** np.floor(np.log10(dt_raw))
    dt = max(s for s in (1, 2, 5) if s * power <= dt_raw * (1 + 1e-12)) * power

    info = {
        "n": n, "v_th": v_th, "v_max": v_max, "gamma": gamma, "V_term": V_term,
        "hit_rate": hit_rate, "dt_overlap": dt_overlap, "dt_hits": dt_hits,
        "dt_gravity": dt_gravity, "dt_raw": dt_raw, "dt": dt,
        "hits_per_step": hit_rate * dt,
        "multi_hit_fraction": (hit_rate * dt) ** 2 / 2,    # steps with 2+ hits
        "relax_time": M / gamma,                           # tau, time to reach V_term
    }

    if verbose:
        print("Time step")
        print(f"  number density n      = {n:.4f}")
        print(f"  gamma (linear drag)   = {gamma:.3f}")
        print(f"  expected V_term       = {V_term:.4f}   (thermal speed {v_th:.2f})")
        print(f"  relaxation time tau   = {M / gamma:.2f}")
        print(f"  dt from overlap       = {dt_overlap:.3g}")
        print(f"  dt from hit rate      = {dt_hits:.3g}")
        print(f"  dt from gravity       = {dt_gravity:.3g}")
        print(f"  dt chosen             = {dt:g}")
        print(f"  ball hits per step    = {hit_rate * dt:.3f}"
              f"   (steps with 2+ hits about {100 * (hit_rate * dt) ** 2 / 2:.2f}%)")
        if V_term > v_th:
            print("  WARNING: expected V_term is above the thermal speed, so the ball is "
                  "not slow compared to the gas. Is g in simulation units?")

    return dt, info



# Quantity computation

# This section only reads the variables at the top of the file (mass_ball,
# mass_particle, N_particles) and the HitCounter that Handle_collisions fills in.

# During the run, once per record:
#     impulse rate on the ball, KE of the gas, KE of the ball, PE of the ball,
#     total energy, gas temperature (KE_gas / number of particles)
# After the run:
#     terminal speed V, drag force F, gamma_measured = slope of F against V

# Run_simulation (near the end of the file) shows how these are used in the
# main loop, and Drag_sweep how Fit_gamma is used after the sweep over g.


# ---- Energies and temperature -------------------------------------------------

def Kinetic_energy_gas(particle_vel):
    """KE of all the gas particles: sum of 1/2 m v^2."""
    return 0.5 * mass_particle * float(np.sum(particle_vel * particle_vel))


def Kinetic_energy_ball(ball_vel):
    """KE of the ball: 1/2 M V^2."""
    return 0.5 * mass_ball * float(ball_vel @ ball_vel)


def Potential_energy_ball(ball_pos, g, y_ref=0.0):
    """PE of the ball: M g (y - y_ref). y_ref is the height where PE = 0
    (use the floor, box[2], if you want PE measured up from the floor)."""
    return mass_ball * g * float(ball_pos[1] - y_ref)


def Gas_temperature(ke_gas, n_particles=None):
    """Gas temperature = KE_gas / number of particles.
    In 2D each particle has 2 degrees of freedom with kT/2 each, so this is kT
    (it should stay near 1 in our units)."""
    if n_particles is None:
        n_particles = N_particles
    return ke_gas / n_particles


def Total_energy_parts(particle_vel, ball_pos, ball_vel, g, y_ref=0.0):
    """Returns (KE_gas, KE_ball, PE_ball, E_total, T_gas) for the current state."""
    ke_gas = Kinetic_energy_gas(particle_vel)
    ke_ball = Kinetic_energy_ball(ball_vel)
    pe_ball = Potential_energy_ball(ball_pos, g, y_ref)
    e_total = ke_gas + ke_ball + pe_ball
    temp = Gas_temperature(ke_gas, len(particle_vel))
    return ke_gas, ke_ball, pe_ball, e_total, temp


# ---- Recording during the run ---------------------------------------------------

class Recorder:
    """Stores one row of quantities every time save() is called.

    save() reads the HitCounter but does NOT reset it. Call counter.reset_record()
    right after save(), as the notes in the collision section say.

    The impulse rate is counter.ball_impulse / (time since the previous record),
    i.e. the average force the gas gave the ball over that record (x and y).
    total_ball_impulse (the running impulse J) is stored too, because the drag
    measurement uses its change over the steady window.
    """

    FIELDS = ("t", "x", "y", "vx", "vy",
              "ke_gas", "ke_ball", "pe_ball", "e_total", "temp",
              "rate_x", "rate_y", "J_x", "J_y",
              "ball_hits", "wall_hits")

    def __init__(self, y_ref=0.0):
        self.y_ref = y_ref
        self.data = {k: [] for k in self.FIELDS}
        self.last_t = None            # time of the previous record

    def save(self, t, particle_vel, ball_pos, ball_vel, g, counter):
        ke_gas, ke_ball, pe_ball, e_total, temp = Total_energy_parts(
            particle_vel, ball_pos, ball_vel, g, self.y_ref)

        record_time = 0.0 if self.last_t is None else t - self.last_t
        if record_time > 0:
            rate = counter.ball_impulse / record_time
        else:
            rate = np.zeros(2)        # the t = 0 record has no time behind it
        self.last_t = t

        row = (t, ball_pos[0], ball_pos[1], ball_vel[0], ball_vel[1],
               ke_gas, ke_ball, pe_ball, e_total, temp,
               rate[0], rate[1],
               counter.total_ball_impulse[0], counter.total_ball_impulse[1],
               counter.ball_hits, counter.wall_hits)
        for k, v in zip(self.FIELDS, row):
            self.data[k].append(float(v))

    def arrays(self):
        """All the records as numpy arrays, in a dictionary keyed by field name."""
        return {k: np.array(v) for k, v in self.data.items()}

    def energy_drift(self):
        """Largest relative change of the total energy since the first record.
        Should be rounding size, far under the plan's 1e-9: the collisions are
        elastic, and Advance_one_step moves the ball with the exact formula for
        constant g, so no energy is made or lost. Anything bigger means a bug."""
        e = np.array(self.data["e_total"])
        if e.size == 0 or e[0] == 0:
            return float("nan")
        return float(np.max(np.abs(e - e[0])) / abs(e[0]))


# ---- After the run -------------------------------------------------------------

def Derive_steady_state(rec, t_start, t_stop=None, g=None):
    """Terminal speed V, drag force F and gamma = F / V from the steady fall.

    rec      a Recorder from one finished run
    t_start  start of the steady window. Use a few relaxation times
             (3 * info["relax_time"] from Compute_time_step); before that the
             ball is still speeding up and F is less than M g.
    t_stop   end of the window (default: the end of the run)
    g        gravity of the run, used for F_expected = M g (optional)

    V  is the downward speed: minus the slope of y against t over the window.
    F  is the drag force: the slope of the running impulse J_y against t over
       the window (the impulse the gas gave the ball per unit time, upward).
    Using slopes of straight-line fits uses every record and is less noisy than
    comparing only the first and last points.

    Returns a dictionary: V, F, gamma (= F / V), V_mean (the mean of -vy, as a
    cross-check), F_expected (= M g, which F should equal in a steady fall;
    nan if g is not given), window (t_first, t_last) and n_records.
    """
    d = rec.arrays()
    t = d["t"]
    mask = t >= t_start
    if t_stop is not None:
        mask &= t <= t_stop
    if np.count_nonzero(mask) < 3:
        raise ValueError("Derive_steady_state: fewer than 3 records in the window. "
                         "The run was too short or t_start is too late.")

    ts = t[mask]
    V = -np.polyfit(ts, d["y"][mask], 1)[0]
    F = np.polyfit(ts, d["J_y"][mask], 1)[0]
    V_mean = -float(np.mean(d["vy"][mask]))

    return {
        "V": float(V),
        "F": float(F),
        "gamma": float(F / V) if V != 0 else float("nan"),
        "V_mean": V_mean,
        "F_expected": float(mass_ball * g) if g is not None else float("nan"),
        "window": (float(ts[0]), float(ts[-1])),
        "n_records": int(ts.size),
    }


def Fit_gamma(V_list, F_list):
    """gamma_measured from a sweep over g: the slope of F against V.

    V_list, F_list   one terminal speed and drag force per run (one per g)

    The drag is F = gamma * V, so the line should pass through zero. Two fits
    are returned: a free straight line (slope and intercept) and a line forced
    through the origin. If the intercept is far from 0, the drag is not linear
    over this range of V.

    Returns a dictionary: gamma (free-fit slope), intercept,
    gamma_origin (through-origin slope), gamma_each (F / V for each run).
    """
    V = np.asarray(V_list, dtype=float)
    F = np.asarray(F_list, dtype=float)
    if V.size < 2:
        raise ValueError("Fit_gamma needs at least 2 runs (different g values)")
    slope, intercept = np.polyfit(V, F, 1)
    return {
        "gamma": float(slope),
        "intercept": float(intercept),
        "gamma_origin": float((V @ F) / (V @ V)),
        "gamma_each": F / V,
    }


# Simulation: one run (the main loop) and the sweep over g


def Run_simulation(g, seed=1, box=box, t_end=5000.0, record_dt=1.0,
                   check_geometry=False, verbose=True):
    """One drop: the ball falls from rest through the gas until Stop_check ends the run.

    g               gravity for this run (simulation units)
    seed            random seed for the starting state (same seed = same run)
    box             (x_min, x_max, y_min, y_max)
    t_end           time limit
    record_dt       time between records (1 time unit, as in the plan)
    check_geometry  True = call Check_geometry after every step and stop with an
                    error if a particle is inside the ball or outside the box
                    (slower, for testing)
    verbose         True = print a short report at the end

    Returns a dictionary with
      the parameters    g, seed, N, m, M, r, R, box, dt (the plan says to save them)
      what happened     steps, t (time at the end), reason (why it stopped), run_time
      rec               the Recorder, with every record
      counter           the HitCounter
      info              the numbers behind dt, from Compute_time_step
      result            V, F, gamma, ... from Derive_steady_state
                        (None if there was no steady window)
      T_window          average gas temperature in the steady window
      energy_drift      from the Recorder
      particle_vel_start, particle_vel_end   gas velocities, for the speed histogram
    """
    clock = time.perf_counter()

    # Time step from the hit rate, and how many steps make one record
    dt, info = Compute_time_step(box, g=g, kT=kT, verbose=False)
    steps_per_record = max(1, round(record_dt / dt))

    # Starting state
    rng = np.random.default_rng(seed)
    particle_pos, particle_vel, ball_pos, ball_vel = Initial_conditions(box, rng)
    particle_vel_start = particle_vel.copy()

    # Counters, and the record at t = 0
    counter = HitCounter()
    rec = Recorder(y_ref=box[2])                 # PE measured up from the floor
    rec.save(0.0, particle_vel, ball_pos, ball_vel, g, counter)
    counter.reset_record()

    # Main loop: one time step each time round
    step = 0
    while True:
        Advance_one_step(particle_pos, particle_vel, ball_pos, ball_vel, box, counter, dt, g)
        step += 1
        t = step * dt              # better than t += dt, which slowly piles up rounding error

        if check_geometry:
            inside_ball, outside_box = Check_geometry(particle_pos, ball_pos, box)
            if inside_ball or outside_box:
                raise RuntimeError(f"Geometry check failed at step {step} (t = {t:g}): "
                                   f"{inside_ball} particle(s) inside the ball, "
                                   f"{outside_box} outside the box")

        if step % steps_per_record == 0:
            rec.save(t, particle_vel, ball_pos, ball_vel, g, counter)
            counter.reset_record()

        stop, reason = Stop_check(ball_pos, ball_vel, t, box, t_end)
        if stop:
            break

    # Save the final state too, unless it was just saved or it is broken
    if step % steps_per_record != 0 and reason != "not finite":
        rec.save(t, particle_vel, ball_pos, ball_vel, g, counter)
        counter.reset_record()

    # Drag from the steady window: 3 relaxation times after the start, to the end.
    # A broken run ("not finite") is thrown away, as the Stop_check notes say.
    result, T_window = None, float("nan")
    if reason != "not finite":
        try:
            result = Derive_steady_state(rec, t_start=3 * info["relax_time"], g=g)
        except ValueError:
            result = None                  # too short: fewer than 3 records in the window
    if result is not None:
        d = rec.arrays()
        first, last = result["window"]
        in_window = (d["t"] >= first) & (d["t"] <= last)
        T_window = float(np.mean(d["temp"][in_window]))

    run = {
        "g": g, "seed": seed, "N": len(particle_pos),
        "m": mass_particle, "M": mass_ball, "r": radious_particles, "R": radious_ball,
        "box": tuple(box), "dt": dt,
        "steps": step, "t": t, "reason": reason,
        "rec": rec, "counter": counter, "info": info,
        "result": result, "T_window": T_window,
        "energy_drift": rec.energy_drift(),
        "particle_vel_start": particle_vel_start,
        "particle_vel_end": particle_vel.copy(),
        "run_time": time.perf_counter() - clock,
    }

    if verbose:
        print(f"g = {g:g}, seed {seed}: stopped ({reason}) at t = {t:.1f}, "
              f"{step:,} steps of dt = {dt:g}, {run['run_time']:.0f} s")
        if result is None:
            print("    no steady window: the run was too short")
        else:
            print(f"    V = {result['V']:.4f}   F = {result['F']:.4f} (M g = {result['F_expected']:.4f})"
                  f"   F / V = {result['gamma']:.2f}   gas T in the window = {T_window:.3f}")
        print(f"    checks: energy drift {run['energy_drift']:.1e}, "
              f"steps with 2+ ball hits {100 * counter.multi_hit_steps / step:.2f}%, "
              f"receding {counter.receding}")
    return run


def Drag_sweep(g_values=G_VALUES, seeds=(1,), **run_options):
    """Run every g with every seed, then fit gamma (the slope of F against V).

    g_values      the g values to run
    seeds         one run per seed for each g (the plan suggests 3 to 5 seeds)
    run_options   passed on to Run_simulation (box, t_end, record_dt,
                  check_geometry, verbose)

    Returns (runs, table, fit):
      runs   every Run_simulation result, in a list
      table  one dictionary per g, averaged over the seeds:
             g, V, V_err, F, F_err, F_expected (= M g), gamma (= F / V),
             T_window, gamma_pred (the plan's prediction at T_window), n_runs.
             The errors are the spread over the seeds / sqrt(number of seeds),
             so they are nan with one seed.
      fit    Fit_gamma of F against V (None with fewer than 2 g values)
    """
    runs, table = [], []
    for g in g_values:
        good = []                                  # runs of this g with a steady window
        for seed in seeds:
            run = Run_simulation(g, seed=seed, **run_options)
            runs.append(run)
            if run["result"] is not None:
                good.append(run)
        if not good:
            print(f"WARNING: no usable run for g = {g:g}")
            continue

        V = np.array([run["result"]["V"] for run in good])
        F = np.array([run["result"]["F"] for run in good])
        T = np.array([run["T_window"] for run in good])
        k = len(good)

        def error(x):          # spread over the seeds / sqrt(number of seeds)
            return float(np.std(x, ddof=1) / np.sqrt(k)) if k > 1 else float("nan")

        # The plan's prediction: gamma = sqrt(2 pi) n m D v_th M / (M + m), D = 2 (R + r).
        # Compute_time_step's gamma is the same without the M / (M + m). v_th = sqrt(kT / m)
        # and the gas warms up during a run, so gamma is scaled by sqrt(T_window / kT).
        gamma_pred = (good[0]["info"]["gamma"] * mass_ball / (mass_ball + mass_particle)
                      * np.sqrt(T.mean() / kT))

        table.append({
            "g": g, "V": float(V.mean()), "V_err": error(V),
            "F": float(F.mean()), "F_err": error(F), "F_expected": mass_ball * g,
            "gamma": float(F.mean() / V.mean()),
            "T_window": float(T.mean()), "gamma_pred": float(gamma_pred),
            "n_runs": k,
        })

    fit = None
    if len(table) >= 2:
        fit = Fit_gamma([row["V"] for row in table], [row["F"] for row in table])

    print()
    print(f"Drag sweep: {len(seeds)} seed(s) per g")
    print("       g        V    V_err        F      M g    F / V   T_window   gamma_pred")
    for row in table:
        print(f"  {row['g']:6g}  {row['V']:7.4f}  {row['V_err']:7.4f}  {row['F']:7.4f}"
              f"  {row['F_expected']:7.4f}  {row['gamma']:7.2f}  {row['T_window']:9.3f}"
              f"  {row['gamma_pred']:11.2f}")
    if fit is not None:
        print(f"gamma measured = slope of F against V = {fit['gamma']:.2f} "
              f"(intercept {fit['intercept']:.3f});  through the origin: {fit['gamma_origin']:.2f}")
    return runs, table, fit


# ---- Saving the results -----------------------------------------------------------

def Save_csv(filename, columns, rows):
    """Write a table to a CSV file: a line of column names, then one line per row."""
    def text(v):
        return f"{v:.10g}" if isinstance(v, (float, np.floating)) else str(v)
    with open(filename, "w") as f:
        f.write(",".join(columns) + "\n")
        for row in rows:
            f.write(",".join(text(v) for v in row) + "\n")


def Save_results(runs, table, folder="results"):
    """Save everything the plots need, so they can be made without running again:
         folder/run_g<g>_seed<seed>.csv     every record of one run (Recorder.FIELDS)
         folder/speeds_g<g>_seed<seed>.csv  gas speeds at the start and the end
         folder/runs.csv                    one line per run: its parameters and result
         folder/drag_sweep.csv              the sweep table, one line per g
    """
    os.makedirs(folder, exist_ok=True)
    nan = float("nan")
    for run in runs:
        name = f"g{run['g']:g}_seed{run['seed']}"
        d = run["rec"].data
        Save_csv(os.path.join(folder, f"run_{name}.csv"), Recorder.FIELDS,
                 zip(*(d[k] for k in Recorder.FIELDS)))
        speed_start = np.sqrt(np.sum(run["particle_vel_start"] ** 2, axis=1))
        speed_end = np.sqrt(np.sum(run["particle_vel_end"] ** 2, axis=1))
        Save_csv(os.path.join(folder, f"speeds_{name}.csv"), ("speed_start", "speed_end"),
                 zip(speed_start, speed_end))

    columns = ("g", "seed", "N", "m", "M", "r", "R", "x_min", "x_max", "y_min", "y_max",
               "dt", "steps", "t_final", "reason", "V", "F", "F_expected", "gamma",
               "T_window", "energy_drift")
    rows = []
    for run in runs:
        res = run["result"] or {}
        rows.append([run["g"], run["seed"], run["N"], run["m"], run["M"], run["r"], run["R"],
                     *run["box"], run["dt"], run["steps"], run["t"], run["reason"],
                     res.get("V", nan), res.get("F", nan), run["M"] * run["g"],
                     res.get("gamma", nan), run["T_window"], run["energy_drift"]])
    Save_csv(os.path.join(folder, "runs.csv"), columns, rows)

    columns = ("g", "V", "V_err", "F", "F_err", "F_expected", "gamma",
               "T_window", "gamma_pred", "n_runs")
    Save_csv(os.path.join(folder, "drag_sweep.csv"), columns,
             ([row[c] for c in columns] for row in table))


# Plotting (Kaitlyn)
# Left for the plotting task. Everything to plot comes out of Drag_sweep (see the
# main block below), or from the CSV files that Save_results writes:
#   runs[i]["rec"].arrays()   records of run i: t, x, y, vx, vy, ke_gas, ke_ball,
#                             pe_ball, e_total, temp, rate_x, rate_y (the drag in
#                             each record), J_x, J_y, ball_hits, wall_hits
#                             (also in results/run_g<g>_seed<seed>.csv)
#   runs[i]["result"]         V, F, gamma, F_expected and window of run i
#   runs[i]["particle_vel_start"], runs[i]["particle_vel_end"]
#                             gas velocities, for the speed histogram
#                             (speeds also in results/speeds_g<g>_seed<seed>.csv)
#   table                     one row per g: g, V, V_err, F, F_err, F_expected,
#                             gamma, T_window, gamma_pred (results/drag_sweep.csv)
#   fit                       gamma, intercept, gamma_origin, gamma_each (Fit_gamma)



# ---- Plots ------------------------------------------------------------------------
# Every function takes what Drag_sweep returns (runs, table, fit) and saves a PNG in
# the results folder. Nothing opens a window, so it also works on a server; pass
# show=True to Make_all_plots to see them on screen as well.

def _first_runs_by_g(runs):
    """One run per g (the first seed that has a steady window), sorted by g."""
    chosen = {}
    for run in runs:
        if run["result"] is not None and run["g"] not in chosen:
            chosen[run["g"]] = run
    return [chosen[g] for g in sorted(chosen)]


def _colors(n):
    """One colour per g, the same in every figure."""
    return [plt.cm.viridis(x) for x in np.linspace(0.05, 0.85, max(n, 2))][:n]


def _finish(fig, path, show):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)


def Plot_energy(runs, folder, show=False):
    """Energy bookkeeping for each g (first seed): how much each energy has changed
    since t = 0, and the relative drift of the total (should be rounding size)."""
    chosen = _first_runs_by_g(runs)
    fig, axes = plt.subplots(len(chosen), 2, figsize=(11, 3.2 * len(chosen)), squeeze=False)
    for (ax_change, ax_drift), run in zip(axes, chosen):
        d = run["rec"].arrays()
        ax_change.plot(d["t"], d["ke_gas"] - d["ke_gas"][0], label="change in KE gas")
        ax_change.plot(d["t"], d["ke_ball"] - d["ke_ball"][0], label="change in KE ball")
        ax_change.plot(d["t"], d["pe_ball"] - d["pe_ball"][0], label="change in PE ball")
        ax_change.plot(d["t"], d["e_total"] - d["e_total"][0], "k--", label="change in total")
        ax_change.set_xlabel("time"); ax_change.set_ylabel("energy change")
        ax_change.set_title(f"g = {run['g']:g}: where the energy goes")
        ax_change.legend(fontsize=8)

        drift = np.abs(d["e_total"] - d["e_total"][0]) / abs(d["e_total"][0])
        ax_drift.semilogy(d["t"], np.maximum(drift, 1e-17), color="k")
        ax_drift.set_xlabel("time"); ax_drift.set_ylabel("|E - E0| / E0")
        ax_drift.set_title(f"total energy drift (max {run['energy_drift']:.1e})")
    _finish(fig, os.path.join(folder, "plot_energy.png"), show)


def Plot_temperature(runs, folder, show=False):
    """Gas temperature (KE_gas / N) against time, one line per g."""
    chosen = _first_runs_by_g(runs)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for color, run in zip(_colors(len(chosen)), chosen):
        d = run["rec"].arrays()
        ax.plot(d["t"], d["temp"], color=color, label=f"g = {run['g']:g}")
    ax.axhline(kT, color="gray", ls=":", label="kT")
    ax.set_xlabel("time"); ax.set_ylabel("T = KE_gas / N"); ax.legend()
    ax.set_title("Gas temperature (the falling ball slowly heats the gas)")
    _finish(fig, os.path.join(folder, "plot_temperature.png"), show)


def Plot_fall(runs, folder, show=False):
    """Ball height and downward speed against time, with the measured V (solid
    segment over the steady window) and the predicted V_term (dashed)."""
    chosen = _first_runs_by_g(runs)
    fig, (ax_y, ax_v) = plt.subplots(1, 2, figsize=(12, 4.5))
    for color, run in zip(_colors(len(chosen)), chosen):
        d = run["rec"].arrays()
        res = run["result"]
        ax_y.plot(d["t"], d["y"], color=color, label=f"g = {run['g']:g}")
        ax_v.plot(d["t"], -d["vy"], color=color, alpha=0.6, label=f"g = {run['g']:g}")
        ax_v.axhline(run["info"]["V_term"], color=color, ls="--", lw=1)
        ax_v.plot(res["window"], [res["V"]] * 2, color=color, lw=3)
    ax_y.set_xlabel("time"); ax_y.set_ylabel("ball height y"); ax_y.legend()
    ax_y.set_title("Ball height")
    ax_v.set_xlabel("time"); ax_v.set_ylabel("downward speed")
    ax_v.set_title("Speed (dashed = predicted V_term, thick = measured V)")
    ax_v.legend()
    _finish(fig, os.path.join(folder, "plot_fall.png"), show)


def Plot_drag_rate(runs, folder, show=False, smooth=10):
    """Impulse rate on the ball (the drag force in each record) against time, one
    panel per g. The steady window is shaded, and M g is the line F should settle on."""
    chosen = _first_runs_by_g(runs)
    fig, axes = plt.subplots(len(chosen), 1, figsize=(8, 2.8 * len(chosen)),
                             sharex=False, squeeze=False)
    for ax, run in zip(axes[:, 0], chosen):
        d = run["rec"].arrays()
        res = run["result"]
        ax.plot(d["t"], d["rate_y"], color="tab:blue", alpha=0.35, lw=0.8, label="per record")
        if len(d["t"]) > smooth:
            kernel = np.ones(smooth) / smooth
            ax.plot(d["t"][smooth - 1:], np.convolve(d["rate_y"], kernel, mode="valid"),
                    color="tab:blue", label=f"{smooth}-record average")
        ax.axhline(mass_ball * run["g"], color="k", ls="--", label="M g")
        ax.axhline(res["F"], color="tab:red", lw=1.5, label=f"measured F = {res['F']:.3f}")
        ax.axvspan(*res["window"], color="gray", alpha=0.15)
        ax.set_ylabel("force on ball (up)")
        ax.set_title(f"g = {run['g']:g}", fontsize=10)
        ax.legend(fontsize=8, loc="lower right")
    axes[-1, 0].set_xlabel("time")
    _finish(fig, os.path.join(folder, "plot_drag_rate.png"), show)


def Plot_drag_curve(table, fit, folder, show=False):
    """The main result: drag force F against terminal speed V, with error bars,
    the fitted line, the line through the origin, and the prediction."""
    V = np.array([row["V"] for row in table])
    F = np.array([row["F"] for row in table])
    Verr = np.nan_to_num(np.array([row["V_err"] for row in table]))
    Ferr = np.nan_to_num(np.array([row["F_err"] for row in table]))

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.errorbar(V, F, xerr=Verr, yerr=Ferr, fmt="o", color="tab:blue", capsize=3,
                label="measured F")
    ax.plot(V, [row["F_expected"] for row in table], "kx", label="M g (expected F)")
    vv = np.linspace(0, V.max() * 1.1, 50)
    if fit is not None:
        ax.plot(vv, fit["gamma"] * vv + fit["intercept"], "-", color="tab:red",
                label=f"fit: slope {fit['gamma']:.2f}, intercept {fit['intercept']:.2f}")
        ax.plot(vv, fit["gamma_origin"] * vv, ":", color="tab:red",
                label=f"through origin: {fit['gamma_origin']:.2f}")
    gamma_pred = float(np.mean([row["gamma_pred"] for row in table]))
    ax.plot(vv, gamma_pred * vv, "--", color="gray", label=f"predicted: {gamma_pred:.2f}")
    ax.set_xlabel("terminal speed V"); ax.set_ylabel("drag force F")
    ax.set_title("Drag force against speed"); ax.legend(fontsize=8)
    _finish(fig, os.path.join(folder, "plot_drag_curve.png"), show)


def Plot_speed_histogram(runs, folder, show=False):
    """Gas speed distribution at the start and end of the first run, with the 2D
    Maxwell-Boltzmann curve for kT. Shows the gas stays thermal."""
    run = _first_runs_by_g(runs)[0]
    m = mass_particle
    speed_start = np.sqrt(np.sum(run["particle_vel_start"] ** 2, axis=1))
    speed_end = np.sqrt(np.sum(run["particle_vel_end"] ** 2, axis=1))
    v = np.linspace(0, max(speed_start.max(), speed_end.max()), 300)
    maxwell = (m * v / kT) * np.exp(-m * v ** 2 / (2 * kT))     # 2D Maxwell-Boltzmann

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(0, v.max(), 50)
    ax.hist(speed_start, bins=bins, density=True, alpha=0.5, label="start")
    ax.hist(speed_end, bins=bins, density=True, alpha=0.5, label="end")
    ax.plot(v, maxwell, "k-", label="2D Maxwell-Boltzmann")
    ax.set_xlabel("particle speed"); ax.set_ylabel("probability density")
    ax.set_title(f"Gas speeds (g = {run['g']:g})"); ax.legend()
    _finish(fig, os.path.join(folder, "plot_speed_histogram.png"), show)


def Make_all_plots(runs, table, fit, folder="results", show=False):
    """Make every plot and save the PNG files in `folder`."""
    os.makedirs(folder, exist_ok=True)
    if not table:
        print("No usable runs, so no plots were made.")
        return
    Plot_energy(runs, folder, show)
    Plot_temperature(runs, folder, show)
    Plot_fall(runs, folder, show)
    Plot_drag_rate(runs, folder, show)
    Plot_drag_curve(table, fit, folder, show)
    Plot_speed_histogram(runs, folder, show)
    print(f"Saved the plots in the '{folder}' folder.")


# Run it
if __name__ == "__main__":
    QUICK_TEST = False      # True = small box and 3,000 particles: a fast check that it all runs
    SEEDS = (1, 2, 3)       # one run per seed for each g (the plan suggests 3 to 5 seeds)

    if QUICK_TEST:
        N_particles = 3000                    # about the same density in a smaller box
        run_box = (0.0, 60.0, 0.0, 100.0)
        check, folder = True, "results_quick_test"    # also check the geometry every step
    else:
        run_box = box
        check, folder = False, "results"

    clock = time.perf_counter()
    runs, table, fit = Drag_sweep(G_VALUES, seeds=SEEDS, box=run_box, check_geometry=check)
    Save_results(runs, table, folder)
    Make_all_plots(runs, table, fit, folder)
    print(f"Saved the results in the '{folder}' folder. Total time {time.perf_counter() - clock:.0f} s")