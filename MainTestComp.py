# N-Body in class project

# Initial Conditions and Variables, Packages, and Modules

import numpy as np
import matplotlib.pyplot as plt
import time


mass_ball = 200     # Mass of the ball (big particle)
mass_particle = 1       # Mass of small particles

radious_ball = 5       # Radious of the ball
radious_particles = 0.5     # Radious of the small particles

N_particles = 10**4

initial_V_x_ball = 0.   # Please change here I just put a number

Initial_V_y_ball = 0.   # Please change here I just put a number

gravity_const = 9.8
"""
Note (From Javad): our plan sweeps g = 0.006, 0.0125, 0.025 and 0.05 (simulation units,
where kT = 1 and m = 1). With 9.8 the ball would fall at about 16, far faster than
the gas particles (typical speed about 1), and reach the floor within about 10 time
units, so there would be no slow, steady fall to measure the drag on.
"""


# Energy Function

""""
def Total_Energy():

    # KE
    # PE


"""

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

# In the main loop:
#     counter = HitCounter()                     # once, before the loop
#     ...each step:
#     Advance_one_step(particle_pos, particle_vel, ball_pos, ball_vel, box, counter, dt, g)
#     t += dt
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

# Add functions here

"""
def


"""


# ==============================================================================
# Quantity computation
# ==============================================================================
# Nothing above this line was changed. This section only reads the variables at
# the top of the file (mass_ball, mass_particle, N_particles) and the HitCounter
# that Handle_collisions already fills in.
#
# During the run, once per record:
#     impulse rate on the ball, KE of the gas, KE of the ball, PE of the ball,
#     total energy, gas temperature (KE_gas / number of particles)
# After the run:
#     terminal speed V, drag force F, gamma_measured = slope of F against V
#
# Suggested use in the main loop (see the HitCounter notes above):
#
#     counter = HitCounter()
#     rec = Recorder(y_ref=box[2])                 # PE measured up from the floor
#     rec.save(t, particle_vel, ball_pos, ball_vel, g, counter)   # t = 0 record
#     counter.reset_record()
#     for step in range(n_steps):
#         Advance_one_step(particle_pos, particle_vel, ball_pos, ball_vel, box, counter, dt, g)
#         t += dt
#         if (step + 1) % steps_per_record == 0:
#             rec.save(t, particle_vel, ball_pos, ball_vel, g, counter)
#             counter.reset_record()
#         stop, reason = Stop_check(ball_pos, ball_vel, t, box, t_end)
#         if stop:
#             break
#     result = Derive_steady_state(rec, t_start=3 * info["relax_time"])  # info from Compute_time_step
#     # repeat for each g, then:
#     fit = Fit_gamma([r["V"] for r in results], [r["F"] for r in results])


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
        Should be about rounding size (the collisions are elastic). Note that the
        ball's fall uses a constant-g update, so a small dt-dependent drift is
        possible, but it should not grow steadily."""
        e = np.array(self.data["e_total"])
        if e.size == 0 or e[0] == 0:
            return float("nan")
        return float(np.max(np.abs(e - e[0])) / abs(e[0]))


# ---- After the run -------------------------------------------------------------

def Derive_steady_state(rec, t_start, t_stop=None):
    """Terminal speed V, drag force F and gamma = F / V from the steady fall.

    rec      a Recorder from one finished run
    t_start  start of the steady window. Use a few relaxation times
             (3 * info["relax_time"] from Compute_time_step); before that the
             ball is still speeding up and F is less than M g.
    t_stop   end of the window (default: the end of the run)

    V  is the downward speed: minus the slope of y against t over the window.
    F  is the drag force: the slope of the running impulse J_y against t over
       the window (the impulse the gas gave the ball per unit time, upward).
    Using slopes of straight-line fits uses every record and is less noisy than
    comparing only the first and last points.

    Returns a dictionary: V, F, gamma (= F / V), V_mean (the mean of -vy, as a
    cross-check), F_expected (= M g, which F should equal in a steady fall),
    window (t_first, t_last) and n_records.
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

if __name__ == "__main__":
    v = np.array([[1., 0.]] * 4)
    print(Kinetic_energy_gas(v))                           # expect 2.0
    print(Kinetic_energy_ball(np.array([0., -1.])))        # expect 100.0 (M = 200)
    print(Potential_energy_ball(np.array([0., 3.]), 0.05)) # expect 30.0
    print(Gas_temperature(2.0, 4))                         # expect 0.5
    
