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



# Initial and boundary conditions

# Boundary conditions: a closed box with four rigid walls. A gas particle that
# reaches a wall bounces back elastically (Find_wall_hits and Reflect_off_wall,
# called by Handle_collisions every step). The ball has no wall rule: Stop_check
# ends the run before the ball gets near the floor, a side wall or the top.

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

    return Handle_collisions(particle_pos, particle_vel, ball_pos, ball_vel, box, counter, dt)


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
#   1. keep two short lists, the particles near the ball and the particles near a
#      wall (Update_near_lists). Only these can collide soon, so only these are checked,
#   2. find every particle that crossed a wall, and every particle whose path
#      during the step touched the ball (not just the ones inside it at the end),
#   3. pass each collision to the two collision resolution functions above,
#   4. count the collisions and add up the impulses since the last record.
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

NEAR_SKIN = 3.0     # extra distance the near lists keep around the ball and the walls


def Update_near_lists(particle_pos, particle_vel, ball_pos, ball_vel, box, counter, dt,
                      skin=NEAR_SKIN):
    """Keep two short lists in counter: the particles near the ball and near a wall.

    Measuring the distance from the ball (and the walls) to all 10,000 particles
    every step is slow, and almost all of them are far away. A particle can only
    hit the ball or a wall soon if it is close to it now. So, now and then, we list
        counter.near_ball   particles closer than contact + skin to the ball's centre
        counter.near_wall   particles closer than r + skin to a wall
    and each step only these are checked (about 60 and 1,000 particles).
    This is the grid idea with a single cell: the cell around the ball.

    The lists stay right until some particle could have moved more than skin,
    seen from the ball. counter.near_moved adds up the most any particle could have
    moved since the lists were made: (fastest gas speed + ball speed) * dt each step.
    When it passes the skin, the lists are made again from all the particles
    (about every 50 steps). dt can be different every step.
    """
    ball_speed = np.sqrt(ball_vel @ ball_vel)
    counter.near_moved += (counter.v_max_gas + ball_speed) * dt
    if counter.near_ball is not None and counter.near_moved <= counter.near_skin:
        return                                     # the lists are still right

    r = radious_particles
    contact = radious_ball + radious_particles
    x_min, x_max, y_min, y_max = box
    x = particle_pos[:, 0]
    y = particle_pos[:, 1]

    # Fastest gas particle now. Wall bounces don't change speeds; a ball hit can,
    # so Handle_collisions puts every particle that hits the ball on both lists.
    speed2 = np.sum(particle_vel * particle_vel, axis=1)
    counter.v_max_gas = float(np.sqrt(speed2.max())) if speed2.size else 0.0

    # The skin must be more than the farthest anything can move in one step.
    counter.near_skin = max(skin, 2 * (counter.v_max_gas + ball_speed) * dt)
    reach = contact + counter.near_skin
    s = counter.near_skin

    dist2 = (x - ball_pos[0]) ** 2 + (y - ball_pos[1]) ** 2
    counter.near_ball = np.flatnonzero(dist2 < reach * reach)
    counter.near_wall = np.flatnonzero((x < x_min + r + s) | (x > x_max - r - s)
                                       | (y < y_min + r + s) | (y > y_max - r - s))
    counter.near_moved = 0.0
    counter.near_rebuilds += 1


def Find_wall_hits(particle_pos, box, r, ids=None):
    """Find the particles that are overlapping a wall.

    A particle overlaps a wall when its centre is closer than its radius r to the
    wall (for the left wall: x < x_min + r).
    ids   the particles to check (default: all of them). Handle_collisions passes
          the near-wall list, so only particles close to a wall are checked.
    Returns a dictionary {"left": ids, "right": ids, "bottom": ids, "top": ids},
    where ids is an array of particle numbers. A particle in a corner is in two
    lists, because it bounces off two walls.
    """
    x_min, x_max, y_min, y_max = box
    if ids is None:
        ids = np.arange(len(particle_pos))
    x = particle_pos[ids, 0]          # x position of every particle checked
    y = particle_pos[ids, 1]          # y position of every particle checked

    # ids[condition] keeps the particle numbers where the condition is True.
    # A particle exactly touching a wall is not a hit yet, so these are strict < and >.
    return {
        "left": ids[x < x_min + r],
        "right": ids[x > x_max - r],
        "bottom": ids[y < y_min + r],
        "top": ids[y > y_max - r],
    }


def Find_ball_hits(particle_pos, particle_vel, ball_pos, ball_vel, contact, dt, ids=None):
    """Find the particles whose path touched the ball during the last step, earliest first.

    Looking only at where the particles are at the end of the step has two
    problems: a fast particle can go into the ball and out again within one step
    and be missed, and a hit is only seen once the particle is already inside the
    ball, so the bounce happens at the wrong place. So instead we follow each
    particle's straight path during the step, seen from the ball, and find where
    it first touched the ball's circle (radius contact = R + r).

    ids   the particles to check (default: all). Handle_collisions passes the
          near-ball list.
    Returns (hit_ids, back): particle hit_ids[k] touched the ball a time back[k]
    before the end of the step (0 = at the end, dt = at the start), earliest first.
    Usually both are empty: there are about 0.06 ball hits per step.
    """
    if ids is None:
        ids = np.arange(len(particle_pos))
    s = particle_pos[ids] - ball_pos     # where each particle is now, seen from the ball
    u = particle_vel[ids] - ball_vel     # how it moves, seen from the ball

    # A time b ago the particle was at s - u*b (a straight line). It was touching
    # the ball when that point was a distance contact from the centre:
    #     |s - u b|^2 = contact^2   ->   A b^2 - 2 B b + C = 0
    # with A = u.u, B = s.u, C = s.s - contact^2. The two answers are
    #     b_in  = (B + sqrt(B^2 - A C)) / A    when it went into the circle
    #     b_out = (B - sqrt(B^2 - A C)) / A    when it came out (if it did)
    # (no answer means the line misses the circle).
    A = np.sum(u * u, axis=1)
    B = np.sum(s * u, axis=1)
    C = np.sum(s * s, axis=1) - contact * contact
    disc = B * B - A * C
    crosses = (A > 0) & (disc > 0)                 # the line goes through the circle
    root = np.sqrt(np.where(crosses, disc, 0.0))
    A_safe = np.where(A > 0, A, 1.0)               # (avoids dividing by 0)
    b_in = np.where(crosses, (B + root) / A_safe, -1.0)
    b_out = np.where(crosses, (B - root) / A_safe, -1.0)

    # A hit in this step: the time inside the circle overlaps the step
    # (b_in >= 0 and b_out <= dt), or the particle is inside the ball now anyway.
    hit = (crosses & (b_in >= 0) & (b_out <= dt)) | (C < 0)
    back = np.clip(np.where(crosses, b_in, 0.0), 0.0, dt)[hit]
    hit_ids = ids[hit]
    order = np.argsort(-back, kind="stable")       # earliest hit (largest back) first
    return hit_ids[order], back[order]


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
        receding             particles found touching the ball that were already
                             moving away, so they didn't bounce. Should stay about 0.
        through_hits         hits where the particle was outside the ball again by
                             the end of the step. Only following the path finds
                             these; the old "inside at the end" test missed them.
        multi_hit_steps      steps with 2 or more ball hits. If this is more than
                             about 1% of the steps, dt is too big.
        steps                steps counted so far

    It also keeps the near lists between steps (see Update_near_lists):
        near_ball, near_wall, near_moved, near_skin, v_max_gas, near_rebuilds
    """

    def __init__(self):
        self.total_ball_hits = 0
        self.total_wall_hits = 0
        self.total_ball_impulse = np.zeros(2)     # (x, y)
        self.total_wall_impulse = np.zeros(2)
        self.receding = 0
        self.through_hits = 0
        self.multi_hit_steps = 0
        self.steps = 0
        # Near lists: made on the first step
        self.near_ball = None
        self.near_wall = None
        self.near_moved = 0.0
        self.near_skin = NEAR_SKIN
        self.v_max_gas = 0.0
        self.near_rebuilds = 0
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


def Handle_collisions(particle_pos, particle_vel, ball_pos, ball_vel, box, counter, dt):
    """Find this step's collisions, have them resolved, and count them.

    dt is the length of the step that was just taken (it can change from step to step).

    Order, from the pseudocode: walls first, then the ball. Ball hits are handled
    one at a time, earliest first, and each one uses the ball velocity left by the
    one before. That is what keeps the total energy exactly constant.

    Returns the impulse the gas gave the ball in this step (it is also added to counter).
    """
    # The masses and radii are read here, from the variables at the top of the file,
    # so a run with a different ball size or mass picks up the new values.
    m, M, r = mass_particle, mass_ball, radious_particles
    contact = radious_ball + radious_particles     # centres closer than this = touching

    # 0. Make the near lists again if they are out of date
    Update_near_lists(particle_pos, particle_vel, ball_pos, ball_vel, box, counter, dt)

    # 1. Particles against the walls (only the ones near a wall can have crossed one)
    #    Each wall is a mirror: Reflect_off_wall mirrors the position back inside
    #    and reverses the velocity component into the wall.
    for wall, ids in Find_wall_hits(particle_pos, box, r, counter.near_wall).items():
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

    # 2. Particles against the ball, earliest hit first. A hit changes the ball's
    #    velocity, so after each one the other paths are checked again.
    step_impulse = np.zeros(2)      # impulse on the ball during this step
    hits = 0                        # particles that really bounced off the ball
    done = []                       # particles already handled in this step
    while True:
        candidates = counter.near_ball
        if done:
            candidates = candidates[~np.isin(candidates, done)]
        hit_ids, back = Find_ball_hits(particle_pos, particle_vel, ball_pos, ball_vel,
                                       contact, dt, candidates)
        if hit_ids.size == 0:
            break
        i, b = hit_ids[0], back[0]  # the earliest hit: particle i, a time b before the end
        done.append(i)

        # Outside the ball again by the end of the step? The old test would have missed it.
        sep = particle_pos[i] - ball_pos
        if sep @ sep >= contact * contact:
            counter.through_hits += 1

        # Move the particle back along its path to where it touched the ball
        # (seen from the ball), so the bounce happens at the right place.
        pos_before = ball_pos.copy()
        vel_before = ball_vel.copy()
        particle_pos[i] -= (particle_vel[i] - vel_before) * b

        dV = Resolve_ball_hit(i, particle_pos, particle_vel, ball_pos, ball_vel, m, M, contact)
        dV = np.asarray(dV, dtype=float)

        # Two checks on Resolve_ball_hit. If either fails, the energy would quietly
        # stop being conserved, so stop the run with a clear message instead.
        if not np.array_equal(ball_pos, pos_before):
            raise ValueError("Resolve_ball_hit moved the ball; it may only change ball_vel")
        if not np.allclose(ball_vel - vel_before, dV, rtol=0.0, atol=1e-12):
            raise ValueError("Resolve_ball_hit must change ball_vel in place by the dV it returns")

        # Let the particle finish the step from the contact point, with its new velocity.
        particle_pos[i] += (particle_vel[i] - vel_before) * b

        if np.any(dV):
            # A real bounce: the ball's momentum changed by M * dV.
            hits += 1
            step_impulse += M * dV
        else:
            # The particle was touching the ball but already moving away: no bounce.
            counter.receding += 1

        # The hit may have made this particle faster than the near lists allow for,
        # so the walls keep checking it until the lists are made again.
        if not np.any(counter.near_wall == i):
            counter.near_wall = np.append(counter.near_wall, i)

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

def Stop_check(ball_pos, ball_vel, t, box, t_end, floor_gap=None, wall_gap=None,
               particle_pos=None):
    """Decide whether the run should stop after this step.

    ball_pos, ball_vel   the ball's position and velocity (2 numbers each)
    t                    the current time
    box                  (x_min, x_max, y_min, y_max)
    t_end                the time limit
    floor_gap            stop when the ball's bottom is closer than this to the floor
                         (default 2R = 10, so it grows if the ball gets bigger)
    wall_gap             stop when the ball is closer than this to a side wall or
                         the top (default R = 5)
    particle_pos         optional: also check that every gas particle is still a
                         real number. This looks at all the particles, so
                         Run_simulation passes it only at each record.

    Returns (stop, reason): stop is True or False, and reason is "not finite",
    "floor", "side wall", "top wall", "time limit", or "" when the run goes on.
    """
    R = radious_ball
    if floor_gap is None:
        floor_gap = 2 * R
    if wall_gap is None:
        wall_gap = R

    # 1. Broken run: a NaN or infinite position or velocity. Checked first because
    #    any comparison with NaN is False, so the checks below would never notice
    #    it and the run would go on until t_end. The same is true for the gas: a
    #    NaN particle would never hit anything again, so it is checked too.
    if not (np.all(np.isfinite(ball_pos)) and np.all(np.isfinite(ball_vel))):
        return True, "not finite"
    if particle_pos is not None and not np.all(np.isfinite(particle_pos)):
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

        # At each record, Stop_check also checks the gas for NaN (it looks at all particles)
        recorded = step % steps_per_record == 0
        stop, reason = Stop_check(ball_pos, ball_vel, t, box, t_end,
                                  particle_pos=particle_pos if recorded else None)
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
              f"receding {counter.receding}, pass-through hits {counter.through_hits}")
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
                   check_geometry=False, verbose=True, dt=None):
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
    dt              time step to use. None (the default) = the one Compute_time_step
                    chooses. Convergence_test sets it to compare runs at different dt.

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

    # Time step from the hit rate (unless one was given), and how many steps make one record
    dt_auto, info = Compute_time_step(box, g=g, kT=kT, verbose=False)
    if dt is None:
        dt = dt_auto
    steps_per_record = max(1, round(record_dt / dt))
    if abs(steps_per_record * dt - record_dt) > 1e-9 * record_dt:
        print(f"WARNING: record_dt = {record_dt:g} is not a whole number of steps of "
              f"dt = {dt:g}; each record covers {steps_per_record * dt:g} instead")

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

        # At each record, Stop_check also checks the gas for NaN (it looks at all particles)
        recorded = step % steps_per_record == 0
        stop, reason = Stop_check(ball_pos, ball_vel, t, box, t_end,
                                  particle_pos=particle_pos if recorded else None)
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
              f"receding {counter.receding}, pass-through hits {counter.through_hits}")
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


# ---- Convergence test: is dt small enough? ------------------------------------------

"""
# Compute_time_step only predicts a safe dt from formulas. This test checks it
against the simulation itself (the "time-step check" in our validation plan):
run the same drop at several time steps and see whether the answer changes.

  * Every dt is run with the same seeds, so each seed starts from exactly the same
    gas and ball at every dt. Each run is compared with the same seed at the
    smallest dt (the most accurate one, "the reference"). Comparing seed by seed
    cancels some of the run-to-run noise.
  * A dt passes if, for both V and F, the difference from the reference is either
    within the noise (2 standard errors) or too small to matter (under rel_tol,
    1%). The second part is needed because F is pinned close to M g, so its error
    bars are tiny and even a 0.1% difference can look "significant".
    If dt is too big, V and F drift away from the reference as dt grows.
  * The "bound" columns give the biggest difference the data still allows
    (|difference| + 2 standard errors, in %): how sharp the test was.
  * The largest dt that passes is the largest safe time step. If even
    2 x Compute_time_step's dt passes, Compute_time_step is being cautious.

Use the biggest g of the sweep: the ball is fastest there, so dt matters most.
The runs at the smallest dt are the slowest (dt / 4 takes 4 times as long).
"""

def Convergence_test(g=max(G_VALUES), dt_factors=(2.0, 1.0, 0.5, 0.25), seeds=(1, 2, 3, 4, 5),
                     box=box, folder="results", rel_tol=0.01, **run_options):
    """Run the same drop at several time steps and check that the results agree.

    g            gravity for the test (default: the biggest g of the sweep)
    dt_factors   time steps to try, as multiples of Compute_time_step's dt.
                 The smallest one is the reference.
    seeds        one run per seed at every dt (more seeds = smaller error bars)
    box          (x_min, x_max, y_min, y_max)
    folder       where convergence.csv and convergence.png are saved (None = don't save)
    rel_tol      a difference smaller than this fraction of the reference (1%) counts
                 as agreeing even if it is outside the noise
    run_options  passed on to Run_simulation (t_end, record_dt, check_geometry)

    Returns (table, runs):
      table  one dictionary per dt: dt, factor, V, V_err, F, F_err, dV, dV_err, dF,
             dF_err (differences from the reference, seed by seed), z_V, z_F
             (difference / its error), bound_V_pct, bound_F_pct (biggest difference
             the data allows, in %), passes, multi_hit_pct, through_per_run,
             hits_per_time, energy_drift, run_time
      runs   every Run_simulation result, as runs[factor][k] for seed k
    """
    dt_auto, info = Compute_time_step(box, g=g, kT=kT, verbose=False)
    factors = sorted(dt_factors, reverse=True)           # biggest dt first
    ref_factor = factors[-1]                             # the smallest dt is the reference
    run_options.setdefault("verbose", False)

    print(f"Convergence test at g = {g:g}: Compute_time_step's dt = {dt_auto:g}, "
          f"trying dt = {', '.join(f'{f * dt_auto:g}' for f in factors)}, "
          f"{len(seeds)} seeds each")

    runs = {}
    for f in factors:
        runs[f] = []
        for seed in seeds:
            run = Run_simulation(g, seed=seed, box=box, dt=f * dt_auto, **run_options)
            runs[f].append(run)
            res = run["result"]
            print(f"  dt = {f * dt_auto:<8g} seed {seed}: "
                  + ("no steady window" if res is None else
                     f"V = {res['V']:.4f}  F = {res['F']:.4f}")
                  + f"   ({run['run_time']:.0f} s)")

    def values(f, key):
        return np.array([np.nan if run["result"] is None else run["result"][key]
                         for run in runs[f]])

    def mean_err(x):
        x = x[np.isfinite(x)]
        if x.size == 0:
            return np.nan, np.nan
        err = np.std(x, ddof=1) / np.sqrt(x.size) if x.size > 1 else np.nan
        return float(np.mean(x)), float(err)

    V_ref, F_ref = values(ref_factor, "V"), values(ref_factor, "F")
    V_ref_mean, F_ref_mean = np.nanmean(V_ref), np.nanmean(F_ref)
    table = []
    for f in factors:
        V, F = values(f, "V"), values(f, "F")
        V_mean, V_err = mean_err(V)
        F_mean, F_err = mean_err(F)
        dV, dV_err = mean_err(V - V_ref)                 # seed by seed
        dF, dF_err = mean_err(F - F_ref)
        if f == ref_factor:
            z_V = z_F = 0.0
            bound_V = bound_F = 0.0
        else:
            z_V = dV / dV_err if dV_err > 0 else np.nan
            z_F = dF / dF_err if dF_err > 0 else np.nan
            bound_V = 100 * (abs(dV) + 2 * dV_err) / V_ref_mean
            bound_F = 100 * (abs(dF) + 2 * dF_err) / F_ref_mean
        ok_V = abs(z_V) < 2 or abs(dV) < rel_tol * V_ref_mean     # within the noise, or negligible
        ok_F = abs(z_F) < 2 or abs(dF) < rel_tol * F_ref_mean
        passes = bool(ok_V and ok_F)

        steps = sum(run["steps"] for run in runs[f])
        t_total = sum(run["t"] for run in runs[f])
        table.append({
            "dt": f * dt_auto, "factor": f,
            "V": V_mean, "V_err": V_err, "F": F_mean, "F_err": F_err,
            "dV": dV, "dV_err": dV_err, "dF": dF, "dF_err": dF_err,
            "z_V": float(z_V), "z_F": float(z_F),
            "bound_V_pct": float(bound_V), "bound_F_pct": float(bound_F), "passes": passes,
            "multi_hit_pct": 100 * sum(r["counter"].multi_hit_steps for r in runs[f]) / steps,
            "through_per_run": sum(r["counter"].through_hits for r in runs[f]) / len(seeds),
            "hits_per_time": sum(r["counter"].total_ball_hits for r in runs[f]) / t_total,
            "energy_drift": max(r["energy_drift"] for r in runs[f]),
            "run_time": sum(r["run_time"] for r in runs[f]) / len(seeds),
        })

    # Report
    print()
    print(f"Convergence test, g = {g:g}, {len(seeds)} seeds per dt "
          f"(reference: dt = {ref_factor * dt_auto:g})")
    print("        dt         V   V_err  V - V_ref    z_V  bound          F   F_err  F - F_ref    z_F  bound"
          "   2+ hits  through/run  energy drift   s/run   result")
    for row in table:
        ref = row["factor"] == ref_factor
        print(f"  {row['dt']:8g}  {row['V']:8.4f}  {row['V_err']:6.4f}"
              f"  {row['dV']:+9.4f}  {row['z_V']:+5.1f}  {row['bound_V_pct']:4.1f}%"
              f"  {row['F']:9.4f}  {row['F_err']:6.4f}  {row['dF']:+9.4f}  {row['z_F']:+5.1f}"
              f"  {row['bound_F_pct']:4.1f}%"
              f"   {row['multi_hit_pct']:6.2f}%  {row['through_per_run']:11.1f}"
              f"  {row['energy_drift']:12.1e}  {row['run_time']:6.0f}   "
              + ("reference" if ref else ("agrees" if row["passes"] else "DIFFERS")))

    # Largest dt that agrees with the reference, along with every smaller dt
    largest_ok = ref_factor * dt_auto
    for row in reversed(table):                          # smallest dt first
        if not row["passes"]:
            break
        largest_ok = row["dt"]
    print(f"\nLargest dt that agrees with the reference: {largest_ok:g}"
          f"   (Compute_time_step chose {dt_auto:g})")
    if largest_ok >= max(factors) * dt_auto and max(factors) > 1:
        print("Even the biggest dt tried agrees: Compute_time_step's dt is on the safe side.")
    elif largest_ok < dt_auto:
        print("WARNING: Compute_time_step's dt does NOT agree with the smaller time steps. "
              "Lower the tolerances in Compute_time_step (or use dt = largest_ok).")
    print(f"'agrees' = the difference is within the noise (2 standard errors) or under "
          f"{100 * rel_tol:g}%. The 'bound' columns say how big a difference could still be "
          f"hiding in the noise. More seeds = a sharper test.")

    if folder is not None:
        os.makedirs(folder, exist_ok=True)
        columns = list(table[0].keys())
        Save_csv(os.path.join(folder, "convergence.csv"), columns,
                 ([row[c] for c in columns] for row in table))

        # V and F against dt, with the reference marked
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        dts = np.array([row["dt"] for row in table])
        for ax, key, label in ((axes[0], "V", "terminal speed V"),
                               (axes[1], "F", "drag force F")):
            y = np.array([row[key] for row in table])
            err = np.array([row[key + "_err"] for row in table])
            ax.errorbar(dts, y, yerr=err, marker="o", capsize=4, color="#257de0")
            ax.axhline(table[-1][key], color="#666666", ls="--", lw=1,
                       label=f"reference (dt = {table[-1]['dt']:g})")
            ax.axvline(dt_auto, color="#f47230", lw=1.5,
                       label=f"Compute_time_step's dt = {dt_auto:g}")
            ax.set_xscale("log")
            ax.set_xlabel("time step dt")
            ax.set_ylabel(label)
            ax.legend(frameon=False, fontsize=8)
        axes[1].axhline(mass_ball * g, color="#191919", lw=1, ls=":", label=f"M g = {mass_ball * g:g}")
        axes[1].legend(frameon=False, fontsize=8)
        fig.suptitle(f"Convergence test, g = {g:g}: mean of {len(seeds)} seeds, "
                     f"error bars = standard error")
        fig.tight_layout()
        fig.savefig(os.path.join(folder, "convergence.png"), dpi=130)
        plt.close(fig)
        print(f"Saved {folder}/convergence.csv and {folder}/convergence.png")

    return table, runs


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
G_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"


def _color_for_g(g, g_values):
    """The same g always gets the same colour, in every figure."""
    g_sorted = sorted(set(g_values))
    return G_COLORS[g_sorted.index(g) % len(G_COLORS)]


def _style(ax, xlabel, ylabel, title=None):
    """Quiet axes: light grid, grey spines and ticks, no top or right spine."""
    ax.set_xlabel(xlabel, color=TEXT)
    ax.set_ylabel(ylabel, color=TEXT)
    if title:
        ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=TEXT_2, labelsize=9)


def _records(run):
    """The records of one run as arrays (from the Recorder, or loaded from CSV)."""
    return run["rec"].arrays() if "rec" in run else run["records"]


def _relax_time(run):
    """tau = M / gamma, the time the ball takes to reach its terminal speed."""
    if "info" in run:
        return run["info"]["relax_time"]
    return Compute_time_step(run["box"], g=run["g"], kT=kT, verbose=False)[1][
        "relax_time"
    ]


def _speeds(run, which):
    """Gas speeds at the "start" or the "end" of a run."""
    key = "speed_" + which
    if key in run:
        return run[key]
    v = run["particle_vel_" + which]
    return np.sqrt(np.sum(v * v, axis=1))


def _moving_average(x, n):
    """Average of each n neighbouring records (centred). Shorter at the ends."""
    n = max(1, min(int(n), len(x)))
    kernel = np.ones(n)
    total = np.convolve(x, kernel, mode="same")
    count = np.convolve(np.ones_like(x), kernel, mode="same")
    return total / count


def _one_run_per_g(runs, seed=None):
    """One run for each g: the given seed, or the first seed run for that g."""
    chosen = {}
    for run in runs:
        if seed is not None and run["seed"] != seed:
            continue
        chosen.setdefault(run["g"], run)
    return [chosen[g] for g in sorted(chosen)]


def Plot_speed_vs_time(runs, table, ax=None, seed=None, smooth=10):
    """Downward speed of the ball, -vy, against time, one line per g.

    The thin faint line is every record; the solid line is a moving average over
    `smooth` records. The dashed line is the terminal speed V measured from the
    steady window, and the dotted line marks where that window starts (3 tau).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    gs = [run["g"] for run in runs]
    V_of_g = {row["g"]: row["V"] for row in table}
    for run in _one_run_per_g(runs, seed):
        d = _records(run)
        c = _color_for_g(run["g"], gs)
        speed = -d["vy"]
        ax.plot(d["t"], speed, color=c, lw=0.6, alpha=0.3)
        ax.plot(d["t"], _moving_average(speed, smooth), color=c, lw=2,
                label=f"g = {run['g']:g}")
        if run["g"] in V_of_g:
            ax.axhline(V_of_g[run["g"]], color=c, ls="--", lw=1)
        ax.axvline(3 * _relax_time(run), color=c, ls=":", lw=1)
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    _style(ax, "time t", "downward speed of the ball,  -v_y",
           "Projectile speed vs time")
    ax.legend(frameon=False, fontsize=9, title="dashed = measured V,  dotted = 3 tau",
              title_fontsize=8)
    return ax


def Plot_drag_vs_time(runs, ax=None, seed=None, smooth=50):
    """Drag force on the ball (upward impulse from the gas per unit time) vs time.

    rate_y is the impulse in each record divided by the record time. It is very
    noisy (a handful of hits per record), so the solid line is a moving average
    over `smooth` records and the raw records are drawn faintly. In the steady
    fall the drag should level off at M g (dashed).
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    gs = [run["g"] for run in runs]
    for run in _one_run_per_g(runs, seed):
        d = _records(run)
        c = _color_for_g(run["g"], gs)
        t, F = d["t"][1:], d["rate_y"][1:]  # the t = 0 record has no time behind it
        ax.plot(t, F, color=c, lw=0.4, alpha=0.08)
        ax.plot(t, _moving_average(F, smooth), color=c, lw=2,
                label=f"g = {run['g']:g}")
        ax.axhline(run["M"] * run["g"], color=c, ls="--", lw=1)
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    # The raw records swing far above and below M g; zoom in on the averages.
    Mg_max = max(run["M"] * run["g"] for run in runs)
    ax.set_ylim(-0.3 * Mg_max, 1.6 * Mg_max)
    _style(ax, "time t", "drag force F (upward)", "Drag vs time")
    ax.legend(frameon=False, fontsize=9,
              title=f"solid = {smooth}-record average,  dashed = M g", title_fontsize=8)
    return ax


def Plot_drag_vs_speed(runs, table, fit, ax=None):
    """Drag force F against terminal speed V, one point per g (mean over seeds).

    Error bars are the standard error over the seeds; small open circles are the
    single runs. Lines: the free straight-line fit, the fit through the origin
    (gamma measured) and the plan's prediction gamma_pred.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6.5, 4.8))
    gs = [run["g"] for run in runs]

    for run in runs:
        res = run.get("result")
        if res:
            ax.plot(res["V"], res["F"], "o", ms=5, mfc="none", alpha=0.5,
                    color=_color_for_g(run["g"], gs))

    for row in table:
        c = _color_for_g(row["g"], gs)
        xerr = row["V_err"] if np.isfinite(row["V_err"]) else None
        yerr = row["F_err"] if np.isfinite(row["F_err"]) else None
        ax.errorbar(row["V"], row["F"], xerr=xerr, yerr=yerr, fmt="o", ms=8,
                    color=c, mec="white", mew=1.5, capsize=3, zorder=3,
                    label=f"g = {row['g']:g}")

    V_max = 1.15 * max(row["V"] for row in table)
    v = np.linspace(0, V_max, 50)
    if fit is not None:
        ax.plot(v, fit["gamma"] * v + fit["intercept"], color=TEXT, lw=1.5,
                label=f"fit: slope {fit['gamma']:.2f}, intercept {fit['intercept']:.3f}")
        ax.plot(v, fit["gamma_origin"] * v, color=TEXT_2, lw=1.2, ls="--",
                label=f"through 0: gamma = {fit['gamma_origin']:.2f}")
    gamma_pred = np.mean([row["gamma_pred"] for row in table])
    ax.plot(v, gamma_pred * v, color=TEXT_2, lw=1.2, ls=":",
            label=f"predicted: gamma = {gamma_pred:.2f}")
    ax.set_xlim(0, V_max)
    ax.set_ylim(0, None)
    _style(ax, "terminal speed V", "drag force F", "Drag vs speed")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    return ax


def Plot_energy(runs, seed=None):
    """Energy bookkeeping, one panel per g.

    KE_gas (about 10,000) is far bigger than the other terms, so each one is
    drawn as its change since t = 0. The ball loses PE, the gas gains about the
    same KE, the ball's KE stays tiny, and the total stays flat at 0.
    """
    chosen = _one_run_per_g(runs, seed)
    ncol = 2 if len(chosen) > 1 else 1
    nrow = int(np.ceil(len(chosen) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.5 * ncol, 3.8 * nrow),
                             squeeze=False)
    parts = (
        ("ke_gas", "gas KE", "#257de0", "-"),
        ("ke_ball", "projectile KE", "#00b894", "-"),
        ("pe_ball", "projectile PE", "#f47230", "-"),
        ("e_total", "total", TEXT, "--"),
    )
    for ax, run in zip(axes.flat, chosen):
        d = _records(run)
        for key, label, c, ls in parts:
            ax.plot(d["t"], d[key] - d[key][0], color=c, lw=2, ls=ls, label=label)
        drift = run.get("energy_drift")  # from the full-precision run
        if drift is None or not np.isfinite(drift):
            drift = np.max(np.abs(d["e_total"] - d["e_total"][0])) / abs(d["e_total"][0])
        _style(ax, "time t", "change since t = 0",
               f"g = {run['g']:g}   (total drift {drift:.1e})")
    for ax in list(axes.flat)[len(chosen):]:
        ax.axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Energy:", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 0.955))
    return fig


def Plot_temperature(runs, ax=None, seed=None):
    """Gas temperature (KE_gas / N) against time, one line per g.

    The PE the ball loses heats the gas, so T should rise slowly above kT = 1. The
    tick of each colour is the temperature energy conservation predicts at the
    end of that run: (PE lost - KE the ball gained) / N.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    gs = [run["g"] for run in runs]
    for run in _one_run_per_g(runs, seed):
        d = _records(run)
        c = _color_for_g(run["g"], gs)
        N = run["N"]
        ax.plot(d["t"], d["temp"], color=c, lw=2, label=f"g = {run['g']:g}")
        T_end = d["temp"][0] + (d["pe_ball"][0] - d["pe_ball"][-1]
                                - (d["ke_ball"][-1] - d["ke_ball"][0])) / N
        ax.plot(d["t"][-1], T_end, marker="_", ms=14, mew=2, color=c)
    ax.axhline(kT, color=TEXT_2, ls="--", lw=1, label=f"kT = {kT:g} (start)")
    _style(ax, "time t", "gas temperature  KE_gas / N", "Gas temperature vs time")
    ax.legend(frameon=False, fontsize=9,
              title="tick at the end = rise from the PE the ball lost", title_fontsize=8)
    return ax


def Plot_speed_histogram(runs, seed=None, g=None, bins=60):
    """Histogram of gas speeds at the start and at the end of one run.

    In 2D the Maxwell-Boltzmann speed distribution (m = 1) is
        f(v) = (v / kT) exp(-v^2 / (2 kT)),
    which at kT = 1 is v exp(-v^2 / 2) (solid). The end panel also shows f(v) at
    the gas temperature reached by the end of the run (dashed), since the gas warms.
    Default run: the biggest g (the most heating), first seed.
    """
    if g is None:
        g = max(run["g"] for run in runs)
    run = next(r for r in runs if r["g"] == g and (seed is None or r["seed"] == seed))
    d = _records(run)
    T_end = d["temp"][-1]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, which, label in ((axes[0], "start", "t = 0"),
                             (axes[1], "end", f"end, t = {d['t'][-1]:.0f}")):
        s = _speeds(run, which)
        v = np.linspace(0, max(5.0, s.max()), 400)
        ax.hist(s, bins=bins, range=(0, v[-1]), density=True, color="#257de0",
                alpha=0.55, edgecolor="white", linewidth=0.5,
                label=f"simulation ({s.size:,} particles)")
        ax.plot(v, v * np.exp(-v**2 / 2), color=TEXT, lw=2,
                label="v exp(-v²/2)   (kT = 1)")
        if which == "end":
            ax.plot(v, v / T_end * np.exp(-v**2 / (2 * T_end)), color="#f47230",
                    lw=2, ls="--", label=f"at the end temperature T = {T_end:.3f}")
        _style(ax, "speed v", "probability density" if which == "start" else "",
               f"Gas speeds, {label}")
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Speed histogram, g = {g:g}, seed {run['seed']}", color=TEXT)
    fig.tight_layout()
    return fig


def Plot_results(runs, table, fit, folder="results", show=False):
    """Make all six figures and save them as PNG files in folder."""
    os.makedirs(folder, exist_ok=True)
    figures = {}

    ax = Plot_speed_vs_time(runs, table)
    figures["plot_speed_vs_time.png"] = ax.figure
    ax = Plot_drag_vs_time(runs)
    figures["plot_drag_vs_time.png"] = ax.figure
    ax = Plot_drag_vs_speed(runs, table, fit)
    figures["plot_drag_vs_speed.png"] = ax.figure
    figures["plot_energy.png"] = Plot_energy(runs)
    ax = Plot_temperature(runs)
    figures["plot_temperature.png"] = ax.figure
    figures["plot_speed_histogram.png"] = Plot_speed_histogram(runs)

    for name, fig in figures.items():
        fig.savefig(os.path.join(folder, name), dpi=140, bbox_inches="tight")
    print(f"Saved {len(figures)} plots in the '{folder}' folder.")
    if show:
        plt.show()
    for fig in figures.values():
        plt.close(fig)


def Load_results(folder="results"):
    """Read back what Save_results wrote, so Plot_results can run without a new sweep.

    Returns (runs, table, fit) in the same shape the plotting functions expect.
    """
    import csv

    def read(name):
        with open(os.path.join(folder, name)) as f:
            return list(csv.DictReader(f))

    def num(x):
        try:
            return float(x)
        except ValueError:
            return x

    runs = []
    for row in read("runs.csv"):
        row = {k: num(v) for k, v in row.items()}
        name = f"g{row['g']:g}_seed{int(row['seed'])}"
        records = np.genfromtxt(os.path.join(folder, f"run_{name}.csv"),
                                delimiter=",", names=True)
        speeds = np.genfromtxt(os.path.join(folder, f"speeds_{name}.csv"),
                               delimiter=",", names=True)
        result = None
        if np.isfinite(row["V"]):
            result = {"V": row["V"], "F": row["F"], "gamma": row["gamma"],
                      "F_expected": row["F_expected"]}
        runs.append({
            "g": row["g"], "seed": int(row["seed"]), "N": int(row["N"]),
            "M": row["M"], "box": (row["x_min"], row["x_max"], row["y_min"], row["y_max"]),
            "result": result, "energy_drift": row["energy_drift"],
            "records": {k: records[k] for k in records.dtype.names},
            "speed_start": speeds["speed_start"], "speed_end": speeds["speed_end"],
        })

    table = [{k: num(v) for k, v in row.items()} for row in read("drag_sweep.csv")]
    fit = None
    if len(table) >= 2:
        fit = Fit_gamma([row["V"] for row in table], [row["F"] for row in table])
    return runs, table, fit


# Run it
if __name__ == "__main__":
    QUICK_TEST = False      # True = small box and 3,000 particles: a fast check that it all runs
    SEEDS = (1, 2, 3)       # one run per seed for each g (the plan suggests 3 to 5 seeds)
    CONVERGENCE_TEST = False    # True = run the time-step convergence test instead of the sweep

    if QUICK_TEST:
        N_particles = 3000                    # about the same density in a smaller box
        run_box = (0.0, 60.0, 0.0, 100.0)
        check, folder = True, "results_quick_test"    # also check the geometry every step
    else:
        run_box = box
        check, folder = False, "results"

    clock = time.perf_counter()
    if CONVERGENCE_TEST:
        # The same drop at 2x, 1x, 1/2 and 1/4 of Compute_time_step's dt, 5 seeds each,
        # at the biggest g (about 5 minutes for the full-size box)
        Convergence_test(max(G_VALUES), box=run_box, folder=folder)
    else:
        runs, table, fit = Drag_sweep(G_VALUES, seeds=SEEDS, box=run_box, check_geometry=check)
        Save_results(runs, table, folder)
        print(f"Saved the results in the '{folder}' folder.")
    print(f"Total time {time.perf_counter() - clock:.0f} s")
    clock = time.perf_counter()
    runs, table, fit = Drag_sweep(G_VALUES, seeds=SEEDS, box=run_box, check_geometry=check)
    Save_results(runs, table, folder)
    print(f"Saved the results in the '{folder}' folder. Total time {time.perf_counter() - clock:.0f} s")
