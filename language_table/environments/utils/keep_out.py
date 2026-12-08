"""Keeps the commanded effector out of a block's footprint (fixed target).

PyBullet cannot stop the position-controlled arm at a static (mass 0) block:
the tip tilts over it and is left offset from the arm. Instead the commanded
tip position is kept outside the block footprint grown by the tip radius, and
slides along that outline with Coulomb friction.
"""

import numpy as np

TIP_RADIUS = 0.0127  # cylinder_real.urdf tipLink collision radius.
KEEP_OUT_MARGIN = 0.002  # The real tip trails the commanded pose by ~1-2 mm.
KEEP_OUT_STEP = 0.002  # Sub-step length when moving the commanded tip.


def convex_hull(points):
  """Counter-clockwise convex hull of 2D points (monotone chain)."""
  pts = sorted(map(tuple, np.asarray(points, float)))
  if len(pts) < 3:
    return np.array(pts)

  def half(seq):
    out = []
    for q in seq:
      while len(out) >= 2 and np.cross(
          np.subtract(out[-1], out[-2]), np.subtract(q, out[-2])) <= 0:
        out.pop()
      out.append(q)
    return out[:-1]

  return np.array(half(pts) + half(pts[::-1]))


def push_out(polygon, radius, point):
  """Nearest point to `point` at least `radius` from the convex polygon."""
  a = polygon
  b = np.roll(polygon, -1, axis=0)
  edge = b - a
  t = np.clip(np.einsum('ij,ij->i', point - a, edge)
              / np.einsum('ij,ij->i', edge, edge), 0, 1)
  nearest = a + t[:, None] * edge
  dist = np.linalg.norm(point - nearest, axis=1)
  i = int(np.argmin(dist))
  # Counter-clockwise polygon: the point is inside if left of every edge.
  inside = bool((np.cross(edge, point - a) > 0).all())
  if not inside and dist[i] >= radius:
    return point
  if dist[i] > 1e-12:
    out = (point - nearest[i]) / dist[i] * (-1 if inside else 1)
  else:  # On the boundary: leave along the edge's outward normal.
    out = np.array([edge[i, 1], -edge[i, 0]]) / np.linalg.norm(edge[i])
  return nearest[i] + radius * out


def keep_out(start, goal, polygon, radius, friction=0.0, step=KEEP_OUT_STEP):
  """Moves from start to goal in small steps without entering the zone.

  The keep-out zone is the convex polygon grown by `radius`. A sub-step that
  would enter it is replaced by Coulomb sliding along its edge: the tip sticks
  if the sideways part of the step is at most `friction` times the inward
  part, otherwise it slides by the sideways part shortened by that amount.

  Returns:
    The reachable end position (2D).
  """
  start, goal = np.asarray(start, float), np.asarray(goal, float)
  pos = push_out(polygon, radius, start)
  count = max(1, int(np.ceil(np.linalg.norm(goal - start) / step)))
  for inc in [(goal - start) / count] * count:
    moved = pos + inc
    fixed = push_out(polygon, radius, moved)
    # A point on the zone's outline can test as inside by a rounding error and
    # come back moved by nothing or by rounding noise, which is no normal.
    gap = np.linalg.norm(fixed - moved)
    if gap <= 1e-12:
      pos = fixed
      continue
    normal = (fixed - moved) / gap  # Outward.
    inward = max(0.0, -float(inc @ normal))
    side = inc + inward * normal
    length = float(np.linalg.norm(side))
    slide = max(0.0, length - friction * inward)
    # Advance to the surface with the inward part, then slide (or stick).
    pos = push_out(polygon, radius, pos - inward * normal)
    if slide > 0:
      pos = push_out(polygon, radius, pos + side / length * slide)
  return pos


def block_footprint(client, body):
  """Convex hull of a block's collision mesh projected onto the table."""
  _, vertices = client.getMeshData(body, -1)
  pos, orn = client.getBasePositionAndOrientation(body)
  rot = np.array(client.getMatrixFromQuaternion(orn)).reshape(3, 3)
  return convex_hull((np.asarray(vertices) @ rot.T + pos)[:, :2])
