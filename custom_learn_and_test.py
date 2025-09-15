import numpy as np
from irsim.lib import register_behavior

# Grid celsl
GRID_W, GRID_H = 4, 3
START = (0, 0)
GOAL  = (3, 2)
TRAP  = (3, 1)
WALL  = (1, 1)

# Actions: 0→, 1←, 2↑, 3↓ (dx,dy)
ACTIONS = [(1,0), (-1,0), (0,1), (0,-1)]

# Params
STEP_REWARD = -0.04
GOAL_REWARD =  1.0
TRAP_REWARD = -1.0
ALPHA = 0.5
GAMMA = 1.0
EPS_INIT = 0.2
EPS_MIN  = 0.01
EPS_DECAY = 0.995   # decay for each round

# Global vars
_Q = {}          # dict: (x,y) -> np.array(4,) for 4 possible directions
_pos = START
_eps = EPS_INIT

def _ensure(s): # Create new line of Q table for new states
    if s not in _Q:
        _Q[s] = np.zeros(4, dtype=float)

def _valid(nx, ny): # Check if state is valid
    return (0 <= nx < GRID_W) and (0 <= ny < GRID_H) and (nx, ny) != WALL

def _valid_actions(x, y): # List valid steps from one state
    idxs = []
    for i, (dx, dy) in enumerate(ACTIONS):
        nx, ny = x + dx, y + dy
        if _valid(nx, ny):
            idxs.append(i)
    return idxs

def _move(x, y, a): # Get new steate
    dx, dy = ACTIONS[a]
    nx, ny = x + dx, y + dy
    if not _valid(nx, ny):
        nx, ny = x, y
    return nx, ny

# TRAIN ------------------------------------------------------------------------------------------------
_train_inited = False
_train_eps_done = 0

@register_behavior("diff", "train")
def train(ego_object, objects=None, **kw):
    global _train_inited, _pos, _eps, _train_eps_done

    # One-time place at START center
    if not _train_inited:
        _train_inited = True
        _pos = START
        ego_object.set_state([START[0] + 0.5, START[1] + 0.5, 0.0]) # Move robot to start pos

    s = _pos 
    acts = _valid_actions(s[0], s[1])
    if not acts:            # shouldn't happen in this grid
        a = 0
    elif (np.random.rand() < _eps) or (s not in _Q):
        a = np.random.choice(acts)                 # explore
    else:
        _ensure(s)
        a = acts[int(np.argmax(_Q[s][acts]))]      # move in teh direction with the highest Q value
    # Take action and get new x and y coor.
    nx, ny = _move(s[0], s[1], a)

    # Reward and terminal state
    if   (nx, ny) == GOAL: reward, terminal = GOAL_REWARD, True
    elif (nx, ny) == TRAP: reward, terminal = TRAP_REWARD, True
    else:                  reward, terminal = STEP_REWARD, False

    # Q-learning
    _ensure(s); _ensure((nx, ny))
    va_next = _valid_actions(nx, ny)
    best_next = 0.0 if terminal or not va_next else np.max(_Q[(nx, ny)][va_next]) # what is the best move to make from the new pos
    td_target = reward + GAMMA * best_next # gamma: balance between reward and best next steps
    _Q[s][a] += ALPHA * (td_target - _Q[s][a])

    # Advance & visualize
    _pos = (nx, ny)
    if terminal:
        _train_eps_done += 1 # Count training steps, not used for anything but could be useful
        _eps = max(EPS_MIN, _eps * EPS_DECAY) # decay eps, will do less exploration, more learned route
        ego_object.set_state([START[0] + 0.5, START[1] + 0.5, 0.0])
        _pos = START
        print(_Q)
    else:
        ego_object.set_state([nx + 0.5, ny + 0.5, 0.0]) # Move object

    return np.array([[0.0], [0.0]], dtype=float) # No speed just jumps

# Test -----------------------------------------------------------------------------------------------------------
_test_init = False
_test_complete = False

@register_behavior("diff", "test")
def test(ego_object, objects=None, **kw):
    global _test_init, _test_complete, _pos

    if not _test_init:
        _test_init = True
        _pos = START
        ego_object.set_state([START[0] + 0.5, START[1] + 0.5, 0.0])
 
    if not _test_complete:
        s = _pos
        _ensure(s)
        acts = _valid_actions(s[0], s[1])
        a = acts[int(np.argmax(_Q[s][acts]))] if acts else 0 # always move on the learned route
        nx, ny = _move(s[0], s[1], a)

        _pos = (nx, ny)
        ego_object.set_state([nx + 0.5, ny + 0.5, 0.0])

        if (nx, ny) in (GOAL, TRAP):
            _test_complete = True

    return np.array([[0.0], [0.0]], dtype=float)
