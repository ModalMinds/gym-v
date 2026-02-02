# Minigrid Action Space Documentation

This document explains the action space for all 7 Minigrid environments. All environments share the **same action space** with 7 possible actions.

## Universal Action Space

All Minigrid environments use the same action mapping:

| Action | Integer Code | Description |
|--------|--------------|-------------|
| `left` | 0 | Turn left 90 degrees (stay in place, only change facing direction) |
| `right` | 1 | Turn right 90 degrees (stay in place, only change facing direction) |
| `forward` | 2 | Move forward one cell in the direction you're facing |
| `pickup` | 3 | Pick up the object directly in front of you |
| `drop` | 4 | Drop the object you're currently carrying |
| `toggle` | 5 | Interact with the object directly in front (open/close doors, toggle switches) |
| `done` | 6 | Declare task complete (optional, most tasks complete automatically) |

## Important Notes

### First-Person View
All environments use **first-person view** (`agent_pov=True`), which means:
- Agents can only see a **7×7 grid** directly in front of them
- Vision is blocked by walls and closed doors (in most environments)
- Agents cannot see behind them or outside their field of view
- Exploration requires turning and moving to discover the environment

### Action Behavior
- **Turning actions** (`left`, `right`): The agent stays in place and only changes facing direction
- **Movement action** (`forward`): The agent attempts to move forward; if blocked by a wall or closed door, the agent stays in place
- **Interaction actions** (`pickup`, `drop`, `toggle`): Only affect objects **directly in front** of the agent (in the cell the agent is facing)

## Environment-Specific Action Usage

### 1. MinigridEmptyEnv
**Goal**: Reach the green goal square in an empty grid.

**Commonly Used Actions**:
- `left`, `right`: Turn to navigate
- `forward`: Move towards goal

**Not Needed**:
- `pickup`, `drop`: No objects to interact with
- `toggle`: No interactable objects
- `done`: Optional (stepping on goal completes automatically)

---

### 2. MinigridDoorKeyEnv
**Goal**: Pick up a key, unlock a door, and reach the goal.

**Action Sequence**:
1. Navigate to find the key (using `left`, `right`, `forward`)
2. `pickup`: Pick up the key when facing it
3. Navigate to the door
4. `toggle`: Unlock and open the door when holding the key
5. Walk through the door to reach the goal

**All Actions Used**:
- `left`, `right`, `forward`: Navigation
- `pickup`: Pick up the key
- `toggle`: Unlock/open door
- `drop`: Rarely needed (can drop key after unlocking)
- `done`: Optional

---

### 3. MinigridFourRoomsEnv
**Goal**: Navigate through four connected rooms to reach the goal.

**Commonly Used Actions**:
- `left`, `right`: Turn to find gaps in walls
- `forward`: Move through rooms and gaps

**Not Needed**:
- `pickup`, `drop`: No objects to interact with
- `toggle`: No doors or switches
- `done`: Optional

---

### 4. MinigridMultiRoomEnv
**Goal**: Navigate through multiple rooms (some with doors) to reach the goal.

**Commonly Used Actions**:
- `left`, `right`, `forward`: Navigation
- `toggle`: Open doors (some may be unlocked, requiring only toggle)
- `pickup`: May need to pick up keys in some room configurations

**Notes**:
- Room configurations vary; some doors may require keys while others just need toggling
- Exploration is key to finding which rooms connect to the goal

---

### 5. MinigridLavaGapEnv
**Goal**: Cross a gap filled with lava to reach the goal.

**Commonly Used Actions**:
- `left`, `right`: Turn to align with safe path
- `forward`: Move carefully to avoid lava

**Critical Warning**:
- Stepping on lava **immediately ends the episode** (failure)
- Precise navigation is essential

**Not Needed**:
- `pickup`, `drop`: No objects
- `toggle`: No interactable objects
- `done`: Optional

---

### 6. MinigridDynamicObstaclesEnv
**Goal**: Navigate to the goal while avoiding moving obstacles.

**Commonly Used Actions**:
- `left`, `right`, `forward`: Navigate while avoiding obstacles

**Critical Warning**:
- Colliding with a **moving obstacle** causes failure
- Obstacles move randomly, requiring careful timing

**Not Needed**:
- `pickup`, `drop`: No objects
- `toggle`: No interactable objects
- `done`: Optional

---

### 7. MinigridUnlockEnv
**Goal**: Unlock a door and reach the goal behind it.

**Commonly Used Actions**:
- `left`, `right`, `forward`: Navigation
- `toggle`: Unlock the door

**Notes**:
- This environment tests unlocking mechanics
- Unlike DoorKey, the key may already be in inventory or the door may be unlockable directly

**Not Needed**:
- `pickup`, `drop`: Typically not needed (depends on variant)
- `done`: Optional

---

## Action Format

When outputting actions, simply provide the action name as a string:

```
forward
```

```
left
```

```
pickup
```

**Invalid actions** will raise a `ValueError` listing the valid action names.

---

## Vision and Exploration Strategy

Since all environments use first-person view with a 7×7 visible grid:

1. **Turn frequently** to explore surroundings
2. **Look before moving** to avoid obstacles/lava
3. **Walls and closed doors** block vision - you must navigate around them to see what's beyond
4. **Objects in front** (keys, doors) are only interactable when directly facing them

This partial observability is a core challenge of Minigrid environments and requires agents to develop exploration strategies rather than relying on full map knowledge.
