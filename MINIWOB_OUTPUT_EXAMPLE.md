# MiniWoB Adapter Output Examples

This document shows the actual outputs with the new structure where:
- **`env.description`**: Contains the current goal (dynamic)
- **`obs.text`**: Contains only visible elements (no goal)

---

## Example 1: ClickTest-v0

```python
import gym_v

env = gym_v.make("MiniWoB/ClickTest-v0")

# Before reset: goal not available yet
print(env.description)
```

**Output (before reset):**
```
MiniWoB Task: click-test

You are interacting with a web page to complete a task.

Goal: (will be shown after reset)

Available Actions:
10 different types of actions are available.

noop(wait_ms: float = 1000)
    Examples:
        noop()
        noop(500)

scroll(delta_x: float = 0, delta_y: float = 200)
    Examples:
        scroll()
        scroll(delta_y=-200)

fill(bid: str, value: str, enable_autocomplete_menu: bool = False)
    Examples:
        fill('45', "multi-line\nexample")
        fill('a12', "example with \"quotes\"")

click(bid: str)
    Examples:
        click('a51')

...

Notes:
- Elements are identified by 'bid' (browser ID) attributes
- The observation text shows all visible element IDs you can interact with
- Use these element IDs in your actions
- Actions use Python function call syntax
- Multiple actions can be chained with newlines

Example action sequences:
  click('a5')
  fill('username', 'john')
  fill('password', 'secret123')
  click('login_button')
```

```python
# Reset environment
obs_dict, info = env.reset(seed=42)
obs = obs_dict["agent_0"]

# After reset: goal is now available
print("=== env.description ===")
print(env.description)

print("\n=== obs.text ===")
print(obs.text)
```

**Output (after reset):**

**`env.description`:**
```
MiniWoB Task: click-test

You are interacting with a web page to complete a task.

Goal: Click on the "Click Me!" button.

Available Actions:
10 different types of actions are available.
...
(same actions as before)
```

**`obs.text`:**
```
Visible elements: a1
```

**`obs.image`:**
- Screenshot showing the button labeled "Click Me!"

---

## Example 2: LoginUser-v0

```python
env = gym_v.make("MiniWoB/LoginUser-v0")
obs_dict, info = env.reset(seed=42)
obs = obs_dict["agent_0"]

print("=== env.description ===")
print(env.description)

print("\n=== obs.text ===")
print(obs.text)
```

**Output:**

**`env.description`:**
```
MiniWoB Task: login-user

You are interacting with a web page to complete a task.

Goal: Enter the username "angela" and the password "9V" into the text fields and press login.

Available Actions:
...
```

**`obs.text`:**
```
Visible elements: a1, a2, a3, a4, a5
```

**Element mapping:**
- a1: Username label
- a2: Username input
- a3: Password label
- a4: Password input
- a5: Login button

---

## Example 3: ChooseList-v0

```python
env = gym_v.make("MiniWoB/ChooseList-v0")
obs_dict, info = env.reset(seed=123)
obs = obs_dict["agent_0"]

print("=== env.description ===")
print(env.description[:200])  # First 200 chars

print("\n=== obs.text ===")
print(obs.text)
```

**Output:**

**`env.description` (excerpt):**
```
MiniWoB Task: choose-list

You are interacting with a web page to complete a task.

Goal: Select "Montenegro" from the dropdown and click Submit.

Available Actions:
...
```

**`obs.text`:**
```
Visible elements: a1, a2, a3
```

---

## Example 4: Dynamic Goal Update During Episode

```python
env = gym_v.make("MiniWoB/LoginUser-v0")
obs_dict, info = env.reset(seed=42)

# Check goal after reset
print("Initial goal:", env.description.split("\n")[4])  # Goal line

# Take a step (might change goal if there's an error)
obs_dict, reward, done, truncated, info = env.step({"agent_0": "noop()"})

# Goal might update (e.g., error message)
print("After step:", env.description.split("\n")[4])
```

---

## Summary of Structure

### `env.description` (Dynamic)
- ✅ Task name
- ✅ **Current goal** (updates after reset and each step)
- ✅ Available actions
- ✅ Usage notes

### `obs.text` (Dynamic)
- ✅ **Visible elements only** (no goal)
- ✅ All element IDs with visibility > 0.5
- ✅ No truncation

### `obs.image`
- ✅ Screenshot of webpage
- ✅ Includes goal text rendered at top

### `obs.metadata["raw_obs"]`
- ✅ Full BrowserGym observation
- ✅ Element properties (bbox, clickable, etc.)
- ✅ DOM and AXTree

---

## VLM Integration Pattern

```python
env = gym_v.make("MiniWoB/LoginUser-v0")
obs_dict, _ = env.reset()
obs = obs_dict["agent_0"]

# Build VLM prompt
vlm_prompt = f"""
{env.description}

Current Observation:
{obs.text}

[Screenshot: {obs.image}]

What action should be taken?
"""

# VLM sees:
# - Goal in description
# - Element IDs in obs.text
# - Visual confirmation in image

# VLM generates action
action = "fill('a2', 'angela')\nfill('a4', '9V')\nclick('a5')"
env.step({"agent_0": action})
```

---

## Key Benefits

1. **Goal in description**: VLM always has access to current goal
2. **Clean obs.text**: Only element IDs, easier to parse
3. **No truncation**: All visible elements included
4. **Dynamic updates**: Goal refreshes after each reset/step
5. **Visual confirmation**: Screenshot shows goal text at top
