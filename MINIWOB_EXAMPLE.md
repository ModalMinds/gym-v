# MiniWoB Environment Output Examples

This document shows actual outputs from the MiniWoB adapter.

## Example 1: ClickTest-v0 (Simple Click Task)

```python
import gym_v

env = gym_v.make("MiniWoB/ClickTest-v0")

# Get environment description (static, same for all episodes)
print(env.description)
```

**Output - `env.description`:**
```
MiniWoB Task: click-test

You are interacting with a web page to complete a task.
The specific goal will be shown in each observation.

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

select_option(bid: str, value: str)
    Examples:
        select_option('a48', 'option1')

click(bid: str)
    Examples:
        click('a51')

dblclick(bid: str)
    Examples:
        dblclick('a12')

hover(bid: str)
    Examples:
        hover('a3')

press(bid: str, key_comb: str)
    Examples:
        press('a12', 'Enter')
        press('a48', 'Control+a')

focus(bid: str)
    Examples:
        focus('a89')

clear(bid: str)
    Examples:
        clear('a51')

Multiple actions can be provided at once, but will be executed sequentially without any feedback from the page.
More than 2-3 actions usually leads to failure or unexpected behavior. Example:
fill('a12', "example")
click('a51')


Notes:
- Elements are identified by 'bid' (browser ID) attributes
- Use the bid from the observation to interact with specific elements
- Actions use Python function call syntax
- Multiple actions can be chained with newlines

Example action sequences:
  click('a5')
  fill('username', 'john')
  fill('password', 'secret123')
  click('login_button')
```

```python
# Reset and get observation (dynamic, changes each episode)
obs_dict, info = env.reset(seed=42)
obs = obs_dict["agent_0"]

print(obs.text)
```

**Output - `obs.text` (Episode 1):**
```
Goal: Click on the "Click Me!" button.

Visible elements: a1
```

**Screenshot (`obs.image`):**
- Shows a white area with a button labeled "Click Me!"
- Element `a1` is the button

**VLM Action:**
```python
action = "click('a1')"
env.step({"agent_0": action})
# Task completed! ✓
```

---

## Example 2: LoginUser-v0 (Form Filling)

```python
env = gym_v.make("MiniWoB/LoginUser-v0")
obs_dict, info = env.reset(seed=42)
obs = obs_dict["agent_0"]

print(obs.text)
```

**Output - `obs.text`:**
```
Goal: Enter the username "angela" and the password "9V" into the text fields and press login.

Visible elements: a1, a2, a3, a4, a5
```

**Element breakdown:**
- `a1`: Username label text
- `a2`: Username input field
- `a3`: Password label text
- `a4`: Password input field
- `a5`: Login button

**VLM Action Sequence:**
```python
action = """fill('a2', 'angela')
fill('a4', '9V')
click('a5')"""

env.step({"agent_0": action})
# Task completed! ✓
```

---

## Example 3: ChooseList-v0 (Dropdown Selection)

```python
env = gym_v.make("MiniWoB/ChooseList-v0")
obs_dict, info = env.reset(seed=123)
obs = obs_dict["agent_0"]

print(obs.text)
```

**Output - `obs.text`:**
```
Goal: Select "Montenegro" from the dropdown and click Submit.

Visible elements: a1, a2, a3
```

**Element breakdown:**
- `a1`: Dropdown select element
- `a2`: Submit button
- `a3`: (possibly label or container)

**VLM Action Sequence:**
```python
action = """select_option('a1', 'Montenegro')
click('a2')"""

env.step({"agent_0": action})
# Task completed! ✓
```

---

## Example 4: ClickButton-v0 (Multiple Buttons)

```python
env = gym_v.make("MiniWoB/ClickButton-v0")
obs_dict, info = env.reset(seed=456)
obs = obs_dict["agent_0"]

print(obs.text)
```

**Output - `obs.text`:**
```
Goal: Click on the "Submit" button.

Visible elements: a1, a2, a3, a4, a5, a6, a7, a8
```

**Scenario:**
- Multiple buttons displayed: "Cancel", "Submit", "Reset", "Back", "Next"
- VLM needs to identify which element corresponds to "Submit"
- Elements a1-a8 are various form elements and buttons

**VLM Action:**
```python
# VLM analyzes the screenshot to determine which bid is the Submit button
action = "click('a3')"  # Assuming a3 is the Submit button
env.step({"agent_0": action})
```

---

## Example 5: Coordinate-based Action (with coord subset)

```python
env = gym_v.make("MiniWoB/ClickTest-v0")  # Uses ["bid", "coord"] actions
obs_dict, info = env.reset()
obs = obs_dict["agent_0"]

# Access element coordinates from metadata
raw_obs = obs.metadata["raw_obs"]
button_props = raw_obs["extra_element_properties"]["a1"]

print(f"Button 'a1' bounding box: {button_props['bbox']}")
# Output: [50, 100, 120, 40]  # [x, y, width, height]
```

**Two ways to click:**

**Method 1: Using bid**
```python
action = "click('a1')"
```

**Method 2: Using coordinates**
```python
x, y, width, height = button_props['bbox']
center_x = x + width / 2
center_y = y + height / 2
action = f"mouse_click({center_x}, {center_y})"
```

---

## Summary of Output Structure

### Static (env.description)
- Task name
- Available actions with signatures
- Usage examples
- Element identification method

### Dynamic (obs.text)
- **Goal**: Specific task instruction (changes each episode)
- **Visible elements**: ALL element IDs with visibility > 0.5 (no truncation)

### Additional (obs.metadata["raw_obs"])
- `extra_element_properties`: Full element info (bbox, visibility, clickable)
- `dom_object`: DOM tree structure
- `axtree_object`: Accessibility tree
- `screenshot`: Base64 encoded image
- `url`: Current page URL

---

## Integration with VLM

```python
env = gym_v.make("MiniWoB/LoginUser-v0")

# 1. Get task description (one-time, at start)
system_prompt = env.description

# 2. Get observation
obs_dict, _ = env.reset()
obs = obs_dict["agent_0"]

# 3. Build VLM prompt
vlm_prompt = f"""
{system_prompt}

Current Observation:
{obs.text}

[Image: {obs.image}]

What action(s) should be taken?
"""

# 4. VLM generates action
vlm_response = "fill('a2', 'angela')\nfill('a4', '9V')\nclick('a5')"

# 5. Execute action
next_obs, reward, done, truncated, info = env.step({"agent_0": vlm_response})
```
