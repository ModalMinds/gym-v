# MiniWoB++ in gym-v (scheme A wrapper)

This integration is a **thin wrapper** around the external [`miniwob`](https://github.com/Farama-Foundation/miniwob-plusplus) package.
`gym-v` does **not** vendor MiniWoB++ HTML assets or Selenium glue code.

## Install

### 1) Install Python deps

From the `gym-v/` directory:

```bash
pip install -e .[miniwob]
```

Note: the PyPI package `miniwob==1.0` pins `Gymnasium==0.29.0`, which conflicts
with `gym-v` (gym-v requires `gymnasium>=1.2.2`). The `gym-v[miniwob]` extra
installs MiniWoB++ from the upstream git repo to avoid this pinning.

### 2) Install a browser + WebDriver (Chrome/Chromium + chromedriver)

MiniWoB++ uses **Selenium WebDriver**. You need:

- **Chrome** or **Chromium**
- a matching **chromedriver** available on `PATH`

#### Ubuntu/Debian (recommended simplest path)

```bash
sudo apt update
sudo apt install -y chromium chromium-driver
```

Then verify:

```bash
chromium --version || true
chromedriver --version
```

#### Manual install (any Linux)

1. Install Chrome/Chromium (system package or official installer)
2. Download **chromedriver** that matches your browser version
3. Put `chromedriver` into a directory on `PATH`, e.g.:

```bash
sudo mv chromedriver /usr/local/bin/chromedriver
sudo chmod +x /usr/local/bin/chromedriver
chromedriver --version
```

Reference: Selenium driver install docs: `https://www.selenium.dev/documentation/webdriver/getting_started/install_drivers/`

## Usage

### Make an env

Two IDs are registered:

- `MiniWoB/MiniWoB-v0` (generic wrapper; pass `subdomain=...`)
- `MiniWoB/click-test-2-v0` (convenience example)

Example:

```python
import gym_v
import gym_v.envs  # registers built-in envs

env = gym_v.make("MiniWoB/click-test-2-v0")
obs, info = env.reset(seed=0)

# obs.image is a PIL.Image (from MiniWoB screenshot)
# obs.text is the task utterance
# obs.metadata contains dom_elements/fields/miniwob_info
print(obs.text)
print(len(obs.metadata["dom_elements"]))

obs, reward, terminated, truncated, info = env.step("click_xy[0.5,0.5]")
env.close()
```

### Action DSL supported by the wrapper

- `none`
- `click_ref[<ref>]` (DOM element reference id)
- `click_xy[x,y]`
  - if `x,y` in \([0,1]\), treated as **normalized** coords
  - otherwise treated as **pixel** coords
- `type[<text>]`
- `press[<key>]` (must be in MiniWoB `allowed_keys`)

## Troubleshooting

### “MiniWoB++ is not installed”

You didn’t install extras:

```bash
pip install -e .[miniwob]
```

### WebDriver errors (chromedriver not found / version mismatch)

Symptoms:
- `selenium.common.exceptions.WebDriverException`
- messages about “chromedriver executable needs to be in PATH”
- “session not created: This version of ChromeDriver only supports Chrome version …”

Fix:
- Ensure `chromedriver --version` runs
- Ensure chromedriver major version matches your Chrome/Chromium major version

### Headless / display issues

Default `render_mode=None` is headless. If you set `render_mode="human"`, you need an X server / GUI.



This integration is a **thin wrapper** around the external [`miniwob`](https://github.com/Farama-Foundation/miniwob-plusplus) package.
`gym-v` does **not** vendor MiniWoB++ HTML assets or Selenium glue code.

## Install

### 1) Install Python deps

From the `gym-v/` directory:

```bash
pip install -e .[miniwob]
```

Note: the PyPI package `miniwob==1.0` pins `Gymnasium==0.29.0`, which conflicts
with `gym-v` (gym-v requires `gymnasium>=1.2.2`). The `gym-v[miniwob]` extra
installs MiniWoB++ from the upstream git repo to avoid this pinning.

### 2) Install a browser + WebDriver (Chrome/Chromium + chromedriver)

MiniWoB++ uses **Selenium WebDriver**. You need:

- **Chrome** or **Chromium**
- a matching **chromedriver** available on `PATH`

#### Ubuntu/Debian (recommended simplest path)

```bash
sudo apt update
sudo apt install -y chromium chromium-driver
```

Then verify:

```bash
chromium --version || true
chromedriver --version
```

#### Manual install (any Linux)

1. Install Chrome/Chromium (system package or official installer)
2. Download **chromedriver** that matches your browser version
3. Put `chromedriver` into a directory on `PATH`, e.g.:

```bash
sudo mv chromedriver /usr/local/bin/chromedriver
sudo chmod +x /usr/local/bin/chromedriver
chromedriver --version
```

Reference: Selenium driver install docs: `https://www.selenium.dev/documentation/webdriver/getting_started/install_drivers/`

## Usage

### Make an env

Two IDs are registered:

- `MiniWoB/MiniWoB-v0` (generic wrapper; pass `subdomain=...`)
- `MiniWoB/click-test-2-v0` (convenience example)

Example:

```python
import gym_v
import gym_v.envs  # registers built-in envs

env = gym_v.make("MiniWoB/click-test-2-v0")
obs, info = env.reset(seed=0)

# obs.image is a PIL.Image (from MiniWoB screenshot)
# obs.text is the task utterance
# obs.metadata contains dom_elements/fields/miniwob_info
print(obs.text)
print(len(obs.metadata["dom_elements"]))

obs, reward, terminated, truncated, info = env.step("click_xy[0.5,0.5]")
env.close()
```

### Action DSL supported by the wrapper

- `none`
- `click_ref[<ref>]` (DOM element reference id)
- `click_xy[x,y]`
  - if `x,y` in \([0,1]\), treated as **normalized** coords
  - otherwise treated as **pixel** coords
- `type[<text>]`
- `press[<key>]` (must be in MiniWoB `allowed_keys`)

## Troubleshooting

### “MiniWoB++ is not installed”

You didn’t install extras:

```bash
pip install -e .[miniwob]
```

### WebDriver errors (chromedriver not found / version mismatch)

Symptoms:
- `selenium.common.exceptions.WebDriverException`
- messages about “chromedriver executable needs to be in PATH”
- “session not created: This version of ChromeDriver only supports Chrome version …”

Fix:
- Ensure `chromedriver --version` runs
- Ensure chromedriver major version matches your Chrome/Chromium major version

### Headless / display issues

Default `render_mode=None` is headless. If you set `render_mode="human"`, you need an X server / GUI.
