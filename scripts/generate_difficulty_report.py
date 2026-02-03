import argparse
import base64
import importlib
import inspect
from io import BytesIO
import pkgutil

from PIL import Image

from gym_v import Env

# Domains to process
DOMAINS = ["gamerl", "perception", "reasongym", "rlve", "sphinx", "textarena", "vgrp"]


def get_env_classes(target_domain=None):
    env_classes = []

    domains = [target_domain] if target_domain else DOMAINS

    # Iterate over domains
    for domain in domains:
        package_name = f"gym_v.envs.{domain}"
        try:
            package = importlib.import_module(package_name)
        except ImportError as e:
            print(f"Error importing domain {domain}: {e}")
            continue

        # Iterate over modules in domain
        if hasattr(package, "__path__"):
            for _, modname, _ in pkgutil.iter_modules(package.__path__):
                if modname == "parameter_controllers":
                    continue

                module_fullname = f"{package_name}.{modname}"
                try:
                    module = importlib.import_module(module_fullname)
                except Exception as e:
                    print(f"Error importing module {module_fullname}: {e}")
                    continue

                # Find Env classes
                for name, obj in inspect.getmembers(module):
                    if inspect.isclass(obj) and issubclass(obj, Env) and obj is not Env:
                        # Exclude base classes if any (by name convention or abstract)
                        if name.endswith("BaseEnv") or name == "VGRPBaseEnv":
                            continue
                        # Avoid duplicates if imported in __init__
                        if obj.__module__ == module_fullname:
                            env_classes.append((domain, name, obj))

    return sorted(env_classes, key=lambda x: (x[0], x[1]))


def image_to_base64(img):
    if img is None:
        return ""
    if isinstance(img, list):
        if not img:
            return ""
        img = img[0]

    if not isinstance(img, Image.Image):
        try:
            # Try to convert numpy array
            img = Image.fromarray(img)
        except:
            return str(type(img))

    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()


def generate_report(
    target_domain=None, start_idx=0, end_idx=None, output_file="difficulty_report.html"
):
    all_envs = get_env_classes(target_domain)

    if end_idx is None:
        end_idx = len(all_envs)

    # Slice
    envs_to_process = all_envs[start_idx:end_idx]
    print(
        f"Processing {len(envs_to_process)} environments (from {start_idx} to {end_idx})..."
    )

    report_data = {}

    for domain, name, cls in envs_to_process:
        print(f"Processing {name} ({domain})...")
        env_data = {"domain": domain, "name": name, "difficulties": {}}

        for diff in [0, 5, 10]:
            try:
                # Instantiate
                env = cls(difficulty=diff)

                # Reset
                try:
                    obs_dict, info_dict = env.reset(seed=42)
                except Exception as e:
                    env_data["difficulties"][diff] = {"error": f"Reset failed: {e}"}
                    continue

                agent_id = next(iter(obs_dict.keys()))
                obs = obs_dict[agent_id]
                info = info_dict[agent_id]

                # Get oracle answer
                oracle_answer = info.get("oracle_answer", "N/A")

                # Get description
                description = env.description

                # Step
                action = {agent_id: str(oracle_answer)}

                try:
                    _, rewards, _, _, _ = env.step(action)
                    reward = rewards[agent_id]
                except Exception as e:
                    reward = f"Step failed: {e}"

                # Parameters
                params = {}
                for k, v in env.__dict__.items():
                    if k.startswith("_") and isinstance(
                        v, (int, float, str, tuple, bool)
                    ):
                        # Filter out internal framework vars
                        if k in ["_agent_ids", "_seed", "_difficulty", "_np_random"]:
                            continue
                        params[k] = v

                # Add to data
                env_data["difficulties"][diff] = {
                    "description": description,
                    "image": image_to_base64(obs.image),
                    "answer": str(oracle_answer),
                    "reward": str(reward),
                    "params": str(params),
                }

                env.close()

            except Exception as e:
                print(f"  Error at difficulty {diff}: {e}")
                env_data["difficulties"][diff] = {"error": str(e)}

        if domain not in report_data:
            report_data[domain] = []
        report_data[domain].append(env_data)

    # Append to existing HTML or create new?
    # For now, let's create separate files or append to JSON and render HTML later.
    # Generating HTML directly for simplicity.

    html = """
    <html>
    <head>
        <style>
            body { font-family: sans-serif; }
            table { border-collapse: collapse; width: 100%; margin-bottom: 20px; }
            th, td { border: 1px solid #ddd; padding: 8px; text-align: left; vertical-align: top; }
            th { background-color: #f2f2f2; }
            img { max-width: 300px; max-height: 300px; }
            .domain-header { background-color: #333; color: white; padding: 10px; margin-top: 30px; }
            .env-header { background-color: #666; color: white; padding: 5px; margin-top: 10px; }
            .param-diff { color: red; font-weight: bold; }
        </style>
    </head>
    <body>
    <h1>Gym-V Difficulty Report</h1>
    """

    for domain, envs in report_data.items():
        html += f"<h2 class='domain-header'>Domain: {domain}</h2>"

        for env in envs:
            html += f"<h3 class='env-header'>{env['name']}</h3>"
            html += "<table><tr><th>Feature</th><th>Difficulty 0</th><th>Difficulty 5</th><th>Difficulty 10</th></tr>"

            # Rows
            for feature in ["description", "image", "answer", "reward", "params"]:
                html += f"<tr><td><b>{feature.capitalize()}</b></td>"
                for diff in [0, 5, 10]:
                    d = env["difficulties"].get(diff, {})
                    if "error" in d:
                        html += f"<td>Error: {d['error']}</td>"
                    else:
                        val = d.get(feature, "")
                        if feature == "image" and val:
                            html += f"<td><img src='data:image/png;base64,{val}'></td>"
                        elif feature == "description":
                            html += f"<td>{val[:200]}...</td>"
                        else:
                            html += f"<td>{val}</td>"
                html += "</tr>"
            html += "</table>"

    html += "</body></html>"

    with open(output_file, "w") as f:
        f.write(html)
    print(f"Report generated: {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", type=str, help="Target domain (optional)")
    parser.add_argument("--start", type=int, default=0, help="Start index")
    parser.add_argument("--end", type=int, default=None, help="End index")
    parser.add_argument(
        "--out", type=str, default="difficulty_report.html", help="Output file"
    )

    args = parser.parse_args()

    generate_report(args.domain, args.start, args.end, args.out)
