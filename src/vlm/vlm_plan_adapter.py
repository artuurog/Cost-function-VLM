"""
VLM-based task adaptation
=========================
Adapts the learned PDDL problem and plan to the current workspace (Sec. III-E):
the VLM receives the learned task description (domain, problem, plan), the
current perception output (workspace image and object positions) and the PDDL
templates, and returns the adapted problem and plan.
"""

import base64
import io
import re
from pathlib import Path

from PIL import Image


USE_LOCAL_INFERENCE = False

VLM_MODEL = "allenai/Molmo2-8B"

HF_TOKEN = ""

# --- Input / output paths --------------------------------------------------
WORKSPACE_IMAGE = "workspace.jpg"     # current scene image
DOMAIN_FILE     = "domain.pddl"       # learned task domain
PROBLEM_FILE    = "problem.pddl"      # learned task problem
PLAN_FILE       = "plan.pddl"         # learned task plan
TEMPLATES_DIR   = "pddl/templates"    # generic PDDL templates
OUTPUT_PROBLEM  = "adapted_problem.pddl"
OUTPUT_PLAN     = "adapted_plan.pddl"

# Perception output: {label: (x, y, z)} position of each object and target
# location in the robot frame [mm]
OBJECT_POSITIONS = {}

# --- Inference parameters --------------------------------------------------
HF_ROUTER_BASE_URL = "https://router.huggingface.co/v1"
MAX_NEW_TOKENS     = 2048
TEMPERATURE        = 0.0


_ACTION_RE = re.compile(
    r"^\(\s*([a-zA-Z_][a-zA-Z0-9_\-]*)"        # action name
    r"((?:\s+[a-zA-Z_][a-zA-Z0-9_\-]*)*)"      
    r"\s*\)$"
)


def read_text(path: str) -> str:
    """Read a UTF-8 text file (e.g. a PDDL file)."""
    return Path(path).read_text(encoding="utf-8")


def load_pil_image(path: str) -> Image.Image:
    """Load an image file as an RGB PIL image (used by the local backend)."""
    return Image.open(path).convert("RGB")


def encode_image_base64(path: str) -> str:
    """
    Load an image file and return it as a base64-encoded JPEG string.
    """
    image = load_pil_image(path)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def format_object_positions(object_positions: dict) -> str:
    """Render the robot-frame positions as 'label: (x, y, z)' lines."""
    if not object_positions:
        return "(no object positions provided)"
    return "\n".join(f"  {label}: ({', '.join(str(c) for c in position)})"
                     for label, position in object_positions.items())


# ===========================================================================
# Prompt construction
# ===========================================================================

# Role / behaviour instructions for the VLM
SYSTEM_INSTRUCTION = (
    "You are a task-adaptation module for a robotic manipulator. You receive the "
    "learned task description (PDDL domain, problem and plan), the PDDL problem and "
    "plan templates, an image of the current workspace, and the positions of the "
    "objects and target locations detected in it, in the robot frame. Associate the "
    "symbolic objects and target locations "
    "of the learned task with the corresponding entities in the current scene, then "
    "adapt the problem and the plan so that their initial state and action arguments "
    "are consistent with the observed scene. Preserve the task objective and the "
    "action semantics; use only actions defined in the domain."
)


def build_adaptation_prompt(domain_text: str,
                            problem_text: str,
                            plan_text: str,
                            object_positions: dict,
                            templates: dict) -> str:
    """
    Build the textual prompt for the VLM. The image is attached separately by
    the backend; this function only assembles the symbolic context and the
    output format.
    """
    positions_block = format_object_positions(object_positions)
    return (
        "Adapt the learned task to the current workspace shown in the image.\n\n"
        f"=== LEARNED PDDL DOMAIN ===\n{domain_text.strip()}\n\n"
        f"=== LEARNED PDDL PROBLEM ===\n{problem_text.strip()}\n\n"
        f"=== LEARNED PDDL PLAN ===\n{plan_text.strip()}\n\n"
        f"=== PROBLEM TEMPLATE ===\n{templates['problem'].strip()}\n\n"
        f"=== PLAN TEMPLATE ===\n{templates['plan'].strip()}\n\n"
        "=== PERCEPTION OUTPUT (robot frame x, y, z in mm) ===\n"
        f"{positions_block}\n\n"
        "=== OUTPUT ===\n"
        "Return the adapted problem and plan, each wrapped in the exact delimiters "
        "below, with valid PDDL inside and nothing else between the tags:\n"
        "<PROBLEM>\n(define (problem ...) (:domain ...) ...)\n</PROBLEM>\n"
        "<PLANNER>\n(one grounded action per line, in execution order)\n</PLANNER>\n"
    )


# ===========================================================================
# VLM backends
# ===========================================================================

def call_vlm_api(image_path: str, prompt: str,
                 model: str, hf_token: str) -> str:
    """
    Query the VLM through the HuggingFace Inference router using the
    OpenAI-compatible client (same pattern as track_objects.py).
    """
    from openai import OpenAI  # imported lazily so local runs don't need it

    if not hf_token:
        raise ValueError("HF_TOKEN is empty but the API backend is selected.")

    client = OpenAI(base_url=HF_ROUTER_BASE_URL, api_key=hf_token)
    b64_image = encode_image_base64(image_path)

    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTION},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_image}"},
                },
            ],
        },
    ]

    print(f"  Calling VLM via HuggingFace router: {model}")
    completion = client.chat.completions.create(
        model=model,
        messages=messages,
        max_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
    )
    return completion.choices[0].message.content


def call_vlm_local(image_path: str, prompt: str, model: str) -> str:
    """
    Run the VLM locally with HuggingFace transformers.

    """
    import torch
    from transformers import AutoProcessor, AutoModelForImageTextToText

    token = HF_TOKEN or None
    print(f"  Loading local VLM: {model}")
    processor = AutoProcessor.from_pretrained(
        model, trust_remote_code=True, token=token
    )
    vlm = AutoModelForImageTextToText.from_pretrained(
        model, torch_dtype="auto", device_map="auto",
        trust_remote_code=True, token=token,
    )

    image = load_pil_image(image_path)
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_INSTRUCTION}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    text = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=text, images=[image], return_tensors="pt").to(vlm.device)

    print("  Generating adapted problem and plan...")
    with torch.no_grad():
        generated = vlm.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
        )

    new_tokens = generated[:, inputs["input_ids"].shape[1]:]
    return processor.batch_decode(new_tokens, skip_special_tokens=True)[0]


def generate_plan_text(image_path: str, prompt: str) -> str:
    """Dispatch to the selected backend and return the raw VLM response."""
    if USE_LOCAL_INFERENCE:
        return call_vlm_local(image_path, prompt, VLM_MODEL)
    return call_vlm_api(image_path, prompt, VLM_MODEL, HF_TOKEN)


# ===========================================================================
# Domain parsing + plan validation
# ===========================================================================

def parse_domain_action_arity(domain_text: str) -> dict:
    """
    Lightweight PDDL domain parser: return {action_name: parameter_count}.
    """
    arity = {}
    pattern = re.compile(
        r"\(\s*:action\s+([a-zA-Z0-9_\-]+).*?:parameters\s*\((.*?)\)",
        re.IGNORECASE | re.DOTALL,
    )
    for match in pattern.finditer(domain_text):
        name = match.group(1).lower()
        params_blob = match.group(2)
        n_params = len(re.findall(r"\?[a-zA-Z0-9_\-]+", params_blob))
        arity[name] = n_params
    return arity


def extract_plan_actions(raw_text: str) -> list:
    """
    Extract grounded action lines from the raw VLM response.

    Tolerates surrounding prose, code fences, bullets and numbering: only lines
    that match the grounded-action grammar are kept.
    """
    actions = []
    for raw in raw_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("```"):
            continue
        # Strip common list prefixes (bullets / numbering); the leading '(' of
        # an action is never stripped because it is not in the strip set.
        line = line.lstrip("-*0123456789. ").strip()
        if _ACTION_RE.match(line):
            actions.append(line)
    return actions


def validate_plan(actions: list, action_arity: dict) -> list:
    """
    Check every grounded action against the domain action signatures.
    Returns a list of human-readable warnings (empty if the plan is clean).
    """
    warnings = []
    for action in actions:
        match = _ACTION_RE.match(action)
        name = match.group(1).lower()
        params = match.group(2).split()
        if name not in action_arity:
            warnings.append(f"unknown action '{name}' (not defined in domain): {action}")
        elif action_arity[name] != len(params):
            warnings.append(
                f"action '{name}' arity mismatch: domain expects "
                f"{action_arity[name]} params, got {len(params)}: {action}"
            )
    return warnings


# ===========================================================================
# Response parsing and output
# ===========================================================================

_SECTION_RE = {
    "problem": re.compile(r"<PROBLEM>\s*(.*?)\s*</PROBLEM>", re.DOTALL | re.IGNORECASE),
    "planner": re.compile(r"<PLANNER>\s*(.*?)\s*</PLANNER>", re.DOTALL | re.IGNORECASE),
}
_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$", re.MULTILINE)


def parse_sections(text: str) -> dict:
    """Extract the <PROBLEM> and <PLANNER> sections from the VLM response."""
    sections = {}
    for name, pattern in _SECTION_RE.items():
        match = pattern.search(text)
        if match is None:
            raise ValueError(
                f"No <{name.upper()}> ... </{name.upper()}> section in the VLM "
                f"output. Raw output:\n{text}"
            )
        sections[name] = _FENCE_RE.sub("", match.group(1)).strip()
    return sections


def load_templates(templates_dir: str) -> dict:
    """Read the generic problem and plan templates."""
    directory = Path(templates_dir)
    return {name: (directory / f"{name}_template.pddl").read_text(encoding="utf-8")
            for name in ("problem", "plan")}


def write_plan(actions: list, output_path: str, model_name: str) -> None:
    """Write the grounded plan to *output_path* (parseable by pddl2rapid.py)."""
    header = [
        "; adapted grounded plan",
        f"; generated by the VLM task adapter (model: {model_name})",
        "; one grounded action per line; consumed by pddl2rapid.py",
        "",
    ]
    Path(output_path).write_text(
        "\n".join(header + actions) + "\n", encoding="utf-8"
    )
    print(f"  Plan written to: {output_path}  ({len(actions)} actions)")


# ===========================================================================
# Top-level adapter
# ===========================================================================

def adapt_task(image_path: str,
               object_positions: dict,
               domain_text: str,
               problem_text: str,
               plan_text: str,
               templates: dict) -> tuple:
    """
    Adapt the learned problem and plan to the scene in *image_path*.

    Returns (adapted_problem_text, adapted_plan_actions). Plan actions that do
    not match the domain signatures are reported as warnings.
    """
    prompt   = build_adaptation_prompt(domain_text, problem_text, plan_text,
                                       object_positions, templates)
    sections = parse_sections(generate_plan_text(image_path, prompt))

    actions = extract_plan_actions(sections["planner"])
    if not actions:
        print("  [WARNING] No grounded actions in the adapted plan.")
    for w in validate_plan(actions, parse_domain_action_arity(domain_text)):
        print(f"  [WARNING] {w}")
    return sections["problem"], actions


def adapt_plan(image_path: str,
               object_positions: dict,
               domain_file: str,
               problem_file: str,
               plan_file: str,
               output_problem: str,
               output_plan: str) -> list:
    """
    Run the task adaptation from files and write the adapted problem and plan.
    Returns the list of grounded action strings.
    """
    print("=== VLM Task Adapter ===")
    print(f"  Backend : {'local (transformers)' if USE_LOCAL_INFERENCE else 'HuggingFace API'}")
    print(f"  Model   : {VLM_MODEL}")
    print(f"  Image   : {image_path}")

    problem, actions = adapt_task(
        image_path, object_positions,
        read_text(domain_file), read_text(problem_file), read_text(plan_file),
        load_templates(TEMPLATES_DIR),
    )
    Path(output_problem).write_text(problem + "\n", encoding="utf-8")
    print(f"  Problem written to: {output_problem}")
    write_plan(actions, output_plan, VLM_MODEL)
    print("=== Done ===")
    return actions


def main() -> None:
    adapt_plan(
        image_path=WORKSPACE_IMAGE,
        object_positions=OBJECT_POSITIONS,
        domain_file=DOMAIN_FILE,
        problem_file=PROBLEM_FILE,
        plan_file=PLAN_FILE,
        output_problem=OUTPUT_PROBLEM,
        output_plan=OUTPUT_PLAN,
    )


if __name__ == "__main__":
    main()
