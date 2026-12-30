"""Load the role prompts kept as Markdown files in ``templates/roles/``."""

from pathlib import Path


ROLE_PROMPTS_DIR = Path(__file__).resolve().parents[2] / "templates" / "roles"


def load_role_prompt(name: str, **values: object) -> str:
    """Read one role prompt and fill in its ``{placeholders}``.

    Parameters
    ----------
    name : str
        File name in ``templates/roles/`` without ``.md``.
    **values : object
        Value for each placeholder in the file.

    Returns
    -------
    str
        The finished prompt.
    """
    template = (ROLE_PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8")
    return template.strip().format(**values)
